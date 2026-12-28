"""Frozen `HuggingFaceH4/MATH-500` benchmark: exporter, LaTeX/SymPy grader, and `maj@k`/`pass@k` runner."""

from __future__ import annotations

import json
import re
import time
import uuid
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

from models import load_model_from_ckpt
from shared.benchmarks import resolve_depth_kwargs
from shared.benchmarks.sampling import decode_batch, strip_think, summarize_voting
from shared.evaluation.manifest import digest, fingerprint
from shared.posttrain.format import encode_prompt_prefix

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MATH500_BUNDLE = ROOT / "data" / "eval" / "math500_v1"
MATH500_VERSION = "math500_v1"
MATH500_SPLITS = ("smoke", "pilot", "confirm", "full")

_FRAC_RE = re.compile(r"\\(?:d|t)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
_TEXT_WRAP_RE = re.compile(r"\\(?:text|mathrm|mathbf|operatorname)\s*\{([^{}]*)\}")
_FINAL_CUE_RE = re.compile(r"(?:####|the\s+(?:final\s+)?answer\s+is[:\s]*)(.+?)$", re.IGNORECASE | re.MULTILINE)


def extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last `\\boxed{...}` (or `\\fbox{...}`) with balanced braces."""
    if not text:
        return None
    matches = list(re.finditer(r"\\(?:boxed|fbox)\s*\{", text))
    if not matches:
        return None
    for m in reversed(matches):
        idx = m.end()
        depth = 1
        chars: list[str] = []
        while idx < len(text) and depth > 0:
            ch = text[idx]
            if ch == "{":
                depth += 1
                chars.append(ch)
            elif ch == "}":
                depth -= 1
                if depth > 0:
                    chars.append(ch)
            else:
                chars.append(ch)
            idx += 1
        if depth == 0:
            return "".join(chars).strip()
    return None


def extract_math_answer(text: str, *, strip_thinking: bool = True) -> str | None:
    """Extract final answer from a MATH-500 completion (`\\boxed{...}`, `####`, or final cue)."""
    body = strip_think(text) if strip_thinking else text
    if not body or not body.strip():
        return None
    boxed = extract_last_boxed(body)
    if boxed is not None:
        return boxed
    # Fallback: check original text if model boxed inside an unclosed <think>
    if strip_thinking:
        boxed_raw = extract_last_boxed(text)
        if boxed_raw is not None:
            return boxed_raw
    cues = list(_FINAL_CUE_RE.finditer(body))
    if cues:
        cand = cues[-1].group(1).strip().rstrip(".")
        if cand:
            return cand
    return None


def normalize_math_expr(expr: str) -> str:
    """Canonicalize common LaTeX formatting differences before exact/symbolic comparison."""
    s = expr.strip()
    s = s.strip("$").strip()
    s = s.rstrip(".").strip()
    for pat in (r"\\left", r"\\right", r"\\!", r"\\,", r"\\;", r"\\:", r"\\quad", r"\\qquad", r"\\displaystyle"):
        s = re.sub(pat, "", s)
    # Unwrap \text{...}, \mathrm{...}
    for _ in range(3):
        nxt = _TEXT_WRAP_RE.sub(r"\1", s)
        if nxt == s:
            break
        s = nxt
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\circ", "")
    s = s.replace("\\%", "%").replace("\\$", "")
    s = re.sub(r"\s+", "", s)
    # Strip trailing unit words after numbers like "42cm" only? Keep conservative: strip commas in numbers.
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    return s


def _try_rational(norm: str) -> Fraction | None:
    """Parse plain integers, decimals, or simple `\\frac{a}{b}` / `a/b` into an exact Fraction."""
    if not norm:
        return None
    s = norm.rstrip("%")
    # Convert single-level \frac{a}{b} -> (a)/(b)
    m = _FRAC_RE.fullmatch(s)
    if m:
        num = _try_rational(m.group(1))
        den = _try_rational(m.group(2))
        if num is not None and den is not None and den != 0:
            return num / den
        return None
    if re.fullmatch(r"[+-]?\d+/[+-]?\d+", s):
        a, b = s.split("/")
        if int(b) != 0:
            return Fraction(int(a), int(b))
    try:
        d = Decimal(s)
        if d.is_finite():
            return Fraction(d)
    except InvalidOperation:
        pass
    return None


def _try_sympy_equal(a: str, b: str) -> bool:
    """Optional symbolic equivalence via SymPy (safe fallback if SymPy isn't installed)."""
    try:
        import sympy as sp  # type: ignore[import-untyped]
    except ImportError:
        return False

    def _to_expr(s: str):
        # Convert simple \frac{x}{y} and \sqrt{x} into sympy-parseable syntax
        t = s
        for _ in range(4):
            nxt = _FRAC_RE.sub(r"((\1)/(\2))", t)
            if nxt == t:
                break
            t = nxt
        t = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"sqrt(\1)", t)
        t = t.replace("\\pi", "pi").replace("^", "**")
        if "\\" in t:
            return None
        return sp.sympify(t, locals={"pi": sp.pi, "sqrt": sp.sqrt, "e": sp.E})

    try:
        ea = _to_expr(a)
        eb = _to_expr(b)
        if ea is None or eb is None:
            return False
        diff = sp.simplify(ea - eb)
        if diff == 0:
            return True
        if ea.is_number and eb.is_number:
            return abs(complex(ea.evalf()) - complex(eb.evalf())) < 1e-6
    except Exception:
        return False
    return False


def math_equivalent(pred: str | None, target: str | None) -> bool:
    """Check mathematical equivalence between predicted and gold MATH-500 answers."""
    if pred is None or target is None:
        return False
    na = normalize_math_expr(pred)
    nb = normalize_math_expr(target)
    if not na or not nb:
        return False
    if na == nb or na.lower() == nb.lower():
        return True
    ra, rb = _try_rational(na), _try_rational(nb)
    if ra is not None and rb is not None:
        return ra == rb
    return _try_sympy_equal(na, nb)


def grade_math500_completion(
    completion: str,
    target: str,
    *,
    stop: str = "eos",
    strip_thinking: bool = True,
) -> dict[str, Any]:
    pred = None if stop == "limit" and extract_last_boxed(completion) is None else extract_math_answer(
        completion, strip_thinking=strip_thinking
    )
    ok = math_equivalent(pred, target) if pred is not None else False
    status = "pass" if ok else ("limit" if stop == "limit" and pred is None else ("invalid" if pred is None else "wrong"))
    return {
        "status": status,
        "correct": int(ok),
        "valid": int(pred is not None),
        "prediction": pred,
    }


def prepare_math500_bundle(out_dir: Path = DEFAULT_MATH500_BUNDLE, *, revision: str | None = None) -> Path:
    """Export and freeze `HuggingFaceH4/MATH-500` test split locally."""
    try:
        from datasets import load_dataset  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "`datasets` is not installed. Run with:\n"
            "  uv run --with datasets hula-bench math500 prepare"
        ) from exc

    if out_dir.exists() and (out_dir / "manifest.json").exists():
        raise FileExistsError(f"MATH-500 bundle already exists at {out_dir}; pass a new --bundle path to rebuild.")

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test", revision=revision)
    rows: list[dict[str, Any]] = []
    for idx, r in enumerate(ds):
        uid = str(r.get("unique_id") or f"math500_{idx:04d}")
        rows.append(
            {
                "id": f"math500/{idx:04d}",
                "unique_id": uid,
                "level": int(r.get("level", 0) or 0),
                "subject": str(r.get("subject", "unknown")),
                "problem": str(r["problem"]).strip(),
                "answer": str(r["answer"]).strip(),
            }
        )

    # Deterministic stratified pilot (20 per level 1..5 = 100 items), smoke (10 items), confirm (400), full (500).
    by_level: dict[int, list[str]] = defaultdict(list)
    for row in rows:
        by_level[row["level"]].append(row["id"])
    pilot_ids: list[str] = []
    for lvl in sorted(by_level):
        pilot_ids.extend(by_level[lvl][:20])
    pilot_set = set(pilot_ids)
    # Top up to 100 if levels are uneven
    for row in rows:
        if len(pilot_ids) >= 100:
            break
        if row["id"] not in pilot_set:
            pilot_ids.append(row["id"])
            pilot_set.add(row["id"])

    smoke_ids = [by_level[lvl][0] for lvl in sorted(by_level) if by_level[lvl]][:10]
    confirm_ids = [r["id"] for r in rows if r["id"] not in pilot_set]
    full_ids = [r["id"] for r in rows]

    out_dir.mkdir(parents=True, exist_ok=True)
    prompts_path = out_dir / "prompts.jsonl"
    keys_path = out_dir / "keys.jsonl"

    with prompts_path.open("w", encoding="utf-8") as pf, keys_path.open("w", encoding="utf-8") as kf:
        for row in rows:
            prompt_text = (
                f"Problem:\n{row['problem']}\n\n"
                "Solve step by step and put your final answer inside \\boxed{...}.\nAnswer:"
            )
            pf.write(
                json.dumps(
                    {
                        "id": row["id"],
                        "level": row["level"],
                        "subject": row["subject"],
                        "prompt": prompt_text,
                        "cap": 512,
                        "stops": ["\nProblem:", "\n\nProblem:"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            kf.write(
                json.dumps(
                    {
                        "id": row["id"],
                        "unique_id": row["unique_id"],
                        "level": row["level"],
                        "subject": row["subject"],
                        "answer": row["answer"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    manifest = {
        "version": MATH500_VERSION,
        "dataset": "HuggingFaceH4/MATH-500",
        "split": "test",
        "revision": revision,
        "n_items": len(rows),
        "prompts_sha256": digest(prompts_path),
        "keys_sha256": digest(keys_path),
        "splits": {
            "smoke": smoke_ids,
            "pilot": pilot_ids,
            "confirm": confirm_ids,
            "full": full_ids,
        },
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared MATH-500 bundle ({len(rows)} items) -> {out_dir}")
    print(f"manifest sha256: {digest(manifest_path)}")
    return out_dir


def load_math500_split(bundle_dir: Path, split: str) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    if split not in manifest["splits"]:
        raise ValueError(f"Unknown MATH-500 split {split!r}; expected one of {list(manifest['splits'])}")
    wanted = set(manifest["splits"][split])
    prompts = [
        json.loads(line)
        for line in (bundle_dir / "prompts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    keys_list = [
        json.loads(line)
        for line in (bundle_dir / "keys.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_id_p = {p["id"]: p for p in prompts if p["id"] in wanted}
    by_id_k = {k["id"]: k for k in keys_list if k["id"] in wanted}
    ordered_prompts = [by_id_p[i] for i in manifest["splits"][split] if i in by_id_p]
    return manifest, ordered_prompts, by_id_k


def summarize_math500_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    pass1 = sum(int(r["correct"]) for r in rows)
    valid = sum(int(r["valid"]) for r in rows)

    summary: dict[str, Any] = {
        "n": n,
        "hits": pass1,
        "pass_at_1": pass1 / max(1, n),
        "valid_rate": valid / max(1, n),
        "avg_new_tokens": sum(int(r.get("new_tokens", 0)) for r in rows) / max(1, n),
    }

    for k in (4, 8):
        if rows and f"maj_at_{k}" in rows[0]:
            summary[f"maj_at_{k}"] = sum(int(r[f"maj_at_{k}"]) for r in rows) / max(1, n)
            summary[f"pass_at_{k}"] = sum(int(r[f"pass_at_{k}"]) for r in rows) / max(1, n)

    by_level: dict[str, dict[str, Any]] = {}
    for lvl in sorted({int(r.get("level", 0)) for r in rows}):
        sub = [r for r in rows if int(r.get("level", 0)) == lvl]
        by_level[str(lvl)] = {
            "n": len(sub),
            "pass_at_1": sum(int(r["correct"]) for r in sub) / max(1, len(sub)),
        }
        for k in (4, 8):
            if sub and f"maj_at_{k}" in sub[0]:
                by_level[str(lvl)][f"maj_at_{k}"] = sum(int(r[f"maj_at_{k}"]) for r in sub) / max(1, len(sub))
    summary["by_level"] = by_level

    by_subject: dict[str, dict[str, Any]] = {}
    for subj in sorted({str(r.get("subject", "unknown")) for r in rows}):
        sub = [r for r in rows if str(r.get("subject", "unknown")) == subj]
        by_subject[subj] = {
            "n": len(sub),
            "pass_at_1": sum(int(r["correct"]) for r in sub) / max(1, len(sub)),
        }
    summary["by_subject"] = by_subject
    return summary


@torch.inference_mode()
def run_math500(
    *,
    ckpt: Path,
    tokenizer: Path,
    bundle_dir: Path = DEFAULT_MATH500_BUNDLE,
    split: str = "pilot",
    samples: int = 1,
    temperature: float = 0.6,
    top_p: float = 0.95,
    seed: int = 1729,
    cap: int | None = None,
    depth: int | None = None,
    kernels: str = "custom",
    chat: bool = False,
    strip_thinking: bool = True,
    device_str: str | None = None,
    output_dir: Path | None = None,
) -> Path:
    """Evaluate a native Hula checkpoint on frozen MATH-500 (`pass@1` + optional `maj@4/8`, `pass@8`)."""
    manifest, prompts, keys = load_math500_split(bundle_dir, split)
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    tok = Tokenizer.from_file(str(tokenizer))
    model, state = load_model_from_ckpt(ckpt, device, kernel_backend=kernels if device.type == "cuda" else "torch")
    settings = resolve_depth_kwargs(model, depth)
    max_seq = int(model.cfg.max_seq_len)

    encoded_inputs: list[tuple[dict[str, Any], list[int], int]] = []
    for p in prompts:
        item_cap = int(cap or p.get("cap", 512))
        if chat:
            _, ids = encode_prompt_prefix(p["id"], [{"role": "user", "content": p["prompt"]}], tok)
        else:
            ids = tok.encode(p["prompt"], add_special_tokens=False).ids
        if len(ids) + item_cap > max_seq:
            item_cap = max(32, max_seq - len(ids))
        encoded_inputs.append((p, list(ids), item_cap))

    step = int(state.get("step", 0))
    arch = getattr(model, "ARCH", "loop30")
    out_root = output_dir or (ckpt.parent / "eval" / str(step) / MATH500_VERSION / split / str(time.time_ns()))
    out_root.mkdir(parents=True, exist_ok=True)

    gens: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    with torch.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
        for idx, (p, ids, item_cap) in enumerate(encoded_inputs):
            if idx % 25 == 0:
                print(f"[math500] {idx}/{len(encoded_inputs)}", flush=True)
            greedy = decode_batch(
                model,
                tok,
                ids,
                "math500",
                device,
                n_samples=1,
                cap=item_cap,
                stops=p.get("stops"),
                inference=settings,
                temperature=0.0,
                seed=seed + idx,
            )[0]
            target = keys[p["id"]]["answer"]
            g_outcome = grade_math500_completion(
                greedy["completion"], target, stop=greedy["stop"], strip_thinking=strip_thinking
            )

            gen_rec: dict[str, Any] = {
                "id": p["id"],
                "prompt_tokens": len(ids),
                **greedy,
            }
            row_rec: dict[str, Any] = {
                "id": p["id"],
                "level": p["level"],
                "subject": p["subject"],
                "new_tokens": greedy["new_tokens"],
                "stop": greedy["stop"],
                **g_outcome,
            }

            if samples > 1:
                sampled = decode_batch(
                    model,
                    tok,
                    ids,
                    "math500",
                    device,
                    n_samples=samples,
                    cap=item_cap,
                    stops=p.get("stops"),
                    inference=settings,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed + idx * 1009,
                )
                s_outcomes = [
                    grade_math500_completion(s["completion"], target, stop=s["stop"], strip_thinking=strip_thinking)
                    for s in sampled
                ]
                vote = summarize_voting(s_outcomes, is_equivalent=math_equivalent, target=target, ks=(4, 8))
                gen_rec["samples"] = [{"completion": s["completion"], "stop": s["stop"], "new_tokens": s["new_tokens"]} for s in sampled]
                row_rec.update(vote)

            gens.append(gen_rec)
            rows.append(row_rec)

    elapsed_s = round(time.perf_counter() - t0, 2)
    gen_path = out_root / "generations.jsonl"
    items_path = out_root / "items.jsonl"
    gen_path.write_text("\n".join(json.dumps(g, ensure_ascii=False) for g in gens) + "\n", encoding="utf-8")
    items_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    summary = {
        "benchmark": MATH500_VERSION,
        "split": split,
        "manifest_hash": digest(bundle_dir / "manifest.json"),
        "arch": arch,
        "model_mode": getattr(model.cfg, "mode", "default"),
        "ckpt": str(ckpt),
        "checkpoint_hash": digest(ckpt),
        "tokenizer": str(tokenizer),
        "step": step,
        "parameters": sum(p.numel() for p in model.parameters()),
        "depth": depth,
        "inference": settings,
        "kernels": kernels,
        "chat": chat,
        "samples": samples,
        "temperature": temperature if samples > 1 else 0.0,
        "top_p": top_p if samples > 1 else 1.0,
        "generation_id": uuid.uuid4().hex,
        "elapsed_s": elapsed_s,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "items_hash": fingerprint(rows),
        **summarize_math500_rows(rows),
    }
    summary_path = out_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    msg = f"MATH-500 ({split}, n={summary['n']}): pass@1={summary['pass_at_1']*100:.2f}%"
    if "maj_at_4" in summary:
        msg += f" | maj@4={summary['maj_at_4']*100:.2f}%"
    if "maj_at_8" in summary:
        msg += f" | maj@8={summary['maj_at_8']*100:.2f}% | pass@8={summary['pass_at_8']*100:.2f}%"
    print(msg)
    print(summary_path)
    return summary_path
