"""Evaluate a Hugging Face baseline (e.g. `plasmova/Superintelligence-1`) on Hula's frozen suites.

Runs isolated from core Hula training dependencies:
  uv run --with transformers --with accelerate --with safetensors \\
    hula-bench hf-baseline --model plasmova/Superintelligence-1 --suite math-lua --split pilot --lua wasm
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import torch

from shared.benchmarks.sampling import strip_think
from shared.evaluation.math_lua.grading import grade as grade_math_lua
from shared.evaluation.math_lua.lua import WASM, Sandbox
from shared.evaluation.math_lua.report import summarize as summarize_math_lua
from shared.evaluation.math_lua.suite import DEFAULT as MATH_LUA_DEFAULT, LUA, load_keys, load_prompts
from shared.evaluation.scoring import stop_at

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASELINES_DIR = ROOT / "data" / "eval" / "baselines" / "hf"


def _slugify(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model_id).strip("_")


def _load_hf_model(model_id: str, device_str: str | None = None):
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "`transformers` is not installed. Run with:\n"
            "  uv run --with transformers --with accelerate --with safetensors hula-bench hf-baseline ..."
        ) from exc

    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=dtype,
    ).to(device)
    model.eval()
    return model, tok, device


def _format_hf_prompt(tok: Any, user_prompt: str, *, effort: str | None = None, use_chat: bool = True) -> str:
    if use_chat and hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        messages: list[dict[str, str]] = []
        if effort is not None:
            messages.append({"role": "system", "content": f"Reasoning effort: {effort}"})
        messages.append({"role": "user", "content": user_prompt})
        try:
            return str(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        except Exception:
            pass
    return user_prompt


@torch.inference_mode()
def _hf_generate_one(
    model: Any,
    tok: Any,
    device: torch.device,
    prompt_text: str,
    *,
    max_new_tokens: int,
    stops: list[str] | None = None,
    task_kind: str = "generic",
) -> dict[str, Any]:
    enc = tok(prompt_text, return_tensors="pt", add_special_tokens=True)
    input_ids = enc["input_ids"].to(device)
    prompt_len = int(input_ids.shape[1])

    t0 = time.perf_counter()
    out_ids = model.generate(
        input_ids=input_ids,
        attention_mask=enc.get("attention_mask", torch.ones_like(input_ids)).to(device),
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tok.eos_token_id,
    )
    elapsed = time.perf_counter() - t0
    new_ids = out_ids[0, prompt_len:].tolist()
    raw = tok.decode(new_ids, skip_special_tokens=True)
    eos_hit = bool(new_ids and tok.eos_token_id is not None and new_ids[-1] == tok.eos_token_id)
    reason = "eos" if eos_hit else ("limit" if len(new_ids) >= max_new_tokens else "eos")

    # Apply task stops only AFTER stripping think tags so thinking steps don't trigger premature stop!
    body = strip_think(raw)
    st = stop_at(task_kind, body, stops)
    if st is not None:
        completion, reason = st[0], st[1]
    else:
        completion = body

    return {
        "raw": raw,
        "completion": completion,
        "stop": reason,
        "prompt_tokens": prompt_len,
        "new_tokens": len(new_ids),
        "prefill_s": 0.0,
        "decode_s": elapsed,
        "diagnostic_s": 0.0,
    }


def run_hf_math_lua(
    *,
    model_id: str,
    bundle_dir: Path = MATH_LUA_DEFAULT,
    split: str = "pilot",
    effort: str = "none",
    use_chat: bool = True,
    lua_backend: str = "wasm",
    wasm_path: Path = WASM,
    max_items: int | None = None,
    extra_cot_tokens: int = 512,
    device_str: str | None = None,
    output_dir: Path | None = None,
) -> Path:
    """Run an HF model on Hula's frozen `math_lua_v1` benchmark using Hula's exact graders."""
    manifest, prompts = load_prompts(bundle_dir, split)
    keys = load_keys(bundle_dir, manifest)
    if max_items is not None and max_items > 0:
        prompts = prompts[:max_items]

    model, tok, device = _load_hf_model(model_id, device_str)
    tasks_present = {p["task"] for p in prompts}
    sandbox = Sandbox(bundle_dir / "luaunit.lua", backend=lua_backend, wasm=wasm_path) if tasks_present.intersection(LUA) else None

    t0 = time.perf_counter()
    gens: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    for idx, p in enumerate(prompts):
        if idx % 25 == 0:
            print(f"[hf-math-lua] {idx}/{len(prompts)}", flush=True)
        formatted = _format_hf_prompt(tok, p["prompt"], effort=effort if use_chat else None, use_chat=use_chat)
        cap = int(p["cap"]) + (extra_cot_tokens if effort != "none" and use_chat else 0)
        g = _hf_generate_one(model, tok, device, formatted, max_new_tokens=cap, stops=p.get("stops"), task_kind=p["task"])
        g["id"] = p["id"]
        gens.append(g)

        gt0 = time.perf_counter()
        outcome = grade_math_lua(
            p,
            keys[p["id"]],
            g,
            sandbox=sandbox,
            three_shot=(split == "bbh3"),
            strip_thinking=True,
        )
        rows.append(
            {
                "id": p["id"],
                "group": p["group"],
                "task": p["task"],
                "prompt_tokens": g["prompt_tokens"],
                "new_tokens": g["new_tokens"],
                "stop": g["stop"],
                "prefill_s": g["prefill_s"],
                "decode_s": g["decode_s"],
                "diagnostic_s": 0.0,
                "grade_s": time.perf_counter() - gt0,
                **outcome,
            }
        )

    elapsed_s = round(time.perf_counter() - t0, 2)
    out_root = output_dir or (DEFAULT_BASELINES_DIR / _slugify(model_id) / f"math_lua_{split}_{effort}")
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "generations.jsonl").write_text("\n".join(json.dumps(g) for g in gens) + "\n", encoding="utf-8")
    (out_root / "items.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    summary = {
        "benchmark": "hf_math_lua",
        "model": model_id,
        "split": split,
        "effort": effort,
        "use_chat": use_chat,
        "elapsed_s": elapsed_s,
        "parameters": sum(p.numel() for p in model.parameters()),
        **summarize_math_lua(rows),
    }
    summary_path = out_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"HF math_lua ({model_id}, split={split}, effort={effort}) -> {summary['domains']}")
    print(summary_path)
    return summary_path


def run_hf_prontoqa(
    *,
    model_id: str,
    pairs_jsonl: Path,
    effort: str = "none",
    use_chat: bool = True,
    max_pairs: int = 200,
    device_str: str | None = None,
    output_dir: Path | None = None,
) -> Path:
    """Score complete-pair accuracy on Hula's PrOntoQA 4/5-hop eval pairs for an HF baseline."""
    rows_in = [json.loads(ln) for ln in pairs_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()][:max_pairs]
    model, tok, device = _load_hf_model(model_id, device_str)

    t0 = time.perf_counter()
    n_pairs = 0
    both_ok = 0
    single_ok = 0
    by_hop: dict[int, list[int]] = {}
    cap = 16 if effort == "none" else 384

    for idx, row in enumerate(rows_in):
        if idx % 25 == 0:
            print(f"[hf-prontoqa] {idx}/{len(rows_in)}", flush=True)
        n_pairs += 1
        hop = int(row.get("hops", 0))
        pair_hits = 0
        for side in ("a", "b"):
            prompt = row[side]["prompt"]
            expected = row[side]["answer"].strip()
            formatted = _format_hf_prompt(tok, prompt, effort=effort if use_chat else None, use_chat=use_chat)
            g = _hf_generate_one(model, tok, device, formatted, max_new_tokens=cap)
            tokens = g["completion"].strip().split()
            got = tokens[0].strip(".,;:") if tokens else ""
            if got.lower() == expected.lower():
                single_ok += 1
                pair_hits += 1
        ok_pair = int(pair_hits == 2)
        both_ok += ok_pair
        by_hop.setdefault(hop, []).append(ok_pair)

    h45 = by_hop.get(4, []) + by_hop.get(5, [])
    summary = {
        "benchmark": "hf_prontoqa",
        "model": model_id,
        "effort": effort,
        "use_chat": use_chat,
        "pairs_jsonl": str(pairs_jsonl),
        "n_pairs": n_pairs,
        "paired_acc": both_ok / max(1, n_pairs),
        "single_acc": single_ok / max(1, 2 * n_pairs),
        "paired_acc_by_hop": {str(h): sum(v) / max(1, len(v)) for h, v in sorted(by_hop.items())},
        "paired_acc_4_and_5_hop": (sum(h45) / len(h45)) if h45 else None,
        "n_4_and_5_hop_pairs": len(h45),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    out_root = output_dir or (DEFAULT_BASELINES_DIR / _slugify(model_id) / f"prontoqa_{effort}")
    out_root.mkdir(parents=True, exist_ok=True)
    summary_path = out_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"HF PrOntoQA ({model_id}, effort={effort}): paired={summary['paired_acc']*100:.2f}%, 4+5hop={summary['paired_acc_4_and_5_hop']}")
    print(summary_path)
    return summary_path
