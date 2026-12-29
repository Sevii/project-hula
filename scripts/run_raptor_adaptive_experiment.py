"""Raptor-Adaptive end-to-end experiment runner:
  1. Offline C=6 vs C=9 oracle audit (overall + first answer token vs trailing/EOS tokens)
  2. Stage 1 log-prob gain + Stage 2 (6-cycle & 9-cycle tail) counterfactual controller fitting
     comparing `linear`, `mlp`, and `scalar` heads across `full_521` vs `static_516` features
  3. Batch-1 decode latency profiler (`fixed_6`, `fixed_9`, `force_deep`, `force_deep_with_sync`,
     `random`, `auto`, and `decide_once` 1-sync fallback)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from models.mantis_raptor_adaptive.config import CONTROLLER_TYPES
from models.mantis_raptor_adaptive.fit import (
    backbone_digest,
    extract_cycle6_features_and_exits,
    fit_adaptive_controller,
    oracle_audit,
    stage2_multitoken_labels,
    sweep_threshold_and_lambda,
)
from models.mantis_raptor_adaptive.model import (
    AdaptiveDepthController,
    MantisRaptorAdaptiveTransformer,
    load_from_raptor_donor,
)
from shared.evaluation.lua_exec import check_lua_exec
from shared.kernels.registry import KernelConfig


@dataclass(frozen=True)
class PromptExample:
    example_id: str
    kind: str  # "prontoqa" | "lua" | "generic"
    prompt: str
    answer: str


def _stable_rank(key: str) -> bytes:
    return hashlib.sha256(f"raptor-adaptive|{key}".encode()).digest()


def load_prompt_examples(
    paths: list[Path],
    *,
    kind: str,
    max_examples: int = 0,
) -> list[PromptExample]:
    """Load flat or paired JSONL examples deterministically."""
    items: list[PromptExample] = []
    for path in paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "a" in row and "b" in row and isinstance(row["a"], dict):
                    base_id = str(row.get("pair_id", f"{path.stem}_{idx}"))
                    for side in ("a", "b"):
                        items.append(
                            PromptExample(
                                example_id=f"{base_id}_{side}",
                                kind=kind,
                                prompt=str(row[side]["prompt"]),
                                answer=str(row[side]["answer"]),
                            )
                        )
                elif "prompt" in row and "answer" in row:
                    ex_id = str(row.get("id", f"{path.stem}_{idx}"))
                    items.append(
                        PromptExample(
                            example_id=ex_id,
                            kind=kind,
                            prompt=str(row["prompt"]),
                            answer=str(row["answer"]),
                        )
                    )
    items.sort(key=lambda ex: _stable_rank(ex.example_id))
    if max_examples > 0:
        items = items[:max_examples]
    return items


def check_answer_match(example: PromptExample, decoded: str, ended_with_eos: bool) -> bool:
    """Grade a generated completion according to task kind."""
    if example.kind == "lua":
        return check_lua_exec(example.answer, decoded, ended_with_eos) == "exact_match"
    got_parts = decoded.strip().split()
    got = got_parts[0] if got_parts else ""
    return got == example.answer.strip()


@torch.no_grad()
def collect_offline_audit_and_features(
    model: MantisRaptorAdaptiveTransformer,
    tokenizer: Tokenizer,
    examples: list[PromptExample],
    *,
    device: torch.device,
    c6_tok_s: float = 165.0,
    c9_tok_s: float = 123.0,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Run teacher-forced C=6 vs C=9 audit and return per-token cached features and gains."""
    eos_id = tokenizer.token_to_id("<|eos|>")
    if eos_id is None:
        eos_id = int(model.cfg.eos_id)

    feat_rows: list[torch.Tensor] = []
    l6_rows: list[torch.Tensor] = []
    l9_rows: list[torch.Tensor] = []
    target_rows: list[torch.Tensor] = []
    gain_rows: list[torch.Tensor] = []
    first_mask_rows: list[torch.Tensor] = []
    first_examples: list[tuple[PromptExample, list[int], torch.Tensor, int, int]] = []

    for ex in examples:
        prompt_ids = tokenizer.encode(ex.prompt, add_special_tokens=False).ids
        ans_ids = tokenizer.encode(ex.answer, add_special_tokens=False).ids + [int(eos_id)]
        if not prompt_ids or not ans_ids:
            continue
        full_ids = prompt_ids + ans_ids[:-1]
        if len(full_ids) > model.cfg.max_seq_len:
            continue
        inp = torch.tensor([full_ids], dtype=torch.long, device=device)
        feats, l6, l9 = extract_cycle6_features_and_exits(model, inp, use_flex_mask=False)

        start = len(prompt_ids) - 1
        ans_len = len(ans_ids)
        ans_feats = feats[0, start : start + ans_len].cpu()
        ans_l6 = l6[0, start : start + ans_len].cpu()
        ans_l9 = l9[0, start : start + ans_len].cpu()
        ans_tgt = torch.tensor(ans_ids, dtype=torch.long)

        lp6 = F.log_softmax(ans_l6, dim=-1).gather(-1, ans_tgt.unsqueeze(-1)).squeeze(-1)
        lp9 = F.log_softmax(ans_l9, dim=-1).gather(-1, ans_tgt.unsqueeze(-1)).squeeze(-1)
        gain = lp9 - lp6

        first_mask = torch.zeros(ans_len, dtype=torch.bool)
        first_mask[0] = True

        feat_rows.append(ans_feats)
        l6_rows.append(ans_l6)
        l9_rows.append(ans_l9)
        target_rows.append(ans_tgt)
        gain_rows.append(gain)
        first_mask_rows.append(first_mask)
        first_examples.append(
            (
                ex,
                prompt_ids,
                ans_feats[0],
                int(ans_l6[0].argmax().item()),
                int(ans_l9[0].argmax().item()),
            )
        )

    if not feat_rows:
        empty = torch.zeros((0, model.cfg.controller_in_dim), dtype=torch.float32)
        empty_l = torch.zeros((0, model.cfg.vocab_size), dtype=torch.float32)
        empty_t = torch.zeros((0,), dtype=torch.long)
        empty_b = torch.zeros((0,), dtype=torch.bool)
        audit = {
            "examples": 0,
            "overall": oracle_audit(empty_l, empty_l, empty_t, c6_tok_s=c6_tok_s, c9_tok_s=c9_tok_s),
            "first_token": oracle_audit(empty_l, empty_l, empty_t, c6_tok_s=c6_tok_s, c9_tok_s=c9_tok_s),
            "trailing_tokens": oracle_audit(empty_l, empty_l, empty_t, c6_tok_s=c6_tok_s, c9_tok_s=c9_tok_s),
        }
        return audit, {
            "features": empty,
            "logprob_gain": torch.zeros((0,), dtype=torch.float32),
            "class_labels": empty_t,
            "first_mask": empty_b,
            "first_examples": [],  # type: ignore[dict-item]
        }

    all_feats = torch.cat(feat_rows, dim=0)
    all_l6 = torch.cat(l6_rows, dim=0)
    all_l9 = torch.cat(l9_rows, dim=0)
    all_tgt = torch.cat(target_rows, dim=0)
    all_gain = torch.cat(gain_rows, dim=0)
    all_first = torch.cat(first_mask_rows, dim=0)

    r6 = all_l6.argmax(dim=-1) == all_tgt
    r9 = all_l9.argmax(dim=-1) == all_tgt
    token_labels = stage2_multitoken_labels(r6, r9)

    audit = {
        "examples": len(feat_rows),
        "overall": oracle_audit(all_l6, all_l9, all_tgt, c6_tok_s=c6_tok_s, c9_tok_s=c9_tok_s),
        "first_token": oracle_audit(
            all_l6, all_l9, all_tgt, mask=all_first, c6_tok_s=c6_tok_s, c9_tok_s=c9_tok_s
        ),
        "trailing_tokens": oracle_audit(
            all_l6, all_l9, all_tgt, mask=~all_first, c6_tok_s=c6_tok_s, c9_tok_s=c9_tok_s
        ),
    }
    return audit, {
        "features": all_feats,
        "logprob_gain": all_gain,
        "class_labels": token_labels,
        "first_mask": all_first,
        "first_examples": first_examples,  # type: ignore[dict-item]
    }


@torch.no_grad()
def collect_stage2_tail_labels(
    model: MantisRaptorAdaptiveTransformer,
    tokenizer: Tokenizer,
    first_examples: list[tuple[PromptExample, list[int], torch.Tensor, int, int]],
    *,
    device: torch.device,
    max_new_tokens: int = 12,
    max_examples: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """Build Stage 2 3-class labels using both 6-cycle and 9-cycle tail rollouts on disagreeing tokens."""
    eos_id = tokenizer.token_to_id("<|eos|>")
    if eos_id is None:
        eos_id = int(model.cfg.eos_id)

    subset = first_examples[:max_examples] if max_examples > 0 else first_examples
    if not subset:
        return (
            torch.zeros((0, model.cfg.controller_in_dim), dtype=torch.float32),
            torch.zeros((0,), dtype=torch.long),
            {"total": 0, "agreed_tie": 0, "disagreed": 0, "spoiled": 0, "tie": 0, "corrected": 0},
        )

    feats: list[torch.Tensor] = []
    labels: list[int] = []
    agreed = 0
    disagreed = 0

    def _rollout_correct(ex: PromptExample, prompt_ids: list[int], first_tok: int, tail_cycles: int) -> bool:
        if first_tok == eos_id:
            return check_answer_match(ex, "", True)
        if max_new_tokens <= 1:
            decoded = tokenizer.decode([first_tok], skip_special_tokens=False)
            return check_answer_match(ex, decoded, False)
        prefix = prompt_ids + [first_tok]
        if len(prefix) >= model.cfg.max_seq_len:
            decoded = tokenizer.decode([first_tok], skip_special_tokens=False)
            return check_answer_match(ex, decoded, False)
        inp = torch.tensor([prefix], dtype=torch.long, device=device)
        tail = model.generate_asymmetric(
            inp,
            max_new_tokens=max_new_tokens - 1,
            cycles_answer=tail_cycles,
            eos_id=eos_id,
        )[0].tolist()
        tokens = [first_tok, *tail]
        ended = bool(tokens and tokens[-1] == eos_id)
        decoded = tokenizer.decode(tokens[:-1] if ended else tokens, skip_special_tokens=False)
        return check_answer_match(ex, decoded, ended)

    for ex, prompt_ids, feat0, tok6, tok9 in subset:
        feats.append(feat0)
        if tok6 == tok9:
            agreed += 1
            labels.append(1)
            continue
        disagreed += 1
        c6_t6 = torch.tensor([_rollout_correct(ex, prompt_ids, tok6, model.cfg.shallow_cycles)])
        c9_t6 = torch.tensor([_rollout_correct(ex, prompt_ids, tok9, model.cfg.shallow_cycles)])
        c6_t9 = torch.tensor([_rollout_correct(ex, prompt_ids, tok6, model.cfg.deep_cycles)])
        c9_t9 = torch.tensor([_rollout_correct(ex, prompt_ids, tok9, model.cfg.deep_cycles)])
        lbl = int(stage2_multitoken_labels(c6_t6, c9_t6, c6_t9, c9_t9).item())
        labels.append(lbl)

    y = torch.tensor(labels, dtype=torch.long)
    stats = {
        "total": len(labels),
        "agreed_tie": agreed,
        "disagreed": disagreed,
        "spoiled": int((y == 0).sum().item()),
        "tie": int((y == 1).sum().item()),
        "corrected": int((y == 2).sum().item()),
    }
    return torch.stack(feats, dim=0), y, stats


def compare_and_fit_controllers(
    model: MantisRaptorAdaptiveTransformer,
    *,
    train_s1_features: torch.Tensor,
    train_s1_gain: torch.Tensor,
    train_s2_features: torch.Tensor,
    train_s2_labels: torch.Tensor,
    dev_features: torch.Tensor,
    dev_labels: torch.Tensor,
    controller_hidden: int = 32,
    stage1_steps: int = 200,
    stage2_steps: int = 300,
    max_missed_correction_frac: float = 0.15,
    seed: int = 1729,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compare `(linear, mlp, scalar) x (full_521, static_516)` and keep the best controller on `model`."""
    device = next(model.parameters()).device
    train_s1_x = train_s1_features.to(device)
    train_s1_g = train_s1_gain.to(device)
    train_s2_x = train_s2_features.to(device)
    train_s2_y = train_s2_labels.to(device)
    dev_x = dev_features.to(device)
    dev_y = dev_labels.to(device)

    results: list[dict[str, Any]] = []
    best_entry: dict[str, Any] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    best_cfg_updates: dict[str, Any] | None = None

    for c_type in CONTROLLER_TYPES:
        for static_only in (False, True):
            torch.manual_seed(seed)
            model.cfg.controller_type = c_type
            model.cfg.controller_hidden = controller_hidden
            model.controller = AdaptiveDepthController(model.cfg).to(device)
            model.freeze_backbone()

            hist1 = fit_adaptive_controller(
                model,
                train_s1_x,
                stage1_logprob_gain=train_s1_g,
                stage2_class_labels=None,
                static_only=static_only,
                stage1_steps=stage1_steps if len(train_s1_x) > 0 else 0,
                stage2_steps=0,
            )
            hist2 = fit_adaptive_controller(
                model,
                train_s2_x,
                stage1_logprob_gain=None,
                stage2_class_labels=train_s2_y,
                static_only=static_only,
                stage1_steps=0,
                stage2_steps=stage2_steps if len(train_s2_x) > 0 else 0,
            )
            sweep = sweep_threshold_and_lambda(
                model,
                dev_x,
                dev_y,
                static_only=static_only,
                max_missed_correction_frac=max_missed_correction_frac,
            )
            entry = {
                "controller_type": c_type,
                "feature_set": "static_516" if static_only else "full_521",
                "static_only": static_only,
                "controller_params": model.cfg.controller_param_count(),
                "stage1_final_loss": hist1.get("stage1_final_loss"),
                "stage2_final_loss": hist2.get("stage2_final_loss"),
                "backbone_digest": hist2["backbone_digest_after"],
                **sweep,
            }
            results.append(entry)

            if not static_only:
                # Prefer full_521 for checkpoint deployment (static_516 is reported for ablation).
                is_better = best_entry is None or (
                    entry["continue_rate"] < best_entry["continue_rate"]
                    or (
                        entry["continue_rate"] == best_entry["continue_rate"]
                        and entry["net_gain"] > best_entry["net_gain"]
                    )
                )
                if is_better:
                    best_entry = entry
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in model.controller.state_dict().items()
                    }
                    best_cfg_updates = {
                        "controller_type": c_type,
                        "controller_hidden": controller_hidden,
                        "exit_threshold": entry["threshold"],
                        "risk_lambda": entry["risk_lambda"],
                    }

    assert best_entry is not None and best_state is not None and best_cfg_updates is not None
    for k, v in best_cfg_updates.items():
        setattr(model.cfg, k, v)
    model.controller = AdaptiveDepthController(model.cfg).to(device)
    model.controller.load_state_dict(best_state)
    model.freeze_backbone()
    model.eval()
    return results, best_entry


@torch.no_grad()
def profile_batch1_latency(
    model: MantisRaptorAdaptiveTransformer,
    prompt_ids_list: list[list[int]],
    *,
    device: torch.device,
    max_new_tokens: int = 12,
    warmup: int = 2,
    repeats: int = 10,
    matched_random_prob: float = 0.25,
) -> dict[str, Any]:
    """Benchmark batch-1 decode latency across fixed, sync-isolated, auto, and decide_once modes."""
    if not prompt_ids_list:
        return {}
    eos_id = -1  # Disable early EOS stop so every mode decodes the exact same number of tokens.
    prompts = [
        torch.tensor([ids[: max(1, model.cfg.max_seq_len - max_new_tokens - 1)]], dtype=torch.long, device=device)
        for ids in prompt_ids_list
    ]
    modes: list[tuple[str, dict[str, Any]]] = [
        ("fixed_6", {"cycles_answer": model.cfg.shallow_cycles, "adaptive_mode": None}),
        ("fixed_9", {"cycles_answer": model.cfg.deep_cycles, "adaptive_mode": None}),
        ("force_deep", {"cycles_answer": None, "adaptive_mode": "force_deep"}),
        ("force_deep_with_sync", {"cycles_answer": None, "adaptive_mode": "force_deep_with_sync"}),
        (
            "random_matched",
            {
                "cycles_answer": None,
                "adaptive_mode": "random",
                "random_continue_prob": matched_random_prob,
            },
        ),
        ("auto", {"cycles_answer": None, "adaptive_mode": "auto"}),
        ("decide_once", {"cycles_answer": None, "adaptive_mode": "decide_once"}),
    ]

    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    model.eval()
    report: dict[str, Any] = {}
    for name, kw in modes:
        for i in range(warmup):
            gen_kw = dict(kw)
            if name == "random_matched":
                gen_kw["random_generator"] = torch.Generator(device="cpu").manual_seed(1729 + i)
            model.generate_asymmetric(prompts[i % len(prompts)], max_new_tokens, eos_id=eos_id, **gen_kw)
        _sync()

        ms_per_tok_samples: list[float] = []
        for i in range(repeats):
            gen_kw = dict(kw)
            if name == "random_matched":
                gen_kw["random_generator"] = torch.Generator(device="cpu").manual_seed(2026 + i)
            p = prompts[i % len(prompts)]
            _sync()
            t0 = time.perf_counter()
            out = model.generate_asymmetric(p, max_new_tokens, eos_id=eos_id, **gen_kw)
            _sync()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            n_tok = max(1, int(out.shape[1]))
            ms_per_tok_samples.append(elapsed_ms / n_tok)

        ms_sorted = sorted(ms_per_tok_samples)
        med = statistics.median(ms_sorted)
        p95 = ms_sorted[min(len(ms_sorted) - 1, int(0.95 * (len(ms_sorted) - 1)))]
        report[name] = {
            "median_ms_per_tok": med,
            "p95_ms_per_tok": p95,
            "tok_per_s": 1000.0 / max(1e-9, med),
        }

    fixed9_ms = report["fixed_9"]["median_ms_per_tok"]
    for name, stats in report.items():
        stats["speedup_vs_fixed9_pct"] = (1.0 - stats["median_ms_per_tok"] / max(1e-9, fixed9_ms)) * 100.0
    report["sync_overhead_ms_per_tok"] = (
        report["force_deep_with_sync"]["median_ms_per_tok"] - report["force_deep"]["median_ms_per_tok"]
    )
    return report


def save_adaptive_checkpoint(
    model: MantisRaptorAdaptiveTransformer,
    donor_ckpt: dict[str, Any],
    donor_path: Path,
    output_path: Path,
) -> str:
    from shared.provenance import CKPT_SCHEMA_VERSION, build_provenance

    digest = backbone_digest(model)
    payload: dict[str, Any] = {
        "ckpt_schema_version": CKPT_SCHEMA_VERSION,
        "arch": model.ARCH,
        "model_config": model.cfg.to_dict(),
        "model_state_dict": model.state_dict(),
        "donor_path": str(donor_path),
        "donor_arch": "mantis_raptor",
        "backbone_digest": digest,
        "step": int(donor_ckpt.get("step", 0)),
        "is_ema": bool(donor_ckpt.get("is_ema", False)),
        "provenance": build_provenance(
            arch=model.ARCH,
            stage="sft_v1/raptor_adaptive",
            recipe=f"adaptive_{model.cfg.controller_type}",
            run_id=output_path.parent.name,
            parent_path=donor_path,
            parent_state=donor_ckpt,
        ),
    }
    for key in ("tokenizer_sha256", "manifest_sha256"):
        if key in donor_ckpt:
            payload[key] = donor_ckpt[key]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(output_path)
    return digest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor", type=Path, required=True, help="Frozen mantis_raptor checkpoint")
    parser.add_argument("--tokenizer", type=Path, default=Path("data/lua_sft/tokenizer.json"))
    parser.add_argument("--prontoqa-train", type=Path, default=None)
    parser.add_argument("--prontoqa-dev", type=Path, default=None)
    parser.add_argument("--lua-train", type=Path, default=None)
    parser.add_argument("--lua-dev", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--kernels", choices=("torch", "custom"), default="custom")
    parser.add_argument("--max-train-examples", type=int, default=400)
    parser.add_argument("--max-dev-examples", type=int, default=200)
    parser.add_argument("--max-stage2-examples", type=int, default=160)
    parser.add_argument("--controller-hidden", type=int, default=32)
    parser.add_argument("--stage1-steps", type=int, default=200)
    parser.add_argument("--stage2-steps", type=int, default=300)
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--latency-repeats", type=int, default=12)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--skip-latency", action="store_true")
    args = parser.parse_args(argv)
    args.donor = args.donor.expanduser()
    args.tokenizer = args.tokenizer.expanduser()
    args.out_dir = args.out_dir.expanduser()
    if args.prontoqa_train is not None:
        args.prontoqa_train = args.prontoqa_train.expanduser()
    if args.prontoqa_dev is not None:
        args.prontoqa_dev = args.prontoqa_dev.expanduser()
    if args.lua_train is not None:
        args.lua_train = args.lua_train.expanduser()
    if args.lua_dev is not None:
        args.lua_dev = args.lua_dev.expanduser()

    device = torch.device(args.device)
    k_backend = args.kernels if device.type == "cuda" else "torch"
    kernels = KernelConfig(default=k_backend, overrides={"mantis_compare_decode": "torch"})
    tok = Tokenizer.from_file(str(args.tokenizer))
    tok.no_padding()
    tok.no_truncation()

    model, donor_ckpt = load_from_raptor_donor(
        args.donor,
        controller_type="mlp",
        controller_hidden=args.controller_hidden,
        device=device,
        kernels=kernels,
    )
    donor_digest = backbone_digest(model)

    dev_examples: list[PromptExample] = []
    if args.prontoqa_dev is not None:
        dev_examples.extend(
            load_prompt_examples([args.prontoqa_dev], kind="prontoqa", max_examples=args.max_dev_examples)
        )
    if args.lua_dev is not None:
        dev_examples.extend(
            load_prompt_examples([args.lua_dev], kind="lua", max_examples=args.max_dev_examples)
        )
    if not dev_examples:
        raise ValueError("Provide at least one existing dev file (--prontoqa-dev or --lua-dev)")

    train_examples: list[PromptExample] = []
    if args.prontoqa_train is not None:
        train_examples.extend(
            load_prompt_examples([args.prontoqa_train], kind="prontoqa", max_examples=args.max_train_examples)
        )
    if args.lua_train is not None:
        train_examples.extend(
            load_prompt_examples([args.lua_train], kind="lua", max_examples=args.max_train_examples)
        )
    # If separate train files are not provided, split dev deterministically 50/50 for train/dev.
    if not train_examples and not args.audit_only:
        mid = max(1, len(dev_examples) // 2)
        train_examples, dev_examples = dev_examples[:mid], dev_examples[mid:]

    dev_audit, dev_cache = collect_offline_audit_and_features(
        model, tok, dev_examples, device=device
    )

    report: dict[str, Any] = {
        "donor": str(args.donor),
        "device": str(device),
        "kernels": k_backend,
        "backbone_digest": donor_digest,
        "dev_audit": dev_audit,
    }

    matched_p = float(dev_audit["overall"]["oracle_continue_rate"])
    if not args.audit_only and train_examples:
        train_audit, train_cache = collect_offline_audit_and_features(
            model, tok, train_examples, device=device
        )
        s2_x, s2_y, s2_stats = collect_stage2_tail_labels(
            model,
            tok,
            train_cache["first_examples"],  # type: ignore[arg-type]
            device=device,
            max_new_tokens=args.max_new_tokens,
            max_examples=args.max_stage2_examples,
        )
        ablation_results, best_controller = compare_and_fit_controllers(
            model,
            train_s1_features=train_cache["features"],
            train_s1_gain=train_cache["logprob_gain"],
            train_s2_features=s2_x,
            train_s2_labels=s2_y,
            dev_features=dev_cache["features"],
            dev_labels=dev_cache["class_labels"],
            controller_hidden=args.controller_hidden,
            stage1_steps=args.stage1_steps,
            stage2_steps=args.stage2_steps,
        )
        ckpt_out = args.out_dir / "ckpt_fitted.pt"
        saved_digest = save_adaptive_checkpoint(model, donor_ckpt, args.donor, ckpt_out)
        if saved_digest != donor_digest:
            raise RuntimeError("Backbone digest changed after fitting controller")
        matched_p = float(best_controller["continue_rate"])
        report["train_audit"] = train_audit
        report["stage2_collection"] = s2_stats
        report["controller_comparison"] = ablation_results
        report["selected_controller"] = best_controller
        report["fitted_ckpt"] = str(ckpt_out)

    if not args.skip_latency:
        prompt_ids_list = [
            tok.encode(ex.prompt, add_special_tokens=False).ids for ex in dev_examples[:8]
        ]
        report["batch1_latency"] = profile_batch1_latency(
            model,
            prompt_ids_list,
            device=device,
            max_new_tokens=args.max_new_tokens,
            repeats=args.latency_repeats,
            matched_random_prob=matched_p,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "adaptive_report.json"
    rendered = json.dumps(report, indent=2, sort_keys=True)
    out_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered, flush=True)


if __name__ == "__main__":
    main()
