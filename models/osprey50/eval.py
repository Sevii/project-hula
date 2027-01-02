"""4-step evaluation, teacher-forced ROLM error audit, and clustered bootstrap gate for Osprey-50M.

Implements the evaluation protocol in `docs/model_concepts/osprey50_concept.md`:
  1. Establish useful context with exact attention:
     exact `work` vs exact `direct` vs `local_only` control vs `evidence_removed` vs `oracle`.
  2. Separate depth from approximation:
     exact C6 / C9 / C12 vs C12 4-read `(1,3,6,10)` vs C12 3-read `(1,3,7)` vs `frozen_reuse`
     vs upstream `(4, 61)` protected spans (keeping the answer phase exact).
  3. Check error accumulation:
     teacher-forced next-token KL, top-1 flip rate, query cosine similarity & selected chunks,
     plus free-generation exact match, complete (base/edit/control) triples, trace validity,
     first invalid step, bad citations, and truncations (failures counted in denominator).
  4. Decision thresholds via paired 95% bootstrap intervals clustered by `world_id`:
     - Pilot gate (8K): exact C12 work beats direct C12 by >= +5 pp on complete triples and beats local-only.
     - Promotion gate: ROLM lower 95% CI > -1 pp final acc and > -2 pp complete triples vs exact C12 work,
       plus >= 1.2x end-to-end throughput.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from models import load_model_from_ckpt
from models.osprey50.config import (
    ANSWER_ID,
    BOS_ID,
    CLOSE_ID,
    DIRECT_ID,
    EOS_ID,
    OPEN_ID,
    REASON_ID,
    ROLMConfig,
)
from models.osprey50.data import DEFAULT_TOKENIZER_PATH, encode_text_clean, load_osprey_tokenizer
from models.osprey50.dataset import OspreyWorldExample, verify_osprey_completion
from models.osprey50.model import Osprey50Transformer


def paired_bootstrap_ci(
    deltas_by_world: list[float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 1729,
) -> dict[str, float]:
    """Paired percentile bootstrap CI clustered by world_id."""
    n = len(deltas_by_world)
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_worlds": 0}
    mean_val = sum(deltas_by_world) / n
    if n == 1:
        return {"mean": mean_val, "ci_low": mean_val, "ci_high": mean_val, "n_worlds": 1}
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += deltas_by_world[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo_idx = max(0, min(n_boot - 1, int(math.floor((alpha / 2.0) * n_boot))))
    hi_idx = max(0, min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * n_boot)) - 1))
    return {
        "mean": mean_val,
        "ci_low": means[lo_idx],
        "ci_high": means[hi_idx],
        "n_worlds": n,
    }


@torch.no_grad()
def evaluate_arm(
    model: Osprey50Transformer,
    tokenizer: Any,
    worlds: list[dict[str, Any]],
    *,
    arm_name: str,
    mode: str,
    cycles: int,
    rolm_config: ROLMConfig,
    local_only_control: bool = False,
    variant_source: str = "triple",  # "triple" | "oracle_base" | "evidence_removed_base"
    shared_cache: Any = None,
) -> dict[str, Any]:
    """Run free generation + exact verification over all worlds for one evaluation arm."""
    world_results: dict[str, dict[str, Any]] = {}
    ep_final_ok = 0
    ep_trace_ok = 0
    ep_strict_ok = 0
    ep_malformed = 0
    ep_truncated = 0
    ep_bad_citations = 0
    first_bad_steps: list[int] = []
    total_episodes = 0
    total_ms = 0.0
    decode_ms_list: list[float] = []
    prefill_ms_list: list[float] = []
    total_work_tok = 0
    total_ans_tok = 0
    total_work_ms = 0.0
    total_ans_ms = 0.0
    rolm_steps_total = 0
    rolm_fallbacks_total = 0

    for wrec in worlds:
        wid = str(wrec["world_id"])
        work_cap = int(wrec["work_cap"])
        ans_cap = int(wrec["answer_cap"])

        if variant_source == "triple":
            variants = [("base", wrec["base"]), ("edit", wrec["edit"]), ("control", wrec["control"])]
        else:
            variants = [(variant_source, wrec[variant_source])]

        v_outcomes: dict[str, dict[str, Any]] = {}
        for vname, raw_ex in variants:
            ex = OspreyWorldExample.from_dict(raw_ex)
            prompt_ids = [BOS_ID, *encode_text_clean(tokenizer, ex.prompt_text)]
            gen = model.generate_osprey(
                prompt_ids,
                mode=mode,
                max_work_tokens=work_cap,
                max_answer_tokens=ans_cap,
                cycles=cycles,
                rolm_config=rolm_config,
                local_only_control=local_only_control,
                cache=shared_cache,
            )
            ver = verify_osprey_completion(
                ex,
                mode=mode,
                generated_ids=gen.generated_ids,
                tokenizer=tokenizer,
                max_work_tokens=work_cap,
                max_answer_tokens=ans_cap,
            )
            total_episodes += 1
            ep_final_ok += int(ver.final_exact_match)
            ep_trace_ok += int(ver.trace_valid)
            ep_strict_ok += int(ver.strict_pass)
            ep_malformed += int(ver.malformed)
            ep_truncated += int(ver.truncated)
            ep_bad_citations += int(ver.bad_citations)
            if ver.first_invalid_step is not None:
                first_bad_steps.append(ver.first_invalid_step)

            total_ms += gen.total_ms
            prefill_ms_list.append(gen.prefill_ms)
            decode_ms_list.append(gen.work_ms + gen.answer_ms)
            total_work_tok += gen.work_tokens
            total_ans_tok += gen.answer_tokens
            total_work_ms += gen.work_ms
            total_ans_ms += gen.answer_ms
            rolm_steps_total += gen.rolm_steps
            rolm_fallbacks_total += gen.rolm_fallbacks

            v_outcomes[vname] = {
                "final_exact_match": ver.final_exact_match,
                "trace_valid": ver.trace_valid,
                "strict_pass": ver.strict_pass,
                "malformed": ver.malformed,
                "truncated": ver.truncated,
                "bad_citations": ver.bad_citations,
                "first_invalid_step": ver.first_invalid_step,
                "stop_reason": gen.stop_reason,
                "reason": ver.reason,
                "total_ms": gen.total_ms,
                "work_tokens": gen.work_tokens,
                "answer_tokens": gen.answer_tokens,
                "rolm_steps": gen.rolm_steps,
            }

        triple_final = (
            all(v_outcomes[v]["final_exact_match"] for v in ("base", "edit", "control"))
            if variant_source == "triple"
            else v_outcomes[variant_source]["final_exact_match"]
        )
        triple_strict = (
            all(v_outcomes[v]["strict_pass"] for v in ("base", "edit", "control"))
            if variant_source == "triple"
            else v_outcomes[variant_source]["strict_pass"]
        )
        world_results[wid] = {
            "family": wrec["family"],
            "placement": wrec["placement"],
            "triple_final_exact": triple_final,
            "triple_strict_pass": triple_strict,
            "mean_final_exact": sum(float(v["final_exact_match"]) for v in v_outcomes.values()) / len(v_outcomes),
            "variants": v_outcomes,
        }

    n_worlds = max(1, len(worlds))
    n_eps = max(1, total_episodes)
    decode_sorted = sorted(decode_ms_list)
    p95_idx = min(len(decode_sorted) - 1, int(0.95 * len(decode_sorted))) if decode_sorted else 0
    total_s = total_ms / 1e3

    by_family: dict[str, dict[str, Any]] = {}
    fam_groups: dict[str, list[dict[str, Any]]] = {}
    for w_res in world_results.values():
        fam_groups.setdefault(str(w_res["family"]), []).append(w_res)
    for fam_name, items in sorted(fam_groups.items()):
        f_worlds = len(items)
        f_eps = sum(len(it["variants"]) for it in items)
        f_final = sum(int(v["final_exact_match"]) for it in items for v in it["variants"].values())
        f_strict = sum(int(v["strict_pass"]) for it in items for v in it["variants"].values())
        by_family[fam_name] = {
            "worlds": f_worlds,
            "episodes": f_eps,
            "final_exact_rate": f_final / max(1, f_eps),
            "strict_pass_rate": f_strict / max(1, f_eps),
            "complete_triple_final_rate": sum(int(it["triple_final_exact"]) for it in items) / max(1, f_worlds),
            "complete_triple_strict_rate": sum(int(it["triple_strict_pass"]) for it in items) / max(1, f_worlds),
        }

    return {
        "arm": arm_name,
        "mode": mode,
        "cycles": cycles,
        "rolm_mode": rolm_config.mode if rolm_config.enabled else "exact",
        "local_only_control": local_only_control,
        "variant_source": variant_source,
        "worlds": len(worlds),
        "episodes": total_episodes,
        "final_exact_rate": ep_final_ok / n_eps,
        "trace_valid_rate": ep_trace_ok / n_eps,
        "strict_pass_rate": ep_strict_ok / n_eps,
        "complete_triple_final_rate": sum(int(w["triple_final_exact"]) for w in world_results.values()) / n_worlds,
        "complete_triple_strict_rate": sum(int(w["triple_strict_pass"]) for w in world_results.values()) / n_worlds,
        "malformed_rate": ep_malformed / n_eps,
        "truncated_rate": ep_truncated / n_eps,
        "bad_citations_total": ep_bad_citations,
        "mean_first_invalid_step": (sum(first_bad_steps) / len(first_bad_steps)) if first_bad_steps else None,
        "rolm_steps_total": rolm_steps_total,
        "rolm_fallbacks_total": rolm_fallbacks_total,
        "mean_prefill_ms": statistics.mean(prefill_ms_list) if prefill_ms_list else 0.0,
        "median_decode_ms": statistics.median(decode_ms_list) if decode_ms_list else 0.0,
        "p95_decode_ms": decode_sorted[p95_idx] if decode_sorted else 0.0,
        "work_tok_per_s": total_work_tok / max(1e-6, total_work_ms / 1e3),
        "answer_tok_per_s": total_ans_tok / max(1e-6, total_ans_ms / 1e3),
        "total_s": total_s,
        "gpu_s_per_correct": total_s / max(1, ep_strict_ok),
        "end_to_end_eps_per_s": total_episodes / max(1e-6, total_s),
        "by_family": by_family,
        "by_world": world_results,
    }


@torch.no_grad()
def teacher_forced_rolm_audit(
    model: Osprey50Transformer,
    tokenizer: Any,
    worlds: list[dict[str, Any]],
    *,
    cycles: int,
    rolm_config: ROLMConfig,
    max_worlds: int = 8,
    max_work_positions: int = 64,
) -> dict[str, Any]:
    """Step 3 teacher-forced comparison: exact vs ROLM KL, top-1 flips, query cosine & selected chunks."""
    device = next(model.parameters()).device
    param_dtype = next(model.parameters()).dtype
    use_bf16 = device.type == "cuda" and param_dtype == torch.float32
    cache_dtype = torch.bfloat16 if use_bf16 else param_dtype

    kls: list[float] = []
    flips = 0
    total_pos = 0
    q_cos_all: list[list[float]] = []

    for wrec in worlds[:max_worlds]:
        ex = OspreyWorldExample.from_dict(wrec["base"])
        prompt_ids = [BOS_ID, *encode_text_clean(tokenizer, ex.prompt_text), REASON_ID, OPEN_ID]
        work_ids = encode_text_clean(tokenizer, ex.work_text)[:max_work_positions]
        if not work_ids:
            continue

        cache = model.make_cache(
            batch_size=1,
            max_seq_len=len(prompt_ids) + len(work_ids) + 4,
            dtype=cache_dtype,
            device=device,
        )
        p_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            model.forward_hidden(p_t[:, :-1], cycles=0, cache=cache, prefix_only=True)
            # Step through OPEN and work tokens teacher-forced, comparing exact vs ROLM at identical KV history.
            seq_to_step = [prompt_ids[-1], *work_ids]
            for tid in seq_to_step:
                t_in = torch.tensor([[tid]], dtype=torch.long, device=device)
                before_len = cache.seq_len
                exact_logits = model(t_in, cycles=cycles, cache=cache, rolm_config=ROLMConfig.exact(), in_work=True)[0]
                # Rewind cache pointer to identical history before probing ROLM!
                cache.seq_len = before_len
                rolm_logits, _, diag = model(
                    t_in,
                    cycles=cycles,
                    cache=cache,
                    rolm_config=rolm_config,
                    in_work=True,
                    return_diagnostics=True,
                )
                assert exact_logits is not None and rolm_logits is not None
                p_log = F.log_softmax(exact_logits[0, -1].float(), dim=-1)
                q_log = F.log_softmax(rolm_logits[0, -1].float(), dim=-1)
                kl = float((p_log.exp() * (p_log - q_log)).sum().item())
                kls.append(max(0.0, kl))
                if int(exact_logits[0, -1].argmax()) != int(rolm_logits[0, -1].argmax()):
                    flips += 1
                total_pos += 1
                if diag and "rolm_query_cosines" in diag:
                    q_cos_all.append(diag["rolm_query_cosines"])

    mean_q_cos: list[float] = []
    if q_cos_all:
        n_c = len(q_cos_all[0])
        mean_q_cos = [sum(row[i] for row in q_cos_all if len(row) > i) / len(q_cos_all) for i in range(n_c)]
    return {
        "positions": total_pos,
        "mean_kl_nats": (sum(kls) / len(kls)) if kls else 0.0,
        "max_kl_nats": max(kls) if kls else 0.0,
        "top1_flip_rate": flips / max(1, total_pos),
        "mean_adjacent_query_cosine": mean_q_cos,
    }


def evaluate_decision_gates(
    arms: dict[str, dict[str, Any]],
    *,
    n_boot: int = 2000,
    seed: int = 1729,
) -> dict[str, Any]:
    """Compute paired world-clustered 95% bootstrap CIs and Osprey pilot/promotion verdicts."""
    out: dict[str, Any] = {}
    ref = arms.get("exact_c12_work")
    if ref is None:
        return out
    world_ids = sorted(ref["by_world"].keys())

    # Gate 1 (8K pilot): exact C12 work beats direct C12 by >= +5 pp on complete triples & beats local-only.
    if "exact_c12_direct" in arms:
        d_arm = arms["exact_c12_direct"]
        triple_deltas = [
            float(ref["by_world"][w]["triple_strict_pass"]) - float(d_arm["by_world"][w]["triple_final_exact"])
            for w in world_ids
            if w in d_arm["by_world"]
        ]
        ci = paired_bootstrap_ci(triple_deltas, n_boot=n_boot, seed=seed)
        out["work_vs_direct_triples"] = ci
        out["pilot_beats_direct_5pp"] = ci["mean"] >= 0.05

    if "local_only_c12_work" in arms:
        loc = arms["local_only_c12_work"]
        loc_deltas = [
            float(ref["by_world"][w]["triple_strict_pass"]) - float(loc["by_world"][w]["triple_strict_pass"])
            for w in world_ids
            if w in loc["by_world"]
        ]
        ci = paired_bootstrap_ci(loc_deltas, n_boot=n_boot, seed=seed + 1)
        out["work_vs_local_only_triples"] = ci
        out["pilot_beats_local_only"] = ci["mean"] > 0.0

    # Gate 2 (Promotion): ROLM C12 vs exact C12 work (CI_low > -1 pp final, > -2 pp triples, >= 1.2x throughput).
    for rolm_key in ("rolm4_c12_work", "rolm3_c12_work", "frozen_c12_work"):
        if rolm_key not in arms:
            continue
        r_arm = arms[rolm_key]
        final_deltas = [
            float(r_arm["by_world"][w]["mean_final_exact"]) - float(ref["by_world"][w]["mean_final_exact"])
            for w in world_ids
            if w in r_arm["by_world"]
        ]
        triple_deltas = [
            float(r_arm["by_world"][w]["triple_strict_pass"]) - float(ref["by_world"][w]["triple_strict_pass"])
            for w in world_ids
            if w in r_arm["by_world"]
        ]
        ci_final = paired_bootstrap_ci(final_deltas, n_boot=n_boot, seed=seed + 2)
        ci_triple = paired_bootstrap_ci(triple_deltas, n_boot=n_boot, seed=seed + 3)
        speedup = r_arm["end_to_end_eps_per_s"] / max(1e-9, ref["end_to_end_eps_per_s"])
        out[f"{rolm_key}_vs_exact"] = {
            "final_accuracy_delta": ci_final,
            "complete_triple_delta": ci_triple,
            "end_to_end_speedup": speedup,
            "passes_promotion_gate": (
                ci_final["ci_low"] > -0.01 and ci_triple["ci_low"] > -0.02 and speedup >= 1.2
            ),
        }
    return out


def _interleave_by_family(worlds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Round-robin interleave worlds across families so `--max-worlds` and audits stay balanced."""
    buckets: dict[str, list[dict[str, Any]]] = {}
    for w in worlds:
        buckets.setdefault(str(w.get("family", "")), []).append(w)
    lists = list(buckets.values())
    out: list[dict[str, Any]] = []
    idx = 0
    while True:
        added = False
        for lst in lists:
            if idx < len(lst):
                out.append(lst[idx])
                added = True
        if not added:
            break
        idx += 1
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--eval-jsonl", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER_PATH)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16", help="Inference weight dtype on CUDA")
    parser.add_argument("--kernels", choices=("torch", "custom"), default="custom")
    parser.add_argument("--max-worlds", type=int, default=None)
    parser.add_argument("--include-ablations", action="store_true", help="Also run 3-read, frozen, upstream-spans, oracle, no-evidence")
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)

    tok, tok_sha = load_osprey_tokenizer(args.tokenizer)
    model, ckpt = load_model_from_ckpt(args.ckpt, device=args.device, kernel_backend=args.kernels)
    if not isinstance(model, Osprey50Transformer):
        raise TypeError(f"Expected Osprey50Transformer checkpoint, got {type(model).__name__}")
    if args.device.startswith("cuda") and args.dtype == "bf16":
        model = model.to(torch.bfloat16)
    model.eval()

    worlds = [json.loads(line) for line in args.eval_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    worlds = _interleave_by_family(worlds)
    if args.max_worlds is not None:
        worlds = worlds[: args.max_worlds]

    arm_specs: list[tuple[str, str, int, ROLMConfig, bool, str]] = [
        ("exact_c12_work", "reason", 12, ROLMConfig.exact(), False, "triple"),
        ("exact_c12_direct", "direct", 12, ROLMConfig.exact(), False, "triple"),
        ("local_only_c12_work", "reason", 12, ROLMConfig.exact(), True, "triple"),
        ("rolm4_c12_work", "reason", 12, ROLMConfig.four_read(), False, "triple"),
    ]
    if args.include_ablations:
        arm_specs.extend(
            [
                ("exact_c6_work", "reason", 6, ROLMConfig.exact(), False, "triple"),
                ("exact_c9_work", "reason", 9, ROLMConfig.exact(), False, "triple"),
                ("rolm3_c12_work", "reason", 12, ROLMConfig.three_read(), False, "triple"),
                ("frozen_c12_work", "reason", 12, ROLMConfig.frozen_reuse(), False, "triple"),
                ("upstream_spans_c12_work", "reason", 12, ROLMConfig.upstream_spans(), False, "triple"),
                ("oracle_c12_work", "reason", 12, ROLMConfig.exact(), False, "oracle_base"),
                ("evidence_removed_c12_work", "reason", 12, ROLMConfig.exact(), False, "evidence_removed_base"),
            ]
        )

    # Allocate one reusable B=1 KV cache for the entire eval run (keeps Front-End CUDA graph cached!).
    device = next(model.parameters()).device
    param_dtype = next(model.parameters()).dtype
    cache_dtype = torch.bfloat16 if (device.type == "cuda" and param_dtype == torch.float32) else param_dtype
    max_target_len = max(
        (int(w.get("seq_len", w.get("target_len", model.cfg.max_seq_len))) for w in worlds),
        default=model.cfg.max_seq_len,
    )
    shared_cache = model.make_cache(
        batch_size=1,
        max_seq_len=min(model.cfg.max_seq_len, max(max_target_len + 1024, 2048)),
        dtype=cache_dtype,
        device=device,
    )
    # Warm up CUDA graphs and custom kernels once before timing any arm so arm-to-arm speedups are unbiased.
    if device.type == "cuda" and worlds:
        with torch.no_grad():
            w_ex = OspreyWorldExample.from_dict(worlds[0]["base"])
            w_pids = [BOS_ID, *encode_text_clean(tok, w_ex.prompt_text)]
            if len(w_pids) + 4 <= shared_cache.max_seq_len:
                w_t = torch.tensor([w_pids], dtype=torch.long, device=device)
                use_amp_w = param_dtype == torch.float32
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp_w):
                    shared_cache.reset()
                    model.forward_hidden(w_t[:, :-1], cycles=0, cache=shared_cache, prefix_only=True)
                    s_pos = shared_cache.seq_len
                    model(w_t[:, -1:], cycles=12, cache=shared_cache, rolm_config=ROLMConfig.exact(), in_work=True)
                    shared_cache.seq_len = s_pos
                    model(w_t[:, -1:], cycles=12, cache=shared_cache, rolm_config=ROLMConfig.four_read(), in_work=True)
                shared_cache.reset()
                torch.cuda.synchronize()

    arms: dict[str, dict[str, Any]] = {}
    for name, mode, cyc, rcfg, loc_only, vsrc in arm_specs:
        res = evaluate_arm(
            model,
            tok,
            worlds,
            arm_name=name,
            mode=mode,
            cycles=cyc,
            rolm_config=rcfg,
            local_only_control=loc_only,
            variant_source=vsrc,
            shared_cache=shared_cache,
        )
        arms[name] = res
        print(
            f"[eval] {name}: final={res['final_exact_rate']:.1%} "
            f"strict={res['strict_pass_rate']:.1%} triples={res['complete_triple_strict_rate']:.1%} "
            f"work={res['work_tok_per_s']:.1f} tok/s total={res['total_s']:.1f}s",
            flush=True,
        )

    tf_audit = {
        "rolm4_c12": teacher_forced_rolm_audit(model, tok, worlds, cycles=12, rolm_config=ROLMConfig.four_read()),
        "rolm3_c12": teacher_forced_rolm_audit(model, tok, worlds, cycles=12, rolm_config=ROLMConfig.three_read()),
    }
    gates = evaluate_decision_gates(arms)

    # Strip per-world verbose dictionaries into a compact summary alongside gates.
    compact_arms = {k: {fk: fv for fk, fv in v.items() if fk != "by_world"} for k, v in arms.items()}
    report = {
        "ckpt": str(args.ckpt),
        "arch": ckpt.get("arch"),
        "eval_dtype": str(next(model.parameters()).dtype),
        "eval_jsonl": str(args.eval_jsonl),
        "tokenizer_sha256": tok_sha,
        "worlds_evaluated": len(worlds),
        "arms": compact_arms,
        "teacher_forced_rolm_audit": tf_audit,
        "decision_gates": gates,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_json.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(args.out_json)
    print(json.dumps({"decision_gates": gates, "teacher_forced_rolm_audit": tf_audit}, indent=2), flush=True)


if __name__ == "__main__":
    main()
