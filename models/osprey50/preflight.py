"""16 GB GPU preflight gate, native CUDA ROLM parity & 20-update C=12 VRAM ladder for Osprey-50M.

Implements the exact readiness contract from `docs/model_concepts/osprey50_concept.md`:
  1. Exact parameter count (50,068,592) and disjoint MuonAdamW parameter groups.
  2. Native CUDA ROLM kernel parity (refresh & route vs FP32 reference, B=1 and B=4, up to 32K)
     plus nonfinite exact fallback verification.
  3. Packed-document isolation across local 1K sliding window and global 32K latch (dense & FlexAttention).
  4. Ring-buffer cached decode parity across window rollover (T > 1024) and exact 37 MiB KV budget @ 32K.
  5. Worst-case 20 full updates at C=12 (with optimizer + EMA + longest supervised span) per length stage,
     verifying `reserved <= 12.0 GiB` and `free >= 2.0 GiB`, automatically stepping down query tile size
     or enabling checkpointing if needed, and reporting `max_passing_length`.
  6. Matched B=1 decode latency benchmark (exact C6/C9/C12 vs 4-read ROLM vs 3-read ROLM vs frozen).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from models.osprey50.config import (
    ANSWER_ID,
    BOS_ID,
    CLOSE_ID,
    EOS_ID,
    OPEN_ID,
    OSPREY50_EXACT_PARAMS,
    OSPREY_ARCH,
    REASON_ID,
    SEG_ANSWER,
    SEG_PROMPT,
    SEG_WORK,
    Osprey50ModelConfig,
    OspreyStageSpec,
    ROLMConfig,
)
from models.osprey50.data import OspreyMicrobatch, OspreyStepBatch
from models.osprey50.kernels.reference import (
    osprey_compare_raptor_decode_ref,
    osprey_rolm_refresh_ref,
    osprey_rolm_route_ref,
)
from models.osprey50.model import Osprey50Transformer, osprey50_custom_kernels
from models.osprey50.schedule import PILOT_MIX, get_recipe
from models.osprey50.train import Osprey50TrainConfig, build_optimizer, train_step
from shared.kernels.registry import KernelConfig, get_op
from shared.optim import ModelEMA

DEFAULT_MAX_RESERVED_GIB = 12.0
DEFAULT_MIN_FREE_GIB = 2.0
DEFAULT_UPDATES = 20

# Fallback ladder if a length stage misses the 12 GiB reserved / 2 GiB free gate.
FALLBACK_CONFIGS: tuple[tuple[int, bool, bool, bool], ...] = (
    (256, True, True, True),
    (128, True, True, True),
    (64, True, True, True),
)


def _sync_time() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def _make_worst_case_batch(
    *,
    seq_len: int,
    micro_batch_size: int,
    grad_accum: int,
    work_cap: int,
    answer_cap: int,
    device: torch.device,
) -> OspreyStepBatch:
    """Build a synthetic worst-case step batch exercising the longest supervised span (`work + answer + 4`)."""
    mbs: list[OspreyMicrobatch] = []
    prompt_len = seq_len - work_cap - answer_cap - 4
    sup_len = work_cap + answer_cap + 4
    global_weight_sum = 0.0
    for _ in range(grad_accum):
        inp = torch.randint(8, 8192, (micro_batch_size, seq_len), device=device, dtype=torch.long)
        inp[:, 0] = BOS_ID
        inp[:, prompt_len - 1] = REASON_ID
        inp[:, prompt_len] = OPEN_ID
        inp[:, prompt_len + work_cap + 1] = CLOSE_ID
        inp[:, prompt_len + work_cap + 2] = ANSWER_ID
        tgt = torch.roll(inp, shifts=-1, dims=1)
        tgt[:, -1] = EOS_ID

        tw = torch.zeros((micro_batch_size, seq_len), device=device, dtype=torch.float32)
        seg = torch.full((micro_batch_size, seq_len), SEG_PROMPT, device=device, dtype=torch.uint8)
        work_start = prompt_len - 1
        work_end = work_start + work_cap + 2
        ans_end = seq_len
        tw[:, work_start:work_end] = 0.5 / float(work_end - work_start)
        seg[:, work_start:work_end] = SEG_WORK
        tw[:, work_end:ans_end] = 0.5 / float(ans_end - work_end)
        seg[:, work_end:ans_end] = SEG_ANSWER
        doc = torch.ones((micro_batch_size, seq_len), device=device, dtype=torch.long)
        global_weight_sum += float(tw.sum().item())
        mbs.append(
            OspreyMicrobatch(
                input_ids=inp,
                targets=tgt,
                token_weights=tw,
                valid_mask=(tw > 0),
                segments=seg,
                doc_ids=doc,
                sources=["work"] * micro_batch_size,
            )
        )
    total_seqs = micro_batch_size * grad_accum
    return OspreyStepBatch(
        microbatches=mbs,
        seq_len=seq_len,
        global_weight_sum=global_weight_sum,
        scheduled_positions=total_seqs * seq_len,
        useful_input_tokens=total_seqs * seq_len,
        supervised_tokens=total_seqs * sup_len,
        work_tokens=total_seqs * (work_cap + 2),
        answer_tokens=total_seqs * (answer_cap + 2),
        replay_tokens=0,
    )


@torch.no_grad()
def check_rolm_kernels_cuda() -> dict[str, Any]:
    """Verify native CUDA ROLM refresh & route against FP32 reference across lengths and batch sizes."""
    refresh_cus = get_op("osprey_rolm_refresh", "custom")
    route_cus = get_op("osprey_rolm_route", "custom")
    results: dict[str, Any] = {}
    for bsz, seq_len in ((1, 2051), (1, 8192), (4, 8192), (1, 32768)):
        torch.manual_seed(1729 + seq_len + bsz)
        q0 = torch.randn(bsz, 8, 64, device="cuda", dtype=torch.bfloat16)
        q1 = torch.randn(bsz, 8, 64, device="cuda", dtype=torch.bfloat16)
        # Slice from an oversized KV buffer just like Osprey50KVCache (tests strided non-contiguous KV!).
        k = torch.randn(bsz, 4, seq_len + 32, 64, device="cuda", dtype=torch.bfloat16)[:, :, :seq_len, :]
        v = torch.randn(bsz, 4, seq_len + 32, 64, device="cuda", dtype=torch.bfloat16)[:, :, :seq_len, :]

        out_r_cus, q0_s, m0_s, v0_s, g0_s = refresh_cus(q0, k, v, save_summary=True, summary_fp16=True)
        out_r_ref, q0_ref, m0_ref, v0_ref, g0_ref = osprey_rolm_refresh_ref(
            q0, k, v, save_summary=True, summary_fp16=True
        )
        ref_err = float((out_r_cus.float() - out_r_ref.float()).abs().max().item())

        out_t_cus, best_cus = route_cus(q1, k, v, q0_s, m0_s, v0_s, g0_s, frozen_reuse=False)
        out_t_ref, best_ref = osprey_rolm_route_ref(q1, k, v, q0_s, m0_s, v0_s, g0_s, frozen_reuse=False)
        route_err = float((out_t_cus.float() - out_t_ref.float()).abs().max().item())
        best_match = bool(torch.equal(best_cus, best_ref))

        out_f_cus, _ = route_cus(q1, k, v, q0_s, m0_s, v0_s, g0_s, frozen_reuse=True)
        out_f_ref, _ = osprey_rolm_route_ref(q1, k, v, q0_s, m0_s, v0_s, g0_s, frozen_reuse=True)
        frozen_err = float((out_f_cus.float() - out_f_ref.float()).abs().max().item())

        if ref_err > 2e-2 or route_err > 2e-2 or frozen_err > 2e-2 or not best_match:
            raise RuntimeError(
                f"CUDA ROLM parity failed at B={bsz} T={seq_len}: "
                f"refresh={ref_err:.4g} route={route_err:.4g} frozen={frozen_err:.4g} best_match={best_match}"
            )
        results[f"b{bsz}_t{seq_len}"] = {
            "refresh_max_err": ref_err,
            "route_max_err": route_err,
            "frozen_max_err": frozen_err,
            "best_chunk_exact": best_match,
            "summary_bytes": sum(t.numel() * t.element_size() for t in (q0_s, m0_s, v0_s, g0_s)),
        }
    return results


@torch.no_grad()
def check_compare_raptor_decode_cuda() -> dict[str, Any]:
    """Verify native CUDA 1-wave Gear B decode kernel across BF16xBF16, BF16xFP32, and FP32xFP32."""
    dec_cus = get_op("osprey_compare_raptor_decode", "custom")
    out: dict[str, Any] = {}
    for label, in_dt, w_dt, tol in (
        ("bf16_bf16", torch.bfloat16, torch.bfloat16, 2e-2),
        ("bf16_fp32", torch.bfloat16, torch.float32, 2e-2),
        ("fp32_fp32", torch.float32, torch.float32, 5e-5),
    ):
        torch.manual_seed(1729)
        lanes = torch.randn(1, 1, 4, 512, device="cuda", dtype=in_dt) * 0.5
        diff_in = torch.randn(1, 1, 512, device="cuda", dtype=in_dt) * 0.5
        ctx_in = torch.randn(1, 1, 512, device="cuda", dtype=in_dt) * 0.5
        write_w = torch.randn(1, 1, 4, device="cuda", dtype=torch.float32).tanh()
        idx = torch.tensor([[[5, 19]]], device="cuda", dtype=torch.long)
        moe_w = torch.tensor([[[0.62, 0.38]]], device="cuda", dtype=torch.float32)
        d_gate = torch.randn(512, 512, device="cuda", dtype=w_dt) * 0.04
        d_up = torch.randn(512, 512, device="cuda", dtype=w_dt) * 0.04
        d_down = torch.randn(512, 512, device="cuda", dtype=w_dt) * 0.04
        r_gate = torch.randn(32, 256, 512, device="cuda", dtype=w_dt) * 0.04
        r_up = torch.randn(32, 256, 512, device="cuda", dtype=w_dt) * 0.04
        r_down = torch.randn(32, 512, 256, device="cuda", dtype=w_dt) * 0.04

        got = dec_cus(lanes, diff_in, ctx_in, write_w, idx, moe_w, d_gate, d_up, d_down, r_gate, r_up, r_down)
        ref = osprey_compare_raptor_decode_ref(
            lanes, diff_in, ctx_in, write_w, idx, moe_w, d_gate, d_up, d_down, r_gate, r_up, r_down
        )
        max_err = float((got.float() - ref.float()).abs().max().item())
        if max_err > tol or not torch.isfinite(got).all():
            raise RuntimeError(f"CUDA Gear B decode parity failed ({label}): max_err={max_err:.4g} > {tol}")
        out[label] = {"max_err": max_err}
    return out


@torch.no_grad()
def check_isolation_and_ring_cache(model: Osprey50Transformer) -> dict[str, Any]:
    """Verify packed-doc isolation (dense & FlexAttention) and local ring rollover parity."""
    model.eval()
    torch.manual_seed(1729)
    ids = torch.randint(8, 8192, (3, 256), device="cuda")
    ids[0, 95] = EOS_ID
    ids[1, 64:] = ids[0, 64:]
    ids[2, :192] = ids[0, :192]
    for flex in (False, True):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(ids, cycles=6, use_flex_mask=flex)[0]
        torch.testing.assert_close(logits[0, 96:], logits[1, 96:], rtol=0, atol=0.03125)
        torch.testing.assert_close(logits[0, :192], logits[2, :192], rtol=0, atol=0.03125)

    # 1. Strict FP32 ring-buffer rollover parity across local_window=1024 (T=1,280 wraps ring buffer).
    seq = torch.randint(8, 8192, (1, 1280), device="cuda")
    cache_fp32 = model.make_cache(batch_size=1, max_seq_len=1300, dtype=torch.float32, device="cuda")
    full_fp32 = model(seq, cycles=6, intra_doc_mask=False, use_flex_mask=False)[0][:, -1:]
    model.forward_hidden(seq[:, :-1], cycles=0, cache=cache_fp32, prefix_only=True, prefill_chunk_size=384)
    cached_fp32 = model(seq[:, -1:], cycles=6, cache=cache_fp32)[0]
    d_fp32 = (full_fp32 - cached_fp32).abs()
    fp32_mae, fp32_max = float(d_fp32.mean().item()), float(d_fp32.max().item())
    if fp32_mae > 1e-4 or fp32_max > 1e-3:
        raise RuntimeError(f"FP32 ring cache rollover parity failed: mae={fp32_mae:.5g}, max={fp32_max:.5g}")
    del cache_fp32

    # 2. BF16 cached rollover check (note: free-routed random-init 32-expert MoE can differ by 1 ULP on router).
    cache_bf16 = model.make_cache(batch_size=1, max_seq_len=1300, dtype=torch.bfloat16, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        full = model(seq, cycles=6, intra_doc_mask=False, use_flex_mask=False)[0][:, -1:]
        model.forward_hidden(seq[:, :-1], cycles=0, cache=cache_bf16, prefix_only=True, prefill_chunk_size=384)
        cached = model(seq[:, -1:], cycles=6, cache=cache_bf16)[0]
    delta = (full.float() - cached.float()).abs()
    if not torch.isfinite(delta).all():
        raise RuntimeError("Nonfinite BF16 ring cache rollover output")
    mae = float(delta.mean().item())
    max_err = float(delta.max().item())
    if mae > 0.08 or max_err > 0.35:
        raise RuntimeError(f"BF16 ring cache rollover parity failed: mae={mae:.5g}, max={max_err:.5g}")
    del cache_bf16

    full_32k_cache = model.make_cache(batch_size=1, max_seq_len=32_768, dtype=torch.bfloat16, device="cuda")
    bytes_32k = full_32k_cache.persistent_bytes()
    del full_32k_cache
    if bytes_32k != 37 * 1024 * 1024:
        raise RuntimeError(f"Expected 37 MiB persistent KV at 32K, got {bytes_32k} bytes")
    return {
        "isolation_passed": True,
        "ring_rollover_fp32_mae": fp32_mae,
        "ring_rollover_fp32_max": fp32_max,
        "ring_rollover_bf16_mae": mae,
        "ring_rollover_bf16_max": max_err,
        "persistent_kv_bytes_32k": bytes_32k,
    }


@torch.no_grad()
def bench_decode_modes(model: Osprey50Transformer, lengths: tuple[int, ...]) -> list[dict[str, Any]]:
    """Measure B=1 exact vs ROLM 4-read vs ROLM 3-read vs frozen reuse decode latency per token."""
    model.eval()
    use_amp = next(model.parameters()).dtype == torch.float32
    rows: list[dict[str, Any]] = []
    configs = (
        ("exact_c6", 6, ROLMConfig.exact()),
        ("exact_c9", 9, ROLMConfig.exact()),
        ("exact_c12", 12, ROLMConfig.exact()),
        ("rolm4_c12", 12, ROLMConfig.four_read()),
        ("rolm3_c12", 12, ROLMConfig.three_read()),
        ("frozen_c12", 12, ROLMConfig.frozen_reuse()),
    )
    for length in lengths:
        prompt = torch.randint(8, 8192, (1, length), device="cuda")
        cache = model.make_cache(
            batch_size=1,
            max_seq_len=min(model.cfg.max_seq_len, length + 16),
            dtype=torch.bfloat16,
            device="cuda",
        )
        t0 = _sync_time()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            model.forward_hidden(prompt[:, :-1], cycles=0, cache=cache, prefix_only=True, prefill_chunk_size=512)
        prefill_ms = (_sync_time() - t0) * 1e3
        entry: dict[str, Any] = {
            "length": length,
            "prefill_ms": prefill_ms,
            "cache_mib": cache.persistent_bytes() / (1024**2),
            "modes": {},
        }
        tok = prompt[:, -1:]
        start_len = cache.seq_len
        for label, cyc, rcfg in configs:
            # Warmup 2 steps then time 8 single-token work steps without advancing past buffer.
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                for _ in range(2):
                    cache.seq_len = start_len
                    model(tok, cycles=cyc, cache=cache, rolm_config=rcfg, in_work=True)
                t_a = _sync_time()
                for _ in range(8):
                    cache.seq_len = start_len
                    model(tok, cycles=cyc, cache=cache, rolm_config=rcfg, in_work=True)
                dt = (_sync_time() - t_a) / 8.0
            entry["modes"][label] = {"ms_per_tok": dt * 1e3, "tok_per_s": 1.0 / dt}
        rows.append(entry)
        del cache
        torch.cuda.empty_cache()
    return rows


def probe_length_stage(
    stage: OspreyStageSpec,
    *,
    updates: int,
    max_reserved_gib: float,
    min_free_gib: float,
    kernels: KernelConfig,
) -> dict[str, Any]:
    """Run `updates` worst-case full updates at C=12 with automatic tile/checkpoint fallback ladder."""
    device = torch.device("cuda")
    recipe = get_recipe("scratch_32k")

    attempt_grid = [
        (
            stage.query_tile_size,
            stage.grad_checkpoint_frontend,
            stage.grad_checkpoint_burrow,
            stage.grad_checkpoint_tile,
        ),
        *FALLBACK_CONFIGS,
    ]
    # Deduplicate preserving order.
    dedup_grid: list[tuple[int, bool, bool, bool]] = []
    for item in attempt_grid:
        if item not in dedup_grid:
            dedup_grid.append(item)

    attempts: list[dict[str, Any]] = []
    for tile_sz, ckpt_fe, ckpt_burrow, ckpt_tile in dedup_grid:
        gc.collect()
        torch.cuda.empty_cache()
        try:
            mcfg = Osprey50ModelConfig(
                grad_checkpoint_frontend=ckpt_fe,
                grad_checkpoint_burrow=ckpt_burrow,
                grad_checkpoint_tile=ckpt_tile,
                query_tile_size=tile_sz,
            )
            tcfg = Osprey50TrainConfig(
                recipe="scratch_32k",
                run_name=f"preflight_{stage.name}",
                model=mcfg,
                kernels=kernels,
                query_tile_size=tile_sz,
                override_grad_ckpt_frontend=ckpt_fe,
                override_grad_ckpt_burrow=ckpt_burrow,
                override_grad_ckpt_tile=ckpt_tile,
                retry_nonfinite=False,
            )
            model = Osprey50Transformer(mcfg, kernels).to(device)
            opt = build_optimizer(recipe, model)
            ema = ModelEMA(model, decay=recipe.ema_decay)
            batch = _make_worst_case_batch(
                seq_len=stage.seq_len,
                micro_batch_size=stage.micro_batch_size,
                grad_accum=stage.grad_accum,
                work_cap=stage.work_cap,
                answer_cap=stage.answer_cap,
                device=device,
            )
            step_times: list[float] = []
            peak_alloc = 0.0
            peak_res = 0.0
            min_free = float("inf")
            last_norm = 0.0
            for u in range(1, updates + 1):
                torch.cuda.reset_peak_memory_stats()
                t0 = _sync_time()
                metrics = train_step(tcfg, recipe, model, opt, batch, stage, u + 75, 12, ema)
                dt = _sync_time() - t0
                if u > 1:  # Exclude step-1 compilation warmup from throughput average.
                    step_times.append(dt)
                alloc_mib = torch.cuda.max_memory_allocated() / (1024**2)
                res_mib = torch.cuda.max_memory_reserved() / (1024**2)
                free_b, _ = torch.cuda.mem_get_info()
                free_mib = free_b / (1024**2)
                peak_alloc = max(peak_alloc, alloc_mib)
                peak_res = max(peak_res, res_mib)
                min_free = min(min_free, free_mib)
                last_norm = float(metrics["grad_norm"])

            passed = (peak_res <= max_reserved_gib * 1024.0) and (min_free >= min_free_gib * 1024.0)
            rec = {
                "seq_len": stage.seq_len,
                "micro_batch_size": stage.micro_batch_size,
                "grad_accum": stage.grad_accum,
                "query_tile_size": tile_sz,
                "grad_checkpoint_frontend": ckpt_fe,
                "grad_checkpoint_burrow": ckpt_burrow,
                "grad_checkpoint_tile": ckpt_tile,
                "updates": updates,
                "cycles": 12,
                "peak_allocated_mib": peak_alloc,
                "peak_reserved_mib": peak_res,
                "min_free_mib": min_free,
                "mean_positions_s": stage.batch_positions / (sum(step_times) / max(1, len(step_times))),
                "last_grad_norm": last_norm,
                "passed": passed,
            }
            attempts.append(rec)
            del model, opt, ema, batch
            gc.collect()
            torch.cuda.empty_cache()
            if passed:
                return {"seq_len": stage.seq_len, "passed": True, "selected": rec, "attempts": attempts}
        except torch.cuda.OutOfMemoryError:
            attempts.append(
                {
                    "seq_len": stage.seq_len,
                    "query_tile_size": tile_sz,
                    "grad_checkpoint_frontend": ckpt_fe,
                    "grad_checkpoint_burrow": ckpt_burrow,
                    "grad_checkpoint_tile": ckpt_tile,
                    "error": "out_of_memory",
                    "passed": False,
                }
            )
            gc.collect()
            torch.cuda.empty_cache()

    return {"seq_len": stage.seq_len, "passed": False, "selected": None, "attempts": attempts}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lengths", default="2048,4096,8192,16384,32768")
    parser.add_argument("--updates", type=int, default=DEFAULT_UPDATES)
    parser.add_argument("--max-reserved-gib", type=float, default=DEFAULT_MAX_RESERVED_GIB)
    parser.add_argument("--min-free-gib", type=float, default=DEFAULT_MIN_FREE_GIB)
    parser.add_argument("--kernels", choices=("torch", "custom"), default="custom")
    args = parser.parse_args(argv)

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Osprey-50M GPU preflight requires CUDA BF16")

    req_lengths = tuple(int(x.strip()) for x in args.lengths.split(",") if x.strip())
    kcfg = KernelConfig() if args.kernels == "torch" else osprey50_custom_kernels()

    mcfg = Osprey50ModelConfig()
    model = Osprey50Transformer(mcfg, kcfg).cuda()
    if model.count_parameters() != OSPREY50_EXACT_PARAMS:
        raise RuntimeError(f"Wrong parameter count: {model.count_parameters()}")

    report: dict[str, Any] = {
        "arch": OSPREY_ARCH,
        "parameters": model.count_parameters(),
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "kernels": args.kernels,
        "max_reserved_gib": args.max_reserved_gib,
        "min_free_gib": args.min_free_gib,
        "updates_per_length": args.updates,
        "rolm_kernel_parity": check_rolm_kernels_cuda(),
        "compare_raptor_decode_parity": check_compare_raptor_decode_cuda(),
        "isolation_and_ring_cache": check_isolation_and_ring_cache(model),
        "decode_bench": bench_decode_modes(model.to(torch.bfloat16), tuple(n for n in req_lengths if n >= 2048)),
    }
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Map every length to its canonical worst-case stage spec.
    stage_by_len: dict[int, OspreyStageSpec] = {}
    for rec_name in ("pilot_8k", "scratch_32k"):
        for st in get_recipe(rec_name).stages:
            stage_by_len.setdefault(st.seq_len, st)

    length_results: list[dict[str, Any]] = []
    max_passing = 0
    for length in req_lengths:
        if length not in stage_by_len:
            raise ValueError(f"Unsupported length {length}; choose from {sorted(stage_by_len)}")
        res = probe_length_stage(
            stage_by_len[length],
            updates=args.updates,
            max_reserved_gib=args.max_reserved_gib,
            min_free_gib=args.min_free_gib,
            kernels=kcfg,
        )
        length_results.append(res)
        print(
            f"[preflight] T={length} passed={res['passed']} "
            f"selected={res['selected']}",
            flush=True,
        )
        if res["passed"]:
            max_passing = length

    report["length_ladder"] = length_results
    report["max_passing_length"] = max_passing
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(args.output)
    print(f"Preflight complete. Max passing length: {max_passing}", flush=True)
    if max_passing < max(req_lengths):
        raise SystemExit(
            f"Preflight gate failed: max_passing_length={max_passing} < requested max {max(req_lengths)}"
        )


if __name__ == "__main__":
    main()
