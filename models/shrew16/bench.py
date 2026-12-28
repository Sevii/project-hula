"""Mandatory pre-run memory & throughput acceptance gate for Shrew-16M (RouteLoop-16M).

Profiles 20 complete R=8 (worst-case 18-block) optimizer updates with dual-exit loss
at batch_tokens=65,536 and seq_len=2,048 across micro_batch_size in {2, 4, 8, 16}.
Pass bar: peak PyTorch reserved <= 12.0 GiB AND free device memory >= 2.0 GiB.
"""

from __future__ import annotations

import argparse
import gc
import time
from typing import Any

import torch

from models.shrew16.config import Shrew16KVPolicy, Shrew16ModelConfig
from models.shrew16.model import Shrew16Transformer


def bench_microbatch(
    micro_batch_size: int,
    compiled: bool,
    grad_checkpoint: bool,
    updates: int = 20,
    warmup: int = 3,
    batch_tokens: int = 65_536,
    seq_len: int = 2_048,
    n_passes: int = 8,
) -> dict[str, Any]:
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    device = torch.device("cuda")
    cfg = Shrew16ModelConfig(mode="shrew16", max_seq_len=seq_len, grad_checkpoint_loops=grad_checkpoint)
    raw_model = Shrew16Transformer(cfg).to(device)
    model: Any = torch.compile(raw_model) if compiled else raw_model
    opt = torch.optim.AdamW(raw_model.param_groups(0.1), lr=4e-4, betas=(0.9, 0.95), fused=True)

    accum = batch_tokens // (micro_batch_size * seq_len)
    x = torch.randint(0, cfg.vocab_size, (micro_batch_size, seq_len), device=device)
    y = torch.randint(0, cfg.vocab_size, (micro_batch_size, seq_len), device=device)

    def _one_update(
        m: Any,
        raw_m: Shrew16Transformer,
        optim: torch.optim.Optimizer,
        xb: torch.Tensor,
        yb: torch.Tensor,
    ) -> None:
        optim.zero_grad(set_to_none=True)
        for _ in range(accum):
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss, _ = m(
                    xb,
                    targets=yb,
                    n_passes=n_passes,
                    aux_mid_pass=max(1, n_passes // 2),
                    aux_mid_weight=0.15,
                    track_load_balance=True,
                )
            assert loss is not None
            (loss / accum).backward()
        torch.nn.utils.clip_grad_norm_(raw_m.parameters(), 1.0)
        optim.step()
        raw_m.update_load_balance_biases(1e-3)

    for _ in range(warmup):
        _one_update(model, raw_model, opt, x, y)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    for _ in range(updates):
        _one_update(model, raw_model, opt, x, y)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024**3)
    peak_res_gib = torch.cuda.max_memory_reserved() / (1024**3)
    _, total_bytes = torch.cuda.mem_get_info()
    total_gib = total_bytes / (1024**3)
    headroom_at_peak_gib = total_gib - peak_res_gib

    tok_s_r = (updates * batch_tokens) / dt
    flops_r = cfg.training_flops_per_token(seq_len, n_passes=float(n_passes), include_dual_exit=True)
    flops_avg = cfg.training_flops_per_token(seq_len, include_dual_exit=True)
    tflops = (tok_s_r * flops_r) / 1e12
    est_1b_hours_r = 1e9 / tok_s_r / 3600.0
    est_1b_hours_curr = est_1b_hours_r * (flops_avg / flops_r)
    passed = (peak_res_gib <= 12.0) and (headroom_at_peak_gib >= 2.0)

    del opt, model, raw_model, x, y
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "micro_batch": micro_batch_size,
        "accum": accum,
        "compiled": compiled,
        "grad_ckpt": grad_checkpoint,
        "peak_alloc_gib": peak_alloc_gib,
        "peak_res_gib": peak_res_gib,
        "free_at_peak_gib": headroom_at_peak_gib,
        "tok_s_r": tok_s_r,
        "tflops": tflops,
        "est_1b_hr_curr": est_1b_hours_curr,
        "passed": passed,
    }


@torch.no_grad()
def bench_decode(seq_prompt: int = 512, gen_tokens: int = 64) -> None:
    device = torch.device("cuda")
    cfg = Shrew16ModelConfig(mode="shrew16")
    model = Shrew16Transformer(cfg).to(device).eval()
    prompt = torch.randint(0, cfg.vocab_size, (1, seq_prompt), device=device)

    for policy in ("per_loop", "loop1_shared"):
        kv_pol: Shrew16KVPolicy = policy  # type: ignore[assignment]
        print(f"\n=== Shrew-16M Decode Latency (B=1, prompt={seq_prompt}, gen={gen_tokens}, BF16, kv={kv_pol}) ===")
        for n_passes in (1, 2, 4, 6, 8, 12):
            cache = model.make_cache(
                batch_size=1, max_seq_len=cfg.max_seq_len, dtype=torch.bfloat16, device=device, n_passes=n_passes, kv_policy=kv_pol
            )
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, _, _ = model(prompt, n_passes=n_passes, cache=cache, kv_policy=kv_pol)
            torch.cuda.synchronize()
            tok = logits[:, -1:].argmax(dim=-1)
            t0 = time.perf_counter()
            for _ in range(gen_tokens):
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits, _, _ = model(tok, n_passes=n_passes, cache=cache, kv_policy=kv_pol)
                tok = logits[:, -1:].argmax(dim=-1)
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            ms_per_tok = dt_ms / gen_tokens
            kv_mib = cache.persistent_bytes() / (1024**2)
            print(
                f"  R={n_passes:2d} ({cfg.n_executed_blocks(n_passes):2d} blk): "
                f"{ms_per_tok:5.2f} ms/tok ({1000.0/ms_per_tok:6.1f} tok/s) | KV cache (T=2048) = {kv_mib:5.1f} MiB"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Shrew-16M 20-update R=8 VRAM & throughput acceptance gate")
    parser.add_argument("--micro-batches", type=int, nargs="+", default=[2, 4, 8, 16])
    parser.add_argument("--updates", type=int, default=20)
    parser.add_argument("--n-passes", type=int, default=8)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--skip-eager", action="store_true")
    parser.add_argument("--skip-compile", action="store_true")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required for Shrew-16M acceptance benchmark"
    free_init, total_init = torch.cuda.mem_get_info()
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}")
    print(f"Free VRAM before bench: {free_init/1024**3:.2f} / {total_init/1024**3:.2f} GiB")
    print(f"Gate: {args.updates} full R={args.n_passes} updates (65,536 tok/upd) | pass requires <= 12.0 GiB reserved & >= 2.0 GiB free\n")

    rows: list[dict[str, Any]] = []
    modes = ([False] if not args.skip_eager else []) + ([True] if not args.skip_compile else [])
    header = f"{'Mode':8s} | {'B_m':>3s} | {'Acc':>3s} | {'Alloc':>7s} | {'Resrvd':>7s} | {'Free':>6s} | {'R8 tok/s':>10s} | {'TF/s':>6s} | {'1B (curr)':>9s} | {'Gate'}"
    print(header)
    print("-" * len(header))

    for compiled in modes:
        for bm in args.micro_batches:
            try:
                r = bench_microbatch(
                    bm, compiled=compiled, grad_checkpoint=args.grad_checkpoint, updates=args.updates, n_passes=args.n_passes
                )
                rows.append(r)
                tag = "compile" if compiled else "eager"
                status = "PASS" if r["passed"] else "FAIL"
                print(
                    f"{tag:8s} | {bm:3d} | {r['accum']:3d} | {r['peak_alloc_gib']:6.2f}G | {r['peak_res_gib']:6.2f}G | "
                    f"{r['free_at_peak_gib']:5.2f}G | {r['tok_s_r']:10,.0f} | {r['tflops']:6.1f} | {r['est_1b_hr_curr']:7.2f} h | {status}"
                )
            except torch.cuda.OutOfMemoryError:
                tag = "compile" if compiled else "eager"
                print(f"{tag:8s} | {bm:3d} | OOM")
                torch.cuda.empty_cache()

    passing = [r for r in rows if r["passed"]]
    if passing:
        best = max(passing, key=lambda r: r["tok_s_r"])
        print(
            f"\n[RECOMMENDED] {'compile' if best['compiled'] else 'eager'} with --micro-batch-size {best['micro_batch']} "
            f"({best['tok_s_r']:,.0f} R={args.n_passes} tok/s, {best['tflops']:.1f} TF/s, "
            f"peak reserved {best['peak_res_gib']:.2f} GiB, est 1B curriculum = {best['est_1b_hr_curr']:.2f} hr)"
        )
    else:
        print("\n[WARNING] No config met <=12 GiB reserved; retry with --grad-checkpoint!")

    bench_decode()


if __name__ == "__main__":
    main()
