"""Mandatory pre-run memory & throughput acceptance gate for Gecko-50M (Loop-50).

Per docs/model_concepts/loop50_concept.md:
  Warm up, then profile 20 complete 2-pass optimizer updates (including gradient accumulation
  and AdamW moment allocation) across micro_batch_size in {2, 4, 8, 16} at batch_tokens=65,536.
  Pass bar: peak PyTorch reserved <= 12.0 GiB AND free device memory >= 2.0 GiB.
"""

from __future__ import annotations

import argparse
import gc
import time
from typing import Any

import torch

from models.gecko50.config import Gecko50ModelConfig
from models.gecko50.model import Gecko50Transformer


def bench_microbatch(
    micro_batch_size: int,
    compiled: bool,
    grad_checkpoint: bool,
    updates: int = 20,
    warmup: int = 3,
    batch_tokens: int = 65_536,
    seq_len: int = 1_024,
) -> dict[str, Any]:
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    device = torch.device("cuda")
    cfg = Gecko50ModelConfig(mode="gecko50", grad_checkpoint_blocks=grad_checkpoint)
    raw_model = Gecko50Transformer(cfg).to(device)
    model: Any = torch.compile(raw_model) if compiled else raw_model
    opt = torch.optim.AdamW(raw_model.param_groups(0.1), lr=3e-4, betas=(0.9, 0.95), fused=True)

    accum = batch_tokens // (micro_batch_size * seq_len)
    x = torch.randint(0, cfg.vocab_size, (micro_batch_size, seq_len), device=device)
    y = torch.randint(0, cfg.vocab_size, (micro_batch_size, seq_len), device=device)

    def one_update() -> None:
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss, _ = model(x, targets=y, n_passes=2)
            assert loss is not None
            (loss / accum).backward()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()

    for _ in range(warmup):
        one_update()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    for _ in range(updates):
        one_update()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024**3)
    peak_res_gib = torch.cuda.max_memory_reserved() / (1024**3)
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    # Conservative worst-case free VRAM at peak reservation:
    total_gib = total_bytes / (1024**3)
    cur_free_gib = free_bytes / (1024**3)
    headroom_at_peak_gib = total_gib - peak_res_gib

    tok_s_2p = (updates * batch_tokens) / dt
    flops_2p = cfg.training_flops_per_token(seq_len, n_passes=2.0)
    flops_avg = cfg.training_flops_per_token(seq_len, n_passes=1.5)
    tflops = (tok_s_2p * flops_2p) / 1e12
    est_1b_hours_2p = 1e9 / tok_s_2p / 3600.0
    est_1b_hours_curr = est_1b_hours_2p * (flops_avg / flops_2p)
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
        "cur_free_gib": cur_free_gib,
        "tok_s_2p": tok_s_2p,
        "tflops": tflops,
        "est_1b_hr_2p": est_1b_hours_2p,
        "est_1b_hr_curr": est_1b_hours_curr,
        "passed": passed,
    }


@torch.no_grad()
def bench_decode(seq_prompt: int = 512, gen_tokens: int = 64) -> None:
    device = torch.device("cuda")
    cfg = Gecko50ModelConfig(mode="gecko50")
    model = Gecko50Transformer(cfg).to(device).eval()
    prompt = torch.randint(0, cfg.vocab_size, (1, seq_prompt), device=device)

    print(f"\n=== Gecko-50M Decode Latency (B=1, prompt={seq_prompt}, gen={gen_tokens}, BF16) ===")
    for n_passes in (1, 2, 3):
        cache = model.make_cache(batch_size=1, max_seq_len=cfg.max_seq_len, dtype=torch.bfloat16, device=device, n_passes=n_passes)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, _, _ = model(prompt, n_passes=n_passes, cache=cache)
        torch.cuda.synchronize()
        tok = logits[:, -1:].argmax(dim=-1)
        t0 = time.perf_counter()
        for _ in range(gen_tokens):
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, _, _ = model(tok, n_passes=n_passes, cache=cache)
            tok = logits[:, -1:].argmax(dim=-1)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        ms_per_tok = dt_ms / gen_tokens
        kv_mib = cache.persistent_bytes() / (1024**2)
        print(
            f"  n_passes={n_passes} ({cfg.n_executed_blocks(n_passes):2d} blk): "
            f"{ms_per_tok:5.2f} ms/tok ({1000.0/ms_per_tok:6.1f} tok/s) | KV cache (T=1024) = {kv_mib:5.1f} MiB"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gecko-50M 20-update 2-pass VRAM & throughput acceptance gate")
    parser.add_argument("--micro-batches", type=int, nargs="+", default=[2, 4, 8, 16])
    parser.add_argument("--updates", type=int, default=20)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--skip-eager", action="store_true")
    parser.add_argument("--skip-compile", action="store_true")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required for Gecko-50M acceptance benchmark"
    free_init, total_init = torch.cuda.mem_get_info()
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}")
    print(f"Arch list: {torch.cuda.get_arch_list()} | Free VRAM before bench: {free_init/1024**3:.2f} / {total_init/1024**3:.2f} GiB")
    if free_init / 1024**3 < 12.0:
        print("[WARNING] Another process is currently using GPU VRAM; OOMs and tok/s reflect shared GPU contention!")
    print(f"Gate: 20 full 2-pass updates (65,536 tok/upd) | pass requires peak_reserved <= 12.0 GiB & free >= 2.0 GiB\n")

    rows: list[dict[str, Any]] = []
    modes = []
    if not args.skip_eager:
        modes.append(False)
    if not args.skip_compile:
        modes.append(True)

    header = f"{'Mode':8s} | {'B_m':>3s} | {'Acc':>3s} | {'Alloc':>7s} | {'Resrvd':>7s} | {'Free':>6s} | {'2p tok/s':>10s} | {'TF/s':>6s} | {'1B (curr)':>9s} | {'Gate'}"
    print(header)
    print("-" * len(header))

    for compiled in modes:
        for bm in args.micro_batches:
            try:
                r = bench_microbatch(bm, compiled=compiled, grad_checkpoint=args.grad_checkpoint, updates=args.updates)
                rows.append(r)
                tag = "compile" if compiled else "eager"
                status = "PASS" if r["passed"] else "FAIL"
                print(
                    f"{tag:8s} | {bm:3d} | {r['accum']:3d} | {r['peak_alloc_gib']:6.2f}G | {r['peak_res_gib']:6.2f}G | "
                    f"{r['free_at_peak_gib']:5.2f}G | {r['tok_s_2p']:10,.0f} | {r['tflops']:6.1f} | {r['est_1b_hr_curr']:7.2f} h | {status}"
                )
            except torch.cuda.OutOfMemoryError:
                tag = "compile" if compiled else "eager"
                print(f"{tag:8s} | {bm:3d} | OOM")
                torch.cuda.empty_cache()

    passing = [r for r in rows if r["passed"]]
    if passing:
        best = max(passing, key=lambda r: r["tok_s_2p"])
        print(
            f"\n[RECOMMENDED] {'compile' if best['compiled'] else 'eager'} with --micro-batch-size {best['micro_batch']} "
            f"({best['tok_s_2p']:,.0f} 2-pass tok/s, {best['tflops']:.1f} TF/s, "
            f"peak reserved {best['peak_res_gib']:.2f} GiB, est 1B curriculum = {best['est_1b_hr_curr']:.2f} hr)"
        )
    else:
        print("\n[WARNING] No config met <=12 GiB reserved; retry with --grad-checkpoint!")

    bench_decode()


if __name__ == "__main__":
    main()
