"""Prefill/decode latency, persistent KV cache footprint, and peak VRAM profiler for Loop30."""

from __future__ import annotations

import argparse
import time

import torch

from hula.config import KernelConfig, Loop30ModelConfig
from hula.model import Loop30KVCache, Loop30Transformer


@torch.no_grad()
def bench_mode(mode: str, device: torch.device, kernels: str = "torch") -> None:
    cfg = Loop30ModelConfig(mode=mode)  # type: ignore[arg-type]
    model = Loop30Transformer(cfg, KernelConfig(default=kernels)).to(device)  # type: ignore[arg-type]
    model.eval()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        model = model.to(dtype=dtype)

    # Verify exact persistent KV cache footprint at T=4096, B=1, BF16
    cache_4k = Loop30KVCache(cfg, batch_size=1, max_seq_len=4096, dtype=torch.bfloat16, device=device)
    kv_mib = cache_4k.persistent_bytes() / (1024**2)
    print(f"\n=== Loop30 Benchmark: mode={mode} | params={model.count_parameters():,} | KV@4K={kv_mib:.2f} MiB ===")
    del cache_4k

    # 1. Prefill latency at T = 512, 2048, 4096
    for t in (512, 2048, 4096):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        x = torch.randint(0, cfg.vocab_size, (1, t), device=device)
        # Warmup
        for _ in range(3):
            cache = Loop30KVCache(cfg, batch_size=1, max_seq_len=t, dtype=dtype, device=device)
            model(x, cache=cache)
        if device.type == "cuda":
            torch.cuda.synchronize()
        iters = 10
        t0 = time.perf_counter()
        for _ in range(iters):
            cache = Loop30KVCache(cfg, batch_size=1, max_seq_len=t, dtype=dtype, device=device)
            model(x, cache=cache)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = ((time.perf_counter() - t0) / iters) * 1000.0
        peak_mib = torch.cuda.max_memory_allocated() / (1024**2) if device.type == "cuda" else 0.0
        print(f"  Prefill T={t:4d}: {ms:7.2f} ms ({t / (ms/1000):,.0f} tok/s) | peak VRAM: {peak_mib:.1f} MiB")

    # 2. Single-token decode latency at context depths 256, 1024, 3840
    for ctx in (256, 1024, 3840):
        decode_steps = 64
        cache = Loop30KVCache(cfg, batch_size=1, max_seq_len=ctx + decode_steps + 4, dtype=dtype, device=device)
        prompt = torch.randint(0, cfg.vocab_size, (1, ctx), device=device)
        model(prompt, cache=cache)
        tok = torch.randint(0, cfg.vocab_size, (1, 1), device=device)
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(decode_steps):
            model(tok, cache=cache)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms_per_tok = ((time.perf_counter() - t0) / decode_steps) * 1000.0
        peak_mib = torch.cuda.max_memory_allocated() / (1024**2) if device.type == "cuda" else 0.0
        print(f"  Decode @ctx={ctx:4d}: {ms_per_tok:6.2f} ms/tok ({1000.0/ms_per_tok:6.1f} tok/s) | peak VRAM: {peak_mib:.1f} MiB")


def main() -> None:
    p = argparse.ArgumentParser(description="Loop30 Latency & Memory Profiler")
    p.add_argument("--device", default="cuda")
    p.add_argument("--kernels", default="torch", choices=["ref", "torch", "custom"])
    args = p.parse_args()
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    bench_mode("one_pass", device, args.kernels)
    bench_mode("two_pass_gated", device, args.kernels)


if __name__ == "__main__":
    main()
