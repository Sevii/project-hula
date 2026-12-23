"""Prefill/decode latency, persistent KV cache footprint, and peak VRAM profiler for Loop30."""

from __future__ import annotations

import argparse
import time

import torch

from hula.config import KernelConfig, Loop30ModelConfig
from hula.model import Loop30KVCache, Loop30Transformer


@torch.inference_mode()
def profile_model(model: Loop30Transformer, device: torch.device, suite: str):
    """Profile a loaded model with warmup and synchronized per-iteration timing."""
    from statistics import median

    cfg = model.cfg
    cuda = device.type == "cuda"
    dtype = torch.bfloat16 if cuda else next(model.parameters()).dtype

    def sync():
        if cuda:
            torch.cuda.synchronize(device)

    def cache():
        return Loop30KVCache(cfg, 1, cfg.max_seq_len, dtype, device)

    result = {"kv_mib": cache().persistent_bytes() / 2**20, "prefill_ms": {}, "decode_ms": {}}
    generator = torch.Generator(device=device).manual_seed(1729)
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    for key, lengths in (("prefill_ms", [512, 2048, 4096]), ("decode_ms", [1024, 256, 3840])):
        for length in lengths[:1] if suite == "quick" else lengths:
            x = torch.randint(cfg.vocab_size, (1, length), device=device, generator=generator)
            timings = []
            decoding = key == "decode_ms"
            kv = cache()
            if decoding:
                model.forward_hidden(x, cache=kv)
                x = x[:, :1]
            for step in range(65 if decoding else 6):
                if not decoding:
                    kv.seq_len = 0
                sync()
                start = time.perf_counter()
                hidden, _ = model.forward_hidden(x, cache=kv)
                torch.nn.functional.linear(hidden[:, -1], model.tok_emb.weight).argmax(dim=-1)
                sync()
                if step:
                    timings.append((time.perf_counter() - start) * 1000)
            result[key][str(length)] = median(timings)
    result["peak_mib"] = torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None
    return result


@torch.no_grad()
def bench_mode(mode: str, device: torch.device, kernels: str = "torch") -> None:
    cfg = Loop30ModelConfig(mode=mode)
    model = Loop30Transformer(cfg, KernelConfig(default=kernels)).to(device).eval()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        result = profile_model(model, device, "mid")
    print(f"Loop30 mode={mode} params={model.count_parameters():,} {result}")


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
