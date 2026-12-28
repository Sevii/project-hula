"""Model-agnostic prefill/decode latency, KV cache footprint, and peak VRAM profiler."""

from __future__ import annotations

import time
from statistics import median
from typing import Any

import torch

from shared.benchmarks import resolve_depth_kwargs
from shared.model_api import final_hidden


@torch.inference_mode()
def profile_model(
    model: Any, device: torch.device, suite: str = "mid", *, depth: int | None = None
) -> dict[str, Any]:
    """Profile any Project Hula model implementing `make_cache`, `forward_hidden`, and `tok_emb`."""
    cfg = model.cfg
    cuda = device.type == "cuda"
    dtype = torch.bfloat16 if cuda else next(model.parameters()).dtype
    kwargs = resolve_depth_kwargs(model, depth)

    def sync() -> None:
        if cuda:
            torch.cuda.synchronize(device)

    def cache():
        return model.make_cache(batch_size=1, max_seq_len=cfg.max_seq_len, dtype=dtype, device=device, **kwargs)

    result: dict[str, Any] = {
        "kv_mib": cache().persistent_bytes() / 2**20,
        "prefill_ms": {},
        "decode_ms": {},
    }
    generator = torch.Generator(device=device).manual_seed(1729)
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    for key, lengths in (("prefill_ms", [512, 2048, 4096]), ("decode_ms", [1024, 256, 3840])):
        decoding = key == "decode_ms"
        steps = 65 if decoding else 6
        for length in lengths[:1] if suite == "quick" else lengths:
            if length + (steps if decoding else 0) > cfg.max_seq_len:
                continue
            x = torch.randint(cfg.vocab_size, (1, length), device=device, generator=generator)
            timings: list[float] = []
            kv = cache()
            if decoding:
                final_hidden(model, x, cache=kv, **kwargs)
                x = x[:, :1]
            for step in range(steps):
                if not decoding:
                    kv.seq_len = 0
                sync()
                start = time.perf_counter()
                hidden, _ = final_hidden(model, x, cache=kv, **kwargs)
                torch.nn.functional.linear(hidden[:, -1], model.tok_emb.weight).argmax(dim=-1)
                sync()
                if step:
                    timings.append((time.perf_counter() - start) * 1000)
            result[key][str(length)] = median(timings)
    result["peak_mib"] = torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None
    return result
