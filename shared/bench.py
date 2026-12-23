"""Model-agnostic prefill/decode latency, KV cache footprint, and peak VRAM profiler."""

from __future__ import annotations

import time
from statistics import median
from typing import Any

import torch


@torch.inference_mode()
def profile_model(model: Any, device: torch.device, suite: str = "mid") -> dict[str, Any]:
    """Profile any Project Hula model implementing `make_cache`, `forward_hidden`, and `tok_emb`."""
    cfg = model.cfg
    cuda = device.type == "cuda"
    dtype = torch.bfloat16 if cuda else next(model.parameters()).dtype

    def sync() -> None:
        if cuda:
            torch.cuda.synchronize(device)

    def cache():
        return model.make_cache(batch_size=1, max_seq_len=cfg.max_seq_len, dtype=dtype, device=device)

    result: dict[str, Any] = {
        "kv_mib": cache().persistent_bytes() / 2**20,
        "prefill_ms": {},
        "decode_ms": {},
    }
    generator = torch.Generator(device=device).manual_seed(1729)
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    for key, lengths in (("prefill_ms", [512, 2048, 4096]), ("decode_ms", [1024, 256, 3840])):
        for length in lengths[:1] if suite == "quick" else lengths:
            if length > cfg.max_seq_len:
                continue
            x = torch.randint(cfg.vocab_size, (1, length), device=device, generator=generator)
            timings: list[float] = []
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
