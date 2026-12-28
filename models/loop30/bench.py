"""Prefill/decode latency, persistent KV cache footprint, and peak VRAM profiler for Loop30."""

from __future__ import annotations

import argparse

import torch

from models.loop30.config import KernelConfig, Loop30ModelConfig
from models.loop30.model import Loop30Transformer
from shared.bench import profile_model


@torch.no_grad()
def bench_mode(mode: str, device: torch.device, kernels: str = "torch") -> None:
    cfg = Loop30ModelConfig(mode=mode)  # type: ignore[arg-type]
    model = Loop30Transformer(cfg, KernelConfig(default=kernels)).to(device).eval()  # type: ignore[arg-type]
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
