"""Prefill/decode latency, persistent KV cache footprint, and peak VRAM profiler for ProbeLoop-50M."""

from __future__ import annotations

import argparse

import torch

from models.probeloop50.config import KernelConfig, ProbeLoop50ModelConfig
from models.probeloop50.model import ProbeLoop50Transformer
from shared.bench import profile_model


@torch.no_grad()
def bench_mode(mode: str, device: torch.device, kernels: str = "torch", strict_fp32: bool = True) -> None:
    cfg = ProbeLoop50ModelConfig(mode=mode, strict_fp32_core=strict_fp32)  # type: ignore[arg-type]
    model = ProbeLoop50Transformer(cfg, KernelConfig(default=kernels)).to(device).eval()  # type: ignore[arg-type]
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        result = profile_model(model, device, "mid")
    print(f"ProbeLoop-50M mode={mode} strict_fp32={strict_fp32} params={model.count_parameters():,} {result}")


def main() -> None:
    p = argparse.ArgumentParser(description="ProbeLoop-50M Latency & Memory Profiler")
    p.add_argument("--device", default="cuda")
    p.add_argument("--kernels", default="torch", choices=["ref", "torch", "custom"])
    p.add_argument("--compare-tf32", action="store_true", help="Also log BF16/TF32 reference numbers")
    args = p.parse_args()
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    bench_mode("warmstart", device, args.kernels, strict_fp32=False)
    bench_mode("probe", device, args.kernels, strict_fp32=True)
    if args.compare_tf32:
        bench_mode("probe", device, args.kernels, strict_fp32=False)


if __name__ == "__main__":
    main()
