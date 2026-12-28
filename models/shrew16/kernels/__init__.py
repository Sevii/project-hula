"""Shrew-16M-specific kernels (fused batch-1..N micro-MoE SwiGLU decode)."""

from __future__ import annotations

import sys

import torch

from models.shrew16.kernels import reference, torch_ops
from shared.kernels.registry import register_custom_kernel, register_op

register_op("micro_moe_decode", reference.micro_moe_decode_ref, torch_ops.micro_moe_decode_torch)
register_op("micro_moe_decode_fused", reference.micro_moe_decode_ref, torch_ops.micro_moe_decode_torch)
register_op("micro_moe_decode_v2", reference.micro_moe_decode_ref, torch_ops.micro_moe_decode_torch)
register_op("micro_moe_decode_mac", reference.micro_moe_decode_ref, torch_ops.micro_moe_decode_torch)

# Auto-register verified custom kernels (lazy-compiled on first use)
import models.shrew16.kernels.custom.micro_moe_decode  # noqa: F401
from models.shrew16.kernels.custom.micro_moe_decode_fused import (
    micro_moe_decode_fused_custom,
)
from models.shrew16.kernels.custom.micro_moe_decode_mac import (
    micro_moe_decode_mac_custom,
)
from models.shrew16.kernels.custom.micro_moe_decode_v2 import (
    micro_moe_decode_v2_custom,
)

register_custom_kernel("micro_moe_decode_fused", micro_moe_decode_fused_custom)


def micro_moe_decode_dispatch(
    z: torch.Tensor,
    idx: torch.Tensor,
    weights: torch.Tensor,
    sh_gate: torch.Tensor,
    sh_up: torch.Tensor,
    sh_down: torch.Tensor,
    r_gate: torch.Tensor,
    r_up: torch.Tensor,
    r_down: torch.Tensor,
) -> torch.Tensor:
    """Device-aware custom dispatcher: CUDA -> Blackwell v2, MPS/macOS CPU -> Apple Silicon Mac."""
    if z.is_cuda:
        return micro_moe_decode_v2_custom(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)
    if z.device.type == "mps" or (z.device.type == "cpu" and sys.platform == "darwin"):
        return micro_moe_decode_mac_custom(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)
    return torch_ops.micro_moe_decode_torch(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)


register_custom_kernel("micro_moe_decode", micro_moe_decode_dispatch)
