"""Trapdoor Spider (`trapdoor24`) operator registry, Blackwell CUDA kernels, and Apple Silicon Mac kernels."""

from __future__ import annotations

import sys

import torch

from models.trapdoor24.kernels import reference, torch_ops
from shared.kernels.registry import register_custom_kernel, register_op

register_op("trapdoor_sinkhorn", reference.sinkhorn_4x4_ref, torch_ops.sinkhorn_4x4_torch)
register_op(
    "trapdoor_mhc_scatter_combine",
    reference.mhc_scatter_combine_ref,
    torch_ops.mhc_scatter_combine_torch,
)
register_op(
    "trapdoor_mhc_mix_writeback",
    reference.mhc_mix_writeback_ref,
    torch_ops.mhc_mix_writeback_torch,
)
register_op(
    "trapdoor_moe_decode",
    reference.trapdoor_moe_decode_ref,
    torch_ops.trapdoor_moe_decode_torch,
)

# Auto-register verified custom kernels (compilation is strictly lazy on first device call!)
from models.trapdoor24.kernels.custom.mac import (
    mhc_mix_writeback_mac_custom,
    mhc_scatter_combine_mac_custom,
    sinkhorn_4x4_mac_custom,
    trapdoor_moe_decode_mac_custom,
)
from models.trapdoor24.kernels.custom.mhc_lane_ops import (
    mhc_mix_writeback_custom as _mhc_mix_writeback_cuda,
    mhc_scatter_combine_custom as _mhc_scatter_combine_cuda,
)
from models.trapdoor24.kernels.custom.micro_moe_decode_t24 import (
    trapdoor_moe_decode_custom as _trapdoor_moe_decode_cuda,
)
from models.trapdoor24.kernels.custom.sinkhorn_4x4 import (
    sinkhorn_4x4_custom as _sinkhorn_4x4_cuda,
)


def _use_mac_kernel(t: torch.Tensor) -> bool:
    return t.device.type == "mps" or (t.device.type == "cpu" and sys.platform == "darwin")


def sinkhorn_4x4_dispatch(logits: torch.Tensor, iters: int = 12) -> torch.Tensor:
    if logits.is_cuda:
        return _sinkhorn_4x4_cuda(logits, iters=iters)
    if _use_mac_kernel(logits):
        return sinkhorn_4x4_mac_custom(logits, iters=iters)
    return torch_ops.sinkhorn_4x4_torch(logits, iters=iters)


def mhc_scatter_combine_dispatch(
    lanes: torch.Tensor,
    d_attn: torch.Tensor,
    beta_a: torch.Tensor,
    alpha_m: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if lanes.is_cuda:
        return _mhc_scatter_combine_cuda(lanes, d_attn, beta_a, alpha_m)
    if _use_mac_kernel(lanes):
        return mhc_scatter_combine_mac_custom(lanes, d_attn, beta_a, alpha_m)
    return torch_ops.mhc_scatter_combine_torch(lanes, d_attn, beta_a, alpha_m)


def mhc_mix_writeback_dispatch(
    lanes_mid: torch.Tensor,
    m_mat: torch.Tensor,
    h_sync: torch.Tensor,
    d_moe: torch.Tensor,
    gamma: torch.Tensor,
    beta_m: torch.Tensor,
) -> torch.Tensor:
    if lanes_mid.is_cuda:
        return _mhc_mix_writeback_cuda(lanes_mid, m_mat, h_sync, d_moe, gamma, beta_m)
    if _use_mac_kernel(lanes_mid):
        return mhc_mix_writeback_mac_custom(lanes_mid, m_mat, h_sync, d_moe, gamma, beta_m)
    return torch_ops.mhc_mix_writeback_torch(lanes_mid, m_mat, h_sync, d_moe, gamma, beta_m)


def trapdoor_moe_decode_dispatch(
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
    if z.is_cuda:
        return _trapdoor_moe_decode_cuda(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)
    if _use_mac_kernel(z):
        return trapdoor_moe_decode_mac_custom(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)
    return torch_ops.trapdoor_moe_decode_torch(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)


register_custom_kernel("trapdoor_sinkhorn", sinkhorn_4x4_dispatch)
register_custom_kernel("trapdoor_mhc_scatter_combine", mhc_scatter_combine_dispatch)
register_custom_kernel("trapdoor_mhc_mix_writeback", mhc_mix_writeback_dispatch)
register_custom_kernel("trapdoor_moe_decode", trapdoor_moe_decode_dispatch)
