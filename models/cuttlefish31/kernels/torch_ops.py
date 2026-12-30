"""PyTorch baseline implementations for Cuttlefish-31M (`cuttlefish31`) operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from models.cuttlefish31.kernels.reference import (
    cuttlefish_comp_rms_cat_ref,
    cuttlefish_householder_step_ref,
    cuttlefish_lane_pool_ref,
    cuttlefish_lane_scatter_add_ref,
    cuttlefish_rms_free_ref,
)


def cuttlefish_householder_step_torch(
    m_ops: torch.Tensor,
    raw_comp: torch.Tensor,
    z0_proj: torch.Tensor,
    op_rank: int = 2,
    mode_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return cuttlefish_householder_step_ref(m_ops, raw_comp, z0_proj, op_rank=op_rank, mode_id=mode_id)


def cuttlefish_lane_pool_torch(
    lanes: torch.Tensor, w_ro: torch.Tensor, b_ro: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    return cuttlefish_lane_pool_ref(lanes, w_ro, b_ro, eps=eps)


def cuttlefish_lane_scatter_add_torch(
    lanes: torch.Tensor,
    h_op: torch.Tensor,
    u_op: torch.Tensor,
    w_write: torch.Tensor,
    b_write: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    return cuttlefish_lane_scatter_add_ref(lanes, h_op, u_op, w_write, b_write, eps=eps)


def cuttlefish_comp_rms_cat_torch(
    p_a: torch.Tensor, h_sync: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    return cuttlefish_comp_rms_cat_ref(p_a, h_sync, eps=eps)


def cuttlefish_rms_free_torch(
    x: torch.Tensor, eps: float = 1e-6, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    return cuttlefish_rms_free_ref(x, eps=eps, out_dtype=out_dtype)


def cuttlefish_swiglu_torch(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up
