"""Cuttlefish-31M (`cuttlefish31`) operator registry and Blackwell (sm_120) CUDA kernels."""

from __future__ import annotations

import torch

from models.cuttlefish31.kernels import reference, torch_ops
from models.cuttlefish31.kernels.custom.householder_ops import (
    cuttlefish_comp_rms_cat_custom,
    cuttlefish_householder_step_custom,
    cuttlefish_lane_pool_custom,
    cuttlefish_lane_scatter_add_custom,
    cuttlefish_rms_free_custom,
    cuttlefish_swiglu_custom,
)
from shared.kernels.registry import register_custom_kernel, register_op

register_op(
    "cuttlefish_householder_step",
    reference.cuttlefish_householder_step_ref,
    torch_ops.cuttlefish_householder_step_torch,
)
register_op(
    "cuttlefish_lane_pool",
    reference.cuttlefish_lane_pool_ref,
    torch_ops.cuttlefish_lane_pool_torch,
)
register_op(
    "cuttlefish_lane_scatter_add",
    reference.cuttlefish_lane_scatter_add_ref,
    torch_ops.cuttlefish_lane_scatter_add_torch,
)
register_op(
    "cuttlefish_comp_rms_cat",
    reference.cuttlefish_comp_rms_cat_ref,
    torch_ops.cuttlefish_comp_rms_cat_torch,
)
register_op(
    "cuttlefish_rms_free",
    reference.cuttlefish_rms_free_ref,
    torch_ops.cuttlefish_rms_free_torch,
)
register_op(
    "cuttlefish_swiglu",
    reference.cuttlefish_swiglu_ref,
    torch_ops.cuttlefish_swiglu_torch,
)


def _householder_step_dispatch(
    m_ops: torch.Tensor,
    raw_comp: torch.Tensor,
    z0_proj: torch.Tensor,
    op_rank: int = 2,
    mode_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if m_ops.is_cuda:
        return cuttlefish_householder_step_custom(m_ops, raw_comp, z0_proj, op_rank=op_rank, mode_id=mode_id)
    return torch_ops.cuttlefish_householder_step_torch(m_ops, raw_comp, z0_proj, op_rank=op_rank, mode_id=mode_id)


def _lane_pool_dispatch(
    lanes: torch.Tensor, w_ro: torch.Tensor, b_ro: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    if lanes.is_cuda:
        return cuttlefish_lane_pool_custom(lanes, w_ro, b_ro, eps=eps)
    return torch_ops.cuttlefish_lane_pool_torch(lanes, w_ro, b_ro, eps=eps)


def _lane_scatter_add_dispatch(
    lanes: torch.Tensor,
    h_op: torch.Tensor,
    u_op: torch.Tensor,
    w_write: torch.Tensor,
    b_write: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    if lanes.is_cuda:
        return cuttlefish_lane_scatter_add_custom(lanes, h_op, u_op, w_write, b_write, eps=eps)
    return torch_ops.cuttlefish_lane_scatter_add_torch(lanes, h_op, u_op, w_write, b_write, eps=eps)


def _comp_rms_cat_dispatch(p_a: torch.Tensor, h_sync: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if p_a.is_cuda:
        return cuttlefish_comp_rms_cat_custom(p_a, h_sync, eps=eps)
    return torch_ops.cuttlefish_comp_rms_cat_torch(p_a, h_sync, eps=eps)


def _rms_free_dispatch(
    x: torch.Tensor, eps: float = 1e-6, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    if x.is_cuda:
        return cuttlefish_rms_free_custom(x, eps=eps, out_dtype=out_dtype)
    return torch_ops.cuttlefish_rms_free_torch(x, eps=eps, out_dtype=out_dtype)


def _swiglu_dispatch(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if gate.is_cuda:
        return cuttlefish_swiglu_custom(gate, up)
    return torch_ops.cuttlefish_swiglu_torch(gate, up)


register_custom_kernel("cuttlefish_householder_step", _householder_step_dispatch)
register_custom_kernel("cuttlefish_lane_pool", _lane_pool_dispatch)
register_custom_kernel("cuttlefish_lane_scatter_add", _lane_scatter_add_dispatch)
register_custom_kernel("cuttlefish_comp_rms_cat", _comp_rms_cat_dispatch)
register_custom_kernel("cuttlefish_rms_free", _rms_free_dispatch)
register_custom_kernel("cuttlefish_swiglu", _swiglu_dispatch)
