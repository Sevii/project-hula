"""Portia-28M (`portia28`) operator registry and Blackwell (sm_120) CUDA kernels."""

from __future__ import annotations

import torch

from models.portia28.kernels import reference, torch_ops
from models.portia28.kernels.custom.canvas_ops import (
    portia_canvas_attn_custom,
    portia_canvas_norm_diff_cat_custom,
    portia_lane_broadcast_add_custom,
    portia_lane_pool_custom,
    portia_mhc_read_norm_custom,
    portia_q_norm_rope_custom,
    portia_swiglu_custom,
)
from shared.kernels.registry import register_custom_kernel, register_op

register_op("portia_canvas_attn", reference.portia_canvas_attn_ref, torch_ops.portia_canvas_attn_torch)
register_op(
    "portia_canvas_norm_diff_cat",
    reference.portia_canvas_norm_diff_cat_ref,
    torch_ops.portia_canvas_norm_diff_cat_torch,
)
register_op("portia_lane_pool", reference.portia_lane_pool_ref, torch_ops.portia_lane_pool_torch)
register_op("portia_mhc_read_norm", reference.portia_mhc_read_norm_ref, torch_ops.portia_mhc_read_norm_torch)
register_op("portia_q_norm_rope", reference.portia_q_norm_rope_ref, torch_ops.portia_q_norm_rope_torch)
register_op(
    "portia_lane_broadcast_add",
    reference.portia_lane_broadcast_add_ref,
    torch_ops.portia_lane_broadcast_add_torch,
)
register_op("portia_swiglu", reference.portia_swiglu_ref, torch_ops.portia_swiglu_torch)


def _canvas_attn_dispatch(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    b_rel: torch.Tensor,
    eps: float = 1e-6,
    mode_id: int = 0,
) -> torch.Tensor:
    if q_proj.is_cuda:
        return portia_canvas_attn_custom(q_proj, k_proj, v_proj, q_norm_w, k_norm_w, b_rel, eps=eps, mode_id=mode_id)
    return torch_ops.portia_canvas_attn_torch(
        q_proj, k_proj, v_proj, q_norm_w, k_norm_w, b_rel, eps=eps, mode_id=mode_id
    )


def _canvas_norm_diff_cat_dispatch(
    p_blk: torch.Tensor,
    wo_out: torch.Tensor,
    w_ffn: torch.Tensor,
    eps: float = 1e-6,
    mode_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if p_blk.is_cuda:
        return portia_canvas_norm_diff_cat_custom(p_blk, wo_out, w_ffn, eps=eps, mode_id=mode_id)
    return torch_ops.portia_canvas_norm_diff_cat_torch(p_blk, wo_out, w_ffn, eps=eps, mode_id=mode_id)


def _lane_pool_dispatch(
    lanes: torch.Tensor, w_ro: torch.Tensor, b_ro: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    if lanes.is_cuda:
        return portia_lane_pool_custom(lanes, w_ro, b_ro, eps=eps)
    return torch_ops.portia_lane_pool_torch(lanes, w_ro, b_ro, eps=eps)


def _mhc_read_norm_dispatch(
    lanes: torch.Tensor, alpha_a: torch.Tensor, w_norm: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    if lanes.is_cuda:
        return portia_mhc_read_norm_custom(lanes, alpha_a, w_norm, eps=eps)
    return torch_ops.portia_mhc_read_norm_torch(lanes, alpha_a, w_norm, eps=eps)


def _q_norm_rope_dispatch(
    q_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    q_cos: torch.Tensor,
    q_sin: torch.Tensor,
    rotary_dim: int = 32,
    eps: float = 1e-6,
) -> torch.Tensor:
    if q_proj.is_cuda:
        return portia_q_norm_rope_custom(q_proj, q_norm_w, q_cos, q_sin, rotary_dim=rotary_dim, eps=eps)
    return torch_ops.portia_q_norm_rope_torch(q_proj, q_norm_w, q_cos, q_sin, rotary_dim=rotary_dim, eps=eps)


def _lane_broadcast_add_dispatch(lanes: torch.Tensor, upd: torch.Tensor) -> torch.Tensor:
    if lanes.is_cuda:
        return portia_lane_broadcast_add_custom(lanes, upd)
    return torch_ops.portia_lane_broadcast_add_torch(lanes, upd)


def _swiglu_dispatch(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if gate.is_cuda:
        return portia_swiglu_custom(gate, up)
    return torch_ops.portia_swiglu_torch(gate, up)


register_custom_kernel("portia_canvas_attn", _canvas_attn_dispatch)
register_custom_kernel("portia_canvas_norm_diff_cat", _canvas_norm_diff_cat_dispatch)
register_custom_kernel("portia_lane_pool", _lane_pool_dispatch)
register_custom_kernel("portia_mhc_read_norm", _mhc_read_norm_dispatch)
register_custom_kernel("portia_q_norm_rope", _q_norm_rope_dispatch)
register_custom_kernel("portia_lane_broadcast_add", _lane_broadcast_add_dispatch)
register_custom_kernel("portia_swiglu", _swiglu_dispatch)
