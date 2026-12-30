"""PistolShrimp-26M (`pistolshrimp26`) operator registry and Blackwell (sm_120) CUDA kernels."""

from __future__ import annotations

import torch

from models.pistolshrimp26.kernels import reference, torch_ops
from models.pistolshrimp26.kernels.custom.piston_ops import (
    pistol_piston_self_attn_custom,
    pistol_q_norm_xattn_custom,
    pistol_rms_pair_cat_custom,
    pistol_sigmoid_blend_custom,
    pistol_small_moe_custom,
    pistol_swiglu_custom,
    pistol_world_cross_attn_custom,
)
from shared.kernels.registry import register_custom_kernel, register_op

register_op("pistol_rms_pair_cat", reference.pistol_rms_pair_cat_ref, torch_ops.pistol_rms_pair_cat_torch)
register_op("pistol_sigmoid_blend", reference.pistol_sigmoid_blend_ref, torch_ops.pistol_sigmoid_blend_torch)
register_op(
    "pistol_piston_self_attn",
    reference.pistol_piston_self_attn_ref,
    torch_ops.pistol_piston_self_attn_torch,
)
register_op("pistol_q_norm_xattn", reference.pistol_q_norm_xattn_ref, torch_ops.pistol_q_norm_xattn_torch)
register_op(
    "pistol_world_cross_attn",
    reference.pistol_world_cross_attn_ref,
    torch_ops.pistol_world_cross_attn_torch,
)
register_op("pistol_swiglu", reference.pistol_swiglu_ref, torch_ops.pistol_swiglu_torch)
register_op("pistol_small_moe", reference.pistol_small_moe_ref, torch_ops.pistol_small_moe_torch)


def _rms_pair_cat_dispatch(h: torch.Tensor, anchor: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if h.is_cuda:
        return pistol_rms_pair_cat_custom(h, anchor, eps=eps)
    return torch_ops.pistol_rms_pair_cat_torch(h, anchor, eps=eps)


def _sigmoid_blend_dispatch(raw_gate: torch.Tensor, h: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    if h.is_cuda:
        return pistol_sigmoid_blend_custom(raw_gate, h, anchor)
    return torch_ops.pistol_sigmoid_blend_torch(raw_gate, h, anchor)


def _piston_self_attn_dispatch(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    if q_proj.is_cuda:
        return pistol_piston_self_attn_custom(q_proj, k_proj, v_proj, q_norm_w, k_norm_w, eps=eps)
    return torch_ops.pistol_piston_self_attn_torch(q_proj, k_proj, v_proj, q_norm_w, k_norm_w, eps=eps)


def _q_norm_xattn_dispatch(
    q_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    k_valid: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    if q_proj.is_cuda:
        return pistol_q_norm_xattn_custom(q_proj, q_norm_w, k_raw, v_raw, k_valid=k_valid, eps=eps)
    return torch_ops.pistol_q_norm_xattn_torch(q_proj, q_norm_w, k_raw, v_raw, k_valid=k_valid, eps=eps)


def _world_cross_attn_dispatch(
    qw_proj: torch.Tensor,
    qw_norm_w: torch.Tensor,
    kp_all: torch.Tensor,
    vp_all: torch.Tensor,
    seg_of_tok: torch.Tensor,
    seg_b: torch.Tensor,
    seg_c0: torch.Tensor,
    seg_c1: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    if qw_proj.is_cuda:
        return pistol_world_cross_attn_custom(
            qw_proj, qw_norm_w, kp_all, vp_all, seg_of_tok, seg_b, seg_c0, seg_c1, eps=eps
        )
    return torch_ops.pistol_world_cross_attn_torch(
        qw_proj, qw_norm_w, kp_all, vp_all, seg_of_tok, seg_b, seg_c0, seg_c1, eps=eps
    )


def _swiglu_dispatch(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if gate.is_cuda:
        return pistol_swiglu_custom(gate, up)
    return torch_ops.pistol_swiglu_torch(gate, up)


def _small_moe_dispatch(
    z_flat: torch.Tensor,
    idx: torch.Tensor,
    weights: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    if z_flat.is_cuda:
        return pistol_small_moe_custom(z_flat, idx, weights, w_gate, w_up, w_down)
    return torch_ops.pistol_small_moe_torch(z_flat, idx, weights, w_gate, w_up, w_down)


register_custom_kernel("pistol_rms_pair_cat", _rms_pair_cat_dispatch)
register_custom_kernel("pistol_sigmoid_blend", _sigmoid_blend_dispatch)
register_custom_kernel("pistol_piston_self_attn", _piston_self_attn_dispatch)
register_custom_kernel("pistol_q_norm_xattn", _q_norm_xattn_dispatch)
register_custom_kernel("pistol_world_cross_attn", _world_cross_attn_dispatch)
register_custom_kernel("pistol_swiglu", _swiglu_dispatch)
register_custom_kernel("pistol_small_moe", _small_moe_dispatch)
