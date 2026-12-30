"""PyTorch baseline implementations for PistolShrimp-26M (`pistolshrimp26`) operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from models.pistolshrimp26.kernels.reference import (
    pistol_piston_self_attn_ref,
    pistol_q_norm_xattn_ref,
    pistol_rms_pair_cat_ref,
    pistol_sigmoid_blend_ref,
    pistol_small_moe_ref,
    pistol_world_cross_attn_ref,
)


def pistol_rms_pair_cat_torch(h: torch.Tensor, anchor: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return pistol_rms_pair_cat_ref(h, anchor, eps=eps)


def pistol_sigmoid_blend_torch(raw_gate: torch.Tensor, h: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    return pistol_sigmoid_blend_ref(raw_gate, h, anchor)


def pistol_piston_self_attn_torch(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    return pistol_piston_self_attn_ref(q_proj, k_proj, v_proj, q_norm_w, k_norm_w, eps=eps)


def pistol_q_norm_xattn_torch(
    q_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    k_valid: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    return pistol_q_norm_xattn_ref(q_proj, q_norm_w, k_raw, v_raw, k_valid=k_valid, eps=eps)


def pistol_world_cross_attn_torch(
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
    return pistol_world_cross_attn_ref(
        qw_proj, qw_norm_w, kp_all, vp_all, seg_of_tok, seg_b, seg_c0, seg_c1, eps=eps
    )


def pistol_swiglu_torch(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


def pistol_small_moe_torch(
    z_flat: torch.Tensor,
    idx: torch.Tensor,
    weights: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    return pistol_small_moe_ref(z_flat, idx, weights, w_gate, w_up, w_down)
