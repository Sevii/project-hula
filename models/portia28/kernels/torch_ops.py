"""PyTorch baseline implementations for Portia-28M (`portia28`) operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from models.portia28.kernels.reference import (
    portia_canvas_attn_ref,
    portia_canvas_norm_diff_cat_ref,
    portia_lane_pool_ref,
    portia_mhc_read_norm_ref,
    portia_q_norm_rope_ref,
)


def portia_canvas_attn_torch(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    b_rel: torch.Tensor,
    eps: float = 1e-6,
    mode_id: int = 0,
) -> torch.Tensor:
    return portia_canvas_attn_ref(q_proj, k_proj, v_proj, q_norm_w, k_norm_w, b_rel, eps=eps, mode_id=mode_id)


def portia_canvas_norm_diff_cat_torch(
    p_blk: torch.Tensor,
    wo_out: torch.Tensor,
    w_ffn: torch.Tensor,
    eps: float = 1e-6,
    mode_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return portia_canvas_norm_diff_cat_ref(p_blk, wo_out, w_ffn, eps=eps, mode_id=mode_id)


def portia_lane_pool_torch(
    lanes: torch.Tensor, w_ro: torch.Tensor, b_ro: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    return portia_lane_pool_ref(lanes, w_ro, b_ro, eps=eps)


def portia_mhc_read_norm_torch(
    lanes: torch.Tensor, alpha_a: torch.Tensor, w_norm: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    return portia_mhc_read_norm_ref(lanes, alpha_a, w_norm, eps=eps)


def portia_q_norm_rope_torch(
    q_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    q_cos: torch.Tensor,
    q_sin: torch.Tensor,
    rotary_dim: int = 32,
    eps: float = 1e-6,
) -> torch.Tensor:
    return portia_q_norm_rope_ref(q_proj, q_norm_w, q_cos, q_sin, rotary_dim=rotary_dim, eps=eps)


def portia_lane_broadcast_add_torch(lanes: torch.Tensor, upd: torch.Tensor) -> torch.Tensor:
    return lanes + upd.unsqueeze(-2)


def portia_swiglu_torch(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up
