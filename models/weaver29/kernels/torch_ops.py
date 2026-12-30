"""PyTorch baseline implementations for Weaver-29M (`weaver29`) operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from models.weaver29.kernels.reference import (
    weaver_fsq_quant_ref,
    weaver_lane_pool_ref,
    weaver_lane_scatter_add_ref,
    weaver_rms_free_ref,
    weaver_tape_attn_ref,
)


def weaver_tape_attn_torch(
    q: torch.Tensor, k_tape: torch.Tensor, v_tape: torch.Tensor
) -> torch.Tensor:
    return weaver_tape_attn_ref(q, k_tape, v_tape)


def weaver_fsq_quant_torch(
    z_lin: torch.Tensor,
    fsq_scale: torch.Tensor,
    fsq_shift: torch.Tensor,
    mode_id: int = 0,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return weaver_fsq_quant_ref(z_lin, fsq_scale, fsq_shift, mode_id=mode_id, out_dtype=out_dtype)


def weaver_lane_pool_torch(
    lanes: torch.Tensor, w_ro: torch.Tensor, b_ro: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    return weaver_lane_pool_ref(lanes, w_ro, b_ro, eps=eps)


def weaver_lane_scatter_add_torch(
    lanes: torch.Tensor,
    ctx_sym: torch.Tensor,
    u_sym: torch.Tensor,
    w_write: torch.Tensor,
    b_write: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    return weaver_lane_scatter_add_ref(lanes, ctx_sym, u_sym, w_write, b_write, eps=eps)


def weaver_rms_free_torch(
    x: torch.Tensor, eps: float = 1e-6, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    return weaver_rms_free_ref(x, eps=eps, out_dtype=out_dtype)


def weaver_swiglu_torch(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up
