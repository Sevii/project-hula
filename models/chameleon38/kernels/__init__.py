"""Chameleon-38M (`chameleon38`) operator registry and Blackwell (sm_120) CUDA kernels."""

from __future__ import annotations

import torch

from models.chameleon38.kernels import reference, torch_ops
from models.chameleon38.kernels.custom.cheb_ops import (
    chameleon_cheb_synth_custom,
    chameleon_lane_combine_rmsnorm_custom,
    chameleon_mhc_prep_custom,
    chameleon_ode_lerp_custom,
    chameleon_ortho_loss_custom,
    chameleon_qnorm_partial_rope_custom,
    chameleon_swiglu_custom,
)
from shared.kernels.registry import register_custom_kernel, register_op

register_op("chameleon_cheb_synth", reference.chameleon_cheb_synth_ref, torch_ops.chameleon_cheb_synth_torch)
register_op("chameleon_mhc_prep", reference.chameleon_mhc_prep_ref, torch_ops.chameleon_mhc_prep_torch)
register_op(
    "chameleon_lane_combine_rmsnorm",
    reference.chameleon_lane_combine_rmsnorm_ref,
    torch_ops.chameleon_lane_combine_rmsnorm_torch,
)
register_op(
    "chameleon_qnorm_partial_rope",
    reference.chameleon_qnorm_partial_rope_ref,
    torch_ops.chameleon_qnorm_partial_rope_torch,
)
register_op("chameleon_swiglu", reference.chameleon_swiglu_ref, torch_ops.chameleon_swiglu_torch)
register_op("chameleon_ode_lerp", reference.chameleon_ode_lerp_ref, torch_ops.chameleon_ode_lerp_torch)
register_op("chameleon_ortho_loss", reference.chameleon_ortho_loss_ref, torch_ops.chameleon_ortho_loss_torch)


def _cheb_synth_dispatch(
    coeffs: torch.Tensor, w_basis: torch.Tensor, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    if w_basis.is_cuda:
        return chameleon_cheb_synth_custom(coeffs, w_basis, out_dtype=out_dtype)
    return torch_ops.chameleon_cheb_synth_torch(coeffs, w_basis, out_dtype=out_dtype)


def _mhc_prep_dispatch(
    lanes: torch.Tensor, h_sync: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    if lanes.is_cuda:
        return chameleon_mhc_prep_custom(lanes, h_sync, eps=eps)
    return torch_ops.chameleon_mhc_prep_torch(lanes, h_sync, eps=eps)


def _lane_combine_rmsnorm_dispatch(
    lanes: torch.Tensor, alpha: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    if lanes.is_cuda:
        return chameleon_lane_combine_rmsnorm_custom(lanes, alpha, weight, eps=eps)
    return torch_ops.chameleon_lane_combine_rmsnorm_torch(lanes, alpha, weight, eps=eps)


def _qnorm_partial_rope_dispatch(
    q: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    if q.is_cuda:
        return chameleon_qnorm_partial_rope_custom(q, weight, cos, sin, rotary_dim, eps=eps)
    return torch_ops.chameleon_qnorm_partial_rope_torch(q, weight, cos, sin, rotary_dim, eps=eps)


def _swiglu_dispatch(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if gate.is_cuda:
        return chameleon_swiglu_custom(gate, up)
    return torch_ops.chameleon_swiglu_torch(gate, up)


def _ode_lerp_dispatch(a: torch.Tensor, b: torch.Tensor, dt: float) -> torch.Tensor:
    if a.is_cuda:
        return chameleon_ode_lerp_custom(a, b, dt)
    return torch_ops.chameleon_ode_lerp_torch(a, b, dt)


def _ortho_loss_dispatch(w_basis: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if w_basis.is_cuda:
        return chameleon_ortho_loss_custom(w_basis, eps=eps)
    return torch_ops.chameleon_ortho_loss_torch(w_basis, eps=eps)


register_custom_kernel("chameleon_cheb_synth", _cheb_synth_dispatch)
register_custom_kernel("chameleon_mhc_prep", _mhc_prep_dispatch)
register_custom_kernel("chameleon_lane_combine_rmsnorm", _lane_combine_rmsnorm_dispatch)
register_custom_kernel("chameleon_qnorm_partial_rope", _qnorm_partial_rope_dispatch)
register_custom_kernel("chameleon_swiglu", _swiglu_dispatch)
register_custom_kernel("chameleon_ode_lerp", _ode_lerp_dispatch)
register_custom_kernel("chameleon_ortho_loss", _ortho_loss_dispatch)
