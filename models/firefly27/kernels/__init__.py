"""Firefly-27M (`firefly27`) operator registry and Blackwell (sm_120) CUDA kernels."""

from __future__ import annotations

import torch

from models.firefly27.kernels import reference, torch_ops
from models.firefly27.kernels.custom.kuramoto_ops import (
    firefly_kuramoto_step_custom,
    firefly_lane_combine_rmsnorm_custom,
    firefly_mhc_prep_custom,
    firefly_qnorm_rope_phase_custom,
    firefly_rms_free_custom,
    firefly_swiglu_custom,
    firefly_theta_sin_mean_custom,
    firefly_unitary_rot_add_custom,
)
from shared.kernels.registry import register_custom_kernel, register_op

register_op(
    "firefly_kuramoto_step",
    reference.firefly_kuramoto_step_ref,
    torch_ops.firefly_kuramoto_step_torch,
)
register_op(
    "firefly_unitary_rot_add",
    reference.firefly_unitary_rot_add_ref,
    torch_ops.firefly_unitary_rot_add_torch,
)
register_op(
    "firefly_qnorm_rope_phase",
    reference.firefly_qnorm_rope_phase_ref,
    torch_ops.firefly_qnorm_rope_phase_torch,
)
register_op(
    "firefly_theta_sin_mean",
    reference.firefly_theta_sin_mean_ref,
    torch_ops.firefly_theta_sin_mean_torch,
)
register_op(
    "firefly_rms_free",
    reference.firefly_rms_free_ref,
    torch_ops.firefly_rms_free_torch,
)
register_op(
    "firefly_mhc_prep",
    reference.firefly_mhc_prep_ref,
    torch_ops.firefly_mhc_prep_torch,
)
register_op(
    "firefly_lane_combine_rmsnorm",
    reference.firefly_lane_combine_rmsnorm_ref,
    torch_ops.firefly_lane_combine_rmsnorm_torch,
)
register_op(
    "firefly_swiglu",
    reference.firefly_swiglu_ref,
    torch_ops.firefly_swiglu_torch,
)


def _kuramoto_step_dispatch(
    lanes: torch.Tensor,
    theta_in: torch.Tensor,
    omega_raw: torch.Tensor,
    b_omega: torch.Tensor,
    a_osc: torch.Tensor,
    b_osc: torch.Tensor,
    g_lane: torch.Tensor,
    eps: float = 1e-6,
    uncoupled: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if lanes.is_cuda:
        return firefly_kuramoto_step_custom(
            lanes, theta_in, omega_raw, b_omega, a_osc, b_osc, g_lane, eps=eps, uncoupled=uncoupled
        )
    return torch_ops.firefly_kuramoto_step_torch(
        lanes, theta_in, omega_raw, b_omega, a_osc, b_osc, g_lane, eps=eps, uncoupled=uncoupled
    )


def _unitary_rot_add_dispatch(
    lanes: torch.Tensor, d_theta: torch.Tensor, delta: torch.Tensor
) -> torch.Tensor:
    if lanes.is_cuda:
        return firefly_unitary_rot_add_custom(lanes, d_theta, delta)
    return torch_ops.firefly_unitary_rot_add_torch(lanes, d_theta, delta)


def _qnorm_rope_phase_dispatch(
    x_proj: torch.Tensor,
    norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    phi_raw: torch.Tensor | None,
    rotary_dim: int,
    eps: float = 1e-6,
    apply_pi_tanh: bool = False,
) -> torch.Tensor:
    if x_proj.is_cuda:
        return firefly_qnorm_rope_phase_custom(
            x_proj,
            norm_weight,
            cos,
            sin,
            phi_raw,
            rotary_dim,
            eps=eps,
            apply_pi_tanh=apply_pi_tanh,
        )
    return torch_ops.firefly_qnorm_rope_phase_torch(
        x_proj,
        norm_weight,
        cos,
        sin,
        phi_raw,
        rotary_dim,
        eps=eps,
        apply_pi_tanh=apply_pi_tanh,
    )


def _theta_sin_mean_dispatch(theta: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    if theta.is_cuda:
        return firefly_theta_sin_mean_custom(theta, out_dtype=out_dtype)
    return torch_ops.firefly_theta_sin_mean_torch(theta, out_dtype=out_dtype)


def _rms_free_dispatch(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if x.is_cuda:
        return firefly_rms_free_custom(x, eps=eps)
    return torch_ops.firefly_rms_free_torch(x, eps=eps)


def _mhc_prep_dispatch(
    lanes: torch.Tensor, h_sync: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    if lanes.is_cuda:
        return firefly_mhc_prep_custom(lanes, h_sync, eps=eps)
    return torch_ops.firefly_mhc_prep_torch(lanes, h_sync, eps=eps)


def _lane_combine_rmsnorm_dispatch(
    lanes: torch.Tensor, alpha: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    if lanes.is_cuda:
        return firefly_lane_combine_rmsnorm_custom(lanes, alpha, weight, eps=eps)
    return torch_ops.firefly_lane_combine_rmsnorm_torch(lanes, alpha, weight, eps=eps)


def _swiglu_dispatch(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if gate.is_cuda:
        return firefly_swiglu_custom(gate, up)
    return torch_ops.firefly_swiglu_torch(gate, up)


register_custom_kernel("firefly_kuramoto_step", _kuramoto_step_dispatch)
register_custom_kernel("firefly_unitary_rot_add", _unitary_rot_add_dispatch)
register_custom_kernel("firefly_qnorm_rope_phase", _qnorm_rope_phase_dispatch)
register_custom_kernel("firefly_theta_sin_mean", _theta_sin_mean_dispatch)
register_custom_kernel("firefly_rms_free", _rms_free_dispatch)
register_custom_kernel("firefly_mhc_prep", _mhc_prep_dispatch)
register_custom_kernel("firefly_lane_combine_rmsnorm", _lane_combine_rmsnorm_dispatch)
register_custom_kernel("firefly_swiglu", _swiglu_dispatch)
