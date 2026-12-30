"""PyTorch baseline implementations for Firefly-27M (`firefly27`) operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from models.firefly27.kernels.reference import (
    firefly_kuramoto_step_ref,
    firefly_lane_combine_rmsnorm_ref,
    firefly_mhc_prep_ref,
    firefly_qnorm_rope_phase_ref,
    firefly_rms_free_ref,
    firefly_theta_sin_mean_ref,
    firefly_unitary_rot_add_ref,
)


def firefly_rms_free_torch(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return firefly_rms_free_ref(x, eps=eps)


def firefly_mhc_prep_torch(
    lanes: torch.Tensor, h_sync: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    return firefly_mhc_prep_ref(lanes, h_sync, eps=eps)


def firefly_lane_combine_rmsnorm_torch(
    lanes: torch.Tensor, alpha: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    return firefly_lane_combine_rmsnorm_ref(lanes, alpha, weight, eps=eps)


def firefly_theta_sin_mean_torch(theta: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    return firefly_theta_sin_mean_ref(theta, out_dtype=out_dtype)


def firefly_qnorm_rope_phase_torch(
    x_proj: torch.Tensor,
    norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    phi_raw: torch.Tensor | None,
    rotary_dim: int,
    eps: float = 1e-6,
    apply_pi_tanh: bool = False,
) -> torch.Tensor:
    return firefly_qnorm_rope_phase_ref(
        x_proj,
        norm_weight,
        cos,
        sin,
        phi_raw,
        rotary_dim,
        eps=eps,
        apply_pi_tanh=apply_pi_tanh,
    )


def firefly_kuramoto_step_torch(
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
    return firefly_kuramoto_step_ref(
        lanes,
        theta_in,
        omega_raw,
        b_omega,
        a_osc,
        b_osc,
        g_lane,
        eps=eps,
        uncoupled=uncoupled,
    )


def firefly_unitary_rot_add_torch(
    lanes: torch.Tensor, d_theta: torch.Tensor, delta: torch.Tensor
) -> torch.Tensor:
    return firefly_unitary_rot_add_ref(lanes, d_theta, delta)


def firefly_swiglu_torch(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up
