"""Pure FP32-math PyTorch ground-truth reference oracles for Firefly-27M (`firefly27`) operators."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def firefly_rms_free_ref(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free RMSNorm on the last dimension with FP32 accumulation."""
    orig_dtype = x.dtype
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return (xf * rstd).to(orig_dtype)


def firefly_mhc_prep_ref(
    lanes: torch.Tensor, h_sync: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused mHC input prep: `(rms_free(lanes), rms_free(lanes.mean(-2) - h_sync))`."""
    orig_dtype = lanes.dtype
    lf = lanes.float()
    l_rstd = torch.rsqrt(lf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    lanes_rms = (lf * l_rstd).to(orig_dtype)
    delta = lf.mean(dim=-2) - h_sync.float()
    d_rstd = torch.rsqrt(delta.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    delta_rms = (delta * d_rstd).to(orig_dtype)
    return lanes_rms, delta_rms


def firefly_lane_combine_rmsnorm_ref(
    lanes: torch.Tensor, alpha: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Fused `RMSNorm(sum_k alpha_k * lanes_k, weight)` with FP32 accumulation."""
    orig_dtype = lanes.dtype
    u = (lanes.float() * alpha.float().unsqueeze(-1)).sum(dim=-2)
    rstd = torch.rsqrt(u.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return (u * rstd * weight.float()).to(orig_dtype)


def firefly_theta_sin_mean_ref(theta: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Compute `sin(theta.float()).mean(dim=-2).to(out_dtype)`."""
    return torch.sin(theta.float()).mean(dim=-2).to(out_dtype)


def firefly_qnorm_rope_phase_ref(
    x_proj: torch.Tensor,
    norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    phi_raw: torch.Tensor | None,
    rotary_dim: int,
    eps: float = 1e-6,
    apply_pi_tanh: bool = False,
) -> torch.Tensor:
    """Fused `transpose(1,2) + RMSNorm(head_dim) + partial RoPE + Content-NoPE phase rotation`.

    Args:
        x_proj: `[B, T, H, head_dim]`
        norm_weight: `[head_dim]`
        cos, sin: `[T, rotary_dim // 2]` or `[1, 1, T, rotary_dim // 2]`
        phi_raw: optional `[B, T, H, (head_dim - rotary_dim) // 2]`
        rotary_dim: number of leading RoPE channels
        eps: RMSNorm epsilon
        apply_pi_tanh: if True, map `phi = pi * tanh(phi_raw)` (static Latch key phases)
    Returns:
        `[B, H, T, head_dim]` contiguous tensor in `x_proj.dtype`.
    """
    orig_dtype = x_proj.dtype
    xf = x_proj.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    x_norm = xf * rstd * norm_weight.float()

    # Positional partial RoPE on `0:rotary_dim`
    c_pos = cos[..., : rotary_dim // 2].float()
    s_pos = sin[..., : rotary_dim // 2].float()
    if c_pos.ndim == 2:
        c_pos = c_pos[None, :, None, :]
        s_pos = s_pos[None, :, None, :]
    elif c_pos.ndim == 4:
        c_pos = c_pos.transpose(1, 2)
        s_pos = s_pos.transpose(1, 2)

    xr = x_norm[..., :rotary_dim]
    xr_e = xr[..., 0::2]
    xr_o = xr[..., 1::2]
    xr_rot = torch.stack((xr_e * c_pos - xr_o * s_pos, xr_e * s_pos + xr_o * c_pos), dim=-1).flatten(-2)

    xn = x_norm[..., rotary_dim:]
    if phi_raw is not None:
        phi = phi_raw.float()
        if apply_pi_tanh:
            phi = math.pi * torch.tanh(phi)
        cp = torch.cos(phi)
        sp = torch.sin(phi)
        xn_e = xn[..., 0::2]
        xn_o = xn[..., 1::2]
        xn = torch.stack((xn_e * cp - xn_o * sp, xn_e * sp + xn_o * cp), dim=-1).flatten(-2)

    out = torch.cat((xr_rot, xn), dim=-1).transpose(1, 2).contiguous()
    return out.to(orig_dtype)


def firefly_kuramoto_step_ref(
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
    """Exact FP32 reference for fused Kuramoto phase update + unitary 2x2 rotation + parameter-free RMSNorm.

    Returns `(theta_next [..., K, n_osc] FP32, d_theta [..., K, n_osc] FP32, u_rot [..., K, 2*n_osc] lanes.dtype)`.
    """
    orig_dtype = lanes.dtype
    k_lanes, n_osc = b_omega.shape
    rank = a_osc.shape[1]

    th = theta_in.float()
    omega = 0.5 * torch.tanh(omega_raw.float() + b_omega.float().view(*([1] * (th.ndim - 2)), k_lanes, n_osc))

    if uncoupled:
        d_theta = omega
    else:
        sin_t = torch.sin(th)
        cos_t = torch.cos(th)
        g_mat = g_lane.float()
        a_mat = a_osc.float()
        b_mat = b_osc.float()
        sb = torch.matmul(sin_t, b_mat)
        cb = torch.matmul(cos_t, b_mat)
        s_proj = torch.einsum("lk,...lr->...kr", g_mat, sb)
        c_proj = torch.einsum("lk,...lr->...kr", g_mat, cb)
        kuramoto = (
            torch.matmul(s_proj, a_mat.transpose(0, 1)) * cos_t
            - torch.matmul(c_proj, a_mat.transpose(0, 1)) * sin_t
        )
        d_theta = omega + (kuramoto / math.sqrt(float(rank)))

    theta_sum = th + d_theta
    theta_next = torch.atan2(torch.sin(theta_sum), torch.cos(theta_sum))

    lf = lanes.float()
    cd = torch.cos(d_theta)
    sd = torch.sin(d_theta)
    xe = lf[..., 0::2]
    xo = lf[..., 1::2]
    l_rot = torch.stack((xe * cd - xo * sd, xe * sd + xo * cd), dim=-1).flatten(-2)
    rstd = torch.rsqrt(l_rot.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    u_rot = (l_rot * rstd).to(orig_dtype)
    return theta_next, d_theta, u_rot


def firefly_unitary_rot_add_ref(
    lanes: torch.Tensor, d_theta: torch.Tensor, delta: torch.Tensor
) -> torch.Tensor:
    """Exact FP32 reference for `(unitary_rotate(lanes, d_theta) + delta.float()).to(lanes.dtype)`."""
    orig_dtype = lanes.dtype
    lf = lanes.float()
    df = d_theta.float()
    cd = torch.cos(df)
    sd = torch.sin(df)
    xe = lf[..., 0::2]
    xo = lf[..., 1::2]
    l_rot = torch.stack((xe * cd - xo * sd, xe * sd + xo * cd), dim=-1).flatten(-2)
    return (l_rot + delta.float()).to(orig_dtype)


def firefly_swiglu_ref(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Exact FP32-math SwiGLU `silu(gate) * up`."""
    return (F.silu(gate.float()) * up.float()).to(gate.dtype)
