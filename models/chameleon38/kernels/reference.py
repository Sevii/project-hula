"""Pure FP32 reference implementations for Chameleon-38M custom operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def chameleon_cheb_synth_ref(
    coeffs: torch.Tensor,
    w_basis: torch.Tensor,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Reference FP32 Chebyshev basis synthesis: `W_out[l] = sum_k c[l, k] * W_basis[k]`."""
    c = coeffs.float()
    wb = w_basis.float()
    squeeze = c.ndim == 1
    if squeeze:
        c = c.unsqueeze(0)
    out = torch.einsum("lk,kij->lij", c, wb)
    if squeeze:
        out = out.squeeze(0)
    target_dtype = w_basis.dtype if out_dtype is None else out_dtype
    return out.to(dtype=target_dtype)


def chameleon_mhc_prep_ref(
    lanes: torch.Tensor,
    h_sync: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference FP32 mHC prep: `(rms_free(lanes), rms_free(lanes.mean(-2) - h_sync))`."""
    lf = lanes.float()
    hs = h_sync.float()
    rms_l = lf * torch.rsqrt(lf.square().mean(dim=-1, keepdim=True) + eps)
    delta = lf.mean(dim=-2) - hs
    rms_d = delta * torch.rsqrt(delta.square().mean(dim=-1, keepdim=True) + eps)
    return rms_l.to(dtype=lanes.dtype), rms_d.to(dtype=lanes.dtype)


def chameleon_lane_combine_rmsnorm_ref(
    lanes: torch.Tensor,
    alpha: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Reference FP32 lane combine + RMSNorm: `RMSNorm(sum_k alpha_k * lanes_k, weight)`."""
    u = (lanes.float() * alpha.float().unsqueeze(-1)).sum(dim=-2)
    rstd = torch.rsqrt(u.square().mean(dim=-1, keepdim=True) + eps)
    return (u * rstd * weight.float()).to(dtype=lanes.dtype)


def chameleon_qnorm_partial_rope_ref(
    q: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Reference FP32 PerHeadRMSNorm + partial RoPE on `[B, H, T, D]`."""
    qf = q.float()
    rstd = torch.rsqrt(qf.square().mean(dim=-1, keepdim=True) + eps)
    qn = qf * rstd * weight.float()
    if rotary_dim == 0:
        return qn.to(dtype=q.dtype)
    q_rot = qn[..., :rotary_dim]
    q_pass = qn[..., rotary_dim:]
    x1 = q_rot[..., 0::2]
    x2 = q_rot[..., 1::2]
    c = cos[..., : rotary_dim // 2].float()
    s = sin[..., : rotary_dim // 2].float()
    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c
    y_rot = torch.stack((y1, y2), dim=-1).flatten(-2)
    out = y_rot if rotary_dim == q.shape[-1] else torch.cat((y_rot, q_pass), dim=-1)
    return out.to(dtype=q.dtype)


def chameleon_swiglu_ref(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Reference FP32 SwiGLU: `silu(gate) * up`."""
    return (F.silu(gate.float()) * up.float()).to(dtype=gate.dtype)


def chameleon_ode_lerp_ref(a: torch.Tensor, b: torch.Tensor, dt: float) -> torch.Tensor:
    """Reference FP32 ODE linear interpolation: `(1 - dt) * a + dt * b`."""
    if dt == 1.0:
        return b
    if dt == 0.0:
        return a
    af = a.float()
    bf = b.float()
    return (af + float(dt) * (bf - af)).to(dtype=a.dtype)


def chameleon_ortho_loss_ref(w_basis: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Reference FP32 basis-orthogonality regularizer: `sum_{j < k} cos^2(W[j], W[k])`."""
    k = w_basis.shape[0]
    if k <= 1:
        return w_basis.new_zeros((), dtype=torch.float32)
    flat = F.normalize(w_basis.float().reshape(k, -1), dim=-1, eps=eps)
    gram = flat @ flat.T
    mask = torch.triu(torch.ones((k, k), dtype=torch.bool, device=gram.device), diagonal=1)
    return gram[mask].square().sum()
