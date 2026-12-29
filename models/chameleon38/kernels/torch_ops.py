"""PyTorch fallback implementations for Chameleon-38M operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from models.trapdoor24.model import parameter_free_rms
from shared.blocks import apply_partial_rope_single


def chameleon_cheb_synth_torch(
    coeffs: torch.Tensor,
    w_basis: torch.Tensor,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    target_dtype = w_basis.dtype if out_dtype is None else out_dtype
    with torch.amp.autocast(device_type=w_basis.device.type, enabled=False):
        c = coeffs.to(dtype=target_dtype)
        wb = w_basis.to(dtype=target_dtype)
        if c.ndim == 1:
            return torch.einsum("k,kij->ij", c, wb)
        return torch.einsum("lk,kij->lij", c, wb)


def chameleon_mhc_prep_torch(
    lanes: torch.Tensor,
    h_sync: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    rms_l = parameter_free_rms(lanes, eps)
    h_bar = lanes.mean(dim=-2)
    rms_d = parameter_free_rms(h_bar - h_sync, eps)
    return rms_l, rms_d


def chameleon_lane_combine_rmsnorm_torch(
    lanes: torch.Tensor,
    alpha: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    u_a = (lanes.float() * alpha.unsqueeze(-1)).sum(dim=-2)
    rstd = torch.rsqrt(u_a.square().mean(dim=-1, keepdim=True) + eps)
    return (u_a * rstd * weight.float()).to(dtype=lanes.dtype)


def chameleon_qnorm_partial_rope_torch(
    q: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    qf = q.float()
    inv = torch.rsqrt(qf.square().mean(dim=-1, keepdim=True) + eps)
    qn = (qf * inv * weight.float()).to(dtype=q.dtype)
    return apply_partial_rope_single(qn, cos, sin, rotary_dim)


def chameleon_swiglu_torch(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


def chameleon_ode_lerp_torch(a: torch.Tensor, b: torch.Tensor, dt: float) -> torch.Tensor:
    if dt == 1.0:
        return b
    if dt == 0.0:
        return a
    return (a.float() + float(dt) * (b.float() - a.float())).to(dtype=a.dtype)


def chameleon_ortho_loss_torch(w_basis: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    k = w_basis.shape[0]
    if k <= 1:
        return w_basis.new_zeros((), dtype=torch.float32)
    with torch.amp.autocast(device_type=w_basis.device.type, enabled=False):
        flat = F.normalize(w_basis.float().reshape(k, -1), dim=-1, eps=eps)
        gram = flat @ flat.T
        mask = torch.triu(torch.ones((k, k), dtype=torch.bool, device=gram.device), diagonal=1)
        return gram[mask].square().sum()
