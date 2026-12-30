"""Pure FP32-math PyTorch ground-truth reference oracles for Cuttlefish-31M (`cuttlefish31`) operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F

OP_MODE_NORMAL = 0
OP_MODE_DIAGONAL = 1
OP_MODE_FREEZE = 2
OP_MODE_NO_SQUARE = 3


def cuttlefish_householder_step_ref(
    m_ops: torch.Tensor,
    raw_comp: torch.Tensor,
    z0_proj: torch.Tensor,
    op_rank: int = 2,
    mode_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP32 reference for rank-R two-sided damped Householder update + `M(M z_0)` execution.

    Args:
        m_ops: `[B, T, G, d_op, d_op]` FP32
        raw_comp: `[B, T, G, op_rank * (2 * d_op + 1)]` BF16/FP32
        z0_proj: `[B, T, G, d_op]` BF16/FP32
        op_rank: number of two-sided damped Householder updates (default 2)
        mode_id: 0=normal, 1=diagonal, 2=freeze_update, 3=no_square
    Returns:
        `(m_next [B, T, G, d_op, d_op] FP32, z_exec [B, T, G, d_op] FP32, beta_grp [B, T, G] FP32)`
    """
    m_dim = m_ops.shape[-1]
    vec_dim = 2 * op_rank * m_dim
    with torch.autocast(device_type=m_ops.device.type, enabled=False):
        raw = raw_comp.float()
        vecs = raw[..., :vec_dim].chunk(2 * op_rank, dim=-1)
        betas = torch.sigmoid(raw[..., vec_dim:])  # [B, T, G, R]

        m_f = m_ops.float()
        if mode_id == OP_MODE_FREEZE:
            beta_eff = torch.zeros_like(betas)
        else:
            beta_eff = betas
            for k_idx in range(op_rank):
                u_k = F.normalize(vecs[2 * k_idx], dim=-1, eps=1e-6)
                v_k = F.normalize(vecs[2 * k_idx + 1], dim=-1, eps=1e-6)
                two_beta = (2.0 * betas[..., k_idx : k_idx + 1]).unsqueeze(-1)
                mv = torch.einsum("...ij,...j->...i", m_f, v_k)
                m_mid = m_f - two_beta * torch.einsum("...i,...j->...ij", mv, v_k)
                um = torch.einsum("...i,...ij->...j", u_k, m_mid)
                m_f = m_mid - two_beta * torch.einsum("...i,...j->...ij", u_k, um)

        if mode_id == OP_MODE_DIAGONAL:
            eye = torch.eye(m_dim, device=m_f.device, dtype=torch.float32)
            m_f = m_f * eye.view(*([1] * (m_f.ndim - 2)), m_dim, m_dim)

        z0 = z0_proj.float()
        z1 = torch.einsum("...ij,...j->...i", m_f, z0)
        if mode_id == OP_MODE_NO_SQUARE:
            z_exec = z1
        else:
            z_exec = torch.einsum("...ij,...j->...i", m_f, z1)

        beta_grp = beta_eff.mean(dim=-1)
    return m_f, z_exec, beta_grp


def cuttlefish_lane_pool_ref(
    lanes: torch.Tensor, w_ro: torch.Tensor, b_ro: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Weighted 4-lane readout: `sum_k softmax(RMS(lanes_k) . w_ro_k + b_ro_k) * lanes_k`."""
    orig_dtype = lanes.dtype
    with torch.autocast(device_type=lanes.device.type, enabled=False):
        lf = lanes.float()
        rstd = torch.rsqrt(lf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        normed = lf * rstd
        scores = torch.einsum("...kd,kd->...k", normed, w_ro.float()) + b_ro.float()
        w_out = F.softmax(scores, dim=-1)
        pooled = (lf * w_out.unsqueeze(-1)).sum(dim=-2)
    return pooled.to(orig_dtype)


def cuttlefish_lane_scatter_add_ref(
    lanes: torch.Tensor,
    h_op: torch.Tensor,
    u_op: torch.Tensor,
    w_write: torch.Tensor,
    b_write: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused signed 4-lane writeback: `lanes + tanh(W_write RMS(h_op) + b_write) * u_op`."""
    orig_dtype = lanes.dtype
    with torch.autocast(device_type=lanes.device.type, enabled=False):
        hf = h_op.float()
        rstd = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        h_rms = hf * rstd
        w_lane = torch.tanh(F.linear(h_rms, w_write.float(), b_write.float()))
        out = lanes.float() + w_lane.unsqueeze(-1) * u_op.float().unsqueeze(-2)
    return out.to(orig_dtype)


def cuttlefish_comp_rms_cat_ref(
    p_a: torch.Tensor, h_sync: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Fused `concat(RMS(p_a), RMS(p_a - h_sync))` cast to `p_a.dtype`."""
    orig_dtype = p_a.dtype
    with torch.autocast(device_type=p_a.device.type, enabled=False):
        pf = p_a.float()
        df = pf - h_sync.float()
        rp = torch.rsqrt(pf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        rd = torch.rsqrt(df.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        out = torch.cat((pf * rp, df * rd), dim=-1)
    return out.to(orig_dtype)


def cuttlefish_rms_free_ref(
    x: torch.Tensor, eps: float = 1e-6, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Parameter-free RMSNorm on the last dimension with optional dtype cast."""
    target = x.dtype if out_dtype is None else out_dtype
    with torch.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        out = xf * rstd
    return out.to(target)


def cuttlefish_swiglu_ref(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Exact FP32-math SwiGLU `silu(gate) * up`."""
    return (F.silu(gate.float()) * up.float()).to(gate.dtype)
