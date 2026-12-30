"""Pure FP32-math PyTorch ground-truth reference oracles for Weaver-29M (`weaver29`) operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F

FSQ_MODE_SNAP = 0
FSQ_MODE_CONTINUOUS = 1
FSQ_MODE_CORRUPT = 2


def weaver_tape_attn_ref(
    q: torch.Tensor, k_tape: torch.Tensor, v_tape: torch.Tensor
) -> torch.Tensor:
    """Exact FP32 1-query x C-key Micro-Tape cross-attention.

    Args:
        q: `[..., H, Dh]` (BF16 or FP32)
        k_tape: `[..., H, C, Dh]` (BF16 or FP32)
        v_tape: `[..., H, C, Dh]` (BF16 or FP32)
    Returns:
        `[..., H, Dh]` in `q.dtype`.
    """
    orig_dtype = q.dtype
    lead = q.shape[:-2]
    h, dh = q.shape[-2:]
    c_len = k_tape.shape[-2]
    n = q.numel() // (h * dh)
    with torch.autocast(device_type=q.device.type, enabled=False):
        qf = q.float().reshape(n, h, 1, dh)
        kf = k_tape.float().reshape(n, h, c_len, dh)
        vf = v_tape.float().reshape(n, h, c_len, dh)
        out = F.scaled_dot_product_attention(qf, kf, vf, is_causal=False)
    return out.reshape(*lead, h, dh).to(orig_dtype)


def weaver_fsq_quant_ref(
    z_lin: torch.Tensor,
    fsq_scale: torch.Tensor,
    fsq_shift: torch.Tensor,
    mode_id: int = 0,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 4-level Lookup-Free FSQ quantization with Straight-Through Estimator.

    Returns `(z_fsq [..., F] in out_dtype, z_snap [..., F] FP32 detached)`.
    """
    target = z_lin.dtype if out_dtype is None else out_dtype
    with torch.autocast(device_type=z_lin.device.type, enabled=False):
        z_pre = fsq_scale.float() * z_lin.float() + fsq_shift.float()
        u_bound = 1.5 * torch.tanh(z_pre / 1.5)
        z_snap = torch.round(u_bound + 0.5) - 0.5
        if mode_id == FSQ_MODE_CONTINUOUS:
            z_fsq = u_bound
        else:
            if mode_id == FSQ_MODE_CORRUPT:
                z_snap = -z_snap
            z_fsq = u_bound + (z_snap - u_bound).detach()
    return z_fsq.to(target), z_snap.detach()


def weaver_lane_pool_ref(
    lanes: torch.Tensor, w_ro: torch.Tensor, b_ro: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Weighted 4-lane readout: `sum_k softmax(RMS(lanes_k) . w_ro_k + b_ro_k) * lanes_k`."""
    orig_dtype = lanes.dtype
    with torch.autocast(device_type=lanes.device.type, enabled=False):
        lf = lanes.float()
        rstd = torch.rsqrt(lf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        scores = torch.einsum("...kd,kd->...k", lf * rstd, w_ro.float()) + b_ro.float()
        w_out = F.softmax(scores, dim=-1)
        pooled = (lf * w_out.unsqueeze(-1)).sum(dim=-2)
    return pooled.to(orig_dtype)


def weaver_lane_scatter_add_ref(
    lanes: torch.Tensor,
    ctx_sym: torch.Tensor,
    u_sym: torch.Tensor,
    w_write: torch.Tensor,
    b_write: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused signed 4-lane writeback: `lanes + tanh(W_write RMS(ctx_sym) + b_write) * u_sym`."""
    orig_dtype = lanes.dtype
    with torch.autocast(device_type=lanes.device.type, enabled=False):
        cf = ctx_sym.float()
        rstd = torch.rsqrt(cf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        w_lane = torch.tanh(F.linear(cf * rstd, w_write.float(), b_write.float()))
        out = lanes.float() + w_lane.unsqueeze(-1) * u_sym.float().unsqueeze(-2)
    return out.to(orig_dtype)


def weaver_rms_free_ref(
    x: torch.Tensor, eps: float = 1e-6, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Parameter-free RMSNorm on the last dimension with optional dtype cast."""
    target = x.dtype if out_dtype is None else out_dtype
    with torch.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        out = xf * rstd
    return out.to(target)


def weaver_swiglu_ref(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Exact FP32-math SwiGLU `silu(gate) * up`."""
    return (F.silu(gate.float()) * up.float()).to(gate.dtype)
