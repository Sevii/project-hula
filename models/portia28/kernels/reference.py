"""Pure FP32-math PyTorch ground-truth reference oracles for Portia-28M (`portia28`) operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F

CANVAS_MODE_NORMAL = 0
CANVAS_MODE_CAUSAL = 1
CANVAS_MODE_DIAGONAL_ISOLATED = 2


def portia_canvas_attn_ref(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    b_rel: torch.Tensor,
    eps: float = 1e-6,
    mode_id: int = 0,
) -> torch.Tensor:
    """Exact FP32 PerHeadRMSNorm(Q/K) + WxW Canvas Attention + B_rel + P@V.

    Args:
        q_proj, k_proj, v_proj: `[M, W, H, Dh]` (BF16 or FP32)
        q_norm_w, k_norm_w: `[Dh]`
        b_rel: `[W, W]`
    Returns:
        `[M, W, H, Dh]` in `q_proj.dtype`.
    """
    orig_dtype = q_proj.dtype
    _, w, _, dh = q_proj.shape
    with torch.autocast(device_type=q_proj.device.type, enabled=False):
        qf = q_proj.transpose(1, 2).float()  # [M, H, W, Dh]
        kf = k_proj.transpose(1, 2).float()
        vf = v_proj.transpose(1, 2).float()
        q_r = torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        k_r = torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        qn = qf * q_r * q_norm_w.float()
        kn = kf * k_r * k_norm_w.float()

        scores = torch.matmul(qn, kn.transpose(-2, -1)) * (dh ** -0.5) + b_rel.float().view(1, 1, w, w)
        if mode_id == CANVAS_MODE_DIAGONAL_ISOLATED:
            allow = torch.eye(w, dtype=torch.bool, device=q_proj.device)
            scores = scores.masked_fill(~allow.view(1, 1, w, w), float("-inf"))
        elif mode_id == CANVAS_MODE_CAUSAL:
            allow = torch.tril(torch.ones((w, w), dtype=torch.bool, device=q_proj.device))
            scores = scores.masked_fill(~allow.view(1, 1, w, w), float("-inf"))
        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, vf).transpose(1, 2).contiguous()
    return out.to(orig_dtype)


def portia_canvas_norm_diff_cat_ref(
    p_blk: torch.Tensor,
    wo_out: torch.Tensor,
    w_ffn: torch.Tensor,
    eps: float = 1e-6,
    mode_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused residual `p_mid = p_blk + wo_out`, `z_norm = RMSNorm(p_mid, w_ffn)`, neighbor-diff RMS & concat.

    Returns:
        `(z_norm [M, W, D], gate_in [M, W, 2*D])` in `p_blk.dtype`.
    """
    orig_dtype = p_blk.dtype
    with torch.autocast(device_type=p_blk.device.type, enabled=False):
        p_mid = p_blk.float() + wo_out.float()
        r_norm = torch.rsqrt(p_mid.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        z_norm = p_mid * r_norm * w_ffn.float()

        if mode_id == CANVAS_MODE_DIAGONAL_ISOLATED:
            diff_fb = torch.zeros_like(p_mid)
        else:
            p_pad = F.pad(p_mid, (0, 0, 1, 1))
            raw_diff = -p_pad[:, :-2] if mode_id == CANVAS_MODE_CAUSAL else (p_pad[:, 2:] - p_pad[:, :-2])
            r_diff = torch.rsqrt(raw_diff.pow(2).mean(dim=-1, keepdim=True) + float(eps))
            diff_fb = raw_diff * r_diff

        z_out = z_norm.to(orig_dtype)
        gate_in = torch.cat((z_out, diff_fb.to(orig_dtype)), dim=-1)
    return z_out, gate_in


def portia_lane_pool_ref(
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


def portia_mhc_read_norm_ref(
    lanes: torch.Tensor, alpha_a: torch.Tensor, w_norm: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Fused 4-lane weighted read `u_a = sum_k alpha_a[k] * lanes[k]` + `RMSNorm(u_a, w_norm)`."""
    orig_dtype = lanes.dtype
    with torch.autocast(device_type=lanes.device.type, enabled=False):
        u_a = (lanes.float() * alpha_a.float().unsqueeze(-1)).sum(dim=-2)
        rstd = torch.rsqrt(u_a.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        out = u_a * rstd * w_norm.float()
    return out.to(orig_dtype)


def portia_q_norm_rope_ref(
    q_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    q_cos: torch.Tensor,
    q_sin: torch.Tensor,
    rotary_dim: int = 32,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused `PerHeadRMSNorm` + Partial RoPE + transpose `[B, T, H, Dh] -> [B, H, T, Dh]`."""
    orig_dtype = q_proj.dtype
    with torch.autocast(device_type=q_proj.device.type, enabled=False):
        qt = q_proj.transpose(1, 2).float()  # [B, H, T, Dh]
        rstd = torch.rsqrt(qt.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        qn = qt * rstd * q_norm_w.float()
        if rotary_dim == 0:
            return qn.to(orig_dtype)
        q_rot = qn[..., :rotary_dim]
        q_pass = qn[..., rotary_dim:]
        x1 = q_rot[..., 0::2]
        x2 = q_rot[..., 1::2]
        c = q_cos[..., : rotary_dim // 2].float()
        s = q_sin[..., : rotary_dim // 2].float()
        if c.ndim == 3:
            c = c.unsqueeze(1)
            s = s.unsqueeze(1)
        y1 = x1 * c - x2 * s
        y2 = x1 * s + x2 * c
        y_rot = torch.stack((y1, y2), dim=-1).flatten(-2)
        out = y_rot if rotary_dim == qn.shape[-1] else torch.cat((y_rot, q_pass), dim=-1)
    return out.to(orig_dtype)


def portia_lane_broadcast_add_ref(lanes: torch.Tensor, upd: torch.Tensor) -> torch.Tensor:
    """Broadcast residual add across K lanes: `lanes + upd.unsqueeze(-2)`."""
    return (lanes.float() + upd.float().unsqueeze(-2)).to(lanes.dtype)


def portia_swiglu_ref(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Exact FP32-math SwiGLU `silu(gate) * up`."""
    return (F.silu(gate.float()) * up.float()).to(gate.dtype)
