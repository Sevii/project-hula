"""Pure FP32-math PyTorch ground-truth reference oracles for PistolShrimp-26M (`pistolshrimp26`) operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def pistol_rms_pair_cat_ref(h: torch.Tensor, anchor: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Fused `cat(RMS_free(h), RMS_free(anchor))` along the last dimension."""
    orig_dtype = h.dtype
    with torch.autocast(device_type=h.device.type, enabled=False):
        hf = h.float()
        af = anchor.float()
        uh = hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        ua = af * torch.rsqrt(af.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        out = torch.cat((uh.to(orig_dtype), ua.to(orig_dtype)), dim=-1)
    return out


def pistol_sigmoid_blend_ref(raw_gate: torch.Tensor, h: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    """Fused `gamma = sigmoid(raw_gate); out = (1 - gamma) * h + gamma * anchor` in FP32."""
    orig_dtype = h.dtype
    with torch.autocast(device_type=h.device.type, enabled=False):
        gamma = torch.sigmoid(raw_gate.float())
        out = (1.0 - gamma) * h.float() + gamma * anchor.float()
    return out.to(orig_dtype)


def pistol_piston_self_attn_ref(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact FP32 PerHeadRMSNorm(Q/K) + bidirectional MxM Piston Self-Attention on `[N, M, H, Dh]`."""
    orig_dtype = q_proj.dtype
    dh = q_proj.shape[-1]
    with torch.autocast(device_type=q_proj.device.type, enabled=False):
        qf = q_proj.transpose(1, 2).float()
        kf = k_proj.transpose(1, 2).float()
        vf = v_proj.transpose(1, 2).float()
        qn = qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + float(eps)) * q_norm_w.float()
        kn = kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + float(eps)) * k_norm_w.float()
        scores = torch.matmul(qn, kn.transpose(-2, -1)) * (dh ** -0.5)
        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, vf).transpose(1, 2).contiguous()
    return out.to(orig_dtype)


def pistol_q_norm_xattn_ref(
    q_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    k_valid: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact FP32 PerHeadRMSNorm(Q) + GQA Raw-Latch Cross-Attention on `q_proj [N, M, H_q, Dh]`."""
    orig_dtype = q_proj.dtype
    n, m, h_q, dh = q_proj.shape
    h_kv = k_raw.shape[1]
    n_rep = h_q // h_kv
    with torch.autocast(device_type=q_proj.device.type, enabled=False):
        qf = q_proj.transpose(1, 2).float()  # [N, H_q, M, Dh]
        qn = qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + float(eps)) * q_norm_w.float()
        kf = (k_raw.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_raw).float()
        vf = (v_raw.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_raw).float()
        scores = torch.matmul(qn, kf.transpose(-2, -1)) * (dh ** -0.5)
        if k_valid is not None:
            scores = scores.masked_fill(~k_valid.view(n, 1, 1, -1), float("-inf"))
        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, vf).transpose(1, 2).contiguous()
    return out.to(orig_dtype)


def pistol_world_cross_attn_ref(
    qw_proj: torch.Tensor,
    qw_norm_w: torch.Tensor,
    kp_all: torch.Tensor,
    vp_all: torch.Tensor,
    seg_of_tok: torch.Tensor,
    seg_b: torch.Tensor,
    seg_c0: torch.Tensor,
    seg_c1: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact FP32 PerHeadRMSNorm(Q_world) + Multi-Segment GQA 32-Piston World Cross-Attention.

    Args:
        qw_proj: `[B, T, H_q, Dh]`
        qw_norm_w: `[Dh]`
        kp_all, vp_all: `[N_seg, H_kv, M, Dh]`
        seg_of_tok: `[B, T]` int32 (`-1` => zero output, else `0..N_seg-1`)
        seg_b, seg_c0, seg_c1: `[N_seg]` int32 segment bounds (`[c0, c1)`)
    Returns:
        `[B, T, H_q, Dh]` in `qw_proj.dtype`.
    """
    del seg_b, seg_c0, seg_c1
    orig_dtype = qw_proj.dtype
    b, t, h_q, dh = qw_proj.shape
    h_kv = kp_all.shape[1]
    n_rep = h_q // h_kv
    with torch.autocast(device_type=qw_proj.device.type, enabled=False):
        qf = qw_proj.float()
        qn = qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + float(eps)) * qw_norm_w.float()
        kf = (kp_all.repeat_interleave(n_rep, dim=1) if n_rep > 1 else kp_all).float()  # [N_seg, H_q, M, Dh]
        vf = (vp_all.repeat_interleave(n_rep, dim=1) if n_rep > 1 else vp_all).float()
        out = torch.zeros_like(qf)
        valid_tok = seg_of_tok >= 0
        if bool(valid_tok.any().item()):
            safe_seg = seg_of_tok.clamp_min(0).long()  # [B, T]
            # Gather per-token segment K/V: [B, T, H_q, M, Dh]
            k_tok = kf[safe_seg]
            v_tok = vf[safe_seg]
            scores = torch.einsum("bthd,bthmd->bthm", qn, k_tok) * (dh ** -0.5)
            probs = F.softmax(scores, dim=-1)
            ctx = torch.einsum("bthm,bthmd->bthd", probs, v_tok)
            out = torch.where(valid_tok.view(b, t, 1, 1), ctx, out)
    return out.to(orig_dtype)


def pistol_swiglu_ref(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Exact FP32-math SwiGLU `silu(gate) * up`."""
    return (F.silu(gate.float()) * up.float()).to(gate.dtype)


def pistol_small_moe_ref(
    z_flat: torch.Tensor,
    idx: torch.Tensor,
    weights: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    """Exact FP32-math routed top-2 Micro-MoE for small piston batches (`N <= 512`)."""
    orig_dtype = z_flat.dtype
    n_tok, k = idx.shape
    with torch.autocast(device_type=z_flat.device.type, enabled=False):
        zf = z_flat.float()
        wf = weights.float()
        wg = w_gate.float()
        wu = w_up.float()
        wd = w_down.float()
        sel = idx.reshape(-1)
        z_k = zf.repeat_interleave(k, dim=0).unsqueeze(-1)
        g_k = torch.bmm(wg[sel], z_k).squeeze(-1)
        u_k = torch.bmm(wu[sel], z_k).squeeze(-1)
        act_k = F.silu(g_k) * u_k
        out_k = torch.bmm(wd[sel], act_k.unsqueeze(-1)).squeeze(-1).view(n_tok, k, -1)
        out = (out_k * wf.unsqueeze(-1)).sum(dim=1)
    return out.to(orig_dtype)
