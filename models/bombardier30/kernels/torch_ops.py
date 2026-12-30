"""PyTorch baseline implementations for Bombardier-30M (`bombardier30`) custom operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from models.bombardier30.kernels import reference


def bombardier_critic_block_sigmas_torch(
    wq: torch.Tensor,
    uq: torch.Tensor,
    wo: torch.Tensor,
    uo: torch.Tensor,
    wg: torch.Tensor,
    ug: torch.Tensor,
    wu: torch.Tensor,
    uu: torch.Tensor,
    wd: torch.Tensor,
    ud: torch.Tensor,
    n_iters: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return reference.bombardier_critic_block_sigmas_ref(
        wq, uq, wo, uo, wg, ug, wu, uu, wd, ud, n_iters=n_iters
    )


def bombardier_critic_res_rms_scale_torch(
    h: torch.Tensor,
    delta: torch.Tensor,
    inv_res_scale: torch.Tensor,
    norm_w: torch.Tensor,
    inv_out_scale: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    h_out = (h.float() + delta.float() * inv_res_scale.float().reshape(())).to(h.dtype)
    z = (F.rms_norm(h_out.float(), (h_out.shape[-1],), norm_w.float(), float(eps)) * inv_out_scale.float().reshape(())).to(h.dtype)
    return h_out, z


def bombardier_critic_q_norm_rope_torch(
    q_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    q_cos: torch.Tensor,
    q_sin: torch.Tensor,
    rotary_dim: int = 32,
    eps: float = 1e-6,
) -> torch.Tensor:
    q = q_proj.transpose(1, 2)
    q = F.rms_norm(q.float(), (q.shape[-1],), q_norm_w.float(), float(eps))
    if rotary_dim == 0:
        return q.to(q_proj.dtype)
    half = rotary_dim // 2
    c = q_cos[..., :half].float()
    s = q_sin[..., :half].float()
    qr = q[..., :rotary_dim]
    q1, q2 = qr[..., 0::2], qr[..., 1::2]
    yr = torch.stack((q1 * c - q2 * s, q1 * s + q2 * c), dim=-1).flatten(-2)
    out = yr if rotary_dim == q.shape[-1] else torch.cat((yr, q[..., rotary_dim:]), dim=-1)
    return out.to(q_proj.dtype)


def bombardier_critic_cross_attn_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_start: torch.Tensor,
    k_end: torch.Tensor,
) -> torch.Tensor:
    b, h_q, n_q, _ = q.shape
    h_kv = k.shape[1]
    k_len = k.shape[2]
    n_rep = h_q // h_kv
    qf = q.float()
    kf = (k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k).float()
    vf = (v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v).float()
    kv_pos = torch.arange(k_len, device=q.device, dtype=torch.int32).view(1, 1, 1, k_len)
    allow = (kv_pos >= k_start.to(torch.int32).view(b, 1, n_q, 1)) & (
        kv_pos <= k_end.to(torch.int32).view(b, 1, n_q, 1)
    )
    has_any = allow.any(dim=-1, keepdim=True)
    # Match reference behavior safely if any query has an empty interval
    safe_mask = torch.where(has_any, allow, torch.ones_like(allow))
    with sdpa_kernel([SDPBackend.MATH]):
        out = F.scaled_dot_product_attention(qf, kf, vf, attn_mask=safe_mask, is_causal=False)
    out = out * has_any.float()
    return out.to(q.dtype)


def bombardier_critic_swiglu_scaled_torch(
    g_raw: torch.Tensor,
    u_raw: torch.Tensor,
    inv_sg: torch.Tensor,
    inv_su: torch.Tensor,
    inv_sd: torch.Tensor,
) -> torch.Tensor:
    return reference.bombardier_critic_swiglu_scaled_ref(g_raw, u_raw, inv_sg, inv_su, inv_sd)


def bombardier_precond_gate_torch(
    p_raw: torch.Tensor, grad_h: torch.Tensor, precond_max: float = 2.0
) -> torch.Tensor:
    return reference.bombardier_precond_gate_ref(p_raw, grad_h, precond_max=precond_max)


def bombardier_tangent_sphere_step_torch(
    h: torch.Tensor,
    g_step: torch.Tensor,
    log_eta_scalar: torch.Tensor,
    grad_norm_eps: float = 0.1,
    eps: float = 1e-6,
    sign: float = -1.0,
) -> torch.Tensor:
    return reference.bombardier_tangent_sphere_step_ref(
        h, g_step, log_eta_scalar, grad_norm_eps=grad_norm_eps, eps=eps, sign=sign
    )


def bombardier_lane_pool_torch(
    lanes: torch.Tensor, w_ro: torch.Tensor, b_ro: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    return reference.bombardier_lane_pool_ref(lanes, w_ro, b_ro, eps=eps)


def bombardier_anchor_exit_norm_torch(
    gate_raw: torch.Tensor,
    p_warm: torch.Tensor,
    h_sync: torch.Tensor,
    coda_norm_w: torch.Tensor,
    exit_normalize: bool = True,
    exit_alpha: float = 0.25,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    return reference.bombardier_anchor_exit_norm_ref(
        gate_raw, p_warm, h_sync, coda_norm_w, exit_normalize=exit_normalize, exit_alpha=exit_alpha, eps=eps
    )


def bombardier_critic_energy_grad_decode_torch(
    h: torch.Tensor,
    k_mem: torch.Tensor,
    v_mem: torch.Tensor,
    q_cos: torch.Tensor,
    q_sin: torch.Tensor,
    k_start: torch.Tensor,
    k_end: torch.Tensor,
    attn_norm_w0: torch.Tensor,
    wq0: torch.Tensor,
    qn0: torch.Tensor,
    wo0: torch.Tensor,
    mlp_norm_w0: torch.Tensor,
    wg0: torch.Tensor,
    wu0: torch.Tensor,
    wd0: torch.Tensor,
    inv_sig0: torch.Tensor,
    attn_norm_w1: torch.Tensor,
    wq1: torch.Tensor,
    qn1: torch.Tensor,
    wo1: torch.Tensor,
    mlp_norm_w1: torch.Tensor,
    wg1: torch.Tensor,
    wu1: torch.Tensor,
    wd1: torch.Tensor,
    inv_sig1: torch.Tensor,
    w_energy: torch.Tensor,
    rotary_dim: int = 32,
    eps: float = 1e-6,
    compute_grad: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    return reference.bombardier_critic_energy_grad_decode_ref(
        h,
        k_mem,
        v_mem,
        q_cos,
        q_sin,
        k_start,
        k_end,
        attn_norm_w0,
        wq0,
        qn0,
        wo0,
        mlp_norm_w0,
        wg0,
        wu0,
        wd0,
        inv_sig0,
        attn_norm_w1,
        wq1,
        qn1,
        wo1,
        mlp_norm_w1,
        wg1,
        wu1,
        wd1,
        inv_sig1,
        w_energy,
        rotary_dim=rotary_dim,
        eps=eps,
        compute_grad=compute_grad,
    )


def bombardier_riemannian_step_decode_torch(
    h: torch.Tensor,
    grad_h: torch.Tensor,
    w_p1: torch.Tensor,
    w_p2: torch.Tensor,
    b_p2: torch.Tensor,
    w_tangent: torch.Tensor,
    log_eta_scalar: torch.Tensor,
    precond_max: float = 2.0,
    grad_norm_eps: float = 0.1,
    eps: float = 1e-6,
    sign: float = -1.0,
) -> torch.Tensor:
    return reference.bombardier_riemannian_step_decode_ref(
        h,
        grad_h,
        w_p1,
        w_p2,
        b_p2,
        w_tangent,
        log_eta_scalar,
        precond_max=precond_max,
        grad_norm_eps=grad_norm_eps,
        eps=eps,
        sign=sign,
    )
