"""Pure FP32 reference implementations for Bombardier-30M (`bombardier30`) custom operators."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _rms_free_fp32(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))


def _power_iter_single_ref(
    weight: torch.Tensor, u_buf: torch.Tensor, n_iters: int = 8
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        wf = weight.detach().float()
        u_prev = u_buf.detach().float()
        if float(u_prev.norm().item()) < 1e-12:
            u = torch.zeros_like(u_prev)
            u[0] = 1.0
        else:
            u = F.normalize(u_prev, dim=0, eps=1e-12)
        v = F.normalize(torch.mv(wf.T, u), dim=0, eps=1e-12)
        for _ in range(max(1, int(n_iters))):
            v = F.normalize(torch.mv(wf.T, u), dim=0, eps=1e-12)
            u = F.normalize(torch.mv(wf, v), dim=0, eps=1e-12)
        sigma = torch.dot(u, torch.mv(wf, v)).abs().clamp_min(1.0)
        if float(torch.dot(u, u_prev).item()) < 0.0:
            u = -u
        return 1.0 / sigma, u


def bombardier_critic_block_sigmas_ref(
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
    """Compute `inv_sigma = 1 / max(1, ||W||_2)` and updated unit probes for all 5 block weights."""
    sq, uq_n = _power_iter_single_ref(wq, uq, n_iters)
    so, uo_n = _power_iter_single_ref(wo, uo, n_iters)
    sg, ug_n = _power_iter_single_ref(wg, ug, n_iters)
    su, uu_n = _power_iter_single_ref(wu, uu, n_iters)
    sd, ud_n = _power_iter_single_ref(wd, ud, n_iters)
    inv_sigmas = torch.stack((sq, so, sg, su, sd), dim=0).to(dtype=torch.float32)
    return inv_sigmas, uq_n, uo_n, ug_n, uu_n, ud_n


def bombardier_critic_res_rms_scale_ref(
    h: torch.Tensor,
    delta: torch.Tensor,
    inv_res_scale: torch.Tensor,
    norm_w: torch.Tensor,
    inv_out_scale: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused `h_out = h + delta * inv_res_scale` and `z = rms(h_out, eps) * norm_w * inv_out_scale`."""
    h_out_f = h.float() + delta.float() * inv_res_scale.float().reshape(())
    z = _rms_free_fp32(h_out_f, eps) * norm_w.float() * inv_out_scale.float().reshape(())
    return h_out_f.to(h.dtype), z.to(h.dtype)


def bombardier_critic_q_norm_rope_ref(
    q_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    q_cos: torch.Tensor,
    q_sin: torch.Tensor,
    rotary_dim: int = 32,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Transpose `[B, N_q, H, D_h] -> [B, H, N_q, D_h]`, apply per-head RMSNorm and partial RoPE."""
    q = q_proj.transpose(1, 2).float()
    qn = q * torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + float(eps)) * q_norm_w.float()
    if rotary_dim == 0:
        return qn.to(q_proj.dtype)
    half = rotary_dim // 2
    c = q_cos[..., :half].float()
    s = q_sin[..., :half].float()
    qr = qn[..., :rotary_dim]
    q1, q2 = qr[..., 0::2], qr[..., 1::2]
    yr = torch.stack((q1 * c - q2 * s, q1 * s + q2 * c), dim=-1).flatten(-2)
    out = yr if rotary_dim == qn.shape[-1] else torch.cat((yr, qn[..., rotary_dim:]), dim=-1)
    return out.to(q_proj.dtype)


def bombardier_critic_cross_attn_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_start: torch.Tensor,
    k_end: torch.Tensor,
) -> torch.Tensor:
    """FP32 reference GQA cross-attention with inclusive per-query KV bounds `[k_start, k_end]`."""
    b, h_q, n_q, d = q.shape
    h_kv = k.shape[1]
    k_len = k.shape[2]
    n_rep = h_q // h_kv
    qf = q.float()
    k_b = k.repeat(b // k.shape[0], 1, 1, 1) if k.shape[0] != b else k
    v_b = v.repeat(b // v.shape[0], 1, 1, 1) if v.shape[0] != b else v
    kf = (k_b.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_b).float()
    vf = (v_b.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_b).float()
    scale = 1.0 / math.sqrt(float(d))
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale  # [B, H_q, N_q, K_len]
    kv_pos = torch.arange(k_len, device=q.device, dtype=torch.int32).view(1, 1, 1, k_len)
    ks_b = k_start.repeat(b // k_start.shape[0], 1) if k_start.shape[0] != b else k_start
    ke_b = k_end.repeat(b // k_end.shape[0], 1) if k_end.shape[0] != b else k_end
    ks = ks_b.to(torch.int32).view(b, 1, n_q, 1)
    ke = ke_b.to(torch.int32).view(b, 1, n_q, 1)
    allow = (kv_pos >= ks) & (kv_pos <= ke)
    has_any = allow.any(dim=-1, keepdim=True)
    masked_scores = scores.masked_fill(~allow, float("-inf"))
    # Guard all-masked rows cleanly so softmax produces 0 instead of NaN
    safe_scores = torch.where(has_any, masked_scores, torch.zeros_like(masked_scores))
    probs = F.softmax(safe_scores, dim=-1) * has_any.float()
    out = torch.matmul(probs, vf)
    return out.to(q.dtype)


def bombardier_critic_swiglu_scaled_ref(
    g_raw: torch.Tensor,
    u_raw: torch.Tensor,
    inv_sg: torch.Tensor,
    inv_su: torch.Tensor,
    inv_sd: torch.Tensor,
) -> torch.Tensor:
    """FP32-accumulated `silu(g_raw * inv_sg) * (u_raw * inv_su) * inv_sd`."""
    g = g_raw.float() * inv_sg.float().reshape(())
    u = u_raw.float() * inv_su.float().reshape(())
    out = F.silu(g) * u * inv_sd.float().reshape(())
    return out.to(g_raw.dtype)


def bombardier_precond_gate_ref(
    p_raw: torch.Tensor, grad_h: torch.Tensor, precond_max: float = 2.0
) -> torch.Tensor:
    """FP32-accumulated `softplus(p_raw).clamp(max=precond_max) * grad_h`."""
    p = F.softplus(p_raw.float()).clamp(max=float(precond_max))
    return (p * grad_h.float()).to(grad_h.dtype)


def bombardier_tangent_sphere_step_ref(
    h: torch.Tensor,
    g_step: torch.Tensor,
    log_eta_scalar: torch.Tensor,
    grad_norm_eps: float = 0.1,
    eps: float = 1e-6,
    sign: float = -1.0,
) -> torch.Tensor:
    """FP32 Riemannian tangent projection + bounded step + unit RMS sphere retraction."""
    hf = h.float()
    gf = g_step.float()
    g_tan = gf - (gf * hf).mean(dim=-1, keepdim=True) * hf
    g_tan_rms = g_tan.pow(2).mean(dim=-1, keepdim=True).sqrt()
    eta = F.softplus(log_eta_scalar.float().reshape(()))
    h_next = hf + float(sign) * eta * g_tan / (g_tan_rms + float(grad_norm_eps))
    return _rms_free_fp32(h_next, eps).to(h.dtype)


def bombardier_lane_pool_ref(
    lanes: torch.Tensor, w_ro: torch.Tensor, b_ro: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """FP32 parameter-free lane RMS + per-lane softmax readout collapse `[B, T, K, D] -> [B, T, D]`."""
    lf = lanes.float()
    normed = _rms_free_fp32(lf, eps)
    scores = torch.einsum("...kd,kd->...k", normed, w_ro.float()) + b_ro.float()
    w = F.softmax(scores, dim=-1)
    return (lf * w.unsqueeze(-1)).sum(dim=-2).to(lanes.dtype)


def bombardier_anchor_exit_norm_ref(
    gate_raw: torch.Tensor,
    p_warm: torch.Tensor,
    h_sync: torch.Tensor,
    coda_norm_w: torch.Tensor,
    exit_normalize: bool = True,
    exit_alpha: float = 0.25,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused post-anchor sigmoid blend + exit_boundary + coda RMSNorm."""
    g = torch.sigmoid(gate_raw.float())
    pf = p_warm.float()
    hf = h_sync.float()
    h_bridged = (pf + g * (hf - pf)).to(p_warm.dtype).float()
    res = _rms_free_fp32(h_bridged, eps) if exit_normalize else h_bridged
    if exit_alpha != 0.0:
        res = res + float(exit_alpha) * _rms_free_fp32(hf, eps)
    x_exit = res.to(p_warm.dtype)
    zc = (_rms_free_fp32(x_exit, eps) * coda_norm_w.float()).to(p_warm.dtype)
    return x_exit, zc


def bombardier_critic_energy_grad_decode_ref(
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
    """Reference 2-layer EnergyCritic forward + exact analytic `dE/dh` (inference_mode-safe)."""
    b, n_q, d = h.shape
    h_q = d // qn0.shape[0]
    head_dim = qn0.shape[0]

    def _run_critic(h_in: torch.Tensor) -> torch.Tensor:
        c = h_in.float()
        layers = (
            (attn_norm_w0, wq0, qn0, wo0, mlp_norm_w0, wg0, wu0, wd0, inv_sig0),
            (attn_norm_w1, wq1, qn1, wo1, mlp_norm_w1, wg1, wu1, wd1, inv_sig1),
        )
        for an_w, wq, qn, wo, mn_w, wg, wu, wd, inv_s in layers:
            z_a = _rms_free_fp32(c, eps) * an_w.float() * inv_s[0].float()
            q_proj = F.linear(z_a, wq.float()).view(b, n_q, h_q, head_dim)
            q_rot = bombardier_critic_q_norm_rope_ref(q_proj, qn, q_cos, q_sin, rotary_dim=rotary_dim, eps=eps)
            attn_out = bombardier_critic_cross_attn_ref(q_rot, k_mem, v_mem, k_start, k_end)
            o_flat = attn_out.transpose(1, 2).contiguous().view(b, n_q, d)
            c = c + F.linear(o_flat, wo.float()) * inv_s[1].float()
            z_m = _rms_free_fp32(c, eps) * mn_w.float()
            act = bombardier_critic_swiglu_scaled_ref(
                F.linear(z_m, wg.float()), F.linear(z_m, wu.float()), inv_s[2], inv_s[3], inv_s[4]
            )
            c = c + F.linear(act, wd.float())
        proj = F.linear(c, w_energy.float())
        return 0.5 * proj.pow(2).sum(dim=-1)

    if not compute_grad:
        with torch.no_grad():
            e = _run_critic(h)
            return e, torch.zeros_like(h, dtype=torch.float32)

    with torch.inference_mode(False), torch.enable_grad():
        h_req = h.detach().float().clone().requires_grad_(True)
        e = _run_critic(h_req)
        (g_h,) = torch.autograd.grad(e.sum(), h_req, create_graph=False)
    return e.detach(), g_h.detach()


def bombardier_riemannian_step_decode_ref(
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
    """Reference fused no-grad Riemannian preconditioner + tangent sphere update."""
    with torch.no_grad():
        hf = h.float()
        gf = grad_h.float()
        p_raw = F.linear(F.silu(F.linear(hf, w_p1.float())), w_p2.float(), b_p2.float())
        pg = bombardier_precond_gate_ref(p_raw, gf, precond_max=precond_max)
        g_step = F.linear(pg, w_tangent.float())
        return bombardier_tangent_sphere_step_ref(
            hf, g_step, log_eta_scalar, grad_norm_eps=grad_norm_eps, eps=eps, sign=sign
        )
