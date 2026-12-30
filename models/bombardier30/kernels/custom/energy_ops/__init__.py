"""PyTorch custom_op wrappers (register_fake + register_autograd) for Bombardier-30M Blackwell CUDA kernels."""

from __future__ import annotations

from pathlib import Path

import torch

from shared.kernels.cuda_loader import load_cuda_extension

_CU_PATH = str((Path(__file__).resolve().parent / "energy_ops.cu").resolve())


def _ext():
    return load_cuda_extension(
        name="bombardier30_energy_ops",
        sources=(_CU_PATH,),
        extra_cuda_cflags=("--use_fast_math",),
    )


# ---------------------------------------------------------------------------
# 1. Batched 5-matrix spectral power iteration (no-grad read-only op)
# ---------------------------------------------------------------------------


@torch.library.custom_op("bombardier30::critic_block_sigmas", mutates_args=())
def _critic_block_sigmas_op(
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
    res = _ext().critic_block_sigmas(wq, uq, wo, uo, wg, ug, wu, uu, wd, ud, int(n_iters))
    return res[0], res[1], res[2], res[3], res[4], res[5]


@_critic_block_sigmas_op.register_fake
def _critic_block_sigmas_fake(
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
    del n_iters
    return (
        torch.empty((5,), dtype=torch.float32, device=wq.device),
        torch.empty_like(uq, dtype=torch.float32),
        torch.empty_like(uo, dtype=torch.float32),
        torch.empty_like(ug, dtype=torch.float32),
        torch.empty_like(uu, dtype=torch.float32),
        torch.empty_like(ud, dtype=torch.float32),
    )


def bombardier_critic_block_sigmas_custom(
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
    return _critic_block_sigmas_op(wq, uq, wo, uo, wg, ug, wu, uu, wd, ud, int(n_iters))


# ---------------------------------------------------------------------------
# 2. Critic Residual Add + RMSNorm + Spectral Scale
# ---------------------------------------------------------------------------


@torch.library.custom_op("bombardier30::critic_res_rms_scale_fwd", mutates_args=())
def _critic_res_rms_scale_fwd_op(
    h: torch.Tensor,
    delta: torch.Tensor,
    inv_res_scale: torch.Tensor,
    norm_w: torch.Tensor,
    inv_out_scale: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    h_out, z = _ext().critic_res_rms_scale_fwd(h, delta, inv_res_scale, norm_w, inv_out_scale, float(eps))
    return h_out, z


@_critic_res_rms_scale_fwd_op.register_fake
def _critic_res_rms_scale_fwd_fake(
    h: torch.Tensor,
    delta: torch.Tensor,
    inv_res_scale: torch.Tensor,
    norm_w: torch.Tensor,
    inv_out_scale: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    del delta, inv_res_scale, norm_w, inv_out_scale, eps
    return torch.empty_like(h), torch.empty_like(h)


@torch.library.custom_op("bombardier30::critic_res_rms_scale_bwd", mutates_args=())
def _critic_res_rms_scale_bwd_op(
    dh_out: torch.Tensor,
    dz: torch.Tensor,
    h_out: torch.Tensor,
    inv_res_scale: torch.Tensor,
    norm_w: torch.Tensor,
    inv_out_scale: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dh, dd, dw = _ext().critic_res_rms_scale_bwd(dh_out, dz, h_out, inv_res_scale, norm_w, inv_out_scale, float(eps))
    return dh, dd, dw


@_critic_res_rms_scale_bwd_op.register_fake
def _critic_res_rms_scale_bwd_fake(
    dh_out: torch.Tensor,
    dz: torch.Tensor,
    h_out: torch.Tensor,
    inv_res_scale: torch.Tensor,
    norm_w: torch.Tensor,
    inv_out_scale: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del dh_out, dz, inv_res_scale, inv_out_scale, eps
    return torch.empty_like(h_out), torch.empty_like(h_out), torch.empty_like(norm_w)


def _critic_res_rms_scale_setup(ctx, inputs, output):
    h, delta, inv_res_scale, norm_w, inv_out_scale, eps = inputs
    del h, delta
    h_out, _ = output
    ctx.save_for_backward(h_out, inv_res_scale, norm_w, inv_out_scale)
    ctx.eps = eps


def _critic_res_rms_scale_bwd(ctx, dh_out, dz):
    h_out, inv_res_scale, norm_w, inv_out_scale = ctx.saved_tensors
    if dh_out is None:
        dh_out = torch.zeros_like(h_out)
    if dz is None:
        dz = torch.zeros_like(h_out)
    dh, dd, dw = _critic_res_rms_scale_bwd_op(dh_out, dz, h_out, inv_res_scale, norm_w, inv_out_scale, ctx.eps)
    return dh, dd, None, dw, None, None


_critic_res_rms_scale_fwd_op.register_autograd(_critic_res_rms_scale_bwd, setup_context=_critic_res_rms_scale_setup)


def bombardier_critic_res_rms_scale_custom(
    h: torch.Tensor,
    delta: torch.Tensor,
    inv_res_scale: torch.Tensor,
    norm_w: torch.Tensor,
    inv_out_scale: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _critic_res_rms_scale_fwd_op(h, delta, inv_res_scale, norm_w, inv_out_scale, float(eps))


# Low-level helpers for analytic zero-autograd prefix descent
def bombardier_critic_rms_scale_fwd_raw(
    h: torch.Tensor, norm_w: torch.Tensor, inv_sigma: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    return _ext().critic_rms_scale_fwd(h, norm_w, inv_sigma, float(eps))


def bombardier_critic_rms_scale_bwd_raw(
    dz: torch.Tensor, h: torch.Tensor, norm_w: torch.Tensor, inv_sigma: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    dh, _ = _ext().critic_rms_scale_bwd(dz, h, norm_w, inv_sigma, float(eps))
    return dh


def bombardier_critic_q_norm_rope_bwd_raw(
    dq_rot: torch.Tensor,
    q_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    q_cos: torch.Tensor,
    q_sin: torch.Tensor,
    rotary_dim: int = 32,
    eps: float = 1e-6,
) -> torch.Tensor:
    dq, _ = _ext().critic_q_norm_rope_bwd(dq_rot, q_proj, q_norm_w, q_cos, q_sin, int(rotary_dim), float(eps))
    return dq


def bombardier_critic_swiglu_scaled_bwd_raw(
    dout: torch.Tensor,
    g_raw: torch.Tensor,
    u_raw: torch.Tensor,
    inv_sg: torch.Tensor,
    inv_su: torch.Tensor,
    inv_sd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    dg, du = _ext().critic_swiglu_scaled_bwd(dout, g_raw, u_raw, inv_sg, inv_su, inv_sd)
    return dg, du


# ---------------------------------------------------------------------------
# 3. Critic Q-Norm + Partial RoPE + Transpose
# ---------------------------------------------------------------------------


@torch.library.custom_op("bombardier30::critic_q_norm_rope_fwd", mutates_args=())
def _critic_q_norm_rope_fwd_op(
    q_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    q_cos: torch.Tensor,
    q_sin: torch.Tensor,
    rotary_dim: int = 32,
    eps: float = 1e-6,
) -> torch.Tensor:
    return _ext().critic_q_norm_rope_fwd(q_proj, q_norm_w, q_cos, q_sin, int(rotary_dim), float(eps))


@_critic_q_norm_rope_fwd_op.register_fake
def _critic_q_norm_rope_fwd_fake(
    q_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    q_cos: torch.Tensor,
    q_sin: torch.Tensor,
    rotary_dim: int = 32,
    eps: float = 1e-6,
) -> torch.Tensor:
    del q_norm_w, q_cos, q_sin, rotary_dim, eps
    b, n_q, h, d_h = q_proj.shape
    return torch.empty((b, h, n_q, d_h), dtype=q_proj.dtype, device=q_proj.device)


@torch.library.custom_op("bombardier30::critic_q_norm_rope_bwd", mutates_args=())
def _critic_q_norm_rope_bwd_op(
    dq_rot: torch.Tensor,
    q_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    q_cos: torch.Tensor,
    q_sin: torch.Tensor,
    rotary_dim: int = 32,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    dq, dw = _ext().critic_q_norm_rope_bwd(dq_rot, q_proj, q_norm_w, q_cos, q_sin, int(rotary_dim), float(eps))
    return dq, dw


@_critic_q_norm_rope_bwd_op.register_fake
def _critic_q_norm_rope_bwd_fake(
    dq_rot: torch.Tensor,
    q_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    q_cos: torch.Tensor,
    q_sin: torch.Tensor,
    rotary_dim: int = 32,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    del dq_rot, q_cos, q_sin, rotary_dim, eps
    return torch.empty_like(q_proj), torch.empty_like(q_norm_w)


def _critic_q_norm_rope_setup(ctx, inputs, output):
    del output
    q_proj, q_norm_w, q_cos, q_sin, rotary_dim, eps = inputs
    ctx.save_for_backward(q_proj, q_norm_w, q_cos, q_sin)
    ctx.rotary_dim = rotary_dim
    ctx.eps = eps


def _critic_q_norm_rope_bwd(ctx, dq_rot):
    q_proj, q_norm_w, q_cos, q_sin = ctx.saved_tensors
    dq, dw = _critic_q_norm_rope_bwd_op(dq_rot, q_proj, q_norm_w, q_cos, q_sin, ctx.rotary_dim, ctx.eps)
    return dq, dw, None, None, None, None


_critic_q_norm_rope_fwd_op.register_autograd(_critic_q_norm_rope_bwd, setup_context=_critic_q_norm_rope_setup)


def bombardier_critic_q_norm_rope_custom(
    q_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    q_cos: torch.Tensor,
    q_sin: torch.Tensor,
    rotary_dim: int = 32,
    eps: float = 1e-6,
) -> torch.Tensor:
    return _critic_q_norm_rope_fwd_op(q_proj, q_norm_w, q_cos, q_sin, int(rotary_dim), float(eps))


# ---------------------------------------------------------------------------
# 4. Critic Flash/Split-KV FP32 GQA Cross-Attention
# ---------------------------------------------------------------------------


@torch.library.custom_op("bombardier30::critic_cross_attn_fwd", mutates_args=())
def _critic_cross_attn_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_start: torch.Tensor,
    k_end: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    out, lse = _ext().critic_cross_attn_fwd(q, k, v, k_start, k_end)
    return out, lse


@_critic_cross_attn_fwd_op.register_fake
def _critic_cross_attn_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_start: torch.Tensor,
    k_end: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    del k, v, k_start, k_end
    b, h_q, n_q, _ = q.shape
    return torch.empty_like(q), torch.empty((b, h_q, n_q), dtype=torch.float32, device=q.device)


@torch.library.custom_op("bombardier30::critic_cross_attn_bwd", mutates_args=())
def _critic_cross_attn_bwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    dout: torch.Tensor,
    k_start: torch.Tensor,
    k_end: torch.Tensor,
    need_dq: bool = True,
    need_dkv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dq, dk, dv = _ext().critic_cross_attn_bwd(q, k, v, out, lse, dout, k_start, k_end, bool(need_dq), bool(need_dkv))
    return dq, dk, dv


@_critic_cross_attn_bwd_op.register_fake
def _critic_cross_attn_bwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    dout: torch.Tensor,
    k_start: torch.Tensor,
    k_end: torch.Tensor,
    need_dq: bool = True,
    need_dkv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del out, lse, dout, k_start, k_end
    dq = torch.empty_like(q) if need_dq else q.new_empty((0,))
    dk = torch.empty_like(k) if need_dkv else k.new_empty((0,))
    dv = torch.empty_like(v) if need_dkv else v.new_empty((0,))
    return dq, dk, dv


def _critic_cross_attn_setup(ctx, inputs, output):
    q, k, v, k_start, k_end = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, out, lse, k_start, k_end)


def _critic_cross_attn_bwd(ctx, dout, _dlse):
    del _dlse
    q, k, v, out, lse, k_start, k_end = ctx.saved_tensors
    need_dq = bool(ctx.needs_input_grad[0])
    need_dk = bool(ctx.needs_input_grad[1])
    need_dv = bool(ctx.needs_input_grad[2])
    need_dkv = need_dk or need_dv
    dq, dk, dv = _critic_cross_attn_bwd_op(q, k, v, out, lse, dout, k_start, k_end, need_dq, need_dkv)
    return (
        dq if need_dq else None,
        dk if need_dk else None,
        dv if need_dv else None,
        None,
        None,
    )


_critic_cross_attn_fwd_op.register_autograd(_critic_cross_attn_bwd, setup_context=_critic_cross_attn_setup)


def bombardier_critic_cross_attn_custom(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_start: torch.Tensor,
    k_end: torch.Tensor,
) -> torch.Tensor:
    out, _ = _critic_cross_attn_fwd_op(q, k, v, k_start, k_end)
    return out


# Low-level forward+lse and backward helpers for zero-autograd analytic prefix descent
def bombardier_critic_cross_attn_fwd_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_start: torch.Tensor,
    k_end: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _ext().critic_cross_attn_fwd(q, k, v, k_start, k_end)


def bombardier_critic_cross_attn_bwd_dq(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    dout: torch.Tensor,
    k_start: torch.Tensor,
    k_end: torch.Tensor,
) -> torch.Tensor:
    dq, _, _ = _ext().critic_cross_attn_bwd(q, k, v, out, lse, dout, k_start, k_end, True, False)
    return dq


# ---------------------------------------------------------------------------
# 5. Critic SwiGLU Scaled
# ---------------------------------------------------------------------------


@torch.library.custom_op("bombardier30::critic_swiglu_scaled_fwd", mutates_args=())
def _critic_swiglu_scaled_fwd_op(
    g_raw: torch.Tensor,
    u_raw: torch.Tensor,
    inv_sg: torch.Tensor,
    inv_su: torch.Tensor,
    inv_sd: torch.Tensor,
) -> torch.Tensor:
    return _ext().critic_swiglu_scaled_fwd(g_raw, u_raw, inv_sg, inv_su, inv_sd)


@_critic_swiglu_scaled_fwd_op.register_fake
def _critic_swiglu_scaled_fwd_fake(
    g_raw: torch.Tensor,
    u_raw: torch.Tensor,
    inv_sg: torch.Tensor,
    inv_su: torch.Tensor,
    inv_sd: torch.Tensor,
) -> torch.Tensor:
    del u_raw, inv_sg, inv_su, inv_sd
    return torch.empty_like(g_raw)


@torch.library.custom_op("bombardier30::critic_swiglu_scaled_bwd", mutates_args=())
def _critic_swiglu_scaled_bwd_op(
    dout: torch.Tensor,
    g_raw: torch.Tensor,
    u_raw: torch.Tensor,
    inv_sg: torch.Tensor,
    inv_su: torch.Tensor,
    inv_sd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    dg, du = _ext().critic_swiglu_scaled_bwd(dout, g_raw, u_raw, inv_sg, inv_su, inv_sd)
    return dg, du


@_critic_swiglu_scaled_bwd_op.register_fake
def _critic_swiglu_scaled_bwd_fake(
    dout: torch.Tensor,
    g_raw: torch.Tensor,
    u_raw: torch.Tensor,
    inv_sg: torch.Tensor,
    inv_su: torch.Tensor,
    inv_sd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    del dout, inv_sg, inv_su, inv_sd
    return torch.empty_like(g_raw), torch.empty_like(u_raw)


def _critic_swiglu_scaled_setup(ctx, inputs, output):
    del output
    g_raw, u_raw, inv_sg, inv_su, inv_sd = inputs
    ctx.save_for_backward(g_raw, u_raw, inv_sg, inv_su, inv_sd)


def _critic_swiglu_scaled_bwd(ctx, dout):
    g_raw, u_raw, inv_sg, inv_su, inv_sd = ctx.saved_tensors
    dg, du = _critic_swiglu_scaled_bwd_op(dout, g_raw, u_raw, inv_sg, inv_su, inv_sd)
    return dg, du, None, None, None


_critic_swiglu_scaled_fwd_op.register_autograd(_critic_swiglu_scaled_bwd, setup_context=_critic_swiglu_scaled_setup)


def bombardier_critic_swiglu_scaled_custom(
    g_raw: torch.Tensor,
    u_raw: torch.Tensor,
    inv_sg: torch.Tensor,
    inv_su: torch.Tensor,
    inv_sd: torch.Tensor,
) -> torch.Tensor:
    return _critic_swiglu_scaled_fwd_op(g_raw, u_raw, inv_sg, inv_su, inv_sd)


# ---------------------------------------------------------------------------
# 6. Preconditioner Gate
# ---------------------------------------------------------------------------


@torch.library.custom_op("bombardier30::precond_gate_fwd", mutates_args=())
def _precond_gate_fwd_op(p_raw: torch.Tensor, grad_h: torch.Tensor, precond_max: float = 2.0) -> torch.Tensor:
    return _ext().precond_gate_fwd(p_raw, grad_h, float(precond_max))


@_precond_gate_fwd_op.register_fake
def _precond_gate_fwd_fake(p_raw: torch.Tensor, grad_h: torch.Tensor, precond_max: float = 2.0) -> torch.Tensor:
    del p_raw, precond_max
    return torch.empty_like(grad_h)


@torch.library.custom_op("bombardier30::precond_gate_bwd", mutates_args=())
def _precond_gate_bwd_op(
    dout: torch.Tensor, p_raw: torch.Tensor, grad_h: torch.Tensor, precond_max: float = 2.0
) -> tuple[torch.Tensor, torch.Tensor]:
    dp, dg = _ext().precond_gate_bwd(dout, p_raw, grad_h, float(precond_max))
    return dp, dg


@_precond_gate_bwd_op.register_fake
def _precond_gate_bwd_fake(
    dout: torch.Tensor, p_raw: torch.Tensor, grad_h: torch.Tensor, precond_max: float = 2.0
) -> tuple[torch.Tensor, torch.Tensor]:
    del dout, precond_max
    return torch.empty_like(p_raw), torch.empty_like(grad_h)


def _precond_gate_setup(ctx, inputs, output):
    del output
    p_raw, grad_h, precond_max = inputs
    ctx.save_for_backward(p_raw, grad_h)
    ctx.precond_max = precond_max


def _precond_gate_bwd(ctx, dout):
    p_raw, grad_h = ctx.saved_tensors
    dp, dg = _precond_gate_bwd_op(dout, p_raw, grad_h, ctx.precond_max)
    return dp, dg, None


_precond_gate_fwd_op.register_autograd(_precond_gate_bwd, setup_context=_precond_gate_setup)


def bombardier_precond_gate_custom(
    p_raw: torch.Tensor, grad_h: torch.Tensor, precond_max: float = 2.0
) -> torch.Tensor:
    return _precond_gate_fwd_op(p_raw, grad_h, float(precond_max))


# ---------------------------------------------------------------------------
# 7. Riemannian Tangent Sphere Step
# ---------------------------------------------------------------------------


@torch.library.custom_op("bombardier30::tangent_sphere_step_fwd", mutates_args=())
def _tangent_sphere_step_fwd_op(
    h: torch.Tensor,
    g_step: torch.Tensor,
    log_eta_scalar: torch.Tensor,
    grad_norm_eps: float = 0.1,
    eps: float = 1e-6,
    sign: float = -1.0,
) -> torch.Tensor:
    return _ext().tangent_sphere_step_fwd(h, g_step, log_eta_scalar, float(grad_norm_eps), float(eps), float(sign))


@_tangent_sphere_step_fwd_op.register_fake
def _tangent_sphere_step_fwd_fake(
    h: torch.Tensor,
    g_step: torch.Tensor,
    log_eta_scalar: torch.Tensor,
    grad_norm_eps: float = 0.1,
    eps: float = 1e-6,
    sign: float = -1.0,
) -> torch.Tensor:
    del g_step, log_eta_scalar, grad_norm_eps, eps, sign
    return torch.empty_like(h)


@torch.library.custom_op("bombardier30::tangent_sphere_step_bwd", mutates_args=())
def _tangent_sphere_step_bwd_op(
    dy: torch.Tensor,
    h: torch.Tensor,
    g_step: torch.Tensor,
    log_eta_scalar: torch.Tensor,
    grad_norm_eps: float = 0.1,
    eps: float = 1e-6,
    sign: float = -1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dh, dg, d_le = _ext().tangent_sphere_step_bwd(
        dy, h, g_step, log_eta_scalar, float(grad_norm_eps), float(eps), float(sign)
    )
    return dh, dg, d_le


@_tangent_sphere_step_bwd_op.register_fake
def _tangent_sphere_step_bwd_fake(
    dy: torch.Tensor,
    h: torch.Tensor,
    g_step: torch.Tensor,
    log_eta_scalar: torch.Tensor,
    grad_norm_eps: float = 0.1,
    eps: float = 1e-6,
    sign: float = -1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del dy, grad_norm_eps, eps, sign
    return torch.empty_like(h), torch.empty_like(g_step), torch.empty_like(log_eta_scalar)


def _tangent_sphere_step_setup(ctx, inputs, output):
    del output
    h, g_step, log_eta_scalar, grad_norm_eps, eps, sign = inputs
    ctx.save_for_backward(h, g_step, log_eta_scalar)
    ctx.grad_norm_eps = grad_norm_eps
    ctx.eps = eps
    ctx.sign = sign


def _tangent_sphere_step_bwd(ctx, dy):
    h, g_step, log_eta_scalar = ctx.saved_tensors
    dh, dg, d_le = _tangent_sphere_step_bwd_op(dy, h, g_step, log_eta_scalar, ctx.grad_norm_eps, ctx.eps, ctx.sign)
    return dh, dg, d_le, None, None, None


_tangent_sphere_step_fwd_op.register_autograd(_tangent_sphere_step_bwd, setup_context=_tangent_sphere_step_setup)


def bombardier_tangent_sphere_step_custom(
    h: torch.Tensor,
    g_step: torch.Tensor,
    log_eta_scalar: torch.Tensor,
    grad_norm_eps: float = 0.1,
    eps: float = 1e-6,
    sign: float = -1.0,
) -> torch.Tensor:
    return _tangent_sphere_step_fwd_op(h, g_step, log_eta_scalar, float(grad_norm_eps), float(eps), float(sign))


# ---------------------------------------------------------------------------
# 8. 4-Lane Readout Pool
# ---------------------------------------------------------------------------


@torch.library.custom_op("bombardier30::lane_pool_fwd", mutates_args=())
def _lane_pool_fwd_op(
    lanes: torch.Tensor, w_ro: torch.Tensor, b_ro: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    return _ext().lane_pool_fwd(lanes, w_ro, b_ro, float(eps))


@_lane_pool_fwd_op.register_fake
def _lane_pool_fwd_fake(
    lanes: torch.Tensor, w_ro: torch.Tensor, b_ro: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    del w_ro, b_ro, eps
    return torch.empty((*lanes.shape[:-2], lanes.shape[-1]), dtype=lanes.dtype, device=lanes.device)


@torch.library.custom_op("bombardier30::lane_pool_bwd", mutates_args=())
def _lane_pool_bwd_op(
    dy: torch.Tensor, lanes: torch.Tensor, w_ro: torch.Tensor, b_ro: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dl, dw, db = _ext().lane_pool_bwd(dy, lanes, w_ro, b_ro, float(eps))
    return dl, dw, db


@_lane_pool_bwd_op.register_fake
def _lane_pool_bwd_fake(
    dy: torch.Tensor, lanes: torch.Tensor, w_ro: torch.Tensor, b_ro: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del dy, eps
    return torch.empty_like(lanes), torch.empty_like(w_ro), torch.empty_like(b_ro)


def _lane_pool_setup(ctx, inputs, output):
    del output
    lanes, w_ro, b_ro, eps = inputs
    ctx.save_for_backward(lanes, w_ro, b_ro)
    ctx.eps = eps


def _lane_pool_bwd(ctx, dy):
    lanes, w_ro, b_ro = ctx.saved_tensors
    dl, dw, db = _lane_pool_bwd_op(dy, lanes, w_ro, b_ro, ctx.eps)
    return dl, dw, db, None


_lane_pool_fwd_op.register_autograd(_lane_pool_bwd, setup_context=_lane_pool_setup)


def bombardier_lane_pool_custom(
    lanes: torch.Tensor, w_ro: torch.Tensor, b_ro: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    return _lane_pool_fwd_op(lanes, w_ro, b_ro, float(eps))


# ---------------------------------------------------------------------------
# 9. Post-Anchor Blend + Exit Boundary + Coda RMSNorm
# ---------------------------------------------------------------------------


@torch.library.custom_op("bombardier30::anchor_exit_norm_fwd", mutates_args=())
def _anchor_exit_norm_fwd_op(
    gate_raw: torch.Tensor,
    p_warm: torch.Tensor,
    h_sync: torch.Tensor,
    coda_norm_w: torch.Tensor,
    exit_normalize: bool = True,
    exit_alpha: float = 0.25,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_exit, zc = _ext().anchor_exit_norm_fwd(
        gate_raw, p_warm, h_sync, coda_norm_w, bool(exit_normalize), float(exit_alpha), float(eps)
    )
    return x_exit, zc


@_anchor_exit_norm_fwd_op.register_fake
def _anchor_exit_norm_fwd_fake(
    gate_raw: torch.Tensor,
    p_warm: torch.Tensor,
    h_sync: torch.Tensor,
    coda_norm_w: torch.Tensor,
    exit_normalize: bool = True,
    exit_alpha: float = 0.25,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    del gate_raw, h_sync, coda_norm_w, exit_normalize, exit_alpha, eps
    return torch.empty_like(p_warm), torch.empty_like(p_warm)


@torch.library.custom_op("bombardier30::anchor_exit_norm_bwd", mutates_args=())
def _anchor_exit_norm_bwd_op(
    dx_exit: torch.Tensor,
    dzc: torch.Tensor,
    gate_raw: torch.Tensor,
    p_warm: torch.Tensor,
    h_sync: torch.Tensor,
    coda_norm_w: torch.Tensor,
    exit_normalize: bool = True,
    exit_alpha: float = 0.25,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dg, dp, dh, dw = _ext().anchor_exit_norm_bwd(
        dx_exit, dzc, gate_raw, p_warm, h_sync, coda_norm_w, bool(exit_normalize), float(exit_alpha), float(eps)
    )
    return dg, dp, dh, dw


@_anchor_exit_norm_bwd_op.register_fake
def _anchor_exit_norm_bwd_fake(
    dx_exit: torch.Tensor,
    dzc: torch.Tensor,
    gate_raw: torch.Tensor,
    p_warm: torch.Tensor,
    h_sync: torch.Tensor,
    coda_norm_w: torch.Tensor,
    exit_normalize: bool = True,
    exit_alpha: float = 0.25,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del dx_exit, dzc, exit_normalize, exit_alpha, eps
    return (
        torch.empty_like(gate_raw),
        torch.empty_like(p_warm),
        torch.empty_like(h_sync),
        torch.empty_like(coda_norm_w),
    )


def _anchor_exit_norm_setup(ctx, inputs, output):
    del output
    gate_raw, p_warm, h_sync, coda_norm_w, exit_normalize, exit_alpha, eps = inputs
    ctx.save_for_backward(gate_raw, p_warm, h_sync, coda_norm_w)
    ctx.exit_normalize = exit_normalize
    ctx.exit_alpha = exit_alpha
    ctx.eps = eps


def _anchor_exit_norm_bwd(ctx, dx_exit, dzc):
    gate_raw, p_warm, h_sync, coda_norm_w = ctx.saved_tensors
    if dx_exit is None:
        dx_exit = torch.zeros_like(p_warm)
    if dzc is None:
        dzc = torch.zeros_like(p_warm)
    dg, dp, dh, dw = _anchor_exit_norm_bwd_op(
        dx_exit, dzc, gate_raw, p_warm, h_sync, coda_norm_w, ctx.exit_normalize, ctx.exit_alpha, ctx.eps
    )
    return dg, dp, dh, dw, None, None, None


_anchor_exit_norm_fwd_op.register_autograd(_anchor_exit_norm_bwd, setup_context=_anchor_exit_norm_setup)


def bombardier_anchor_exit_norm_custom(
    gate_raw: torch.Tensor,
    p_warm: torch.Tensor,
    h_sync: torch.Tensor,
    coda_norm_w: torch.Tensor,
    exit_normalize: bool = True,
    exit_alpha: float = 0.25,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _anchor_exit_norm_fwd_op(
        gate_raw, p_warm, h_sync, coda_norm_w, bool(exit_normalize), float(exit_alpha), float(eps)
    )


# ---------------------------------------------------------------------------
# 10 & 11. Zero-Autograd Analytic Decode / Best-of-K Engine (1 <= B * N_q <= 8)
# ---------------------------------------------------------------------------


@torch.library.custom_op("bombardier30::critic_energy_grad_decode", mutates_args=())
def _critic_energy_grad_decode_op(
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
    e, gh = _ext().critic_energy_grad_decode(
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
        int(rotary_dim),
        float(eps),
        bool(compute_grad),
    )
    return e, gh


@_critic_energy_grad_decode_op.register_fake
def _critic_energy_grad_decode_fake(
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
    del (
        k_mem, v_mem, q_cos, q_sin, k_start, k_end,
        attn_norm_w0, wq0, qn0, wo0, mlp_norm_w0, wg0, wu0, wd0, inv_sig0,
        attn_norm_w1, wq1, qn1, wo1, mlp_norm_w1, wg1, wu1, wd1, inv_sig1,
        w_energy, rotary_dim, eps, compute_grad,
    )
    b, n_q, d = h.shape
    return (
        torch.empty((b, n_q), dtype=torch.float32, device=h.device),
        torch.empty((b, n_q, d), dtype=torch.float32, device=h.device),
    )


def bombardier_critic_energy_grad_decode_custom(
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
    return _critic_energy_grad_decode_op(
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
        int(rotary_dim),
        float(eps),
        bool(compute_grad),
    )


@torch.library.custom_op("bombardier30::riemannian_step_decode", mutates_args=())
def _riemannian_step_decode_op(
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
    return _ext().riemannian_step_decode(
        h,
        grad_h,
        w_p1,
        w_p2,
        b_p2,
        w_tangent,
        log_eta_scalar,
        float(precond_max),
        float(grad_norm_eps),
        float(eps),
        float(sign),
    )


@_riemannian_step_decode_op.register_fake
def _riemannian_step_decode_fake(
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
    del grad_h, w_p1, w_p2, b_p2, w_tangent, log_eta_scalar, precond_max, grad_norm_eps, eps, sign
    return torch.empty_like(h, dtype=torch.float32)


def bombardier_riemannian_step_decode_custom(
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
    return _riemannian_step_decode_op(
        h,
        grad_h,
        w_p1,
        w_p2,
        b_p2,
        w_tangent,
        log_eta_scalar,
        float(precond_max),
        float(grad_norm_eps),
        float(eps),
        float(sign),
    )
