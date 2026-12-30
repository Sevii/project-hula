"""Bombardier-30M (`bombardier30`) operator registry and Blackwell (sm_120) CUDA kernels."""

from __future__ import annotations

import torch

from models.bombardier30.kernels import reference, torch_ops
from models.bombardier30.kernels.custom.energy_ops import (
    bombardier_anchor_exit_norm_custom,
    bombardier_critic_block_sigmas_custom,
    bombardier_critic_cross_attn_custom,
    bombardier_critic_energy_grad_decode_custom,
    bombardier_critic_q_norm_rope_custom,
    bombardier_critic_swiglu_scaled_custom,
    bombardier_lane_pool_custom,
    bombardier_precond_gate_custom,
    bombardier_riemannian_step_decode_custom,
    bombardier_tangent_sphere_step_custom,
)
from shared.kernels.registry import register_custom_kernel, register_op

register_op(
    "bombardier_critic_block_sigmas",
    reference.bombardier_critic_block_sigmas_ref,
    torch_ops.bombardier_critic_block_sigmas_torch,
)
register_op(
    "bombardier_critic_q_norm_rope",
    reference.bombardier_critic_q_norm_rope_ref,
    torch_ops.bombardier_critic_q_norm_rope_torch,
)
register_op(
    "bombardier_critic_cross_attn",
    reference.bombardier_critic_cross_attn_ref,
    torch_ops.bombardier_critic_cross_attn_torch,
)
register_op(
    "bombardier_critic_swiglu_scaled",
    reference.bombardier_critic_swiglu_scaled_ref,
    torch_ops.bombardier_critic_swiglu_scaled_torch,
)
register_op(
    "bombardier_precond_gate",
    reference.bombardier_precond_gate_ref,
    torch_ops.bombardier_precond_gate_torch,
)
register_op(
    "bombardier_tangent_sphere_step",
    reference.bombardier_tangent_sphere_step_ref,
    torch_ops.bombardier_tangent_sphere_step_torch,
)
register_op(
    "bombardier_lane_pool",
    reference.bombardier_lane_pool_ref,
    torch_ops.bombardier_lane_pool_torch,
)
register_op(
    "bombardier_anchor_exit_norm",
    reference.bombardier_anchor_exit_norm_ref,
    torch_ops.bombardier_anchor_exit_norm_torch,
)
register_op(
    "bombardier_critic_energy_grad_decode",
    reference.bombardier_critic_energy_grad_decode_ref,
    torch_ops.bombardier_critic_energy_grad_decode_torch,
)
register_op(
    "bombardier_riemannian_step_decode",
    reference.bombardier_riemannian_step_decode_ref,
    torch_ops.bombardier_riemannian_step_decode_torch,
)


def _block_sigmas_dispatch(wq, uq, wo, uo, wg, ug, wu, uu, wd, ud, n_iters: int = 8):
    if wq.is_cuda:
        return bombardier_critic_block_sigmas_custom(wq, uq, wo, uo, wg, ug, wu, uu, wd, ud, n_iters=n_iters)
    return torch_ops.bombardier_critic_block_sigmas_torch(wq, uq, wo, uo, wg, ug, wu, uu, wd, ud, n_iters=n_iters)


def _q_norm_rope_dispatch(q_proj, q_norm_w, q_cos, q_sin, rotary_dim: int = 32, eps: float = 1e-6):
    if q_proj.is_cuda:
        return bombardier_critic_q_norm_rope_custom(q_proj, q_norm_w, q_cos, q_sin, rotary_dim=rotary_dim, eps=eps)
    return torch_ops.bombardier_critic_q_norm_rope_torch(q_proj, q_norm_w, q_cos, q_sin, rotary_dim=rotary_dim, eps=eps)


def _cross_attn_dispatch(q, k, v, k_start, k_end):
    if q.is_cuda:
        return bombardier_critic_cross_attn_custom(q, k, v, k_start, k_end)
    return torch_ops.bombardier_critic_cross_attn_torch(q, k, v, k_start, k_end)


def _swiglu_scaled_dispatch(g_raw, u_raw, inv_sg, inv_su, inv_sd):
    if g_raw.is_cuda:
        return bombardier_critic_swiglu_scaled_custom(g_raw, u_raw, inv_sg, inv_su, inv_sd)
    return torch_ops.bombardier_critic_swiglu_scaled_torch(g_raw, u_raw, inv_sg, inv_su, inv_sd)


def _precond_gate_dispatch(p_raw, grad_h, precond_max: float = 2.0):
    if p_raw.is_cuda:
        return bombardier_precond_gate_custom(p_raw, grad_h, precond_max=precond_max)
    return torch_ops.bombardier_precond_gate_torch(p_raw, grad_h, precond_max=precond_max)


def _tangent_step_dispatch(h, g_step, log_eta_scalar, grad_norm_eps: float = 0.1, eps: float = 1e-6, sign: float = -1.0):
    if h.is_cuda:
        return bombardier_tangent_sphere_step_custom(
            h, g_step, log_eta_scalar, grad_norm_eps=grad_norm_eps, eps=eps, sign=sign
        )
    return torch_ops.bombardier_tangent_sphere_step_torch(
        h, g_step, log_eta_scalar, grad_norm_eps=grad_norm_eps, eps=eps, sign=sign
    )


def _lane_pool_dispatch(lanes, w_ro, b_ro, eps: float = 1e-6):
    if lanes.is_cuda:
        return bombardier_lane_pool_custom(lanes, w_ro, b_ro, eps=eps)
    return torch_ops.bombardier_lane_pool_torch(lanes, w_ro, b_ro, eps=eps)


def _anchor_exit_dispatch(gate_raw, p_warm, h_sync, coda_norm_w, exit_normalize: bool = True, exit_alpha: float = 0.25, eps: float = 1e-6):
    if gate_raw.is_cuda:
        return bombardier_anchor_exit_norm_custom(
            gate_raw, p_warm, h_sync, coda_norm_w, exit_normalize=exit_normalize, exit_alpha=exit_alpha, eps=eps
        )
    return torch_ops.bombardier_anchor_exit_norm_torch(
        gate_raw, p_warm, h_sync, coda_norm_w, exit_normalize=exit_normalize, exit_alpha=exit_alpha, eps=eps
    )


def _critic_eg_dec_dispatch(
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
    rotary_dim: int = 32,
    eps: float = 1e-6,
    compute_grad: bool = True,
):
    if h.is_cuda and not torch.is_grad_enabled():
        return bombardier_critic_energy_grad_decode_custom(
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
    return torch_ops.bombardier_critic_energy_grad_decode_torch(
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


def _riem_dec_dispatch(
    h,
    grad_h,
    w_p1,
    w_p2,
    b_p2,
    w_tangent,
    log_eta_scalar,
    precond_max: float = 2.0,
    grad_norm_eps: float = 0.1,
    eps: float = 1e-6,
    sign: float = -1.0,
):
    if h.is_cuda and not torch.is_grad_enabled():
        return bombardier_riemannian_step_decode_custom(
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
    return torch_ops.bombardier_riemannian_step_decode_torch(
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


register_custom_kernel("bombardier_critic_block_sigmas", _block_sigmas_dispatch)
register_custom_kernel("bombardier_critic_q_norm_rope", _q_norm_rope_dispatch)
register_custom_kernel("bombardier_critic_cross_attn", _cross_attn_dispatch)
register_custom_kernel("bombardier_critic_swiglu_scaled", _swiglu_scaled_dispatch)
register_custom_kernel("bombardier_precond_gate", _precond_gate_dispatch)
register_custom_kernel("bombardier_tangent_sphere_step", _tangent_step_dispatch)
register_custom_kernel("bombardier_lane_pool", _lane_pool_dispatch)
register_custom_kernel("bombardier_anchor_exit_norm", _anchor_exit_dispatch)
register_custom_kernel("bombardier_critic_energy_grad_decode", _critic_eg_dec_dispatch)
register_custom_kernel("bombardier_riemannian_step_decode", _riem_dec_dispatch)
