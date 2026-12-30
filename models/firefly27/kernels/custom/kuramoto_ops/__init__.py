"""Blackwell (sm_120) CUDA bindings and torch.compile-clean custom_ops for Firefly-27M."""

from __future__ import annotations

from pathlib import Path

import torch

from models.firefly27.kernels.torch_ops import (
    firefly_kuramoto_step_torch,
    firefly_lane_combine_rmsnorm_torch,
    firefly_mhc_prep_torch,
    firefly_qnorm_rope_phase_torch,
    firefly_rms_free_torch,
    firefly_swiglu_torch,
    firefly_theta_sin_mean_torch,
    firefly_unitary_rot_add_torch,
)
from shared.kernels.cuda_loader import load_cuda_extension

_SRC = str(Path(__file__).resolve().parent / "kuramoto_ops.cu")


def _ext():
    return load_cuda_extension("hula_firefly27_kuramoto_ops", (_SRC,))


# ============================================================================
# Op 1: firefly_kuramoto_step
# ============================================================================

@torch.library.custom_op("hula::firefly_kuramoto_step_fwd", mutates_args=())
def _kuramoto_step_fwd_op(
    lanes: torch.Tensor,
    theta: torch.Tensor,
    omega_raw: torch.Tensor,
    b_omega: torch.Tensor,
    a_osc: torch.Tensor,
    b_osc: torch.Tensor,
    g_lane: torch.Tensor,
    eps: float,
    uncoupled: bool,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().kuramoto_step_fwd(
        lanes, theta, omega_raw, b_omega, a_osc, b_osc, g_lane, eps, uncoupled, need_saved
    )
    return out[0], out[1], out[2], out[3]


@_kuramoto_step_fwd_op.register_fake
def _kuramoto_step_fwd_fake(
    lanes: torch.Tensor,
    theta: torch.Tensor,
    omega_raw: torch.Tensor,
    b_omega: torch.Tensor,
    a_osc: torch.Tensor,
    b_osc: torch.Tensor,
    g_lane: torch.Tensor,
    eps: float,
    uncoupled: bool,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = lanes.shape[0]
    rstd = (
        torch.empty((n, 4), device=lanes.device, dtype=torch.float32)
        if need_saved
        else torch.empty((0,), device=lanes.device, dtype=torch.float32)
    )
    return (
        torch.empty_like(theta, dtype=torch.float32),
        torch.empty_like(theta, dtype=torch.float32),
        torch.empty_like(lanes),
        rstd,
    )


@torch.library.custom_op("hula::firefly_kuramoto_step_bwd", mutates_args=())
def _kuramoto_step_bwd_op(
    lanes: torch.Tensor,
    theta: torch.Tensor,
    omega_raw: torch.Tensor,
    b_omega: torch.Tensor,
    a_osc: torch.Tensor,
    b_osc: torch.Tensor,
    g_lane: torch.Tensor,
    d_theta: torch.Tensor,
    rstd: torch.Tensor,
    g_th_next: torch.Tensor,
    g_d_theta: torch.Tensor,
    g_u_rot: torch.Tensor,
    uncoupled: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    out = _ext().kuramoto_step_bwd(
        lanes,
        theta,
        omega_raw,
        b_omega,
        a_osc,
        b_osc,
        g_lane,
        d_theta,
        rstd,
        g_th_next,
        g_d_theta,
        g_u_rot,
        uncoupled,
    )
    return out[0], out[1], out[2], out[3], out[4], out[5], out[6]


@_kuramoto_step_bwd_op.register_fake
def _kuramoto_step_bwd_fake(
    lanes: torch.Tensor,
    theta: torch.Tensor,
    omega_raw: torch.Tensor,
    b_omega: torch.Tensor,
    a_osc: torch.Tensor,
    b_osc: torch.Tensor,
    g_lane: torch.Tensor,
    d_theta: torch.Tensor,
    rstd: torch.Tensor,
    g_th_next: torch.Tensor,
    g_d_theta: torch.Tensor,
    g_u_rot: torch.Tensor,
    uncoupled: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    return (
        torch.empty_like(lanes),
        torch.empty_like(theta, dtype=torch.float32),
        torch.empty_like(omega_raw),
        torch.empty_like(b_omega, dtype=torch.float32),
        torch.empty_like(a_osc, dtype=torch.float32),
        torch.empty_like(b_osc, dtype=torch.float32),
        torch.empty_like(g_lane, dtype=torch.float32),
    )


def _kuramoto_step_setup(ctx, inputs, output):
    lanes, theta, omega_raw, b_omega, a_osc, b_osc, g_lane, _eps, uncoupled, _need_saved = inputs
    _theta_next, d_theta, _u_rot, rstd = output
    ctx.uncoupled = bool(uncoupled)
    ctx.save_for_backward(lanes, theta, omega_raw, b_omega, a_osc, b_osc, g_lane, d_theta, rstd)


def _kuramoto_step_backward(ctx, g_th_next, g_d_theta, g_u_rot, _g_rstd):
    lanes, theta, omega_raw, b_omega, a_osc, b_osc, g_lane, d_theta, rstd = ctx.saved_tensors
    dev = lanes.device
    gtn = torch.empty((0,), device=dev, dtype=torch.float32) if g_th_next is None else g_th_next.float()
    gdt = torch.empty((0,), device=dev, dtype=torch.float32) if g_d_theta is None else g_d_theta.float()
    gur = torch.empty((0,), device=dev, dtype=lanes.dtype) if g_u_rot is None else g_u_rot.to(lanes.dtype)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dl, dth, dom, dbo, da, db, dg = _kuramoto_step_bwd_op(
            lanes, theta, omega_raw, b_omega, a_osc, b_osc, g_lane, d_theta, rstd, gtn, gdt, gur, ctx.uncoupled
        )
    return (
        dl if ctx.needs_input_grad[0] else None,
        dth if ctx.needs_input_grad[1] else None,
        dom if ctx.needs_input_grad[2] else None,
        dbo if ctx.needs_input_grad[3] else None,
        da if ctx.needs_input_grad[4] else None,
        db if ctx.needs_input_grad[5] else None,
        dg if ctx.needs_input_grad[6] else None,
        None,
        None,
        None,
    )


_kuramoto_step_fwd_op.register_autograd(_kuramoto_step_backward, setup_context=_kuramoto_step_setup)


def firefly_kuramoto_step_custom(
    lanes: torch.Tensor,
    theta_in: torch.Tensor,
    omega_raw: torch.Tensor,
    b_omega: torch.Tensor,
    a_osc: torch.Tensor,
    b_osc: torch.Tensor,
    g_lane: torch.Tensor,
    eps: float = 1e-6,
    uncoupled: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        not lanes.is_cuda
        or lanes.ndim < 2
        or lanes.shape[-2] != 4
        or lanes.shape[-1] != 512
        or theta_in.shape[-2:] != (4, 256)
        or a_osc.shape != (256, 32)
        or b_osc.shape != (256, 32)
        or g_lane.shape != (4, 4)
        or lanes.dtype not in (torch.float32, torch.bfloat16)
    ):
        return firefly_kuramoto_step_torch(
            lanes, theta_in, omega_raw, b_omega, a_osc, b_osc, g_lane, eps=eps, uncoupled=uncoupled
        )

    lead = lanes.shape[:-2]
    n = lanes.numel() // (4 * 512)
    l3 = lanes.reshape(n, 4, 512)
    th3 = theta_in.float().reshape(n, 4, 256)
    om3 = omega_raw.to(lanes.dtype).reshape(n, 4, 256)
    need_saved = torch.is_grad_enabled() and any(
        t.requires_grad for t in (l3, th3, om3, b_omega, a_osc, b_osc, g_lane)
    )
    with torch.amp.autocast(device_type="cuda", enabled=False):
        th_next, d_theta, u_rot, _ = _kuramoto_step_fwd_op(
            l3,
            th3,
            om3,
            b_omega.float(),
            a_osc.float(),
            b_osc.float(),
            g_lane.float(),
            float(eps),
            bool(uncoupled),
            need_saved,
        )
    return (
        th_next.reshape(*lead, 4, 256),
        d_theta.reshape(*lead, 4, 256),
        u_rot.reshape(*lead, 4, 512),
    )


# ============================================================================
# Op 2: firefly_unitary_rot_add
# ============================================================================

@torch.library.custom_op("hula::firefly_unitary_rot_add_fwd", mutates_args=())
def _unitary_rot_add_fwd_op(
    lanes: torch.Tensor, d_theta: torch.Tensor, delta: torch.Tensor
) -> torch.Tensor:
    return _ext().unitary_rot_add_fwd(lanes, d_theta, delta)


@_unitary_rot_add_fwd_op.register_fake
def _unitary_rot_add_fwd_fake(
    lanes: torch.Tensor, d_theta: torch.Tensor, delta: torch.Tensor
) -> torch.Tensor:
    return torch.empty_like(lanes)


@torch.library.custom_op("hula::firefly_unitary_rot_add_bwd", mutates_args=())
def _unitary_rot_add_bwd_op(
    lanes: torch.Tensor, d_theta: torch.Tensor, grad_out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().unitary_rot_add_bwd(lanes, d_theta, grad_out)
    return out[0], out[1]


@_unitary_rot_add_bwd_op.register_fake
def _unitary_rot_add_bwd_fake(
    lanes: torch.Tensor, d_theta: torch.Tensor, grad_out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(lanes), torch.empty_like(d_theta, dtype=torch.float32)


def _unitary_rot_add_setup(ctx, inputs, output):
    lanes, d_theta, _delta = inputs
    del output
    ctx.save_for_backward(lanes, d_theta)


def _unitary_rot_add_backward(ctx, grad_out):
    lanes, d_theta = ctx.saved_tensors
    need_l = bool(ctx.needs_input_grad[0])
    need_d = bool(ctx.needs_input_grad[1])
    need_delta = bool(ctx.needs_input_grad[2])
    dl = None
    ddth = None
    if need_l or need_d:
        with torch.amp.autocast(device_type="cuda", enabled=False):
            dl_out, ddth_out = _unitary_rot_add_bwd_op(lanes, d_theta, grad_out.to(lanes.dtype))
        dl = dl_out if need_l else None
        ddth = ddth_out if need_d else None
    ddelta = grad_out.to(lanes.dtype) if need_delta else None
    return dl, ddth, ddelta


_unitary_rot_add_fwd_op.register_autograd(_unitary_rot_add_backward, setup_context=_unitary_rot_add_setup)


def firefly_unitary_rot_add_custom(
    lanes: torch.Tensor, d_theta: torch.Tensor, delta: torch.Tensor
) -> torch.Tensor:
    if (
        not lanes.is_cuda
        or lanes.shape[-1] % 2 != 0
        or lanes.dtype not in (torch.float32, torch.bfloat16)
    ):
        return firefly_unitary_rot_add_torch(lanes, d_theta, delta)
    orig_shape = lanes.shape
    p = orig_shape[-1] // 2
    m = lanes.numel() // orig_shape[-1]
    with torch.amp.autocast(device_type="cuda", enabled=False):
        out = _unitary_rot_add_fwd_op(
            lanes.reshape(m, 2 * p),
            d_theta.float().reshape(m, p),
            delta.to(lanes.dtype).reshape(m, 2 * p),
        )
    return out.reshape(orig_shape)


# ============================================================================
# Op 3: firefly_qnorm_rope_phase
# ============================================================================

@torch.library.custom_op("hula::firefly_qnorm_rope_phase_fwd", mutates_args=())
def _qnorm_rope_phase_fwd_op(
    x_proj: torch.Tensor,
    norm_w: torch.Tensor,
    cos_p: torch.Tensor,
    sin_p: torch.Tensor,
    phi_raw: torch.Tensor,
    eps: float,
    apply_pi_tanh: bool,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().qnorm_rope_phase_fwd(
        x_proj, norm_w, cos_p, sin_p, phi_raw, eps, apply_pi_tanh, need_saved
    )
    return out[0], out[1]


@_qnorm_rope_phase_fwd_op.register_fake
def _qnorm_rope_phase_fwd_fake(
    x_proj: torch.Tensor,
    norm_w: torch.Tensor,
    cos_p: torch.Tensor,
    sin_p: torch.Tensor,
    phi_raw: torch.Tensor,
    eps: float,
    apply_pi_tanh: bool,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, t, h, d = x_proj.shape
    rstd = (
        torch.empty((b * t * h,), device=x_proj.device, dtype=torch.float32)
        if need_saved
        else torch.empty((0,), device=x_proj.device, dtype=torch.float32)
    )
    return torch.empty((b, h, t, d), device=x_proj.device, dtype=x_proj.dtype), rstd


@torch.library.custom_op("hula::firefly_qnorm_rope_phase_bwd", mutates_args=())
def _qnorm_rope_phase_bwd_op(
    x_proj: torch.Tensor,
    norm_w: torch.Tensor,
    cos_p: torch.Tensor,
    sin_p: torch.Tensor,
    phi_raw: torch.Tensor,
    rstd: torch.Tensor,
    grad_out: torch.Tensor,
    apply_pi_tanh: bool,
    need_dphi: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().qnorm_rope_phase_bwd(
        x_proj, norm_w, cos_p, sin_p, phi_raw, rstd, grad_out, apply_pi_tanh, need_dphi
    )
    return out[0], out[1], out[2]


@_qnorm_rope_phase_bwd_op.register_fake
def _qnorm_rope_phase_bwd_fake(
    x_proj: torch.Tensor,
    norm_w: torch.Tensor,
    cos_p: torch.Tensor,
    sin_p: torch.Tensor,
    phi_raw: torch.Tensor,
    rstd: torch.Tensor,
    grad_out: torch.Tensor,
    apply_pi_tanh: bool,
    need_dphi: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    d_phi = (
        torch.empty_like(phi_raw)
        if (phi_raw.numel() > 0 and need_dphi)
        else torch.empty((0,), device=x_proj.device, dtype=torch.float32)
    )
    return torch.empty_like(x_proj), torch.empty_like(norm_w), d_phi


def _qnorm_rope_phase_setup(ctx, inputs, output):
    x_proj, norm_w, cos_p, sin_p, phi_raw, _eps, apply_pi_tanh, _need_saved = inputs
    _out, rstd = output
    ctx.apply_pi_tanh = bool(apply_pi_tanh)
    ctx.has_phi = phi_raw.numel() > 0
    ctx.save_for_backward(x_proj, norm_w, cos_p, sin_p, phi_raw, rstd)


def _qnorm_rope_phase_backward(ctx, grad_out, _g_rstd):
    x_proj, norm_w, cos_p, sin_p, phi_raw, rstd = ctx.saved_tensors
    need_dphi = bool(ctx.has_phi and ctx.needs_input_grad[4])
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dx, dw, dphi = _qnorm_rope_phase_bwd_op(
            x_proj,
            norm_w,
            cos_p,
            sin_p,
            phi_raw,
            rstd,
            grad_out.to(x_proj.dtype),
            ctx.apply_pi_tanh,
            need_dphi,
        )
    return (
        dx if ctx.needs_input_grad[0] else None,
        dw if ctx.needs_input_grad[1] else None,
        None,
        None,
        dphi if need_dphi else None,
        None,
        None,
        None,
    )


_qnorm_rope_phase_fwd_op.register_autograd(_qnorm_rope_phase_backward, setup_context=_qnorm_rope_phase_setup)


def firefly_qnorm_rope_phase_custom(
    x_proj: torch.Tensor,
    norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    phi_raw: torch.Tensor | None,
    rotary_dim: int,
    eps: float = 1e-6,
    apply_pi_tanh: bool = False,
) -> torch.Tensor:
    if (
        not x_proj.is_cuda
        or x_proj.ndim != 4
        or x_proj.shape[-1] != 64
        or rotary_dim != 32
        or x_proj.dtype not in (torch.float32, torch.bfloat16)
        or norm_weight.dtype not in (torch.float32, torch.bfloat16)
        or (phi_raw is not None and phi_raw.dtype not in (torch.float32, torch.bfloat16))
    ):
        return firefly_qnorm_rope_phase_torch(
            x_proj,
            norm_weight,
            cos,
            sin,
            phi_raw,
            rotary_dim,
            eps=eps,
            apply_pi_tanh=apply_pi_tanh,
        )

    t_len = x_proj.shape[1]
    cos_2d = cos[..., :16].reshape(t_len, 16).float()
    sin_2d = sin[..., :16].reshape(t_len, 16).float()
    phi_t = (
        torch.empty((0,), device=x_proj.device, dtype=torch.float32)
        if phi_raw is None
        else phi_raw
    )
    need_saved = torch.is_grad_enabled() and (
        x_proj.requires_grad
        or norm_weight.requires_grad
        or (phi_raw is not None and phi_raw.requires_grad)
    )
    with torch.amp.autocast(device_type="cuda", enabled=False):
        out, _ = _qnorm_rope_phase_fwd_op(
            x_proj,
            norm_weight,
            cos_2d,
            sin_2d,
            phi_t,
            float(eps),
            bool(apply_pi_tanh),
            need_saved,
        )
    return out


# ============================================================================
# Op 4: firefly_theta_sin_mean
# ============================================================================

@torch.library.custom_op("hula::firefly_theta_sin_mean_fwd", mutates_args=())
def _theta_sin_mean_fwd_op(theta: torch.Tensor, out_bf16: bool) -> torch.Tensor:
    return _ext().theta_sin_mean_fwd(theta, out_bf16)


@_theta_sin_mean_fwd_op.register_fake
def _theta_sin_mean_fwd_fake(theta: torch.Tensor, out_bf16: bool) -> torch.Tensor:
    dt = torch.bfloat16 if out_bf16 else torch.float32
    return torch.empty((theta.shape[0], theta.shape[2]), device=theta.device, dtype=dt)


@torch.library.custom_op("hula::firefly_theta_sin_mean_bwd", mutates_args=())
def _theta_sin_mean_bwd_op(theta: torch.Tensor, grad_out: torch.Tensor) -> torch.Tensor:
    return _ext().theta_sin_mean_bwd(theta, grad_out)


@_theta_sin_mean_bwd_op.register_fake
def _theta_sin_mean_bwd_fake(theta: torch.Tensor, grad_out: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(theta, dtype=torch.float32)


def _theta_sin_mean_setup(ctx, inputs, output):
    theta, _out_bf16 = inputs
    del output
    ctx.save_for_backward(theta)


def _theta_sin_mean_backward(ctx, grad_out):
    (theta,) = ctx.saved_tensors
    if not ctx.needs_input_grad[0]:
        return None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dth = _theta_sin_mean_bwd_op(theta, grad_out)
    return dth, None


_theta_sin_mean_fwd_op.register_autograd(_theta_sin_mean_backward, setup_context=_theta_sin_mean_setup)


def firefly_theta_sin_mean_custom(theta: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    if (
        not theta.is_cuda
        or theta.ndim < 2
        or out_dtype not in (torch.float32, torch.bfloat16)
    ):
        return firefly_theta_sin_mean_torch(theta, out_dtype=out_dtype)
    lead = theta.shape[:-2]
    k, m = theta.shape[-2], theta.shape[-1]
    n = theta.numel() // (k * m)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        out = _theta_sin_mean_fwd_op(theta.float().reshape(n, k, m), out_dtype == torch.bfloat16)
    return out.reshape(*lead, m)


# ============================================================================
# Op 5: firefly_rms_free
# ============================================================================

@torch.library.custom_op("hula::firefly_rms_free_fwd", mutates_args=())
def _rms_free_fwd_op(
    x: torch.Tensor, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().rms_free_fwd(x, eps, need_saved)
    return out[0], out[1]


@_rms_free_fwd_op.register_fake
def _rms_free_fwd_fake(
    x: torch.Tensor, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    rstd = (
        torch.empty((x.shape[0],), device=x.device, dtype=torch.float32)
        if need_saved
        else torch.empty((0,), device=x.device, dtype=torch.float32)
    )
    return torch.empty_like(x), rstd


@torch.library.custom_op("hula::firefly_rms_free_bwd", mutates_args=())
def _rms_free_bwd_op(x: torch.Tensor, dy: torch.Tensor, rstd: torch.Tensor) -> torch.Tensor:
    return _ext().rms_free_bwd(x, dy, rstd)


@_rms_free_bwd_op.register_fake
def _rms_free_bwd_fake(x: torch.Tensor, dy: torch.Tensor, rstd: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


def _rms_free_setup(ctx, inputs, output):
    x, _eps, _need_saved = inputs
    _y, rstd = output
    ctx.save_for_backward(x, rstd)


def _rms_free_backward(ctx, dy, _g_rstd):
    x, rstd = ctx.saved_tensors
    if not ctx.needs_input_grad[0]:
        return None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dx = _rms_free_bwd_op(x, dy.to(x.dtype), rstd)
    return dx, None, None


_rms_free_fwd_op.register_autograd(_rms_free_backward, setup_context=_rms_free_setup)


def firefly_rms_free_custom(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if (
        not x.is_cuda
        or x.shape[-1] % 2 != 0
        or x.dtype not in (torch.float32, torch.bfloat16)
    ):
        return firefly_rms_free_torch(x, eps=eps)
    orig_shape = x.shape
    d = orig_shape[-1]
    n = x.numel() // d
    need_saved = torch.is_grad_enabled() and x.requires_grad
    with torch.amp.autocast(device_type="cuda", enabled=False):
        y, _ = _rms_free_fwd_op(x.reshape(n, d), float(eps), need_saved)
    return y.reshape(orig_shape)


# ============================================================================
# Op 6: firefly_mhc_prep
# ============================================================================

@torch.library.custom_op("hula::firefly_mhc_prep_fwd", mutates_args=())
def _mhc_prep_fwd_op(
    lanes: torch.Tensor, h_sync: torch.Tensor, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().mhc_prep_fwd(lanes, h_sync, eps, need_saved)
    return out[0], out[1], out[2], out[3]


@_mhc_prep_fwd_op.register_fake
def _mhc_prep_fwd_fake(
    lanes: torch.Tensor, h_sync: torch.Tensor, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = lanes.shape[0]
    r_l = (
        torch.empty((n, 4), device=lanes.device, dtype=torch.float32)
        if need_saved
        else torch.empty((0,), device=lanes.device, dtype=torch.float32)
    )
    r_d = (
        torch.empty((n,), device=lanes.device, dtype=torch.float32)
        if need_saved
        else torch.empty((0,), device=lanes.device, dtype=torch.float32)
    )
    return torch.empty_like(lanes), torch.empty_like(h_sync), r_l, r_d


@torch.library.custom_op("hula::firefly_mhc_prep_bwd", mutates_args=())
def _mhc_prep_bwd_op(
    lanes: torch.Tensor,
    h_sync: torch.Tensor,
    rstd_l: torch.Tensor,
    rstd_d: torch.Tensor,
    d_lanes_rms: torch.Tensor,
    d_delta_rms: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().mhc_prep_bwd(lanes, h_sync, rstd_l, rstd_d, d_lanes_rms, d_delta_rms)
    return out[0], out[1]


@_mhc_prep_bwd_op.register_fake
def _mhc_prep_bwd_fake(
    lanes: torch.Tensor,
    h_sync: torch.Tensor,
    rstd_l: torch.Tensor,
    rstd_d: torch.Tensor,
    d_lanes_rms: torch.Tensor,
    d_delta_rms: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(lanes), torch.empty_like(h_sync)


def _mhc_prep_setup(ctx, inputs, output):
    lanes, h_sync, _eps, _need_saved = inputs
    _l_rms, _d_rms, r_l, r_d = output
    ctx.save_for_backward(lanes, h_sync, r_l, r_d)


def _mhc_prep_backward(ctx, d_lanes_rms, d_delta_rms, _g_rl, _g_rd):
    lanes, h_sync, r_l, r_d = ctx.saved_tensors
    gl = torch.zeros_like(lanes) if d_lanes_rms is None else d_lanes_rms.to(lanes.dtype)
    gd = torch.zeros_like(h_sync) if d_delta_rms is None else d_delta_rms.to(h_sync.dtype)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dl, dh = _mhc_prep_bwd_op(lanes, h_sync, r_l, r_d, gl, gd)
    return (
        dl if ctx.needs_input_grad[0] else None,
        dh if ctx.needs_input_grad[1] else None,
        None,
        None,
    )


_mhc_prep_fwd_op.register_autograd(_mhc_prep_backward, setup_context=_mhc_prep_setup)


def firefly_mhc_prep_custom(
    lanes: torch.Tensor, h_sync: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        not lanes.is_cuda
        or lanes.ndim < 2
        or lanes.shape[-2] != 4
        or lanes.shape[-1] % 2 != 0
        or lanes.dtype not in (torch.float32, torch.bfloat16)
    ):
        return firefly_mhc_prep_torch(lanes, h_sync, eps=eps)
    lead = lanes.shape[:-2]
    d = lanes.shape[-1]
    n = lanes.numel() // (4 * d)
    l3 = lanes.reshape(n, 4, d)
    h2 = h_sync.to(lanes.dtype).reshape(n, d)
    need_saved = torch.is_grad_enabled() and (l3.requires_grad or h2.requires_grad)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        l_rms, d_rms, _, _ = _mhc_prep_fwd_op(l3, h2, float(eps), need_saved)
    return l_rms.reshape(*lead, 4, d), d_rms.reshape(*lead, d)


# ============================================================================
# Op 7: firefly_lane_combine_rmsnorm
# ============================================================================

@torch.library.custom_op("hula::firefly_lane_combine_rmsnorm_fwd", mutates_args=())
def _lane_combine_rmsnorm_fwd_op(
    lanes: torch.Tensor,
    alpha: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().lane_combine_rmsnorm_fwd(lanes, alpha, weight, eps, need_saved)
    return out[0], out[1]


@_lane_combine_rmsnorm_fwd_op.register_fake
def _lane_combine_rmsnorm_fwd_fake(
    lanes: torch.Tensor,
    alpha: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    n, _, d = lanes.shape
    rstd = (
        torch.empty((n,), device=lanes.device, dtype=torch.float32)
        if need_saved
        else torch.empty((0,), device=lanes.device, dtype=torch.float32)
    )
    return torch.empty((n, d), device=lanes.device, dtype=lanes.dtype), rstd


@torch.library.custom_op("hula::firefly_lane_combine_rmsnorm_bwd", mutates_args=())
def _lane_combine_rmsnorm_bwd_op(
    lanes: torch.Tensor,
    alpha: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    dz: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().lane_combine_rmsnorm_bwd(lanes, alpha, weight, rstd, dz)
    return out[0], out[1], out[2]


@_lane_combine_rmsnorm_bwd_op.register_fake
def _lane_combine_rmsnorm_bwd_fake(
    lanes: torch.Tensor,
    alpha: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    dz: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty_like(lanes), torch.empty_like(alpha), torch.empty_like(weight)


def _lane_combine_rmsnorm_setup(ctx, inputs, output):
    lanes, alpha, weight, _eps, _need_saved = inputs
    _z, rstd = output
    ctx.save_for_backward(lanes, alpha, weight, rstd)


def _lane_combine_rmsnorm_backward(ctx, dz, _g_rstd):
    lanes, alpha, weight, rstd = ctx.saved_tensors
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dl, da, dw = _lane_combine_rmsnorm_bwd_op(lanes, alpha, weight, rstd, dz.to(lanes.dtype))
    return (
        dl if ctx.needs_input_grad[0] else None,
        da if ctx.needs_input_grad[1] else None,
        dw if ctx.needs_input_grad[2] else None,
        None,
        None,
    )


_lane_combine_rmsnorm_fwd_op.register_autograd(
    _lane_combine_rmsnorm_backward, setup_context=_lane_combine_rmsnorm_setup
)


def firefly_lane_combine_rmsnorm_custom(
    lanes: torch.Tensor, alpha: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    if (
        not lanes.is_cuda
        or lanes.ndim < 2
        or lanes.shape[-2] != 4
        or lanes.shape[-1] % 2 != 0
        or lanes.dtype not in (torch.float32, torch.bfloat16)
        or weight.dtype not in (torch.float32, torch.bfloat16)
    ):
        return firefly_lane_combine_rmsnorm_torch(lanes, alpha, weight, eps=eps)
    lead = lanes.shape[:-2]
    d = lanes.shape[-1]
    n = lanes.numel() // (4 * d)
    l3 = lanes.reshape(n, 4, d)
    a2 = alpha.float().reshape(n, 4)
    need_saved = torch.is_grad_enabled() and (l3.requires_grad or a2.requires_grad or weight.requires_grad)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        z, _ = _lane_combine_rmsnorm_fwd_op(l3, a2, weight, float(eps), need_saved)
    return z.reshape(*lead, d)


# ============================================================================
# Op 8: firefly_swiglu
# ============================================================================

@torch.library.custom_op("hula::firefly_swiglu_fwd", mutates_args=())
def _swiglu_fwd_op(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _ext().swiglu_fwd(gate, up)


@_swiglu_fwd_op.register_fake
def _swiglu_fwd_fake(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(gate)


@torch.library.custom_op("hula::firefly_swiglu_bwd", mutates_args=())
def _swiglu_bwd_op(
    gate: torch.Tensor, up: torch.Tensor, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().swiglu_bwd(gate, up, dout)
    return out[0], out[1]


@_swiglu_bwd_op.register_fake
def _swiglu_bwd_fake(
    gate: torch.Tensor, up: torch.Tensor, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(gate), torch.empty_like(up)


def _swiglu_setup(ctx, inputs, output):
    gate, up = inputs
    del output
    ctx.save_for_backward(gate, up)


def _swiglu_backward(ctx, dout):
    gate, up = ctx.saved_tensors
    if not ctx.needs_input_grad[0] and not ctx.needs_input_grad[1]:
        return None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dg, du = _swiglu_bwd_op(gate, up, dout.to(gate.dtype))
    return (dg if ctx.needs_input_grad[0] else None), (du if ctx.needs_input_grad[1] else None)


_swiglu_fwd_op.register_autograd(_swiglu_backward, setup_context=_swiglu_setup)


def firefly_swiglu_custom(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if (
        not gate.is_cuda
        or gate.dtype != up.dtype
        or gate.dtype not in (torch.float32, torch.bfloat16)
    ):
        return firefly_swiglu_torch(gate, up)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _swiglu_fwd_op(gate, up)
