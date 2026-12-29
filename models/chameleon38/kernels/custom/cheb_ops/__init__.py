"""Blackwell (sm_120) CUDA bindings and torch.compile-clean custom_ops for Chameleon-38M."""

from __future__ import annotations

from pathlib import Path

import torch

from models.chameleon38.kernels.torch_ops import (
    chameleon_cheb_synth_torch,
    chameleon_lane_combine_rmsnorm_torch,
    chameleon_mhc_prep_torch,
    chameleon_ode_lerp_torch,
    chameleon_ortho_loss_torch,
    chameleon_qnorm_partial_rope_torch,
    chameleon_swiglu_torch,
)
from shared.kernels.cuda_loader import load_cuda_extension

_SRC = str(Path(__file__).resolve().parent / "cheb_ops.cu")


def _ext():
    return load_cuda_extension("hula_chameleon38_cheb_ops", (_SRC,))


# ============================================================================
# Op 1: chameleon_cheb_synth
# ============================================================================

@torch.library.custom_op("hula::chameleon_cheb_synth_fwd", mutates_args=())
def _cheb_synth_fwd_op(coeffs: torch.Tensor, w_basis: torch.Tensor, out_bf16: bool) -> torch.Tensor:
    return _ext().cheb_synth_fwd(coeffs, w_basis, out_bf16)


@_cheb_synth_fwd_op.register_fake
def _cheb_synth_fwd_fake(coeffs: torch.Tensor, w_basis: torch.Tensor, out_bf16: bool) -> torch.Tensor:
    dt = torch.bfloat16 if out_bf16 else torch.float32
    return torch.empty((coeffs.shape[0], w_basis.shape[1], w_basis.shape[2]), device=w_basis.device, dtype=dt)


@torch.library.custom_op("hula::chameleon_cheb_synth_bwd", mutates_args=())
def _cheb_synth_bwd_op(
    d_w_out: torch.Tensor,
    coeffs: torch.Tensor,
    w_basis: torch.Tensor,
    need_dc: bool,
    need_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().cheb_synth_bwd(d_w_out, coeffs, w_basis, need_dc, need_dw)
    return out[0], out[1]


@_cheb_synth_bwd_op.register_fake
def _cheb_synth_bwd_fake(
    d_w_out: torch.Tensor,
    coeffs: torch.Tensor,
    w_basis: torch.Tensor,
    need_dc: bool,
    need_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    dc = torch.empty_like(coeffs, dtype=torch.float32)
    dw = torch.empty_like(w_basis) if need_dw else torch.empty((0,), device=w_basis.device, dtype=w_basis.dtype)
    return dc, dw


def _cheb_synth_setup(ctx, inputs, output):
    coeffs, w_basis, _out_bf16 = inputs
    del output
    ctx.save_for_backward(coeffs, w_basis)


def _cheb_synth_backward(ctx, d_w_out):
    coeffs, w_basis = ctx.saved_tensors
    need_dc = bool(ctx.needs_input_grad[0])
    need_dw = bool(ctx.needs_input_grad[1])
    if not need_dc and not need_dw:
        return None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dc, dw = _cheb_synth_bwd_op(d_w_out, coeffs, w_basis, need_dc, need_dw)
    return (dc.to(coeffs.dtype) if need_dc else None), (dw if need_dw else None), None


_cheb_synth_fwd_op.register_autograd(_cheb_synth_backward, setup_context=_cheb_synth_setup)


def chameleon_cheb_synth_custom(
    coeffs: torch.Tensor,
    w_basis: torch.Tensor,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    target_dtype = w_basis.dtype if out_dtype is None else out_dtype
    if (
        not w_basis.is_cuda
        or w_basis.ndim != 3
        or w_basis.shape[0] > 16
        or w_basis.dtype not in (torch.float32, torch.bfloat16)
        or target_dtype not in (torch.float32, torch.bfloat16)
    ):
        return chameleon_cheb_synth_torch(coeffs, w_basis, out_dtype=target_dtype)

    squeeze = coeffs.ndim == 1
    c2 = coeffs.unsqueeze(0) if squeeze else coeffs
    if c2.shape[0] * c2.shape[1] > 1024:
        return chameleon_cheb_synth_torch(coeffs, w_basis, out_dtype=target_dtype)
    c2_f = c2.float()
    with torch.amp.autocast(device_type="cuda", enabled=False):
        out = _cheb_synth_fwd_op(c2_f, w_basis, target_dtype == torch.bfloat16)
    return out.squeeze(0) if squeeze else out


# ============================================================================
# Op 2: chameleon_mhc_prep
# ============================================================================

@torch.library.custom_op("hula::chameleon_mhc_prep_fwd", mutates_args=())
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
    rstd_l = torch.empty((n, 4), device=lanes.device, dtype=torch.float32) if need_saved else torch.empty((0,), device=lanes.device, dtype=torch.float32)
    rstd_d = torch.empty((n,), device=lanes.device, dtype=torch.float32) if need_saved else torch.empty((0,), device=lanes.device, dtype=torch.float32)
    return torch.empty_like(lanes), torch.empty_like(h_sync), rstd_l, rstd_d


@torch.library.custom_op("hula::chameleon_mhc_prep_bwd", mutates_args=())
def _mhc_prep_bwd_op(
    lanes: torch.Tensor,
    h_sync: torch.Tensor,
    rstd_lanes: torch.Tensor,
    rstd_delta: torch.Tensor,
    d_rms_lanes: torch.Tensor,
    d_rms_delta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().mhc_prep_bwd(lanes, h_sync, rstd_lanes, rstd_delta, d_rms_lanes, d_rms_delta)
    return out[0], out[1]


@_mhc_prep_bwd_op.register_fake
def _mhc_prep_bwd_fake(
    lanes: torch.Tensor,
    h_sync: torch.Tensor,
    rstd_lanes: torch.Tensor,
    rstd_delta: torch.Tensor,
    d_rms_lanes: torch.Tensor,
    d_rms_delta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(lanes), torch.empty_like(h_sync)


def _mhc_prep_setup(ctx, inputs, output):
    lanes, h_sync, _eps, _need_saved = inputs
    _rms_l, _rms_d, rstd_l, rstd_d = output
    ctx.save_for_backward(lanes, h_sync, rstd_l, rstd_d)


def _mhc_prep_backward(ctx, d_rms_l, d_rms_d, *_unused):
    lanes, h_sync, rstd_l, rstd_d = ctx.saved_tensors
    if d_rms_l is None:
        d_rms_l = torch.zeros_like(lanes)
    if d_rms_d is None:
        d_rms_d = torch.zeros_like(h_sync)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        d_lanes, d_h_sync = _mhc_prep_bwd_op(lanes, h_sync, rstd_l, rstd_d, d_rms_l, d_rms_d)
    return d_lanes, d_h_sync, None, None


_mhc_prep_fwd_op.register_autograd(_mhc_prep_backward, setup_context=_mhc_prep_setup)


def chameleon_mhc_prep_custom(
    lanes: torch.Tensor, h_sync: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        not lanes.is_cuda
        or lanes.shape[-2] != 4
        or (lanes.shape[-1] % 4 != 0)
        or lanes.dtype not in (torch.float32, torch.bfloat16)
        or lanes.dtype != h_sync.dtype
    ):
        return chameleon_mhc_prep_torch(lanes, h_sync, eps=eps)
    lead = lanes.shape[:-2]
    d = lanes.shape[-1]
    n = lanes.numel() // (4 * d)
    l3 = lanes.reshape(n, 4, d)
    h2 = h_sync.reshape(n, d)
    need_saved = bool(torch.is_grad_enabled() and (lanes.requires_grad or h_sync.requires_grad))
    with torch.amp.autocast(device_type="cuda", enabled=False):
        rms_l, rms_d, _, _ = _mhc_prep_fwd_op(l3, h2, float(eps), need_saved)
    return rms_l.view(*lead, 4, d), rms_d.view(*lead, d)


# ============================================================================
# Op 3: chameleon_lane_combine_rmsnorm
# ============================================================================

@torch.library.custom_op("hula::chameleon_lane_combine_rmsnorm_fwd", mutates_args=())
def _lane_combine_rmsnorm_fwd_op(
    lanes: torch.Tensor, alpha: torch.Tensor, weight: torch.Tensor, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().lane_combine_rmsnorm_fwd(lanes, alpha, weight, eps, need_saved)
    return out[0], out[1]


@_lane_combine_rmsnorm_fwd_op.register_fake
def _lane_combine_rmsnorm_fwd_fake(
    lanes: torch.Tensor, alpha: torch.Tensor, weight: torch.Tensor, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    n, _, d = lanes.shape
    z = torch.empty((n, d), device=lanes.device, dtype=lanes.dtype)
    r = torch.empty((n,), device=lanes.device, dtype=torch.float32) if need_saved else torch.empty((0,), device=lanes.device, dtype=torch.float32)
    return z, r


@torch.library.custom_op("hula::chameleon_lane_combine_rmsnorm_bwd", mutates_args=())
def _lane_combine_rmsnorm_bwd_op(
    lanes: torch.Tensor,
    alpha: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    d_z_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().lane_combine_rmsnorm_bwd(lanes, alpha, weight, rstd, d_z_out)
    return out[0], out[1], out[2]


@_lane_combine_rmsnorm_bwd_op.register_fake
def _lane_combine_rmsnorm_bwd_fake(
    lanes: torch.Tensor,
    alpha: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    d_z_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(lanes),
        torch.empty_like(alpha, dtype=torch.float32),
        torch.empty_like(weight, dtype=torch.float32),
    )


def _lane_combine_setup(ctx, inputs, output):
    lanes, alpha, weight, _eps, _need_saved = inputs
    _z, rstd = output
    ctx.save_for_backward(lanes, alpha, weight, rstd)


def _lane_combine_backward(ctx, d_z, *_unused):
    lanes, alpha, weight, rstd = ctx.saved_tensors
    with torch.amp.autocast(device_type="cuda", enabled=False):
        d_lanes, d_alpha, d_weight = _lane_combine_rmsnorm_bwd_op(lanes, alpha, weight, rstd, d_z)
    return d_lanes, d_alpha.to(alpha.dtype), d_weight.to(weight.dtype), None, None


_lane_combine_rmsnorm_fwd_op.register_autograd(_lane_combine_backward, setup_context=_lane_combine_setup)


def chameleon_lane_combine_rmsnorm_custom(
    lanes: torch.Tensor, alpha: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    d = lanes.shape[-1]
    if (
        not lanes.is_cuda
        or lanes.shape[-2] != 4
        or d > 1024
        or (d % 4 != 0)
        or lanes.dtype not in (torch.float32, torch.bfloat16)
    ):
        return chameleon_lane_combine_rmsnorm_torch(lanes, alpha, weight, eps=eps)
    lead = lanes.shape[:-2]
    n = lanes.numel() // (4 * d)
    l3 = lanes.reshape(n, 4, d)
    a2 = alpha.reshape(n, 4).float()
    w1 = weight.float()
    need_saved = bool(torch.is_grad_enabled() and (lanes.requires_grad or alpha.requires_grad or weight.requires_grad))
    with torch.amp.autocast(device_type="cuda", enabled=False):
        z, _ = _lane_combine_rmsnorm_fwd_op(l3, a2, w1, float(eps), need_saved)
    return z.view(*lead, d)


# ============================================================================
# Op 4: chameleon_qnorm_partial_rope
# ============================================================================

@torch.library.custom_op("hula::chameleon_qnorm_partial_rope_fwd", mutates_args=())
def _qnorm_rope_fwd_op(
    q: torch.Tensor,
    weight: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    rotary_dim: int,
    eps: float,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().qnorm_partial_rope_fwd(q, weight, cos_t, sin_t, rotary_dim, eps, need_saved)
    return out[0], out[1]


@_qnorm_rope_fwd_op.register_fake
def _qnorm_rope_fwd_fake(
    q: torch.Tensor,
    weight: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    rotary_dim: int,
    eps: float,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, h, t, _ = q.shape
    r = torch.empty((b, h, t), device=q.device, dtype=torch.float32) if need_saved else torch.empty((0,), device=q.device, dtype=torch.float32)
    return torch.empty_like(q), r


@torch.library.custom_op("hula::chameleon_qnorm_partial_rope_bwd", mutates_args=())
def _qnorm_rope_bwd_op(
    q: torch.Tensor,
    weight: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    rstd: torch.Tensor,
    d_q_out: torch.Tensor,
    rotary_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().qnorm_partial_rope_bwd(q, weight, cos_t, sin_t, rstd, d_q_out, rotary_dim)
    return out[0], out[1]


@_qnorm_rope_bwd_op.register_fake
def _qnorm_rope_bwd_fake(
    q: torch.Tensor,
    weight: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    rstd: torch.Tensor,
    d_q_out: torch.Tensor,
    rotary_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(q), torch.empty_like(weight, dtype=torch.float32)


def _qnorm_rope_setup(ctx, inputs, output):
    q, weight, cos_t, sin_t, rotary_dim, _eps, _need_saved = inputs
    _q_out, rstd = output
    ctx.save_for_backward(q, weight, cos_t, sin_t, rstd)
    ctx.rotary_dim = int(rotary_dim)


def _qnorm_rope_backward(ctx, d_q_out, *_unused):
    q, weight, cos_t, sin_t, rstd = ctx.saved_tensors
    with torch.amp.autocast(device_type="cuda", enabled=False):
        d_q, d_weight = _qnorm_rope_bwd_op(q, weight, cos_t, sin_t, rstd, d_q_out, ctx.rotary_dim)
    return d_q, d_weight.to(weight.dtype), None, None, None, None, None


_qnorm_rope_fwd_op.register_autograd(_qnorm_rope_backward, setup_context=_qnorm_rope_setup)


def chameleon_qnorm_partial_rope_custom(
    q: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    if (
        not q.is_cuda
        or q.ndim != 4
        or q.shape[-1] > 256
        or (q.shape[-1] % 2 != 0)
        or (rotary_dim % 2 != 0)
        or q.dtype not in (torch.float32, torch.bfloat16)
    ):
        return chameleon_qnorm_partial_rope_torch(q, weight, cos, sin, rotary_dim, eps=eps)
    half_rot = rotary_dim // 2
    cos_t = cos[0, 0, :, :half_rot].float().contiguous() if half_rot > 0 else cos.new_empty((q.shape[2], 0), dtype=torch.float32)
    sin_t = sin[0, 0, :, :half_rot].float().contiguous() if half_rot > 0 else sin.new_empty((q.shape[2], 0), dtype=torch.float32)
    need_saved = bool(torch.is_grad_enabled() and (q.requires_grad or weight.requires_grad))
    with torch.amp.autocast(device_type="cuda", enabled=False):
        q_out, _ = _qnorm_rope_fwd_op(q, weight.float(), cos_t, sin_t, int(rotary_dim), float(eps), need_saved)
    return q_out


# ============================================================================
# Op 5: chameleon_swiglu
# ============================================================================

@torch.library.custom_op("hula::chameleon_swiglu_fwd", mutates_args=())
def _swiglu_fwd_op(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _ext().swiglu_fwd(gate, up)


@_swiglu_fwd_op.register_fake
def _swiglu_fwd_fake(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(gate)


@torch.library.custom_op("hula::chameleon_swiglu_bwd", mutates_args=())
def _swiglu_bwd_op(gate: torch.Tensor, up: torch.Tensor, d_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().swiglu_bwd(gate, up, d_out)
    return out[0], out[1]


@_swiglu_bwd_op.register_fake
def _swiglu_bwd_fake(gate: torch.Tensor, up: torch.Tensor, d_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(gate), torch.empty_like(up)


def _swiglu_setup(ctx, inputs, output):
    gate, up = inputs
    del output
    ctx.save_for_backward(gate, up)


def _swiglu_backward(ctx, d_out):
    gate, up = ctx.saved_tensors
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _swiglu_bwd_op(gate, up, d_out)


_swiglu_fwd_op.register_autograd(_swiglu_backward, setup_context=_swiglu_setup)


def chameleon_swiglu_custom(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if not gate.is_cuda or gate.dtype not in (torch.float32, torch.bfloat16) or gate.dtype != up.dtype:
        return chameleon_swiglu_torch(gate, up)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _swiglu_fwd_op(gate, up)


# ============================================================================
# Op 6: chameleon_ode_lerp (Zero Saved Activations!)
# ============================================================================

@torch.library.custom_op("hula::chameleon_ode_lerp_fwd", mutates_args=())
def _ode_lerp_fwd_op(a: torch.Tensor, b: torch.Tensor, dt: float) -> torch.Tensor:
    return _ext().ode_lerp_fwd(a, b, dt)


@_ode_lerp_fwd_op.register_fake
def _ode_lerp_fwd_fake(a: torch.Tensor, b: torch.Tensor, dt: float) -> torch.Tensor:
    return torch.empty_like(a)


@torch.library.custom_op("hula::chameleon_ode_lerp_bwd", mutates_args=())
def _ode_lerp_bwd_op(d_out: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().ode_lerp_bwd(d_out, dt)
    return out[0], out[1]


@_ode_lerp_bwd_op.register_fake
def _ode_lerp_bwd_fake(d_out: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(d_out), torch.empty_like(d_out)


def _ode_lerp_setup(ctx, inputs, output):
    _a, _b, dt = inputs
    del output
    ctx.dt = float(dt)


def _ode_lerp_backward(ctx, d_out):
    with torch.amp.autocast(device_type="cuda", enabled=False):
        d_a, d_b = _ode_lerp_bwd_op(d_out, ctx.dt)
    return d_a, d_b, None


_ode_lerp_fwd_op.register_autograd(_ode_lerp_backward, setup_context=_ode_lerp_setup)


def chameleon_ode_lerp_custom(a: torch.Tensor, b: torch.Tensor, dt: float) -> torch.Tensor:
    if dt == 1.0:
        return b
    if dt == 0.0:
        return a
    if not a.is_cuda or a.dtype not in (torch.float32, torch.bfloat16) or a.dtype != b.dtype:
        return chameleon_ode_lerp_torch(a, b, dt)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _ode_lerp_fwd_op(a, b, float(dt))


# ============================================================================
# Op 7: chameleon_ortho_loss
# ============================================================================

@torch.library.custom_op("hula::chameleon_ortho_loss_fwd", mutates_args=())
def _ortho_loss_fwd_op(w_basis: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().ortho_loss_fwd(w_basis, eps)
    return out[0], out[1]


@_ortho_loss_fwd_op.register_fake
def _ortho_loss_fwd_fake(w_basis: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    k = w_basis.shape[0]
    return (
        torch.empty((), device=w_basis.device, dtype=torch.float32),
        torch.empty((k, k), device=w_basis.device, dtype=torch.float32),
    )


@torch.library.custom_op("hula::chameleon_ortho_loss_bwd", mutates_args=())
def _ortho_loss_bwd_op(
    w_basis: torch.Tensor, gram: torch.Tensor, d_loss: torch.Tensor, eps: float
) -> torch.Tensor:
    return _ext().ortho_loss_bwd(w_basis, gram, d_loss, eps)


@_ortho_loss_bwd_op.register_fake
def _ortho_loss_bwd_fake(
    w_basis: torch.Tensor, gram: torch.Tensor, d_loss: torch.Tensor, eps: float
) -> torch.Tensor:
    return torch.empty_like(w_basis)


def _ortho_setup(ctx, inputs, output):
    w_basis, eps = inputs
    _loss, gram = output
    ctx.save_for_backward(w_basis, gram)
    ctx.eps = float(eps)


def _ortho_backward(ctx, d_loss, _d_gram):
    w_basis, gram = ctx.saved_tensors
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dw = _ortho_loss_bwd_op(w_basis, gram, d_loss, ctx.eps)
    return dw, None


_ortho_loss_fwd_op.register_autograd(_ortho_backward, setup_context=_ortho_setup)


def chameleon_ortho_loss_custom(w_basis: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if (
        not w_basis.is_cuda
        or w_basis.ndim != 3
        or w_basis.shape[0] > 16
        or w_basis.dtype not in (torch.float32, torch.bfloat16)
    ):
        return chameleon_ortho_loss_torch(w_basis, eps=eps)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        loss, _ = _ortho_loss_fwd_op(w_basis, float(eps))
    return loss
