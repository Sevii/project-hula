"""Blackwell (sm_120) CUDA bindings and torch.compile-clean custom_ops for Weaver-29M."""

from __future__ import annotations

from pathlib import Path

import torch

from models.weaver29.kernels.torch_ops import (
    weaver_fsq_quant_torch,
    weaver_lane_pool_torch,
    weaver_lane_scatter_add_torch,
    weaver_rms_free_torch,
    weaver_swiglu_torch,
    weaver_tape_attn_torch,
)
from shared.kernels.cuda_loader import load_cuda_extension

_SRC = str(Path(__file__).resolve().parent / "tape_ops.cu")


def _ext():
    return load_cuda_extension("hula_weaver29_tape_ops", (_SRC,))


# ============================================================================
# Op 1: weaver_tape_attn (1-query x C-key Micro-Tape cross-attention)
# ============================================================================

@torch.library.custom_op("hula::weaver_tape_attn_fwd", mutates_args=())
def _tape_attn_fwd_op(
    q: torch.Tensor, k_tape: torch.Tensor, v_tape: torch.Tensor, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().tape_attn_fwd(q, k_tape, v_tape, need_saved)
    return out[0], out[1]


@_tape_attn_fwd_op.register_fake
def _tape_attn_fwd_fake(
    q: torch.Tensor, k_tape: torch.Tensor, v_tape: torch.Tensor, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    del v_tape
    nh = q.shape[0]
    c_len = k_tape.shape[1]
    opts = dict(device=q.device, dtype=torch.float32)
    probs = torch.empty((nh, c_len), **opts) if need_saved else torch.empty((0,), **opts)
    return torch.empty_like(q), probs


@torch.library.custom_op("hula::weaver_tape_attn_bwd", mutates_args=())
def _tape_attn_bwd_op(
    q: torch.Tensor,
    k_tape: torch.Tensor,
    v_tape: torch.Tensor,
    probs: torch.Tensor,
    dout: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().tape_attn_bwd(q, k_tape, v_tape, probs, dout)
    return out[0], out[1], out[2]


@_tape_attn_bwd_op.register_fake
def _tape_attn_bwd_fake(
    q: torch.Tensor,
    k_tape: torch.Tensor,
    v_tape: torch.Tensor,
    probs: torch.Tensor,
    dout: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del probs, dout
    return torch.empty_like(q), torch.empty_like(k_tape), torch.empty_like(v_tape)


def _tape_attn_setup(ctx, inputs, output):
    q, k_tape, v_tape, _need_saved = inputs
    _out, probs = output
    ctx.save_for_backward(q, k_tape, v_tape, probs)


def _tape_attn_backward(ctx, dout, _gprobs):
    q, k_tape, v_tape, probs = ctx.saved_tensors
    if not any(ctx.needs_input_grad[:3]):
        return None, None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dq, dk, dv = _tape_attn_bwd_op(q, k_tape, v_tape, probs, dout.to(q.dtype))
    return (
        dq if ctx.needs_input_grad[0] else None,
        dk if ctx.needs_input_grad[1] else None,
        dv if ctx.needs_input_grad[2] else None,
        None,
    )


_tape_attn_fwd_op.register_autograd(_tape_attn_backward, setup_context=_tape_attn_setup)


def weaver_tape_attn_custom(
    q: torch.Tensor, k_tape: torch.Tensor, v_tape: torch.Tensor
) -> torch.Tensor:
    if (
        not q.is_cuda
        or q.ndim < 2
        or k_tape.ndim != q.ndim + 1
        or v_tape.shape != k_tape.shape
        or q.shape[-1] != 64
        or k_tape.shape[-1] != 64
        or k_tape.shape[-2] < 1
        or k_tape.shape[-2] > 64
        or q.dtype not in (torch.float32, torch.bfloat16)
        or k_tape.dtype not in (torch.float32, torch.bfloat16)
        or v_tape.dtype not in (torch.float32, torch.bfloat16)
    ):
        return weaver_tape_attn_torch(q, k_tape, v_tape)
    lead = q.shape[:-2]
    h, dh = q.shape[-2:]
    c_len = k_tape.shape[-2]
    nh = q.numel() // dh
    q2 = q.reshape(nh, dh)
    k3 = k_tape.to(q.dtype).reshape(nh, c_len, dh)
    v3 = v_tape.to(q.dtype).reshape(nh, c_len, dh)
    need_saved = torch.is_grad_enabled() and (q2.requires_grad or k3.requires_grad or v3.requires_grad)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        out, _ = _tape_attn_fwd_op(q2, k3, v3, need_saved)
    return out.reshape(*lead, h, dh)


# ============================================================================
# Op 2: weaver_fsq_quant (Fused 4-level FSQ scale/shift + tanh + round STE)
# ============================================================================

@torch.library.custom_op("hula::weaver_fsq_quant_fwd", mutates_args=())
def _fsq_quant_fwd_op(
    z_lin: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, mode_id: int, out_bf16: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().fsq_quant_fwd(z_lin, scale, shift, mode_id, out_bf16)
    return out[0], out[1]


@_fsq_quant_fwd_op.register_fake
def _fsq_quant_fwd_fake(
    z_lin: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, mode_id: int, out_bf16: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    del scale, shift, mode_id
    dt = torch.bfloat16 if out_bf16 else torch.float32
    return torch.empty_like(z_lin, dtype=dt), torch.empty_like(z_lin, dtype=torch.float32)


@torch.library.custom_op("hula::weaver_fsq_quant_bwd", mutates_args=())
def _fsq_quant_bwd_op(
    z_lin: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, gz: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().fsq_quant_bwd(z_lin, scale, shift, gz)
    return out[0], out[1], out[2]


@_fsq_quant_bwd_op.register_fake
def _fsq_quant_bwd_fake(
    z_lin: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, gz: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del gz
    return (
        torch.empty_like(z_lin),
        torch.empty_like(scale, dtype=torch.float32),
        torch.empty_like(shift, dtype=torch.float32),
    )


def _fsq_quant_setup(ctx, inputs, output):
    z_lin, scale, shift, _mode_id, _out_bf16 = inputs
    del output
    ctx.sc_dtype = scale.dtype
    ctx.sh_dtype = shift.dtype
    ctx.save_for_backward(z_lin, scale, shift)


def _fsq_quant_backward(ctx, gz_fsq, _gz_snap):
    z_lin, scale, shift = ctx.saved_tensors
    if gz_fsq is None or not any(ctx.needs_input_grad[:3]):
        return None, None, None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dz, dsc, dsh = _fsq_quant_bwd_op(z_lin, scale, shift, gz_fsq)
    return (
        dz if ctx.needs_input_grad[0] else None,
        dsc.to(ctx.sc_dtype) if ctx.needs_input_grad[1] else None,
        dsh.to(ctx.sh_dtype) if ctx.needs_input_grad[2] else None,
        None,
        None,
    )


_fsq_quant_fwd_op.register_autograd(_fsq_quant_backward, setup_context=_fsq_quant_setup)


def weaver_fsq_quant_custom(
    z_lin: torch.Tensor,
    fsq_scale: torch.Tensor,
    fsq_shift: torch.Tensor,
    mode_id: int = 0,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    target = z_lin.dtype if out_dtype is None else out_dtype
    f_dim = z_lin.shape[-1] if z_lin.ndim >= 1 else 0
    if (
        not z_lin.is_cuda
        or f_dim < 1
        or f_dim > 128
        or z_lin.dtype not in (torch.float32, torch.bfloat16)
        or target not in (torch.float32, torch.bfloat16)
    ):
        return weaver_fsq_quant_torch(z_lin, fsq_scale, fsq_shift, mode_id=mode_id, out_dtype=target)
    lead = z_lin.shape[:-1]
    n = z_lin.numel() // f_dim
    with torch.amp.autocast(device_type="cuda", enabled=False):
        z_fsq, z_snap = _fsq_quant_fwd_op(
            z_lin.reshape(n, f_dim),
            fsq_scale,
            fsq_shift,
            int(mode_id),
            target == torch.bfloat16,
        )
    return z_fsq.reshape(*lead, f_dim), z_snap.detach().reshape(*lead, f_dim)


# ============================================================================
# Op 3: weaver_lane_pool
# ============================================================================

@torch.library.custom_op("hula::weaver_lane_pool_fwd", mutates_args=())
def _lane_pool_fwd_op(
    lanes: torch.Tensor, w_ro: torch.Tensor, b_ro: torch.Tensor, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().lane_pool_fwd(lanes, w_ro, b_ro, eps, need_saved)
    return out[0], out[1], out[2]


@_lane_pool_fwd_op.register_fake
def _lane_pool_fwd_fake(
    lanes: torch.Tensor, w_ro: torch.Tensor, b_ro: torch.Tensor, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del w_ro, b_ro, eps
    n, _, d = lanes.shape
    opts = dict(device=lanes.device, dtype=torch.float32)
    rstd = torch.empty((n, 4), **opts) if need_saved else torch.empty((0,), **opts)
    wout = torch.empty((n, 4), **opts) if need_saved else torch.empty((0,), **opts)
    return torch.empty((n, d), device=lanes.device, dtype=lanes.dtype), rstd, wout


@torch.library.custom_op("hula::weaver_lane_pool_bwd", mutates_args=())
def _lane_pool_bwd_op(
    lanes: torch.Tensor, w_ro: torch.Tensor, rstd: torch.Tensor, w_out: torch.Tensor, d_pooled: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().lane_pool_bwd(lanes, w_ro, rstd, w_out, d_pooled)
    return out[0], out[1], out[2]


@_lane_pool_bwd_op.register_fake
def _lane_pool_bwd_fake(
    lanes: torch.Tensor, w_ro: torch.Tensor, rstd: torch.Tensor, w_out: torch.Tensor, d_pooled: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del rstd, w_out, d_pooled
    return (
        torch.empty_like(lanes),
        torch.empty_like(w_ro, dtype=torch.float32),
        torch.empty((4,), device=lanes.device, dtype=torch.float32),
    )


def _lane_pool_setup(ctx, inputs, output):
    lanes, w_ro, b_ro, _eps, _need_saved = inputs
    _pooled, rstd, wout = output
    ctx.w_dtype = w_ro.dtype
    ctx.b_dtype = b_ro.dtype
    ctx.save_for_backward(lanes, w_ro, rstd, wout)


def _lane_pool_backward(ctx, d_pooled, _gr, _gw):
    lanes, w_ro, rstd, wout = ctx.saved_tensors
    if not any(ctx.needs_input_grad[:3]):
        return None, None, None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dl, dw, db = _lane_pool_bwd_op(lanes, w_ro, rstd, wout, d_pooled.to(lanes.dtype))
    return (
        dl if ctx.needs_input_grad[0] else None,
        dw.to(ctx.w_dtype) if ctx.needs_input_grad[1] else None,
        db.to(ctx.b_dtype) if ctx.needs_input_grad[2] else None,
        None,
        None,
    )


_lane_pool_fwd_op.register_autograd(_lane_pool_backward, setup_context=_lane_pool_setup)


def weaver_lane_pool_custom(
    lanes: torch.Tensor, w_ro: torch.Tensor, b_ro: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    if (
        not lanes.is_cuda
        or lanes.ndim < 2
        or lanes.shape[-2] != 4
        or lanes.shape[-1] % 2 != 0
        or lanes.dtype not in (torch.float32, torch.bfloat16)
    ):
        return weaver_lane_pool_torch(lanes, w_ro, b_ro, eps=eps)
    lead = lanes.shape[:-2]
    d = lanes.shape[-1]
    n = lanes.numel() // (4 * d)
    l3 = lanes.reshape(n, 4, d)
    need_saved = torch.is_grad_enabled() and (l3.requires_grad or w_ro.requires_grad or b_ro.requires_grad)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        pooled, _, _ = _lane_pool_fwd_op(l3, w_ro, b_ro, float(eps), need_saved)
    return pooled.reshape(*lead, d)


# ============================================================================
# Op 4: weaver_lane_scatter_add
# ============================================================================

@torch.library.custom_op("hula::weaver_lane_scatter_add_fwd", mutates_args=())
def _lane_scatter_fwd_op(
    lanes: torch.Tensor,
    ctx_sym: torch.Tensor,
    u_sym: torch.Tensor,
    w_wr: torch.Tensor,
    b_wr: torch.Tensor,
    eps: float,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().lane_scatter_add_fwd(lanes, ctx_sym, u_sym, w_wr, b_wr, eps, need_saved)
    return out[0], out[1], out[2]


@_lane_scatter_fwd_op.register_fake
def _lane_scatter_fwd_fake(
    lanes: torch.Tensor,
    ctx_sym: torch.Tensor,
    u_sym: torch.Tensor,
    w_wr: torch.Tensor,
    b_wr: torch.Tensor,
    eps: float,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del ctx_sym, u_sym, w_wr, b_wr, eps
    n = lanes.shape[0]
    opts = dict(device=lanes.device, dtype=torch.float32)
    rstd = torch.empty((n,), **opts) if need_saved else torch.empty((0,), **opts)
    wl = torch.empty((n, 4), **opts) if need_saved else torch.empty((0,), **opts)
    return torch.empty_like(lanes), rstd, wl


@torch.library.custom_op("hula::weaver_lane_scatter_add_bwd", mutates_args=())
def _lane_scatter_bwd_op(
    ctx_sym: torch.Tensor,
    u_sym: torch.Tensor,
    w_wr: torch.Tensor,
    rstd: torch.Tensor,
    w_lane: torch.Tensor,
    dout: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().lane_scatter_add_bwd(ctx_sym, u_sym, w_wr, rstd, w_lane, dout)
    return out[0], out[1], out[2], out[3]


@_lane_scatter_bwd_op.register_fake
def _lane_scatter_bwd_fake(
    ctx_sym: torch.Tensor,
    u_sym: torch.Tensor,
    w_wr: torch.Tensor,
    rstd: torch.Tensor,
    w_lane: torch.Tensor,
    dout: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del rstd, w_lane, dout
    return (
        torch.empty_like(ctx_sym),
        torch.empty_like(u_sym),
        torch.empty_like(w_wr, dtype=torch.float32),
        torch.empty((4,), device=ctx_sym.device, dtype=torch.float32),
    )


def _lane_scatter_setup(ctx, inputs, output):
    lanes, ctx_sym, u_sym, w_wr, b_wr, _eps, _need_saved = inputs
    _out, rstd, wl = output
    ctx.l_dtype = lanes.dtype
    ctx.w_dtype = w_wr.dtype
    ctx.b_dtype = b_wr.dtype
    ctx.save_for_backward(ctx_sym, u_sym, w_wr, rstd, wl)


def _lane_scatter_backward(ctx, dout, _gr, _gwl):
    ctx_sym, u_sym, w_wr, rstd, wl = ctx.saved_tensors
    dl = dout.to(ctx.l_dtype) if ctx.needs_input_grad[0] else None
    need_rest = any(ctx.needs_input_grad[1:5])
    if not need_rest:
        return dl, None, None, None, None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dh, du, dw, db = _lane_scatter_bwd_op(ctx_sym, u_sym, w_wr, rstd, wl, dout.to(ctx_sym.dtype))
    return (
        dl,
        dh if ctx.needs_input_grad[1] else None,
        du if ctx.needs_input_grad[2] else None,
        dw.to(ctx.w_dtype) if ctx.needs_input_grad[3] else None,
        db.to(ctx.b_dtype) if ctx.needs_input_grad[4] else None,
        None,
        None,
    )


_lane_scatter_fwd_op.register_autograd(_lane_scatter_backward, setup_context=_lane_scatter_setup)


def weaver_lane_scatter_add_custom(
    lanes: torch.Tensor,
    ctx_sym: torch.Tensor,
    u_sym: torch.Tensor,
    w_write: torch.Tensor,
    b_write: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    if (
        not lanes.is_cuda
        or lanes.ndim < 2
        or lanes.shape[-2] != 4
        or lanes.shape[-1] % 2 != 0
        or lanes.dtype not in (torch.float32, torch.bfloat16)
    ):
        return weaver_lane_scatter_add_torch(lanes, ctx_sym, u_sym, w_write, b_write, eps=eps)
    lead = lanes.shape[:-2]
    d = lanes.shape[-1]
    n = lanes.numel() // (4 * d)
    l3 = lanes.reshape(n, 4, d)
    h2 = ctx_sym.to(lanes.dtype).reshape(n, d)
    u2 = u_sym.to(lanes.dtype).reshape(n, d)
    need_saved = torch.is_grad_enabled() and any(
        t.requires_grad for t in (l3, h2, u2, w_write, b_write)
    )
    with torch.amp.autocast(device_type="cuda", enabled=False):
        out, _, _ = _lane_scatter_fwd_op(l3, h2, u2, w_write, b_write, float(eps), need_saved)
    return out.reshape(*lead, 4, d)


# ============================================================================
# Op 5: weaver_rms_free
# ============================================================================

@torch.library.custom_op("hula::weaver_rms_free_fwd", mutates_args=())
def _rms_free_fwd_op(
    x: torch.Tensor, eps: float, out_bf16: bool, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().rms_free_fwd(x, eps, out_bf16, need_saved)
    return out[0], out[1]


@_rms_free_fwd_op.register_fake
def _rms_free_fwd_fake(
    x: torch.Tensor, eps: float, out_bf16: bool, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    del eps
    dt = torch.bfloat16 if out_bf16 else torch.float32
    rstd = (
        torch.empty((x.shape[0],), device=x.device, dtype=torch.float32)
        if need_saved
        else torch.empty((0,), device=x.device, dtype=torch.float32)
    )
    return torch.empty_like(x, dtype=dt), rstd


@torch.library.custom_op("hula::weaver_rms_free_bwd", mutates_args=())
def _rms_free_bwd_op(x: torch.Tensor, dy: torch.Tensor, rstd: torch.Tensor) -> torch.Tensor:
    return _ext().rms_free_bwd(x, dy, rstd)


@_rms_free_bwd_op.register_fake
def _rms_free_bwd_fake(x: torch.Tensor, dy: torch.Tensor, rstd: torch.Tensor) -> torch.Tensor:
    del dy, rstd
    return torch.empty_like(x)


def _rms_free_setup(ctx, inputs, output):
    x, _eps, _out_bf16, _need_saved = inputs
    _y, rstd = output
    ctx.save_for_backward(x, rstd)


def _rms_free_backward(ctx, dy, _gr):
    x, rstd = ctx.saved_tensors
    if not ctx.needs_input_grad[0]:
        return None, None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dx = _rms_free_bwd_op(x, dy, rstd)
    return dx, None, None, None


_rms_free_fwd_op.register_autograd(_rms_free_backward, setup_context=_rms_free_setup)


def weaver_rms_free_custom(
    x: torch.Tensor, eps: float = 1e-6, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    target = x.dtype if out_dtype is None else out_dtype
    if (
        not x.is_cuda
        or x.shape[-1] % 2 != 0
        or x.dtype not in (torch.float32, torch.bfloat16)
        or target not in (torch.float32, torch.bfloat16)
    ):
        return weaver_rms_free_torch(x, eps=eps, out_dtype=target)
    orig_shape = x.shape
    d = orig_shape[-1]
    n = x.numel() // d
    need_saved = torch.is_grad_enabled() and x.requires_grad
    with torch.amp.autocast(device_type="cuda", enabled=False):
        y, _ = _rms_free_fwd_op(x.reshape(n, d), float(eps), target == torch.bfloat16, need_saved)
    return y.reshape(orig_shape)


# ============================================================================
# Op 6: weaver_swiglu
# ============================================================================

@torch.library.custom_op("hula::weaver_swiglu_fwd", mutates_args=())
def _swiglu_fwd_op(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _ext().swiglu_fwd(gate, up)


@_swiglu_fwd_op.register_fake
def _swiglu_fwd_fake(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    del up
    return torch.empty_like(gate)


@torch.library.custom_op("hula::weaver_swiglu_bwd", mutates_args=())
def _swiglu_bwd_op(gate: torch.Tensor, up: torch.Tensor, dout: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().swiglu_bwd(gate, up, dout)
    return out[0], out[1]


@_swiglu_bwd_op.register_fake
def _swiglu_bwd_fake(gate: torch.Tensor, up: torch.Tensor, dout: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    del dout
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


def weaver_swiglu_custom(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if (
        not gate.is_cuda
        or gate.dtype != up.dtype
        or gate.dtype not in (torch.float32, torch.bfloat16)
        or (gate.dtype == torch.bfloat16 and gate.numel() % 2 != 0)
    ):
        return weaver_swiglu_torch(gate, up)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _swiglu_fwd_op(gate, up)
