"""Blackwell (sm_120) CUDA bindings and torch.compile-clean custom_ops for Portia-28M."""

from __future__ import annotations

from pathlib import Path

import torch

from models.portia28.kernels.torch_ops import (
    portia_canvas_attn_torch,
    portia_canvas_norm_diff_cat_torch,
    portia_lane_broadcast_add_torch,
    portia_lane_pool_torch,
    portia_mhc_read_norm_torch,
    portia_q_norm_rope_torch,
    portia_swiglu_torch,
)
from shared.kernels.cuda_loader import load_cuda_extension

_SRC = str(Path(__file__).resolve().parent / "canvas_ops.cu")


def _ext():
    return load_cuda_extension("hula_portia28_canvas_ops", (_SRC,))


# ============================================================================
# Op 1: portia_canvas_attn
# ============================================================================

@torch.library.custom_op("hula::portia_canvas_attn_fwd", mutates_args=())
def _canvas_attn_fwd_op(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    b_rel: torch.Tensor,
    eps: float,
    mode_id: int,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().canvas_attn_fwd(q_proj, k_proj, v_proj, qw, kw, b_rel, eps, mode_id, need_saved)
    return out[0], out[1], out[2], out[3]


@_canvas_attn_fwd_op.register_fake
def _canvas_attn_fwd_fake(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    b_rel: torch.Tensor,
    eps: float,
    mode_id: int,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del k_proj, v_proj, qw, kw, b_rel, eps, mode_id
    mh = q_proj.shape[0] * q_proj.shape[2]
    opts = dict(device=q_proj.device, dtype=torch.float32)
    probs = torch.empty((mh, 8, 8), **opts) if need_saved else torch.empty((0,), **opts)
    qr = torch.empty((mh, 8), **opts) if need_saved else torch.empty((0,), **opts)
    kr = torch.empty((mh, 8), **opts) if need_saved else torch.empty((0,), **opts)
    return torch.empty_like(q_proj), probs, qr, kr


@torch.library.custom_op("hula::portia_canvas_attn_bwd", mutates_args=())
def _canvas_attn_bwd_op(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    probs: torch.Tensor,
    q_rstd: torch.Tensor,
    k_rstd: torch.Tensor,
    dout: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().canvas_attn_bwd(q_proj, k_proj, v_proj, qw, kw, probs, q_rstd, k_rstd, dout)
    return out[0], out[1], out[2], out[3], out[4], out[5]


@_canvas_attn_bwd_op.register_fake
def _canvas_attn_bwd_fake(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    probs: torch.Tensor,
    q_rstd: torch.Tensor,
    k_rstd: torch.Tensor,
    dout: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del probs, q_rstd, k_rstd, dout
    opts = dict(device=q_proj.device, dtype=torch.float32)
    return (
        torch.empty_like(q_proj),
        torch.empty_like(k_proj),
        torch.empty_like(v_proj),
        torch.empty_like(qw, dtype=torch.float32),
        torch.empty_like(kw, dtype=torch.float32),
        torch.empty((8, 8), **opts),
    )


def _canvas_attn_setup(ctx, inputs, output):
    q_proj, k_proj, v_proj, qw, kw, b_rel, _eps, _mode_id, _need_saved = inputs
    _out, probs, qr, kr = output
    ctx.qw_dtype = qw.dtype
    ctx.kw_dtype = kw.dtype
    ctx.br_dtype = b_rel.dtype
    ctx.save_for_backward(q_proj, k_proj, v_proj, qw, kw, probs, qr, kr)


def _canvas_attn_backward(ctx, dout, _gp, _gqr, _gkr):
    q_proj, k_proj, v_proj, qw, kw, probs, qr, kr = ctx.saved_tensors
    if not any(ctx.needs_input_grad[:6]):
        return None, None, None, None, None, None, None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dq, dk, dv, dqw, dkw, dbr = _canvas_attn_bwd_op(
            q_proj, k_proj, v_proj, qw, kw, probs, qr, kr, dout.to(q_proj.dtype)
        )
    return (
        dq if ctx.needs_input_grad[0] else None,
        dk if ctx.needs_input_grad[1] else None,
        dv if ctx.needs_input_grad[2] else None,
        dqw.to(ctx.qw_dtype) if ctx.needs_input_grad[3] else None,
        dkw.to(ctx.kw_dtype) if ctx.needs_input_grad[4] else None,
        dbr.to(ctx.br_dtype) if ctx.needs_input_grad[5] else None,
        None,
        None,
        None,
    )


_canvas_attn_fwd_op.register_autograd(_canvas_attn_backward, setup_context=_canvas_attn_setup)


def portia_canvas_attn_custom(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    b_rel: torch.Tensor,
    eps: float = 1e-6,
    mode_id: int = 0,
) -> torch.Tensor:
    if (
        not q_proj.is_cuda
        or q_proj.ndim != 4
        or q_proj.shape[1] != 8
        or q_proj.shape[3] != 64
        or k_proj.shape != q_proj.shape
        or v_proj.shape != q_proj.shape
        or b_rel.shape != (8, 8)
        or q_proj.dtype not in (torch.float32, torch.bfloat16)
    ):
        return portia_canvas_attn_torch(
            q_proj, k_proj, v_proj, q_norm_w, k_norm_w, b_rel, eps=eps, mode_id=mode_id
        )
    need_saved = torch.is_grad_enabled() and any(
        t.requires_grad for t in (q_proj, k_proj, v_proj, q_norm_w, k_norm_w, b_rel)
    )
    with torch.amp.autocast(device_type="cuda", enabled=False):
        out, _, _, _ = _canvas_attn_fwd_op(
            q_proj,
            k_proj.to(q_proj.dtype),
            v_proj.to(q_proj.dtype),
            q_norm_w,
            k_norm_w,
            b_rel,
            float(eps),
            int(mode_id),
            need_saved,
        )
    return out


# ============================================================================
# Op 2: portia_canvas_norm_diff_cat
# ============================================================================

@torch.library.custom_op("hula::portia_canvas_norm_diff_cat_fwd", mutates_args=())
def _canvas_norm_diff_fwd_op(
    p_blk: torch.Tensor,
    wo_out: torch.Tensor,
    w_ffn: torch.Tensor,
    eps: float,
    mode_id: int,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().canvas_norm_diff_cat_fwd(p_blk, wo_out, w_ffn, eps, mode_id, need_saved)
    return out[0], out[1], out[2], out[3]


@_canvas_norm_diff_fwd_op.register_fake
def _canvas_norm_diff_fwd_fake(
    p_blk: torch.Tensor,
    wo_out: torch.Tensor,
    w_ffn: torch.Tensor,
    eps: float,
    mode_id: int,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del wo_out, w_ffn, eps, mode_id
    m, w, d = p_blk.shape
    opts = dict(device=p_blk.device, dtype=torch.float32)
    rn = torch.empty((m, w), **opts) if need_saved else torch.empty((0,), **opts)
    rd = torch.empty((m, w), **opts) if need_saved else torch.empty((0,), **opts)
    return torch.empty_like(p_blk), torch.empty((m, w, 2 * d), device=p_blk.device, dtype=p_blk.dtype), rn, rd


@torch.library.custom_op("hula::portia_canvas_norm_diff_cat_bwd", mutates_args=())
def _canvas_norm_diff_bwd_op(
    p_blk: torch.Tensor,
    wo_out: torch.Tensor,
    w_ffn: torch.Tensor,
    rn: torch.Tensor,
    rd: torch.Tensor,
    dz_norm: torch.Tensor,
    dgate_in: torch.Tensor,
    mode_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().canvas_norm_diff_cat_bwd(p_blk, wo_out, w_ffn, rn, rd, dz_norm, dgate_in, mode_id)
    return out[0], out[1]


@_canvas_norm_diff_bwd_op.register_fake
def _canvas_norm_diff_bwd_fake(
    p_blk: torch.Tensor,
    wo_out: torch.Tensor,
    w_ffn: torch.Tensor,
    rn: torch.Tensor,
    rd: torch.Tensor,
    dz_norm: torch.Tensor,
    dgate_in: torch.Tensor,
    mode_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del wo_out, rn, rd, dz_norm, dgate_in, mode_id
    return torch.empty_like(p_blk), torch.empty_like(w_ffn, dtype=torch.float32)


def _canvas_norm_diff_setup(ctx, inputs, output):
    p_blk, wo_out, w_ffn, _eps, mode_id, _need_saved = inputs
    _z, _g, rn, rd = output
    ctx.mode_id = int(mode_id)
    ctx.w_dtype = w_ffn.dtype
    ctx.save_for_backward(p_blk, wo_out, w_ffn, rn, rd)


def _canvas_norm_diff_backward(ctx, dz_norm, dgate_in, _grn, _grd):
    p_blk, wo_out, w_ffn, rn, rd = ctx.saved_tensors
    if not any(ctx.needs_input_grad[:3]):
        return None, None, None, None, None, None
    empty = torch.empty((0,), device=p_blk.device, dtype=p_blk.dtype)
    dz = empty if dz_norm is None else dz_norm.to(p_blk.dtype)
    dg = empty if dgate_in is None else dgate_in.to(p_blk.dtype)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dp_mid, dw = _canvas_norm_diff_bwd_op(p_blk, wo_out, w_ffn, rn, rd, dz, dg, ctx.mode_id)
    return (
        dp_mid if ctx.needs_input_grad[0] else None,
        dp_mid if ctx.needs_input_grad[1] else None,
        dw.to(ctx.w_dtype) if ctx.needs_input_grad[2] else None,
        None,
        None,
        None,
    )


_canvas_norm_diff_fwd_op.register_autograd(_canvas_norm_diff_backward, setup_context=_canvas_norm_diff_setup)


def portia_canvas_norm_diff_cat_custom(
    p_blk: torch.Tensor,
    wo_out: torch.Tensor,
    w_ffn: torch.Tensor,
    eps: float = 1e-6,
    mode_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        not p_blk.is_cuda
        or p_blk.ndim != 3
        or p_blk.shape[1] != 8
        or p_blk.shape[2] != 512
        or wo_out.shape != p_blk.shape
        or p_blk.dtype not in (torch.float32, torch.bfloat16)
    ):
        return portia_canvas_norm_diff_cat_torch(p_blk, wo_out, w_ffn, eps=eps, mode_id=mode_id)
    need_saved = torch.is_grad_enabled() and any(t.requires_grad for t in (p_blk, wo_out, w_ffn))
    with torch.amp.autocast(device_type="cuda", enabled=False):
        z_norm, gate_in, _, _ = _canvas_norm_diff_fwd_op(
            p_blk, wo_out.to(p_blk.dtype), w_ffn, float(eps), int(mode_id), need_saved
        )
    return z_norm, gate_in


# ============================================================================
# Op 3: portia_lane_pool
# ============================================================================

@torch.library.custom_op("hula::portia_lane_pool_fwd", mutates_args=())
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


@torch.library.custom_op("hula::portia_lane_pool_bwd", mutates_args=())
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


def portia_lane_pool_custom(
    lanes: torch.Tensor, w_ro: torch.Tensor, b_ro: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    if (
        not lanes.is_cuda
        or lanes.ndim < 2
        or lanes.shape[-2] != 4
        or lanes.shape[-1] % 2 != 0
        or lanes.shape[-1] > 512
        or lanes.dtype not in (torch.float32, torch.bfloat16)
    ):
        return portia_lane_pool_torch(lanes, w_ro, b_ro, eps=eps)
    lead = lanes.shape[:-2]
    d = lanes.shape[-1]
    n = lanes.numel() // (4 * d)
    l3 = lanes.reshape(n, 4, d)
    need_saved = torch.is_grad_enabled() and (l3.requires_grad or w_ro.requires_grad or b_ro.requires_grad)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        pooled, _, _ = _lane_pool_fwd_op(l3, w_ro, b_ro, float(eps), need_saved)
    return pooled.reshape(*lead, d)


# ============================================================================
# Op 4: portia_mhc_read_norm
# ============================================================================

@torch.library.custom_op("hula::portia_mhc_read_norm_fwd", mutates_args=())
def _mhc_read_norm_fwd_op(
    lanes: torch.Tensor, alpha: torch.Tensor, w_norm: torch.Tensor, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().mhc_read_norm_fwd(lanes, alpha, w_norm, eps, need_saved)
    return out[0], out[1]


@_mhc_read_norm_fwd_op.register_fake
def _mhc_read_norm_fwd_fake(
    lanes: torch.Tensor, alpha: torch.Tensor, w_norm: torch.Tensor, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    del alpha, w_norm, eps
    n, _, d = lanes.shape
    rstd = (
        torch.empty((n,), device=lanes.device, dtype=torch.float32)
        if need_saved
        else torch.empty((0,), device=lanes.device, dtype=torch.float32)
    )
    return torch.empty((n, d), device=lanes.device, dtype=lanes.dtype), rstd


@torch.library.custom_op("hula::portia_mhc_read_norm_bwd", mutates_args=())
def _mhc_read_norm_bwd_op(
    lanes: torch.Tensor, alpha: torch.Tensor, w_norm: torch.Tensor, rstd: torch.Tensor, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().mhc_read_norm_bwd(lanes, alpha, w_norm, rstd, dout)
    return out[0], out[1], out[2]


@_mhc_read_norm_bwd_op.register_fake
def _mhc_read_norm_bwd_fake(
    lanes: torch.Tensor, alpha: torch.Tensor, w_norm: torch.Tensor, rstd: torch.Tensor, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del rstd, dout
    return (
        torch.empty_like(lanes),
        torch.empty_like(alpha, dtype=torch.float32),
        torch.empty_like(w_norm, dtype=torch.float32),
    )


def _mhc_read_norm_setup(ctx, inputs, output):
    lanes, alpha, w_norm, _eps, _need_saved = inputs
    _out, rstd = output
    ctx.a_dtype = alpha.dtype
    ctx.w_dtype = w_norm.dtype
    ctx.save_for_backward(lanes, alpha, w_norm, rstd)


def _mhc_read_norm_backward(ctx, dout, _gr):
    lanes, alpha, w_norm, rstd = ctx.saved_tensors
    if not any(ctx.needs_input_grad[:3]):
        return None, None, None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dl, da, dw = _mhc_read_norm_bwd_op(lanes, alpha, w_norm, rstd, dout.to(lanes.dtype))
    return (
        dl if ctx.needs_input_grad[0] else None,
        da.to(ctx.a_dtype) if ctx.needs_input_grad[1] else None,
        dw.to(ctx.w_dtype) if ctx.needs_input_grad[2] else None,
        None,
        None,
    )


_mhc_read_norm_fwd_op.register_autograd(_mhc_read_norm_backward, setup_context=_mhc_read_norm_setup)


def portia_mhc_read_norm_custom(
    lanes: torch.Tensor, alpha_a: torch.Tensor, w_norm: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    if (
        not lanes.is_cuda
        or lanes.ndim < 2
        or lanes.shape[-2] != 4
        or lanes.shape[-1] % 2 != 0
        or lanes.shape[-1] > 512
        or lanes.dtype not in (torch.float32, torch.bfloat16)
    ):
        return portia_mhc_read_norm_torch(lanes, alpha_a, w_norm, eps=eps)
    lead = lanes.shape[:-2]
    d = lanes.shape[-1]
    n = lanes.numel() // (4 * d)
    l3 = lanes.reshape(n, 4, d)
    a2 = alpha_a.reshape(n, 4)
    need_saved = torch.is_grad_enabled() and (l3.requires_grad or a2.requires_grad or w_norm.requires_grad)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        out, _ = _mhc_read_norm_fwd_op(l3, a2, w_norm, float(eps), need_saved)
    return out.reshape(*lead, d)


# ============================================================================
# Op 5: portia_q_norm_rope
# ============================================================================

@torch.library.custom_op("hula::portia_q_norm_rope_fwd", mutates_args=())
def _q_norm_rope_fwd_op(
    q_proj: torch.Tensor,
    qw: torch.Tensor,
    q_cos: torch.Tensor,
    q_sin: torch.Tensor,
    eps: float,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().q_norm_rope_fwd(q_proj, qw, q_cos, q_sin, eps, need_saved)
    return out[0], out[1]


@_q_norm_rope_fwd_op.register_fake
def _q_norm_rope_fwd_fake(
    q_proj: torch.Tensor,
    qw: torch.Tensor,
    q_cos: torch.Tensor,
    q_sin: torch.Tensor,
    eps: float,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del qw, q_cos, q_sin, eps
    b, t, h, dh = q_proj.shape
    rstd = (
        torch.empty((b * t * h,), device=q_proj.device, dtype=torch.float32)
        if need_saved
        else torch.empty((0,), device=q_proj.device, dtype=torch.float32)
    )
    return torch.empty((b, h, t, dh), device=q_proj.device, dtype=q_proj.dtype), rstd


@torch.library.custom_op("hula::portia_q_norm_rope_bwd", mutates_args=())
def _q_norm_rope_bwd_op(
    q_proj: torch.Tensor,
    qw: torch.Tensor,
    q_cos: torch.Tensor,
    q_sin: torch.Tensor,
    rstd: torch.Tensor,
    dq_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().q_norm_rope_bwd(q_proj, qw, q_cos, q_sin, rstd, dq_out)
    return out[0], out[1]


@_q_norm_rope_bwd_op.register_fake
def _q_norm_rope_bwd_fake(
    q_proj: torch.Tensor,
    qw: torch.Tensor,
    q_cos: torch.Tensor,
    q_sin: torch.Tensor,
    rstd: torch.Tensor,
    dq_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    del q_cos, q_sin, rstd, dq_out
    return torch.empty_like(q_proj), torch.empty_like(qw, dtype=torch.float32)


def _q_norm_rope_setup(ctx, inputs, output):
    q_proj, qw, q_cos, q_sin, _eps, _need_saved = inputs
    _out, rstd = output
    ctx.w_dtype = qw.dtype
    ctx.save_for_backward(q_proj, qw, q_cos, q_sin, rstd)


def _q_norm_rope_backward(ctx, dq_out, _gr):
    q_proj, qw, q_cos, q_sin, rstd = ctx.saved_tensors
    if not ctx.needs_input_grad[0] and not ctx.needs_input_grad[1]:
        return None, None, None, None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dq, dqw = _q_norm_rope_bwd_op(q_proj, qw, q_cos, q_sin, rstd, dq_out.to(q_proj.dtype))
    return (
        dq if ctx.needs_input_grad[0] else None,
        dqw.to(ctx.w_dtype) if ctx.needs_input_grad[1] else None,
        None,
        None,
        None,
        None,
    )


_q_norm_rope_fwd_op.register_autograd(_q_norm_rope_backward, setup_context=_q_norm_rope_setup)


def portia_q_norm_rope_custom(
    q_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    q_cos: torch.Tensor,
    q_sin: torch.Tensor,
    rotary_dim: int = 32,
    eps: float = 1e-6,
) -> torch.Tensor:
    if (
        not q_proj.is_cuda
        or q_proj.ndim != 4
        or q_proj.shape[-1] != 64
        or rotary_dim != 32
        or q_proj.dtype not in (torch.float32, torch.bfloat16)
    ):
        return portia_q_norm_rope_torch(q_proj, q_norm_w, q_cos, q_sin, rotary_dim=rotary_dim, eps=eps)
    b, t, _, _ = q_proj.shape
    c3 = q_cos.squeeze(1) if q_cos.ndim == 4 else q_cos
    s3 = q_sin.squeeze(1) if q_sin.ndim == 4 else q_sin
    c3 = c3[..., :16].expand(b, t, 16)
    s3 = s3[..., :16].expand(b, t, 16)
    need_saved = torch.is_grad_enabled() and (q_proj.requires_grad or q_norm_w.requires_grad)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        out, _ = _q_norm_rope_fwd_op(q_proj, q_norm_w, c3, s3, float(eps), need_saved)
    return out


# ============================================================================
# Op 6: portia_lane_broadcast_add
# ============================================================================

@torch.library.custom_op("hula::portia_lane_broadcast_add_fwd", mutates_args=())
def _lane_bcast_fwd_op(lanes: torch.Tensor, upd: torch.Tensor) -> torch.Tensor:
    return _ext().lane_broadcast_add_fwd(lanes, upd)


@_lane_bcast_fwd_op.register_fake
def _lane_bcast_fwd_fake(lanes: torch.Tensor, upd: torch.Tensor) -> torch.Tensor:
    del upd
    return torch.empty_like(lanes)


@torch.library.custom_op("hula::portia_lane_broadcast_add_bwd", mutates_args=())
def _lane_bcast_bwd_op(dout: torch.Tensor) -> torch.Tensor:
    return _ext().lane_broadcast_add_bwd(dout)


@_lane_bcast_bwd_op.register_fake
def _lane_bcast_bwd_fake(dout: torch.Tensor) -> torch.Tensor:
    return torch.empty((dout.shape[0], dout.shape[2]), device=dout.device, dtype=dout.dtype)


def _lane_bcast_setup(ctx, inputs, output):
    lanes, upd = inputs
    del output
    ctx.l_dtype = lanes.dtype
    ctx.u_dtype = upd.dtype


def _lane_bcast_backward(ctx, dout):
    dl = dout.to(ctx.l_dtype) if ctx.needs_input_grad[0] else None
    if not ctx.needs_input_grad[1]:
        return dl, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        du = _lane_bcast_bwd_op(dout.to(ctx.l_dtype)).to(ctx.u_dtype)
    return dl, du


_lane_bcast_fwd_op.register_autograd(_lane_bcast_backward, setup_context=_lane_bcast_setup)


def portia_lane_broadcast_add_custom(lanes: torch.Tensor, upd: torch.Tensor) -> torch.Tensor:
    if (
        not lanes.is_cuda
        or lanes.ndim < 2
        or lanes.shape[-2] != 4
        or lanes.shape[-1] % 2 != 0
        or lanes.dtype not in (torch.float32, torch.bfloat16)
    ):
        return portia_lane_broadcast_add_torch(lanes, upd)
    lead = lanes.shape[:-2]
    d = lanes.shape[-1]
    n = lanes.numel() // (4 * d)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        out = _lane_bcast_fwd_op(lanes.reshape(n, 4, d), upd.to(lanes.dtype).reshape(n, d))
    return out.reshape(*lead, 4, d)


# ============================================================================
# Op 7: portia_swiglu
# ============================================================================

@torch.library.custom_op("hula::portia_swiglu_fwd", mutates_args=())
def _swiglu_fwd_op(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _ext().swiglu_fwd(gate, up)


@_swiglu_fwd_op.register_fake
def _swiglu_fwd_fake(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    del up
    return torch.empty_like(gate)


@torch.library.custom_op("hula::portia_swiglu_bwd", mutates_args=())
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


def portia_swiglu_custom(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if (
        not gate.is_cuda
        or gate.dtype != up.dtype
        or gate.dtype not in (torch.float32, torch.bfloat16)
        or (gate.dtype == torch.bfloat16 and gate.numel() % 2 != 0)
    ):
        return portia_swiglu_torch(gate, up)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _swiglu_fwd_op(gate, up)
