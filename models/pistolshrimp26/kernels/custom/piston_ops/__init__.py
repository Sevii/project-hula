"""Blackwell (sm_120) CUDA bindings and torch.compile-clean custom_ops for PistolShrimp-26M."""

from __future__ import annotations

from pathlib import Path

import torch

from models.pistolshrimp26.kernels.torch_ops import (
    pistol_piston_self_attn_torch,
    pistol_q_norm_xattn_torch,
    pistol_rms_pair_cat_torch,
    pistol_sigmoid_blend_torch,
    pistol_small_moe_torch,
    pistol_swiglu_torch,
    pistol_world_cross_attn_torch,
)
from shared.kernels.cuda_loader import load_cuda_extension

_SRC = str(Path(__file__).resolve().parent / "piston_ops.cu")


def _ext():
    return load_cuda_extension("hula_pistolshrimp26_piston_ops", (_SRC,))


# ============================================================================
# Op 1: pistol_rms_pair_cat
# ============================================================================

@torch.library.custom_op("hula::pistol_rms_pair_cat_fwd", mutates_args=())
def _rms_pair_cat_fwd_op(
    h: torch.Tensor, anchor: torch.Tensor, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().rms_pair_cat_fwd(h, anchor, eps, need_saved)
    return out[0], out[1], out[2]


@_rms_pair_cat_fwd_op.register_fake
def _rms_pair_cat_fwd_fake(
    h: torch.Tensor, anchor: torch.Tensor, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del anchor, eps
    n, d = h.shape
    opts = dict(device=h.device, dtype=torch.float32)
    rh = torch.empty((n,), **opts) if need_saved else torch.empty((0,), **opts)
    ra = torch.empty((n,), **opts) if need_saved else torch.empty((0,), **opts)
    return torch.empty((n, 2 * d), device=h.device, dtype=h.dtype), rh, ra


@torch.library.custom_op("hula::pistol_rms_pair_cat_bwd", mutates_args=())
def _rms_pair_cat_bwd_op(
    h: torch.Tensor, anchor: torch.Tensor, rh: torch.Tensor, ra: torch.Tensor, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().rms_pair_cat_bwd(h, anchor, rh, ra, dout)
    return out[0], out[1]


@_rms_pair_cat_bwd_op.register_fake
def _rms_pair_cat_bwd_fake(
    h: torch.Tensor, anchor: torch.Tensor, rh: torch.Tensor, ra: torch.Tensor, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    del rh, ra, dout
    return torch.empty_like(h), torch.empty_like(anchor)


def _rms_pair_cat_setup(ctx, inputs, output):
    h, anchor, _eps, _need_saved = inputs
    _out, rh, ra = output
    ctx.save_for_backward(h, anchor, rh, ra)


def _rms_pair_cat_backward(ctx, dout, _grh, _gra):
    h, anchor, rh, ra = ctx.saved_tensors
    if not ctx.needs_input_grad[0] and not ctx.needs_input_grad[1]:
        return None, None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dh, da = _rms_pair_cat_bwd_op(h, anchor, rh, ra, dout.to(h.dtype))
    return (
        dh if ctx.needs_input_grad[0] else None,
        da if ctx.needs_input_grad[1] else None,
        None,
        None,
    )


_rms_pair_cat_fwd_op.register_autograd(_rms_pair_cat_backward, setup_context=_rms_pair_cat_setup)


def pistol_rms_pair_cat_custom(h: torch.Tensor, anchor: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if (
        not h.is_cuda
        or h.shape != anchor.shape
        or h.shape[-1] % 2 != 0
        or h.dtype not in (torch.float32, torch.bfloat16)
    ):
        return pistol_rms_pair_cat_torch(h, anchor, eps=eps)
    lead = h.shape[:-1]
    d = h.shape[-1]
    n = h.numel() // d
    h2 = h.reshape(n, d)
    a2 = anchor.to(h.dtype).reshape(n, d)
    need_saved = torch.is_grad_enabled() and (h2.requires_grad or a2.requires_grad)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        out, _, _ = _rms_pair_cat_fwd_op(h2, a2, float(eps), need_saved)
    return out.reshape(*lead, 2 * d)


# ============================================================================
# Op 2: pistol_sigmoid_blend
# ============================================================================

@torch.library.custom_op("hula::pistol_sigmoid_blend_fwd", mutates_args=())
def _sigmoid_blend_fwd_op(raw_g: torch.Tensor, h: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    return _ext().sigmoid_blend_fwd(raw_g, h, anchor)


@_sigmoid_blend_fwd_op.register_fake
def _sigmoid_blend_fwd_fake(raw_g: torch.Tensor, h: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    del raw_g, anchor
    return torch.empty_like(h)


@torch.library.custom_op("hula::pistol_sigmoid_blend_bwd", mutates_args=())
def _sigmoid_blend_bwd_op(
    raw_g: torch.Tensor, h: torch.Tensor, anchor: torch.Tensor, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().sigmoid_blend_bwd(raw_g, h, anchor, dout)
    return out[0], out[1], out[2]


@_sigmoid_blend_bwd_op.register_fake
def _sigmoid_blend_bwd_fake(
    raw_g: torch.Tensor, h: torch.Tensor, anchor: torch.Tensor, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del dout
    return torch.empty_like(raw_g), torch.empty_like(h), torch.empty_like(anchor)


def _sigmoid_blend_setup(ctx, inputs, output):
    raw_g, h, anchor = inputs
    del output
    ctx.save_for_backward(raw_g, h, anchor)


def _sigmoid_blend_backward(ctx, dout):
    raw_g, h, anchor = ctx.saved_tensors
    if not any(ctx.needs_input_grad[:3]):
        return None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dg, dh, da = _sigmoid_blend_bwd_op(raw_g, h, anchor, dout.to(h.dtype))
    return (
        dg if ctx.needs_input_grad[0] else None,
        dh if ctx.needs_input_grad[1] else None,
        da if ctx.needs_input_grad[2] else None,
    )


_sigmoid_blend_fwd_op.register_autograd(_sigmoid_blend_backward, setup_context=_sigmoid_blend_setup)


def pistol_sigmoid_blend_custom(raw_gate: torch.Tensor, h: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    if (
        not h.is_cuda
        or raw_gate.shape != h.shape
        or anchor.shape != h.shape
        or h.numel() % 2 != 0
        or h.dtype not in (torch.float32, torch.bfloat16)
    ):
        return pistol_sigmoid_blend_torch(raw_gate, h, anchor)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _sigmoid_blend_fwd_op(raw_gate.to(h.dtype), h, anchor.to(h.dtype))


# ============================================================================
# Op 3: pistol_piston_self_attn
# ============================================================================

@torch.library.custom_op("hula::pistol_piston_self_attn_fwd", mutates_args=())
def _piston_sa_fwd_op(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    eps: float,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().piston_self_attn_fwd(q_proj, k_proj, v_proj, qw, kw, eps, need_saved)
    return out[0], out[1], out[2], out[3]


@_piston_sa_fwd_op.register_fake
def _piston_sa_fwd_fake(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    eps: float,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del k_proj, v_proj, qw, kw, eps
    nh = q_proj.shape[0] * q_proj.shape[2]
    opts = dict(device=q_proj.device, dtype=torch.float32)
    probs = torch.empty((nh, 32, 32), **opts) if need_saved else torch.empty((0,), **opts)
    qr = torch.empty((nh, 32), **opts) if need_saved else torch.empty((0,), **opts)
    kr = torch.empty((nh, 32), **opts) if need_saved else torch.empty((0,), **opts)
    return torch.empty_like(q_proj), probs, qr, kr


@torch.library.custom_op("hula::pistol_piston_self_attn_bwd", mutates_args=())
def _piston_sa_bwd_op(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    probs: torch.Tensor,
    qr: torch.Tensor,
    kr: torch.Tensor,
    dout: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().piston_self_attn_bwd(q_proj, k_proj, v_proj, qw, kw, probs, qr, kr, dout)
    return out[0], out[1], out[2], out[3], out[4]


@_piston_sa_bwd_op.register_fake
def _piston_sa_bwd_fake(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    probs: torch.Tensor,
    qr: torch.Tensor,
    kr: torch.Tensor,
    dout: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del probs, qr, kr, dout
    return (
        torch.empty_like(q_proj),
        torch.empty_like(k_proj),
        torch.empty_like(v_proj),
        torch.empty_like(qw, dtype=torch.float32),
        torch.empty_like(kw, dtype=torch.float32),
    )


def _piston_sa_setup(ctx, inputs, output):
    q_proj, k_proj, v_proj, qw, kw, _eps, _need_saved = inputs
    _out, probs, qr, kr = output
    ctx.qw_dtype = qw.dtype
    ctx.kw_dtype = kw.dtype
    ctx.save_for_backward(q_proj, k_proj, v_proj, qw, kw, probs, qr, kr)


def _piston_sa_backward(ctx, dout, _gp, _gqr, _gkr):
    q_proj, k_proj, v_proj, qw, kw, probs, qr, kr = ctx.saved_tensors
    if not any(ctx.needs_input_grad[:5]):
        return None, None, None, None, None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dq, dk, dv, dqw, dkw = _piston_sa_bwd_op(
            q_proj, k_proj, v_proj, qw, kw, probs, qr, kr, dout.to(q_proj.dtype)
        )
    return (
        dq if ctx.needs_input_grad[0] else None,
        dk if ctx.needs_input_grad[1] else None,
        dv if ctx.needs_input_grad[2] else None,
        dqw.to(ctx.qw_dtype) if ctx.needs_input_grad[3] else None,
        dkw.to(ctx.kw_dtype) if ctx.needs_input_grad[4] else None,
        None,
        None,
    )


_piston_sa_fwd_op.register_autograd(_piston_sa_backward, setup_context=_piston_sa_setup)


def pistol_piston_self_attn_custom(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    if (
        not q_proj.is_cuda
        or q_proj.ndim != 4
        or q_proj.shape[1] != 32
        or q_proj.shape[3] != 64
        or k_proj.shape != q_proj.shape
        or v_proj.shape != q_proj.shape
        or q_proj.dtype not in (torch.float32, torch.bfloat16)
    ):
        return pistol_piston_self_attn_torch(q_proj, k_proj, v_proj, q_norm_w, k_norm_w, eps=eps)
    need_saved = torch.is_grad_enabled() and any(
        t.requires_grad for t in (q_proj, k_proj, v_proj, q_norm_w, k_norm_w)
    )
    with torch.amp.autocast(device_type="cuda", enabled=False):
        out, _, _, _ = _piston_sa_fwd_op(
            q_proj, k_proj.to(q_proj.dtype), v_proj.to(q_proj.dtype), q_norm_w, k_norm_w, float(eps), need_saved
        )
    return out


# ============================================================================
# Op 4: pistol_q_norm_xattn
# ============================================================================

@torch.library.custom_op("hula::pistol_q_norm_xattn_fwd", mutates_args=())
def _q_norm_xattn_fwd_op(
    q_proj: torch.Tensor,
    qw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    k_valid: torch.Tensor,
    eps: float,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().q_norm_xattn_fwd(q_proj, qw, k_raw, v_raw, k_valid, eps, need_saved)
    return out[0], out[1], out[2]


@_q_norm_xattn_fwd_op.register_fake
def _q_norm_xattn_fwd_fake(
    q_proj: torch.Tensor,
    qw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    k_valid: torch.Tensor,
    eps: float,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del qw, k_raw, v_raw, k_valid, eps
    tot = q_proj.shape[0] * q_proj.shape[1] * q_proj.shape[2]
    opts = dict(device=q_proj.device, dtype=torch.float32)
    lse = torch.empty((tot,), **opts) if need_saved else torch.empty((0,), **opts)
    qr = torch.empty((tot,), **opts) if need_saved else torch.empty((0,), **opts)
    return torch.empty_like(q_proj), lse, qr


@torch.library.custom_op("hula::pistol_q_norm_xattn_bwd", mutates_args=())
def _q_norm_xattn_bwd_op(
    q_proj: torch.Tensor,
    qw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    k_valid: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    qr: torch.Tensor,
    dout: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    res = _ext().q_norm_xattn_bwd(q_proj, qw, k_raw, v_raw, k_valid, out, lse, qr, dout)
    return res[0], res[1], res[2], res[3]


@_q_norm_xattn_bwd_op.register_fake
def _q_norm_xattn_bwd_fake(
    q_proj: torch.Tensor,
    qw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    k_valid: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    qr: torch.Tensor,
    dout: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del k_valid, out, lse, qr, dout
    return (
        torch.empty_like(q_proj),
        torch.empty_like(qw, dtype=torch.float32),
        torch.empty_like(k_raw),
        torch.empty_like(v_raw),
    )


def _q_norm_xattn_setup(ctx, inputs, output):
    q_proj, qw, k_raw, v_raw, k_valid, _eps, _need_saved = inputs
    out, lse, qr = output
    ctx.qw_dtype = qw.dtype
    ctx.save_for_backward(q_proj, qw, k_raw, v_raw, k_valid, out, lse, qr)


def _q_norm_xattn_backward(ctx, dout, _glse, _gqr):
    q_proj, qw, k_raw, v_raw, k_valid, out, lse, qr = ctx.saved_tensors
    if not any(ctx.needs_input_grad[:4]):
        return None, None, None, None, None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dq, dqw, dk, dv = _q_norm_xattn_bwd_op(
            q_proj, qw, k_raw, v_raw, k_valid, out, lse, qr, dout.to(q_proj.dtype)
        )
    return (
        dq if ctx.needs_input_grad[0] else None,
        dqw.to(ctx.qw_dtype) if ctx.needs_input_grad[1] else None,
        dk if ctx.needs_input_grad[2] else None,
        dv if ctx.needs_input_grad[3] else None,
        None,
        None,
        None,
    )


_q_norm_xattn_fwd_op.register_autograd(_q_norm_xattn_backward, setup_context=_q_norm_xattn_setup)


def pistol_q_norm_xattn_custom(
    q_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    k_valid: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    if (
        not q_proj.is_cuda
        or q_proj.ndim != 4
        or k_raw.ndim != 4
        or q_proj.shape[-1] != 64
        or k_raw.shape[-1] != 64
        or q_proj.shape[2] % k_raw.shape[1] != 0
        or q_proj.dtype not in (torch.float32, torch.bfloat16)
    ):
        return pistol_q_norm_xattn_torch(q_proj, q_norm_w, k_raw, v_raw, k_valid=k_valid, eps=eps)
    kv_mask = (
        torch.empty((0,), device=q_proj.device, dtype=torch.bool)
        if k_valid is None
        else k_valid.to(device=q_proj.device, dtype=torch.bool)
    )
    need_saved = torch.is_grad_enabled() and any(t.requires_grad for t in (q_proj, q_norm_w, k_raw, v_raw))
    with torch.amp.autocast(device_type="cuda", enabled=False):
        out, _, _ = _q_norm_xattn_fwd_op(
            q_proj, q_norm_w, k_raw.to(q_proj.dtype), v_raw.to(q_proj.dtype), kv_mask, float(eps), need_saved
        )
    return out


# ============================================================================
# Op 5: pistol_world_cross_attn
# ============================================================================

@torch.library.custom_op("hula::pistol_world_cross_attn_fwd", mutates_args=())
def _world_xattn_fwd_op(
    qw_proj: torch.Tensor,
    qw: torch.Tensor,
    kp_all: torch.Tensor,
    vp_all: torch.Tensor,
    seg_of_tok: torch.Tensor,
    seg_b: torch.Tensor,
    seg_c0: torch.Tensor,
    seg_c1: torch.Tensor,
    eps: float,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del seg_b, seg_c0, seg_c1
    out = _ext().world_cross_attn_fwd(qw_proj, qw, kp_all, vp_all, seg_of_tok, eps, need_saved)
    return out[0], out[1], out[2]


@_world_xattn_fwd_op.register_fake
def _world_xattn_fwd_fake(
    qw_proj: torch.Tensor,
    qw: torch.Tensor,
    kp_all: torch.Tensor,
    vp_all: torch.Tensor,
    seg_of_tok: torch.Tensor,
    seg_b: torch.Tensor,
    seg_c0: torch.Tensor,
    seg_c1: torch.Tensor,
    eps: float,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del qw, kp_all, vp_all, seg_of_tok, seg_b, seg_c0, seg_c1, eps
    tot = qw_proj.shape[0] * qw_proj.shape[1] * qw_proj.shape[2]
    opts = dict(device=qw_proj.device, dtype=torch.float32)
    lse = torch.empty((tot,), **opts) if need_saved else torch.empty((0,), **opts)
    qr = torch.empty((tot,), **opts) if need_saved else torch.empty((0,), **opts)
    return torch.empty_like(qw_proj), lse, qr


@torch.library.custom_op("hula::pistol_world_cross_attn_bwd", mutates_args=())
def _world_xattn_bwd_op(
    qw_proj: torch.Tensor,
    qw: torch.Tensor,
    kp_all: torch.Tensor,
    vp_all: torch.Tensor,
    seg_of_tok: torch.Tensor,
    seg_b: torch.Tensor,
    seg_c0: torch.Tensor,
    seg_c1: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    qr: torch.Tensor,
    dout: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    res = _ext().world_cross_attn_bwd(
        qw_proj, qw, kp_all, vp_all, seg_of_tok, seg_b, seg_c0, seg_c1, out, lse, qr, dout
    )
    return res[0], res[1], res[2], res[3]


@_world_xattn_bwd_op.register_fake
def _world_xattn_bwd_fake(
    qw_proj: torch.Tensor,
    qw: torch.Tensor,
    kp_all: torch.Tensor,
    vp_all: torch.Tensor,
    seg_of_tok: torch.Tensor,
    seg_b: torch.Tensor,
    seg_c0: torch.Tensor,
    seg_c1: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    qr: torch.Tensor,
    dout: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del seg_of_tok, seg_b, seg_c0, seg_c1, out, lse, qr, dout
    return (
        torch.empty_like(qw_proj),
        torch.empty_like(qw, dtype=torch.float32),
        torch.empty_like(kp_all),
        torch.empty_like(vp_all),
    )


def _world_xattn_setup(ctx, inputs, output):
    qw_proj, qw, kp_all, vp_all, seg_of_tok, seg_b, seg_c0, seg_c1, _eps, _need_saved = inputs
    out, lse, qr = output
    ctx.qw_dtype = qw.dtype
    ctx.save_for_backward(qw_proj, qw, kp_all, vp_all, seg_of_tok, seg_b, seg_c0, seg_c1, out, lse, qr)


def _world_xattn_backward(ctx, dout, _glse, _gqr):
    qw_proj, qw, kp_all, vp_all, seg_of_tok, seg_b, seg_c0, seg_c1, out, lse, qr = ctx.saved_tensors
    if not any(ctx.needs_input_grad[:4]):
        return None, None, None, None, None, None, None, None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dq, dqw, dk, dv = _world_xattn_bwd_op(
            qw_proj, qw, kp_all, vp_all, seg_of_tok, seg_b, seg_c0, seg_c1, out, lse, qr, dout.to(qw_proj.dtype)
        )
    return (
        dq if ctx.needs_input_grad[0] else None,
        dqw.to(ctx.qw_dtype) if ctx.needs_input_grad[1] else None,
        dk if ctx.needs_input_grad[2] else None,
        dv if ctx.needs_input_grad[3] else None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


_world_xattn_fwd_op.register_autograd(_world_xattn_backward, setup_context=_world_xattn_setup)


def pistol_world_cross_attn_custom(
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
    if (
        not qw_proj.is_cuda
        or qw_proj.ndim != 4
        or kp_all.ndim != 4
        or qw_proj.shape[-1] != 64
        or kp_all.shape[-1] != 64
        or qw_proj.shape[2] % kp_all.shape[1] != 0
        or qw_proj.dtype not in (torch.float32, torch.bfloat16)
    ):
        return pistol_world_cross_attn_torch(
            qw_proj, qw_norm_w, kp_all, vp_all, seg_of_tok, seg_b, seg_c0, seg_c1, eps=eps
        )
    need_saved = torch.is_grad_enabled() and any(t.requires_grad for t in (qw_proj, qw_norm_w, kp_all, vp_all))
    with torch.amp.autocast(device_type="cuda", enabled=False):
        out, _, _ = _world_xattn_fwd_op(
            qw_proj,
            qw_norm_w,
            kp_all.to(qw_proj.dtype),
            vp_all.to(qw_proj.dtype),
            seg_of_tok,
            seg_b,
            seg_c0,
            seg_c1,
            float(eps),
            need_saved,
        )
    return out


# ============================================================================
# Op 6: pistol_swiglu
# ============================================================================

@torch.library.custom_op("hula::pistol_swiglu_fwd", mutates_args=())
def _swiglu_fwd_op(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _ext().swiglu_fwd(gate, up)


@_swiglu_fwd_op.register_fake
def _swiglu_fwd_fake(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    del up
    return torch.empty_like(gate)


@torch.library.custom_op("hula::pistol_swiglu_bwd", mutates_args=())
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


def pistol_swiglu_custom(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if (
        not gate.is_cuda
        or gate.dtype != up.dtype
        or gate.dtype not in (torch.float32, torch.bfloat16)
        or (gate.dtype == torch.bfloat16 and gate.numel() % 2 != 0)
    ):
        return pistol_swiglu_torch(gate, up)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _swiglu_fwd_op(gate, up)


# ============================================================================
# Op 7: pistol_small_moe
# ============================================================================

@torch.library.custom_op("hula::pistol_small_moe_fwd", mutates_args=())
def _small_moe_fwd_op(
    z: torch.Tensor,
    idx: torch.Tensor,
    weights: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    need_saved: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    out = _ext().small_moe_fwd(z, idx, weights, w_gate, w_up, w_down, need_saved)
    return out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7], out[8]


@_small_moe_fwd_op.register_fake
def _small_moe_fwd_fake(
    z: torch.Tensor,
    idx: torch.Tensor,
    weights: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    need_saved: bool,
):
    del idx, weights, w_up, w_down
    n, d = z.shape
    e, h, _ = w_gate.shape
    opts = dict(device=z.device, dtype=z.dtype)
    i32 = dict(device=z.device, dtype=torch.int32)
    f32 = dict(device=z.device, dtype=torch.float32)
    g_b = torch.empty((n, 2, h), **opts) if need_saved else torch.empty((0,), **opts)
    u_b = torch.empty((n, 2, h), **opts) if need_saved else torch.empty((0,), **opts)
    return (
        torch.empty((n, d), **opts),
        torch.empty((n, 2, h), **opts),
        torch.empty((n, 2, d), **opts),
        g_b,
        u_b,
        torch.empty((e,), **i32),
        torch.empty((e, 2 * n), **i32),
        torch.empty((e, 2 * n), **i32),
        torch.empty((e, 2 * n), **f32),
    )


@torch.library.custom_op("hula::pistol_small_moe_bwd", mutates_args=())
def _small_moe_bwd_op(
    z: torch.Tensor,
    idx: torch.Tensor,
    weights: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    act_buf: torch.Tensor,
    y_pair: torch.Tensor,
    g_buf: torch.Tensor,
    u_buf: torch.Tensor,
    exp_cnt: torch.Tensor,
    exp_tok: torch.Tensor,
    exp_slot: torch.Tensor,
    exp_w: torch.Tensor,
    dout: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().small_moe_bwd(
        z, idx, weights, w_gate, w_up, w_down, act_buf, y_pair, g_buf, u_buf, exp_cnt, exp_tok, exp_slot, exp_w, dout
    )
    return out[0], out[1], out[2], out[3], out[4]


@_small_moe_bwd_op.register_fake
def _small_moe_bwd_fake(
    z: torch.Tensor,
    idx: torch.Tensor,
    weights: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    act_buf: torch.Tensor,
    y_pair: torch.Tensor,
    g_buf: torch.Tensor,
    u_buf: torch.Tensor,
    exp_cnt: torch.Tensor,
    exp_tok: torch.Tensor,
    exp_slot: torch.Tensor,
    exp_w: torch.Tensor,
    dout: torch.Tensor,
):
    del idx, act_buf, y_pair, g_buf, u_buf, exp_cnt, exp_tok, exp_slot, exp_w, dout
    return (
        torch.empty_like(z),
        torch.empty_like(weights, dtype=torch.float32),
        torch.empty_like(w_gate),
        torch.empty_like(w_up),
        torch.empty_like(w_down),
    )


def _small_moe_setup(ctx, inputs, output):
    z, idx, weights, w_gate, w_up, w_down, _need_saved = inputs
    _out, act_buf, y_pair, g_buf, u_buf, exp_cnt, exp_tok, exp_slot, exp_w = output
    ctx.w_dtype = weights.dtype
    ctx.save_for_backward(
        z, idx, weights, w_gate, w_up, w_down, act_buf, y_pair, g_buf, u_buf, exp_cnt, exp_tok, exp_slot, exp_w
    )


def _small_moe_backward(ctx, dout, *_unused):
    z, idx, weights, w_gate, w_up, w_down, act_buf, y_pair, g_buf, u_buf, exp_cnt, exp_tok, exp_slot, exp_w = (
        ctx.saved_tensors
    )
    if not any(ctx.needs_input_grad[:6]):
        return None, None, None, None, None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dz, dw, dwg, dwu, dwd = _small_moe_bwd_op(
            z,
            idx,
            weights,
            w_gate,
            w_up,
            w_down,
            act_buf,
            y_pair,
            g_buf,
            u_buf,
            exp_cnt,
            exp_tok,
            exp_slot,
            exp_w,
            dout.to(z.dtype),
        )
    return (
        dz if ctx.needs_input_grad[0] else None,
        None,
        dw.to(ctx.w_dtype) if ctx.needs_input_grad[2] else None,
        dwg if ctx.needs_input_grad[3] else None,
        dwu if ctx.needs_input_grad[4] else None,
        dwd if ctx.needs_input_grad[5] else None,
        None,
    )


_small_moe_fwd_op.register_autograd(_small_moe_backward, setup_context=_small_moe_setup)


def pistol_small_moe_custom(
    z_flat: torch.Tensor,
    idx: torch.Tensor,
    weights: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    if (
        not z_flat.is_cuda
        or z_flat.ndim != 2
        or idx.ndim != 2
        or idx.shape[1] != 2
        or z_flat.shape[1] != 512
        or w_gate.shape[1] != 256
        or w_gate.shape[0] > 32
        or z_flat.dtype not in (torch.float32, torch.bfloat16)
    ):
        return pistol_small_moe_torch(z_flat, idx, weights, w_gate, w_up, w_down)
    wg = w_gate if w_gate.dtype == z_flat.dtype else w_gate.to(z_flat.dtype)
    wu = w_up if w_up.dtype == z_flat.dtype else w_up.to(z_flat.dtype)
    wd = w_down if w_down.dtype == z_flat.dtype else w_down.to(z_flat.dtype)
    need_saved = torch.is_grad_enabled() and any(t.requires_grad for t in (z_flat, weights, wg, wu, wd))
    with torch.amp.autocast(device_type="cuda", enabled=False):
        out = _small_moe_fwd_op(z_flat, idx, weights, wg, wu, wd, need_saved)[0]
    return out
