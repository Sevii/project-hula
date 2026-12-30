"""Blackwell (sm_120) CUDA bindings and torch.compile-clean custom_ops for Sidewinder-36M."""

from __future__ import annotations

from pathlib import Path

import torch

from models.sidewinder36.kernels.torch_ops import (
    sidewinder_dense_swiglu_decode_torch,
    sidewinder_dual_ce_kl_loss_torch,
    sidewinder_lm_head_argmax_decode_torch,
    sidewinder_mlp_norm_delta_cat_torch,
    sidewinder_moe_permute_torch,
    sidewinder_moe_unpermute_add_torch,
    sidewinder_qk_norm_rope_torch,
    sidewinder_rmsnorm_torch,
    sidewinder_sigmoid_blend_torch,
    sidewinder_stage_rms_pair_cat_torch,
    sidewinder_swiglu_interleaved_torch,
    sidewinder_swiglu_torch,
    sidewinder_wavefront_attn_decode_torch,
    sidewinder_wavefront_moe_decode_torch,
    sidewinder_wavefront_sync_anchor_decode_torch,
)
from shared.kernels.cuda_loader import load_cuda_extension

_SRC = str(Path(__file__).resolve().parent / "wavefront_ops.cu")


def _ext():
    return load_cuda_extension("hula_sidewinder36_wavefront_ops", (_SRC,))


def _active_dtype(x: torch.Tensor) -> torch.dtype:
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


# ============================================================================
# Op 1: sidewinder_rmsnorm
# ============================================================================

@torch.library.custom_op("hula::sidewinder_rmsnorm_fwd", mutates_args=())
def _rmsnorm_fwd_op(
    x: torch.Tensor, weight: torch.Tensor, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().rmsnorm_fwd(x, weight, eps, need_saved)
    return out[0], out[1]


@_rmsnorm_fwd_op.register_fake
def _rmsnorm_fwd_fake(
    x: torch.Tensor, weight: torch.Tensor, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    del weight, eps
    r = (
        torch.empty((x.shape[0],), device=x.device, dtype=torch.float32)
        if need_saved
        else torch.empty((0,), device=x.device, dtype=torch.float32)
    )
    return torch.empty_like(x), r


@torch.library.custom_op("hula::sidewinder_rmsnorm_bwd", mutates_args=())
def _rmsnorm_bwd_op(
    x: torch.Tensor, weight: torch.Tensor, r: torch.Tensor, dy: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().rmsnorm_bwd(x, weight, r, dy)
    return out[0], out[1]


@_rmsnorm_bwd_op.register_fake
def _rmsnorm_bwd_fake(
    x: torch.Tensor, weight: torch.Tensor, r: torch.Tensor, dy: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    del r, dy
    return torch.empty_like(x), torch.empty_like(weight, dtype=torch.float32)


def _rmsnorm_setup(ctx, inputs, output):
    x, weight, _eps, _need_saved = inputs
    _y, r = output
    ctx.w_dtype = weight.dtype
    ctx.save_for_backward(x, weight, r)


def _rmsnorm_backward(ctx, dy, _dr):
    x, weight, r = ctx.saved_tensors
    if not ctx.needs_input_grad[0] and not ctx.needs_input_grad[1]:
        return None, None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dx, dw = _rmsnorm_bwd_op(x, weight, r, dy.to(x.dtype))
    return (
        dx if ctx.needs_input_grad[0] else None,
        dw.to(ctx.w_dtype) if ctx.needs_input_grad[1] else None,
        None,
        None,
    )


_rmsnorm_fwd_op.register_autograd(_rmsnorm_backward, setup_context=_rmsnorm_setup)


def sidewinder_rmsnorm_custom(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if (
        not x.is_cuda
        or x.shape[-1] % 2 != 0
        or x.dtype not in (torch.float32, torch.bfloat16)
    ):
        return sidewinder_rmsnorm_torch(x, weight, eps=eps)
    lead = x.shape[:-1]
    d = x.shape[-1]
    n = x.numel() // d
    x2 = x.reshape(n, d)
    need_saved = torch.is_grad_enabled() and (x2.requires_grad or weight.requires_grad)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        y, _ = _rmsnorm_fwd_op(x2, weight, float(eps), need_saved)
    return y.reshape(*lead, d)


# ============================================================================
# Op 2: sidewinder_swiglu
# ============================================================================

@torch.library.custom_op("hula::sidewinder_swiglu_fwd", mutates_args=())
def _swiglu_fwd_op(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _ext().swiglu_fwd(gate, up)


@_swiglu_fwd_op.register_fake
def _swiglu_fwd_fake(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    del up
    return torch.empty_like(gate)


@torch.library.custom_op("hula::sidewinder_swiglu_bwd", mutates_args=())
def _swiglu_bwd_op(
    gate: torch.Tensor, up: torch.Tensor, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().swiglu_bwd(gate, up, dout)
    return out[0], out[1]


@_swiglu_bwd_op.register_fake
def _swiglu_bwd_fake(
    gate: torch.Tensor, up: torch.Tensor, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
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


def sidewinder_swiglu_custom(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if (
        not gate.is_cuda
        or gate.shape != up.shape
        or gate.numel() % 2 != 0
        or gate.dtype not in (torch.float32, torch.bfloat16)
    ):
        return sidewinder_swiglu_torch(gate, up)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _swiglu_fwd_op(gate, up.to(gate.dtype))


# ============================================================================
# Op 3: sidewinder_swiglu_interleaved
# ============================================================================

@torch.library.custom_op("hula::sidewinder_swiglu_interleaved_fwd", mutates_args=())
def _swiglu_int_fwd_op(gu: torch.Tensor) -> torch.Tensor:
    return _ext().swiglu_interleaved_fwd(gu)


@_swiglu_int_fwd_op.register_fake
def _swiglu_int_fwd_fake(gu: torch.Tensor) -> torch.Tensor:
    return torch.empty((gu.shape[0], gu.shape[1] // 2), device=gu.device, dtype=gu.dtype)


@torch.library.custom_op("hula::sidewinder_swiglu_interleaved_bwd", mutates_args=())
def _swiglu_int_bwd_op(gu: torch.Tensor, dout: torch.Tensor) -> torch.Tensor:
    return _ext().swiglu_interleaved_bwd(gu, dout)


@_swiglu_int_bwd_op.register_fake
def _swiglu_int_bwd_fake(gu: torch.Tensor, dout: torch.Tensor) -> torch.Tensor:
    del dout
    return torch.empty_like(gu)


def _swiglu_int_setup(ctx, inputs, output):
    (gu,) = inputs
    del output
    ctx.save_for_backward(gu)


def _swiglu_int_backward(ctx, dout):
    (gu,) = ctx.saved_tensors
    if not ctx.needs_input_grad[0]:
        return None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _swiglu_int_bwd_op(gu, dout.to(gu.dtype))


_swiglu_int_fwd_op.register_autograd(_swiglu_int_backward, setup_context=_swiglu_int_setup)


def sidewinder_swiglu_interleaved_custom(gu: torch.Tensor) -> torch.Tensor:
    if (
        not gu.is_cuda
        or gu.ndim != 2
        or gu.shape[1] % 16 != 0
        or gu.dtype not in (torch.float32, torch.bfloat16)
    ):
        return sidewinder_swiglu_interleaved_torch(gu)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _swiglu_int_fwd_op(gu)


# ============================================================================
# Op 4: sidewinder_qk_norm_rope
# ============================================================================

@torch.library.custom_op("hula::sidewinder_qk_norm_rope_fwd", mutates_args=())
def _qk_norm_rope_fwd_op(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
    eps: float,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().qk_norm_rope_fwd(q_proj, k_proj, qw, kw, cos, sin, rotary_dim, eps, need_saved)
    return out[0], out[1], out[2], out[3]


@_qk_norm_rope_fwd_op.register_fake
def _qk_norm_rope_fwd_fake(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
    eps: float,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del qw, kw, cos, sin, rotary_dim, eps
    b, t, hq, hd = q_proj.shape
    hkv = k_proj.shape[2]
    f32 = dict(device=q_proj.device, dtype=torch.float32)
    qr = torch.empty((b * hq * t,), **f32) if need_saved else torch.empty((0,), **f32)
    kr = torch.empty((b * hkv * t,), **f32) if need_saved else torch.empty((0,), **f32)
    return (
        torch.empty((b, hq, t, hd), device=q_proj.device, dtype=q_proj.dtype),
        torch.empty((b, hkv, t, hd), device=k_proj.device, dtype=k_proj.dtype),
        qr,
        kr,
    )


@torch.library.custom_op("hula::sidewinder_qk_norm_rope_bwd", mutates_args=())
def _qk_norm_rope_bwd_op(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    qr: torch.Tensor,
    kr: torch.Tensor,
    dq_out: torch.Tensor,
    dk_out: torch.Tensor,
    rotary_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().qk_norm_rope_bwd(q_proj, k_proj, qw, kw, cos, sin, qr, kr, dq_out, dk_out, rotary_dim)
    return out[0], out[1], out[2], out[3]


@_qk_norm_rope_bwd_op.register_fake
def _qk_norm_rope_bwd_fake(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    qr: torch.Tensor,
    kr: torch.Tensor,
    dq_out: torch.Tensor,
    dk_out: torch.Tensor,
    rotary_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del cos, sin, qr, kr, dq_out, dk_out, rotary_dim
    return (
        torch.empty_like(q_proj),
        torch.empty_like(k_proj),
        torch.empty_like(qw, dtype=torch.float32),
        torch.empty_like(kw, dtype=torch.float32),
    )


def _qk_norm_rope_setup(ctx, inputs, output):
    q_proj, k_proj, qw, kw, cos, sin, rotary_dim, _eps, _need_saved = inputs
    _qo, _ko, qr, kr = output
    ctx.rotary_dim = rotary_dim
    ctx.qw_dtype = qw.dtype
    ctx.kw_dtype = kw.dtype
    ctx.save_for_backward(q_proj, k_proj, qw, kw, cos, sin, qr, kr)


def _qk_norm_rope_backward(ctx, dq_out, dk_out, _gqr, _gkr):
    q_proj, k_proj, qw, kw, cos, sin, qr, kr = ctx.saved_tensors
    if not any(ctx.needs_input_grad[:4]):
        return (None,) * 9
    b, t, hq, hd = q_proj.shape
    hkv = k_proj.shape[2]
    dq_in = dq_out.to(q_proj.dtype) if dq_out is not None else torch.zeros((b, hq, t, hd), device=q_proj.device, dtype=q_proj.dtype)
    dk_in = dk_out.to(k_proj.dtype) if dk_out is not None else torch.zeros((b, hkv, t, hd), device=k_proj.device, dtype=k_proj.dtype)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dq, dk, dqw, dkw = _qk_norm_rope_bwd_op(
            q_proj, k_proj, qw, kw, cos, sin, qr, kr, dq_in, dk_in, ctx.rotary_dim
        )
    return (
        dq if ctx.needs_input_grad[0] else None,
        dk if ctx.needs_input_grad[1] else None,
        dqw.to(ctx.qw_dtype) if ctx.needs_input_grad[2] else None,
        dkw.to(ctx.kw_dtype) if ctx.needs_input_grad[3] else None,
        None,
        None,
        None,
        None,
        None,
    )


_qk_norm_rope_fwd_op.register_autograd(_qk_norm_rope_backward, setup_context=_qk_norm_rope_setup)


def sidewinder_qk_norm_rope_custom(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int = 32,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        not q_proj.is_cuda
        or q_proj.ndim != 4
        or k_proj.ndim != 4
        or q_proj.shape[3] != 64
        or k_proj.shape[3] != 64
        or q_proj.shape[:2] != k_proj.shape[:2]
        or cos.numel() != q_proj.shape[1] * 32
        or sin.numel() != q_proj.shape[1] * 32
        or rotary_dim % 2 != 0
        or rotary_dim > 64
        or q_proj.dtype not in (torch.float32, torch.bfloat16)
    ):
        return sidewinder_qk_norm_rope_torch(
            q_proj, k_proj, q_norm_w, k_norm_w, cos, sin, rotary_dim=rotary_dim, eps=eps
        )
    need_saved = torch.is_grad_enabled() and any(
        t.requires_grad for t in (q_proj, k_proj, q_norm_w, k_norm_w)
    )
    with torch.amp.autocast(device_type="cuda", enabled=False):
        qo, ko, _, _ = _qk_norm_rope_fwd_op(
            q_proj, k_proj.to(q_proj.dtype), q_norm_w, k_norm_w, cos, sin, int(rotary_dim), float(eps), need_saved
        )
    return qo, ko


# ============================================================================
# Op 5: sidewinder_stage_rms_pair_cat
# ============================================================================

@torch.library.custom_op("hula::sidewinder_stage_rms_pair_cat_fwd", mutates_args=())
def _stage_rms_fwd_op(
    h: torch.Tensor, stage_vec: torch.Tensor, anchor: torch.Tensor, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().stage_rms_pair_cat_fwd(h, stage_vec, anchor, eps, need_saved)
    return out[0], out[1], out[2], out[3]


@_stage_rms_fwd_op.register_fake
def _stage_rms_fwd_fake(
    h: torch.Tensor, stage_vec: torch.Tensor, anchor: torch.Tensor, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del stage_vec, anchor, eps
    n, d = h.shape
    f32 = dict(device=h.device, dtype=torch.float32)
    rh = torch.empty((n,), **f32) if need_saved else torch.empty((0,), **f32)
    ra = torch.empty((n,), **f32) if need_saved else torch.empty((0,), **f32)
    return torch.empty_like(h), torch.empty((n, 2 * d), device=h.device, dtype=h.dtype), rh, ra


@torch.library.custom_op("hula::sidewinder_stage_rms_pair_cat_bwd", mutates_args=())
def _stage_rms_bwd_op(
    hs: torch.Tensor,
    anchor: torch.Tensor,
    rh: torch.Tensor,
    ra: torch.Tensor,
    dhs: torch.Tensor,
    dgate_in: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().stage_rms_pair_cat_bwd(hs, anchor, rh, ra, dhs, dgate_in)
    return out[0], out[1], out[2]


@_stage_rms_bwd_op.register_fake
def _stage_rms_bwd_fake(
    hs: torch.Tensor,
    anchor: torch.Tensor,
    rh: torch.Tensor,
    ra: torch.Tensor,
    dhs: torch.Tensor,
    dgate_in: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del rh, ra, dhs, dgate_in
    return (
        torch.empty_like(hs),
        torch.empty((hs.shape[1],), device=hs.device, dtype=torch.float32),
        torch.empty_like(anchor),
    )


def _stage_rms_setup(ctx, inputs, output):
    _h, stage_vec, anchor, _eps, _need_saved = inputs
    hs, _gate_in, rh, ra = output
    ctx.stage_dtype = stage_vec.dtype
    ctx.save_for_backward(hs, anchor, rh, ra)


def _stage_rms_backward(ctx, dhs, dgate_in, _grh, _gra):
    hs, anchor, rh, ra = ctx.saved_tensors
    if not any(ctx.needs_input_grad[:3]):
        return None, None, None, None, None
    dhs_t = dhs.to(hs.dtype) if dhs is not None else torch.empty((0,), device=hs.device, dtype=hs.dtype)
    dg_t = (
        dgate_in.to(hs.dtype)
        if dgate_in is not None
        else torch.zeros((hs.shape[0], 2 * hs.shape[1]), device=hs.device, dtype=hs.dtype)
    )
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dh, dstage, da = _stage_rms_bwd_op(hs, anchor, rh, ra, dhs_t, dg_t)
    return (
        dh if ctx.needs_input_grad[0] else None,
        dstage.to(ctx.stage_dtype) if ctx.needs_input_grad[1] else None,
        da if ctx.needs_input_grad[2] else None,
        None,
        None,
    )


_stage_rms_fwd_op.register_autograd(_stage_rms_backward, setup_context=_stage_rms_setup)


def sidewinder_stage_rms_pair_cat_custom(
    h: torch.Tensor, stage_vec: torch.Tensor, anchor: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        not h.is_cuda
        or h.shape != anchor.shape
        or h.shape[-1] != 512
        or stage_vec.numel() != 512
        or h.dtype not in (torch.float32, torch.bfloat16)
    ):
        return sidewinder_stage_rms_pair_cat_torch(h, stage_vec, anchor, eps=eps)
    lead = h.shape[:-1]
    n = h.numel() // 512
    h2 = h.reshape(n, 512)
    a2 = anchor.to(h.dtype).reshape(n, 512)
    sv = stage_vec.reshape(512)
    need_saved = torch.is_grad_enabled() and (h2.requires_grad or sv.requires_grad or a2.requires_grad)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        hs, gate_in, _, _ = _stage_rms_fwd_op(h2, sv, a2, float(eps), need_saved)
    return hs.reshape(*lead, 512), gate_in.reshape(*lead, 1024)


# ============================================================================
# Op 6: sidewinder_sigmoid_blend
# ============================================================================

@torch.library.custom_op("hula::sidewinder_sigmoid_blend_fwd", mutates_args=())
def _sigmoid_blend_fwd_op(raw_g: torch.Tensor, h: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    return _ext().sigmoid_blend_fwd(raw_g, h, anchor)


@_sigmoid_blend_fwd_op.register_fake
def _sigmoid_blend_fwd_fake(raw_g: torch.Tensor, h: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    del raw_g, anchor
    return torch.empty_like(h)


@torch.library.custom_op("hula::sidewinder_sigmoid_blend_bwd", mutates_args=())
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


def sidewinder_sigmoid_blend_custom(
    raw_gate: torch.Tensor, h: torch.Tensor, anchor: torch.Tensor
) -> torch.Tensor:
    if (
        not h.is_cuda
        or raw_gate.shape != h.shape
        or anchor.shape != h.shape
        or h.numel() % 8 != 0
        or h.dtype not in (torch.float32, torch.bfloat16)
    ):
        return sidewinder_sigmoid_blend_torch(raw_gate, h, anchor)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _sigmoid_blend_fwd_op(raw_gate.to(h.dtype), h, anchor.to(h.dtype))


# ============================================================================
# Op 7: sidewinder_mlp_norm_delta_cat
# ============================================================================

@torch.library.custom_op("hula::sidewinder_mlp_norm_delta_cat_fwd", mutates_args=())
def _mlp_norm_delta_fwd_op(
    h: torch.Tensor, anchor: torch.Tensor, norm_w: torch.Tensor, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().mlp_norm_delta_cat_fwd(h, anchor, norm_w, eps, need_saved)
    return out[0], out[1], out[2], out[3]


@_mlp_norm_delta_fwd_op.register_fake
def _mlp_norm_delta_fwd_fake(
    h: torch.Tensor, anchor: torch.Tensor, norm_w: torch.Tensor, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del anchor, norm_w, eps
    n, d = h.shape
    f32 = dict(device=h.device, dtype=torch.float32)
    rh = torch.empty((n,), **f32) if need_saved else torch.empty((0,), **f32)
    rd = torch.empty((n,), **f32) if need_saved else torch.empty((0,), **f32)
    return torch.empty_like(h), torch.empty((n, 2 * d), device=h.device, dtype=h.dtype), rh, rd


@torch.library.custom_op("hula::sidewinder_mlp_norm_delta_cat_bwd", mutates_args=())
def _mlp_norm_delta_bwd_op(
    h: torch.Tensor,
    anchor: torch.Tensor,
    norm_w: torch.Tensor,
    rh: torch.Tensor,
    rd: torch.Tensor,
    dzm: torch.Tensor,
    drouter_in: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().mlp_norm_delta_cat_bwd(h, anchor, norm_w, rh, rd, dzm, drouter_in)
    return out[0], out[1], out[2]


@_mlp_norm_delta_bwd_op.register_fake
def _mlp_norm_delta_bwd_fake(
    h: torch.Tensor,
    anchor: torch.Tensor,
    norm_w: torch.Tensor,
    rh: torch.Tensor,
    rd: torch.Tensor,
    dzm: torch.Tensor,
    drouter_in: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del rh, rd, dzm, drouter_in
    return torch.empty_like(h), torch.empty_like(anchor), torch.empty_like(norm_w, dtype=torch.float32)


def _mlp_norm_delta_setup(ctx, inputs, output):
    h, anchor, norm_w, _eps, _need_saved = inputs
    _zm, _ri, rh, rd = output
    ctx.w_dtype = norm_w.dtype
    ctx.save_for_backward(h, anchor, norm_w, rh, rd)


def _mlp_norm_delta_backward(ctx, dzm, drouter_in, _grh, _grd):
    h, anchor, norm_w, rh, rd = ctx.saved_tensors
    if not any(ctx.needs_input_grad[:3]):
        return None, None, None, None, None
    dzm_t = dzm.to(h.dtype) if dzm is not None else torch.empty((0,), device=h.device, dtype=h.dtype)
    dr_t = drouter_in.to(h.dtype) if drouter_in is not None else torch.empty((0,), device=h.device, dtype=h.dtype)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dh, da, dw = _mlp_norm_delta_bwd_op(h, anchor, norm_w, rh, rd, dzm_t, dr_t)
    return (
        dh if ctx.needs_input_grad[0] else None,
        da if ctx.needs_input_grad[1] else None,
        dw.to(ctx.w_dtype) if ctx.needs_input_grad[2] else None,
        None,
        None,
    )


_mlp_norm_delta_fwd_op.register_autograd(_mlp_norm_delta_backward, setup_context=_mlp_norm_delta_setup)


def sidewinder_mlp_norm_delta_cat_custom(
    h: torch.Tensor, anchor: torch.Tensor, norm_w: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        not h.is_cuda
        or h.shape != anchor.shape
        or h.shape[-1] != 512
        or norm_w.numel() != 512
        or h.dtype not in (torch.float32, torch.bfloat16)
    ):
        return sidewinder_mlp_norm_delta_cat_torch(h, anchor, norm_w, eps=eps)
    lead = h.shape[:-1]
    n = h.numel() // 512
    h2 = h.reshape(n, 512)
    a2 = anchor.to(h.dtype).reshape(n, 512)
    need_saved = torch.is_grad_enabled() and (h2.requires_grad or a2.requires_grad or norm_w.requires_grad)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        zm, router_in, _, _ = _mlp_norm_delta_fwd_op(h2, a2, norm_w, float(eps), need_saved)
    return zm.reshape(*lead, 512), router_in.reshape(*lead, 1024)


# ============================================================================
# Op 8: sidewinder_moe_permute
# ============================================================================

@torch.library.custom_op("hula::sidewinder_moe_permute_fwd", mutates_args=())
def _moe_permute_fwd_op(
    z: torch.Tensor, idx: torch.Tensor, n_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().moe_permute_fwd(z, idx, n_experts)
    return out[0], out[1], out[2], out[3]


@_moe_permute_fwd_op.register_fake
def _moe_permute_fwd_fake(
    z: torch.Tensor, idx: torch.Tensor, n_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del idx
    n, d = z.shape
    i32 = dict(device=z.device, dtype=torch.int32)
    return (
        torch.empty((2 * n, d), device=z.device, dtype=z.dtype),
        torch.empty((n_experts,), **i32),
        torch.empty((2 * n,), **i32),
        torch.empty((n, 2), **i32),
    )


@torch.library.custom_op("hula::sidewinder_moe_permute_bwd", mutates_args=())
def _moe_permute_bwd_op(dsorted_z: torch.Tensor, tok_to_sorted: torch.Tensor) -> torch.Tensor:
    return _ext().moe_permute_bwd(dsorted_z, tok_to_sorted)


@_moe_permute_bwd_op.register_fake
def _moe_permute_bwd_fake(dsorted_z: torch.Tensor, tok_to_sorted: torch.Tensor) -> torch.Tensor:
    return torch.empty((tok_to_sorted.shape[0], dsorted_z.shape[1]), device=dsorted_z.device, dtype=dsorted_z.dtype)


def _moe_permute_setup(ctx, inputs, output):
    z, _idx, _n_exp = inputs
    _sz, _offs, _st, tok_to_sorted = output
    ctx.z_dtype = z.dtype
    ctx.save_for_backward(tok_to_sorted)


def _moe_permute_backward(ctx, dsorted_z, _goffs, _gst, _gt2s):
    (tok_to_sorted,) = ctx.saved_tensors
    if not ctx.needs_input_grad[0] or dsorted_z is None:
        return None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dz = _moe_permute_bwd_op(dsorted_z.to(ctx.z_dtype), tok_to_sorted)
    return dz, None, None


_moe_permute_fwd_op.register_autograd(_moe_permute_backward, setup_context=_moe_permute_setup)


def sidewinder_moe_permute_custom(
    z_flat: torch.Tensor, idx: torch.Tensor, n_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        not z_flat.is_cuda
        or z_flat.ndim != 2
        or z_flat.shape[1] != 512
        or idx.ndim != 2
        or idx.shape[1] != 2
        or n_experts > 32
        or z_flat.dtype not in (torch.float32, torch.bfloat16)
    ):
        return sidewinder_moe_permute_torch(z_flat, idx, n_experts)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _moe_permute_fwd_op(z_flat, idx, int(n_experts))


# ============================================================================
# Op 9: sidewinder_moe_unpermute_add
# ============================================================================

@torch.library.custom_op("hula::sidewinder_moe_unpermute_add_fwd", mutates_args=())
def _moe_unpermute_fwd_op(
    sorted_out: torch.Tensor,
    weights: torch.Tensor,
    tok_to_sorted: torch.Tensor,
    h_resid: torch.Tensor,
    y_shared: torch.Tensor,
) -> torch.Tensor:
    return _ext().moe_unpermute_add_fwd(sorted_out, weights, tok_to_sorted, h_resid, y_shared)


@_moe_unpermute_fwd_op.register_fake
def _moe_unpermute_fwd_fake(
    sorted_out: torch.Tensor,
    weights: torch.Tensor,
    tok_to_sorted: torch.Tensor,
    h_resid: torch.Tensor,
    y_shared: torch.Tensor,
) -> torch.Tensor:
    del sorted_out, weights, tok_to_sorted, y_shared
    return torch.empty_like(h_resid)


@torch.library.custom_op("hula::sidewinder_moe_unpermute_add_bwd", mutates_args=())
def _moe_unpermute_bwd_op(
    sorted_out: torch.Tensor, weights: torch.Tensor, tok_to_sorted: torch.Tensor, dy: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().moe_unpermute_add_bwd(sorted_out, weights, tok_to_sorted, dy)
    return out[0], out[1]


@_moe_unpermute_bwd_op.register_fake
def _moe_unpermute_bwd_fake(
    sorted_out: torch.Tensor, weights: torch.Tensor, tok_to_sorted: torch.Tensor, dy: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    del tok_to_sorted, dy
    return torch.empty_like(sorted_out), torch.empty_like(weights, dtype=torch.float32)


def _moe_unpermute_setup(ctx, inputs, output):
    sorted_out, weights, tok_to_sorted, h_resid, y_shared = inputs
    del output
    ctx.w_dtype = weights.dtype
    ctx.h_dtype = h_resid.dtype
    ctx.ys_dtype = y_shared.dtype
    ctx.save_for_backward(sorted_out, weights, tok_to_sorted)


def _moe_unpermute_backward(ctx, dy):
    sorted_out, weights, tok_to_sorted = ctx.saved_tensors
    if not any(ctx.needs_input_grad):
        return None, None, None, None, None
    dso = dw = None
    if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
        with torch.amp.autocast(device_type="cuda", enabled=False):
            dso_c, dw_c = _moe_unpermute_bwd_op(sorted_out, weights, tok_to_sorted, dy.to(sorted_out.dtype))
        if ctx.needs_input_grad[0]:
            dso = dso_c
        if ctx.needs_input_grad[1]:
            dw = dw_c.to(ctx.w_dtype)
    dh = dy.to(ctx.h_dtype) if ctx.needs_input_grad[3] else None
    dys = dy.to(ctx.ys_dtype) if ctx.needs_input_grad[4] else None
    return dso, dw, None, dh, dys


_moe_unpermute_fwd_op.register_autograd(_moe_unpermute_backward, setup_context=_moe_unpermute_setup)


def sidewinder_moe_unpermute_add_custom(
    sorted_out: torch.Tensor,
    weights: torch.Tensor,
    tok_to_sorted: torch.Tensor,
    sorted_tok: torch.Tensor,
    h_resid: torch.Tensor,
    y_shared: torch.Tensor,
) -> torch.Tensor:
    if (
        not h_resid.is_cuda
        or h_resid.ndim != 2
        or h_resid.shape[1] != 512
        or tok_to_sorted.ndim != 2
        or tok_to_sorted.shape[1] != 2
        or h_resid.dtype not in (torch.float32, torch.bfloat16)
    ):
        return sidewinder_moe_unpermute_add_torch(
            sorted_out, weights, tok_to_sorted, sorted_tok, h_resid, y_shared
        )
    dt = h_resid.dtype
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _moe_unpermute_fwd_op(
            sorted_out.to(dt), weights, tok_to_sorted.to(torch.int32), h_resid, y_shared.to(dt)
        )


# ============================================================================
# Op 10: sidewinder_dual_ce_kl_loss
# ============================================================================

@torch.library.custom_op("hula::sidewinder_dual_ce_kl_fwd", mutates_args=())
def _dual_ce_kl_fwd_op(
    z1: torch.Tensor,
    z4: torch.Tensor,
    targets: torch.Tensor,
    token_weights: torch.Tensor,
    weight_denom: float,
    w_stage1: float,
    w_kl: float,
    kl_temp: float,
    need_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().dual_ce_kl_fwd(
        z1, z4, targets, token_weights, weight_denom, w_stage1, w_kl, kl_temp, need_grad
    )
    return out[0], out[1], out[2], out[3], out[4]


@_dual_ce_kl_fwd_op.register_fake
def _dual_ce_kl_fwd_fake(
    z1: torch.Tensor,
    z4: torch.Tensor,
    targets: torch.Tensor,
    token_weights: torch.Tensor,
    weight_denom: float,
    w_stage1: float,
    w_kl: float,
    kl_temp: float,
    need_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del z4, targets, token_weights, weight_denom, w_stage1, w_kl, kl_temp
    f32 = dict(device=z1.device, dtype=torch.float32)
    dz1 = torch.empty_like(z1) if need_grad else torch.empty((0,), device=z1.device, dtype=z1.dtype)
    return torch.empty((), **f32), torch.empty((), **f32), torch.empty((), **f32), torch.empty((), **f32), dz1


@torch.library.custom_op("hula::sidewinder_dual_ce_kl_bwd", mutates_args=())
def _dual_ce_kl_bwd_op(saved_dz1: torch.Tensor, dloss: torch.Tensor) -> torch.Tensor:
    return _ext().dual_ce_kl_bwd(saved_dz1, dloss)


@_dual_ce_kl_bwd_op.register_fake
def _dual_ce_kl_bwd_fake(saved_dz1: torch.Tensor, dloss: torch.Tensor) -> torch.Tensor:
    del dloss
    return torch.empty_like(saved_dz1)


def _dual_ce_kl_setup(ctx, inputs, output):
    del inputs
    _loss, _ce1, _kl, _agree, saved_dz1 = output
    ctx.save_for_backward(saved_dz1)


def _dual_ce_kl_backward(ctx, dloss, _dce1, _dkl, _dagree, _ddz1):
    (saved_dz1,) = ctx.saved_tensors
    if not ctx.needs_input_grad[0] or dloss is None:
        return (None,) * 9
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dz1 = _dual_ce_kl_bwd_op(saved_dz1, dloss)
    return dz1, None, None, None, None, None, None, None, None


_dual_ce_kl_fwd_op.register_autograd(_dual_ce_kl_backward, setup_context=_dual_ce_kl_setup)


def sidewinder_dual_ce_kl_loss_custom(
    z1: torch.Tensor,
    z4_det: torch.Tensor,
    targets: torch.Tensor,
    token_weights: torch.Tensor,
    weight_denom: float,
    w_stage1: float,
    w_kl: float,
    kl_temp: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        not z1.is_cuda
        or z1.dtype not in (torch.float32, torch.bfloat16)
        or z1.shape[-1] != z4_det.shape[-1]
    ):
        return sidewinder_dual_ce_kl_loss_torch(
            z1, z4_det, targets, token_weights, weight_denom, w_stage1, w_kl, kl_temp
        )
    v = z1.shape[-1]
    z1_2d = z1.reshape(-1, v)
    z4_2d = z4_det.detach().to(z1.dtype).reshape(-1, v)
    t_1d = targets.reshape(-1)
    w_1d = token_weights.reshape(-1)
    need_grad = torch.is_grad_enabled() and z1_2d.requires_grad
    with torch.amp.autocast(device_type="cuda", enabled=False):
        loss, ce1, kl, agree, _ = _dual_ce_kl_fwd_op(
            z1_2d, z4_2d, t_1d, w_1d, float(weight_denom), float(w_stage1), float(w_kl), float(kl_temp), need_grad
        )
    return loss, ce1, kl, agree


# ============================================================================
# Ops 11-14: Wavefront & Serial Decode Kernels (M<=4, B=1, 100% bit-exact M=4 == M=1)
# ============================================================================

def sidewinder_wavefront_sync_anchor_decode_custom(
    h_pack: torch.Tensor,
    anchor_pack: torch.Tensor,
    e_stage: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    b_up: torch.Tensor,
    stages: list[int],
    eps: float = 1e-6,
) -> torch.Tensor:
    m = h_pack.shape[0]
    if (
        not h_pack.is_cuda
        or torch.is_grad_enabled()
        or m < 1
        or m > 4
        or h_pack.shape != (m, 512)
        or w_down.shape != (64, 1024)
        or w_up.shape != (512, 64)
        or h_pack.dtype not in (torch.float32, torch.bfloat16)
    ):
        return sidewinder_wavefront_sync_anchor_decode_torch(
            h_pack, anchor_pack, e_stage, w_down, w_up, b_up, stages, eps=eps
        )
    s0 = int(stages[0])
    s1 = int(stages[1]) if m > 1 else 0
    s2 = int(stages[2]) if m > 2 else 0
    s3 = int(stages[3]) if m > 3 else 0
    dt = _active_dtype(h_pack)
    hc = h_pack if h_pack.dtype == dt else h_pack.to(dt)
    ac = anchor_pack if anchor_pack.dtype == dt else anchor_pack.to(dt)
    # Keep weights in native dtype (BF16 or FP32) for zero cast overhead
    w_dt = w_down.dtype
    es = e_stage if e_stage.dtype == w_dt else e_stage.to(w_dt)
    wu = w_up if w_up.dtype == w_dt else w_up.to(w_dt)
    return _ext().wavefront_sync_anchor_decode(hc, ac, es, w_down, wu, b_up, s0, s1, s2, s3, float(eps))


def sidewinder_wavefront_attn_decode_custom(
    h_pack: torch.Tensor,
    attn_norm_w: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    wo: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    k_banks: torch.Tensor,
    v_banks: torch.Tensor,
    bank_indices: list[int],
    positions: list[int],
    n_q_heads: int = 8,
    n_kv_heads: int = 4,
    rotary_dim: int = 32,
    eps: float = 1e-6,
) -> torch.Tensor:
    m = h_pack.shape[0]
    if (
        not h_pack.is_cuda
        or torch.is_grad_enabled()
        or m < 1
        or m > 4
        or h_pack.shape != (m, 512)
        or n_q_heads != 8
        or n_kv_heads != 4
        or rotary_dim % 2 != 0
        or rotary_dim > 64
        or k_banks.shape[1] != 1
        or k_banks.shape[2] != 4
        or k_banks.shape[4] != 64
        or not k_banks.is_contiguous()
        or not v_banks.is_contiguous()
        or h_pack.dtype not in (torch.float32, torch.bfloat16)
        or k_banks.dtype not in (torch.float32, torch.bfloat16)
    ):
        return sidewinder_wavefront_attn_decode_torch(
            h_pack,
            attn_norm_w,
            wq,
            wk,
            wv,
            wo,
            q_norm_w,
            k_norm_w,
            rope_cos,
            rope_sin,
            k_banks,
            v_banks,
            bank_indices,
            positions,
            n_q_heads=n_q_heads,
            n_kv_heads=n_kv_heads,
            rotary_dim=rotary_dim,
            eps=eps,
        )
    b0 = int(bank_indices[0])
    b1 = int(bank_indices[1]) if m > 1 else 0
    b2 = int(bank_indices[2]) if m > 2 else 0
    b3 = int(bank_indices[3]) if m > 3 else 0
    p0 = int(positions[0])
    p1 = int(positions[1]) if m > 1 else 0
    p2 = int(positions[2]) if m > 2 else 0
    p3 = int(positions[3]) if m > 3 else 0
    dt = _active_dtype(h_pack)
    hc = h_pack if h_pack.dtype == dt else h_pack.to(dt)
    w_dt = wq.dtype
    wkc = wk if wk.dtype == w_dt else wk.to(w_dt)
    wvc = wv if wv.dtype == w_dt else wv.to(w_dt)
    woc = wo if wo.dtype == w_dt else wo.to(w_dt)
    return _ext().wavefront_attn_decode(
        hc,
        attn_norm_w,
        wq,
        wkc,
        wvc,
        woc,
        q_norm_w,
        k_norm_w,
        rope_cos,
        rope_sin,
        k_banks,
        v_banks,
        b0,
        b1,
        b2,
        b3,
        p0,
        p1,
        p2,
        p3,
        int(rotary_dim),
        float(eps),
    )


def sidewinder_wavefront_moe_decode_custom(
    h_pack: torch.Tensor,
    anchor_pack: torch.Tensor,
    mlp_norm_w: torch.Tensor,
    router_w: torch.Tensor,
    load_balance_bias: torch.Tensor,
    sh_gate: torch.Tensor,
    sh_up: torch.Tensor,
    sh_down: torch.Tensor,
    r_gate: torch.Tensor,
    r_up: torch.Tensor,
    r_down: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    m = h_pack.shape[0]
    if (
        not h_pack.is_cuda
        or torch.is_grad_enabled()
        or m < 1
        or m > 4
        or h_pack.shape != (m, 512)
        or r_gate.shape != (32, 256, 512)
        or sh_gate.shape != (256, 512)
        or router_w.shape != (32, 1024)
        or h_pack.dtype not in (torch.float32, torch.bfloat16)
        or not _ext().has_wave_sm64()
    ):
        return sidewinder_wavefront_moe_decode_torch(
            h_pack,
            anchor_pack,
            mlp_norm_w,
            router_w,
            load_balance_bias,
            sh_gate,
            sh_up,
            sh_down,
            r_gate,
            r_up,
            r_down,
            eps=eps,
        )
    dt = _active_dtype(h_pack)
    hc = h_pack if h_pack.dtype == dt else h_pack.to(dt)
    ac = anchor_pack if anchor_pack.dtype == dt else anchor_pack.to(dt)
    out = _ext().wavefront_moe_decode(
        hc, ac, mlp_norm_w, router_w, load_balance_bias, sh_gate, sh_up, sh_down, r_gate, r_up, r_down, float(eps)
    )
    return out[0], out[1]


def sidewinder_lm_head_argmax_decode_custom(h_pack: torch.Tensor, tok_emb_w: torch.Tensor) -> torch.Tensor:
    m = h_pack.shape[0]
    if (
        not h_pack.is_cuda
        or torch.is_grad_enabled()
        or m < 1
        or m > 4
        or h_pack.shape != (m, 512)
        or tok_emb_w.shape[1] != 512
        or h_pack.dtype not in (torch.float32, torch.bfloat16)
    ):
        return sidewinder_lm_head_argmax_decode_torch(h_pack, tok_emb_w)
    dt = _active_dtype(h_pack)
    hc = h_pack if h_pack.dtype == dt else h_pack.to(dt)
    return _ext().lm_head_argmax_decode(hc, tok_emb_w)


def sidewinder_dense_swiglu_decode_custom(
    h_pack: torch.Tensor,
    in_norm_w: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    final_norm_w: torch.Tensor | None = None,
    draft_w1: torch.Tensor | None = None,
    draft_w2: torch.Tensor | None = None,
    draft_row_idx: int = -1,
    eps: float = 1e-6,
) -> torch.Tensor:
    m = h_pack.shape[0]
    f_dim = w_gate.shape[0]
    has_draft = draft_row_idx >= 0 and draft_w1 is not None and draft_w2 is not None
    if (
        not h_pack.is_cuda
        or torch.is_grad_enabled()
        or m < 1
        or m > 2
        or h_pack.shape != (m, 512)
        or in_norm_w.numel() != 512
        or w_gate.shape != (f_dim, 512)
        or w_up.shape != (f_dim, 512)
        or w_down.shape != (512, f_dim)
        or f_dim > 1280
        or f_dim % 16 != 0
        or (final_norm_w is not None and final_norm_w.numel() != 512)
        or (has_draft and (draft_row_idx >= m or draft_w1.shape != (64, 512) or draft_w2.shape != (512, 64)))
        or h_pack.dtype not in (torch.float32, torch.bfloat16)
        or not _ext().has_wave_sm64()
    ):
        return sidewinder_dense_swiglu_decode_torch(
            h_pack,
            in_norm_w,
            w_gate,
            w_up,
            w_down,
            final_norm_w=final_norm_w,
            draft_w1=draft_w1,
            draft_w2=draft_w2,
            draft_row_idx=draft_row_idx,
            eps=eps,
        )
    dt = _active_dtype(h_pack)
    hc = h_pack if h_pack.dtype == dt else h_pack.to(dt)
    empty_t = torch.empty((0,), device=h_pack.device, dtype=w_gate.dtype)
    fnw = final_norm_w if final_norm_w is not None else empty_t
    dw1 = draft_w1 if has_draft and draft_w1 is not None else empty_t
    dw2 = draft_w2 if has_draft and draft_w2 is not None else empty_t
    return _ext().dense_swiglu_decode(
        hc, in_norm_w, w_gate, w_up, w_down, fnw, dw1, dw2, int(draft_row_idx if has_draft else -1), float(eps)
    )
