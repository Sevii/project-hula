"""Blackwell (sm_120) CUDA bindings and torch.compile-clean custom_ops for Nautilus-24M."""

from __future__ import annotations

from pathlib import Path

import torch

from models.nautilus24.kernels.torch_ops import (
    nautilus_convex_anchor_blend_torch,
    nautilus_dual_rms_cat_torch,
    nautilus_moe_decode_torch,
    nautilus_qnorm_partial_rope_pack_torch,
    nautilus_rms_free_torch,
    nautilus_stack_read_top_torch,
    nautilus_stack_update_torch,
)
from shared.kernels.cuda_loader import load_cuda_extension

_SRC = str(Path(__file__).resolve().parent / "stack_ops.cu")


def _ext():
    return load_cuda_extension("hula_nautilus24_stack_ops", (_SRC,))


# ============================================================================
# Op 1: nautilus_stack_read_top
# ============================================================================

@torch.library.custom_op("hula::nautilus_stack_read_top_fwd", mutates_args=())
def _stack_read_top_fwd_op(chambers: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    return _ext().stack_read_top_fwd(chambers, alpha)


@_stack_read_top_fwd_op.register_fake
def _stack_read_top_fwd_fake(chambers: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    del alpha
    return torch.empty((chambers.shape[0], chambers.shape[2]), device=chambers.device, dtype=torch.float32)


@torch.library.custom_op("hula::nautilus_stack_read_top_bwd", mutates_args=())
def _stack_read_top_bwd_op(
    chambers: torch.Tensor, alpha: torch.Tensor, g_top: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().stack_read_top_bwd(chambers, alpha, g_top)
    return out[0], out[1]


@_stack_read_top_bwd_op.register_fake
def _stack_read_top_bwd_fake(
    chambers: torch.Tensor, alpha: torch.Tensor, g_top: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    del g_top
    return torch.empty_like(chambers), torch.empty_like(alpha, dtype=torch.float32)


def _stack_read_top_setup(ctx, inputs, output):
    chambers, alpha = inputs
    del output
    ctx.save_for_backward(chambers, alpha)


def _stack_read_top_backward(ctx, g_top):
    chambers, alpha = ctx.saved_tensors
    if not ctx.needs_input_grad[0] and not ctx.needs_input_grad[1]:
        return None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        d_ch, d_al = _stack_read_top_bwd_op(chambers, alpha, g_top.float())
    return (d_ch if ctx.needs_input_grad[0] else None), (d_al if ctx.needs_input_grad[1] else None)


_stack_read_top_fwd_op.register_autograd(_stack_read_top_backward, setup_context=_stack_read_top_setup)


def nautilus_stack_read_top_custom(chambers: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    if (
        not chambers.is_cuda
        or chambers.ndim < 3
        or chambers.shape[-2] > 32
        or chambers.shape[-1] % 2 != 0
        or chambers.dtype not in (torch.float32, torch.bfloat16)
    ):
        return nautilus_stack_read_top_torch(chambers, alpha)
    lead = chambers.shape[:-3]
    s, depth, ds = chambers.shape[-3:]
    ns = chambers.numel() // (depth * ds)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        out = _stack_read_top_fwd_op(chambers.reshape(ns, depth, ds), alpha.float().reshape(ns, depth))
    return out.reshape(*lead, s * ds)


# ============================================================================
# Op 2: nautilus_stack_update
# ============================================================================

@torch.library.custom_op("hula::nautilus_stack_update_fwd", mutates_args=())
def _stack_update_fwd_op(
    chambers: torch.Tensor,
    alpha: torch.Tensor,
    logits: torch.Tensor,
    v_new: torch.Tensor,
    tau: torch.Tensor,
    mode_id: int,
    use_ste: bool,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().stack_update_fwd(chambers, alpha, logits, v_new, tau, mode_id, use_ste, need_saved)
    return out[0], out[1], out[2], out[3]


@_stack_update_fwd_op.register_fake
def _stack_update_fwd_fake(
    chambers: torch.Tensor,
    alpha: torch.Tensor,
    logits: torch.Tensor,
    v_new: torch.Tensor,
    tau: torch.Tensor,
    mode_id: int,
    use_ste: bool,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del logits, v_new, tau, mode_id, use_ste
    ns, depth = alpha.shape
    weff = (
        torch.empty((ns, depth), device=chambers.device, dtype=torch.float32)
        if need_saved
        else torch.empty((0,), device=chambers.device, dtype=torch.float32)
    )
    return (
        torch.empty_like(chambers),
        torch.empty_like(alpha, dtype=torch.float32),
        torch.empty((ns, 4), device=chambers.device, dtype=torch.float32),
        weff,
    )


@torch.library.custom_op("hula::nautilus_stack_update_bwd", mutates_args=())
def _stack_update_bwd_op(
    chambers: torch.Tensor,
    alpha: torch.Tensor,
    logits: torch.Tensor,
    v_new: torch.Tensor,
    tau: torch.Tensor,
    w_eff: torch.Tensor,
    g_chambers_n: torch.Tensor,
    g_alpha_n: torch.Tensor,
    g_probs: torch.Tensor,
    mode_id: int,
    use_ste: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().stack_update_bwd(
        chambers, alpha, logits, v_new, tau, w_eff, g_chambers_n, g_alpha_n, g_probs, mode_id, use_ste
    )
    return out[0], out[1], out[2], out[3]


@_stack_update_bwd_op.register_fake
def _stack_update_bwd_fake(
    chambers: torch.Tensor,
    alpha: torch.Tensor,
    logits: torch.Tensor,
    v_new: torch.Tensor,
    tau: torch.Tensor,
    w_eff: torch.Tensor,
    g_chambers_n: torch.Tensor,
    g_alpha_n: torch.Tensor,
    g_probs: torch.Tensor,
    mode_id: int,
    use_ste: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del tau, w_eff, g_chambers_n, g_alpha_n, g_probs, mode_id, use_ste
    return (
        torch.empty_like(chambers),
        torch.empty_like(alpha, dtype=torch.float32),
        torch.empty_like(logits, dtype=torch.float32),
        torch.empty_like(v_new),
    )


def _stack_update_setup(ctx, inputs, output):
    chambers, alpha, logits, v_new, tau, mode_id, use_ste, _need_saved = inputs
    _ch_n, _al_n, _probs, w_eff = output
    ctx.mode_id = int(mode_id)
    ctx.use_ste = bool(use_ste)
    ctx.save_for_backward(chambers, alpha, logits, v_new, tau, w_eff)


def _stack_update_backward(ctx, g_ch_n, g_al_n, g_probs, _g_weff):
    chambers, alpha, logits, v_new, tau, w_eff = ctx.saved_tensors
    dev = chambers.device
    gch = torch.empty((0,), device=dev, dtype=chambers.dtype) if g_ch_n is None else g_ch_n.to(chambers.dtype)
    gal = torch.empty((0,), device=dev, dtype=torch.float32) if g_al_n is None else g_al_n.float()
    gpr = torch.empty((0,), device=dev, dtype=torch.float32) if g_probs is None else g_probs.float()
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dch, dal, dlg, dvn = _stack_update_bwd_op(
            chambers, alpha, logits, v_new, tau, w_eff, gch, gal, gpr, ctx.mode_id, ctx.use_ste
        )
    return (
        dch if ctx.needs_input_grad[0] else None,
        dal if ctx.needs_input_grad[1] else None,
        dlg if ctx.needs_input_grad[2] else None,
        dvn if ctx.needs_input_grad[3] else None,
        None,
        None,
        None,
        None,
    )


_stack_update_fwd_op.register_autograd(_stack_update_backward, setup_context=_stack_update_setup)


def nautilus_stack_update_custom(
    chambers: torch.Tensor,
    alpha: torch.Tensor,
    logits: torch.Tensor,
    v_new: torch.Tensor,
    tau: torch.Tensor,
    mode_id: int = 0,
    use_ste: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        not chambers.is_cuda
        or chambers.ndim < 3
        or chambers.shape[-2] > 32
        or chambers.shape[-1] % 2 != 0
        or chambers.dtype not in (torch.float32, torch.bfloat16)
    ):
        return nautilus_stack_update_torch(
            chambers, alpha, logits, v_new, tau, mode_id=mode_id, use_ste=use_ste
        )
    lead = chambers.shape[:-2]  # (..., S)
    depth, ds = chambers.shape[-2:]
    ns = chambers.numel() // (depth * ds)
    ch3 = chambers.reshape(ns, depth, ds)
    al2 = alpha.float().reshape(ns, depth)
    lg2 = logits.float().reshape(ns, 4)
    vn2 = v_new.to(chambers.dtype).reshape(ns, ds)
    tau1 = tau.float().reshape(1)
    need_saved = torch.is_grad_enabled() and any(t.requires_grad for t in (ch3, al2, lg2, vn2))
    with torch.amp.autocast(device_type="cuda", enabled=False):
        ch_n, al_n, probs, _ = _stack_update_fwd_op(
            ch3, al2, lg2, vn2, tau1, int(mode_id), bool(use_ste), need_saved
        )
    return (
        ch_n.reshape(*lead, depth, ds),
        al_n.reshape(*lead, depth),
        probs.reshape(*lead, 4),
    )


# ============================================================================
# Op 3: nautilus_moe_decode (inference/decode M <= 8 fast path)
# ============================================================================

@torch.library.custom_op("hula::nautilus_moe_decode_fwd", mutates_args=())
def _moe_decode_fwd_op(
    z: torch.Tensor,
    idx: torch.Tensor,
    weights: torch.Tensor,
    r_gate: torch.Tensor,
    r_up: torch.Tensor,
    r_down: torch.Tensor,
) -> torch.Tensor:
    return _ext().moe_decode_fwd(z, idx, weights, r_gate, r_up, r_down)


@_moe_decode_fwd_op.register_fake
def _moe_decode_fwd_fake(
    z: torch.Tensor,
    idx: torch.Tensor,
    weights: torch.Tensor,
    r_gate: torch.Tensor,
    r_up: torch.Tensor,
    r_down: torch.Tensor,
) -> torch.Tensor:
    del idx, weights, r_gate, r_up, r_down
    return torch.empty_like(z)


def nautilus_moe_decode_custom(
    z: torch.Tensor,
    idx: torch.Tensor,
    weights: torch.Tensor,
    r_gate: torch.Tensor,
    r_up: torch.Tensor,
    r_down: torch.Tensor,
) -> torch.Tensor:
    if (
        not z.is_cuda
        or torch.is_grad_enabled()
        or z.shape[0] > 8
        or z.shape[1] % 2 != 0
        or r_gate.shape[1] % 2 != 0
        or z.dtype not in (torch.float32, torch.bfloat16)
        or r_gate.dtype not in (torch.float32, torch.bfloat16)
        or r_gate.dtype != r_up.dtype
        or r_gate.dtype != r_down.dtype
    ):
        return nautilus_moe_decode_torch(z, idx, weights, r_gate, r_up, r_down)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _moe_decode_fwd_op(z, idx, weights.float(), r_gate, r_up, r_down)


# ============================================================================
# Op 4: nautilus_qnorm_partial_rope_pack
# ============================================================================

@torch.library.custom_op("hula::nautilus_qnorm_partial_rope_fwd", mutates_args=())
def _qnorm_rope_fwd_op(
    q_in: torch.Tensor,
    norm_w: torch.Tensor,
    cos_p: torch.Tensor,
    sin_p: torch.Tensor,
    eps: float,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().qnorm_partial_rope_fwd(q_in, norm_w, cos_p, sin_p, eps, need_saved)
    return out[0], out[1]


@_qnorm_rope_fwd_op.register_fake
def _qnorm_rope_fwd_fake(
    q_in: torch.Tensor,
    norm_w: torch.Tensor,
    cos_p: torch.Tensor,
    sin_p: torch.Tensor,
    eps: float,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del norm_w, cos_p, sin_p, eps
    b, t, h, d = q_in.shape
    rstd = (
        torch.empty((b * t * h,), device=q_in.device, dtype=torch.float32)
        if need_saved
        else torch.empty((0,), device=q_in.device, dtype=torch.float32)
    )
    return torch.empty((b, h, t, d), device=q_in.device, dtype=q_in.dtype), rstd


@torch.library.custom_op("hula::nautilus_qnorm_partial_rope_bwd", mutates_args=())
def _qnorm_rope_bwd_op(
    q_in: torch.Tensor,
    norm_w: torch.Tensor,
    cos_p: torch.Tensor,
    sin_p: torch.Tensor,
    rstd: torch.Tensor,
    grad_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().qnorm_partial_rope_bwd(q_in, norm_w, cos_p, sin_p, rstd, grad_out)
    return out[0], out[1]


@_qnorm_rope_bwd_op.register_fake
def _qnorm_rope_bwd_fake(
    q_in: torch.Tensor,
    norm_w: torch.Tensor,
    cos_p: torch.Tensor,
    sin_p: torch.Tensor,
    rstd: torch.Tensor,
    grad_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    del cos_p, sin_p, rstd, grad_out
    return torch.empty_like(q_in), torch.empty_like(norm_w)


def _qnorm_rope_setup(ctx, inputs, output):
    q_in, norm_w, cos_p, sin_p, _eps, _need_saved = inputs
    _out, rstd = output
    ctx.save_for_backward(q_in, norm_w, cos_p, sin_p, rstd)


def _qnorm_rope_backward(ctx, grad_out, _g_rstd):
    q_in, norm_w, cos_p, sin_p, rstd = ctx.saved_tensors
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dq, dw = _qnorm_rope_bwd_op(q_in, norm_w, cos_p, sin_p, rstd, grad_out.to(q_in.dtype))
    return (
        dq if ctx.needs_input_grad[0] else None,
        dw if ctx.needs_input_grad[1] else None,
        None,
        None,
        None,
        None,
    )


_qnorm_rope_fwd_op.register_autograd(_qnorm_rope_backward, setup_context=_qnorm_rope_setup)


def nautilus_qnorm_partial_rope_pack_custom(
    q_in: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    if (
        not q_in.is_cuda
        or q_in.ndim != 4
        or q_in.shape[-1] != 64
        or rotary_dim != 32
        or q_in.dtype not in (torch.float32, torch.bfloat16)
        or weight.dtype not in (torch.float32, torch.bfloat16)
    ):
        return nautilus_qnorm_partial_rope_pack_torch(q_in, weight, cos, sin, rotary_dim, eps=eps)
    t_len = q_in.shape[1]
    cos_2d = cos[..., :16].reshape(t_len, 16).float()
    sin_2d = sin[..., :16].reshape(t_len, 16).float()
    need_saved = torch.is_grad_enabled() and (q_in.requires_grad or weight.requires_grad)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        out, _ = _qnorm_rope_fwd_op(q_in, weight, cos_2d, sin_2d, float(eps), need_saved)
    return out


# ============================================================================
# Op 5: nautilus_dual_rms_cat
# ============================================================================

@torch.library.custom_op("hula::nautilus_dual_rms_cat_fwd", mutates_args=())
def _dual_rms_cat_fwd_op(
    a: torch.Tensor, b: torch.Tensor, eps: float, out_bf16: bool, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().dual_rms_cat_fwd(a, b, eps, out_bf16, need_saved)
    return out[0], out[1], out[2]


@_dual_rms_cat_fwd_op.register_fake
def _dual_rms_cat_fwd_fake(
    a: torch.Tensor, b: torch.Tensor, eps: float, out_bf16: bool, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del b, eps
    n, d = a.shape
    dt = torch.bfloat16 if out_bf16 else torch.float32
    ra = torch.empty((n,), device=a.device, dtype=torch.float32) if need_saved else torch.empty((0,), device=a.device, dtype=torch.float32)
    rb = torch.empty((n,), device=a.device, dtype=torch.float32) if need_saved else torch.empty((0,), device=a.device, dtype=torch.float32)
    return torch.empty((n, 2 * d), device=a.device, dtype=dt), ra, rb


@torch.library.custom_op("hula::nautilus_dual_rms_cat_bwd", mutates_args=())
def _dual_rms_cat_bwd_op(
    a: torch.Tensor, b: torch.Tensor, rstd_a: torch.Tensor, rstd_b: torch.Tensor, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().dual_rms_cat_bwd(a, b, rstd_a, rstd_b, dout)
    return out[0], out[1]


@_dual_rms_cat_bwd_op.register_fake
def _dual_rms_cat_bwd_fake(
    a: torch.Tensor, b: torch.Tensor, rstd_a: torch.Tensor, rstd_b: torch.Tensor, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    del rstd_a, rstd_b, dout
    return torch.empty_like(a), torch.empty_like(b)


def _dual_rms_cat_setup(ctx, inputs, output):
    a, b, _eps, _out_bf16, _need_saved = inputs
    _out, ra, rb = output
    ctx.save_for_backward(a, b, ra, rb)


def _dual_rms_cat_backward(ctx, dout, _gra, _grb):
    a, b, ra, rb = ctx.saved_tensors
    if not ctx.needs_input_grad[0] and not ctx.needs_input_grad[1]:
        return None, None, None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        da, db = _dual_rms_cat_bwd_op(a, b, ra, rb, dout)
    return (
        da if ctx.needs_input_grad[0] else None,
        db if ctx.needs_input_grad[1] else None,
        None,
        None,
        None,
    )


_dual_rms_cat_fwd_op.register_autograd(_dual_rms_cat_backward, setup_context=_dual_rms_cat_setup)


def nautilus_dual_rms_cat_custom(
    a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    target = a.dtype if out_dtype is None else out_dtype
    if (
        not a.is_cuda
        or a.shape != b.shape
        or a.shape[-1] % 2 != 0
        or a.dtype not in (torch.float32, torch.bfloat16)
        or b.dtype not in (torch.float32, torch.bfloat16)
        or target not in (torch.float32, torch.bfloat16)
    ):
        return nautilus_dual_rms_cat_torch(a, b, eps=eps, out_dtype=target)
    lead = a.shape[:-1]
    d = a.shape[-1]
    n = a.numel() // d
    a2 = a.reshape(n, d)
    b2 = b.reshape(n, d)
    need_saved = torch.is_grad_enabled() and (a2.requires_grad or b2.requires_grad)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        out, _, _ = _dual_rms_cat_fwd_op(a2, b2, float(eps), target == torch.bfloat16, need_saved)
    return out.reshape(*lead, 2 * d)


# ============================================================================
# Op 6: nautilus_convex_anchor_blend
# ============================================================================

@torch.library.custom_op("hula::nautilus_convex_anchor_blend_fwd", mutates_args=())
def _convex_anchor_fwd_op(h: torch.Tensor, anchor: torch.Tensor, g_logits: torch.Tensor) -> torch.Tensor:
    return _ext().convex_anchor_blend_fwd(h, anchor, g_logits)


@_convex_anchor_fwd_op.register_fake
def _convex_anchor_fwd_fake(h: torch.Tensor, anchor: torch.Tensor, g_logits: torch.Tensor) -> torch.Tensor:
    del anchor, g_logits
    return torch.empty_like(h)


@torch.library.custom_op("hula::nautilus_convex_anchor_blend_bwd", mutates_args=())
def _convex_anchor_bwd_op(
    h: torch.Tensor, anchor: torch.Tensor, g_logits: torch.Tensor, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().convex_anchor_blend_bwd(h, anchor, g_logits, dout)
    return out[0], out[1], out[2]


@_convex_anchor_bwd_op.register_fake
def _convex_anchor_bwd_fake(
    h: torch.Tensor, anchor: torch.Tensor, g_logits: torch.Tensor, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del dout
    return torch.empty_like(h), torch.empty_like(anchor), torch.empty_like(g_logits)


def _convex_anchor_setup(ctx, inputs, output):
    h, anchor, g_logits = inputs
    del output
    ctx.save_for_backward(h, anchor, g_logits)


def _convex_anchor_backward(ctx, dout):
    h, anchor, g_logits = ctx.saved_tensors
    if not any(ctx.needs_input_grad):
        return None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dh, da, dg = _convex_anchor_bwd_op(h, anchor, g_logits, dout.to(h.dtype))
    return (
        dh if ctx.needs_input_grad[0] else None,
        da if ctx.needs_input_grad[1] else None,
        dg if ctx.needs_input_grad[2] else None,
    )


_convex_anchor_fwd_op.register_autograd(_convex_anchor_backward, setup_context=_convex_anchor_setup)


def nautilus_convex_anchor_blend_custom(
    h: torch.Tensor, anchor: torch.Tensor, gate_logits: torch.Tensor
) -> torch.Tensor:
    if (
        not h.is_cuda
        or h.numel() % 2 != 0
        or h.dtype not in (torch.float32, torch.bfloat16)
    ):
        return nautilus_convex_anchor_blend_torch(h, anchor, gate_logits)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _convex_anchor_fwd_op(h, anchor.to(h.dtype), gate_logits.to(h.dtype))


# ============================================================================
# Op 7: nautilus_rms_free
# ============================================================================

@torch.library.custom_op("hula::nautilus_rms_free_fwd", mutates_args=())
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


@torch.library.custom_op("hula::nautilus_rms_free_bwd", mutates_args=())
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


def _rms_free_backward(ctx, dy, _g_rstd):
    x, rstd = ctx.saved_tensors
    if not ctx.needs_input_grad[0]:
        return None, None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dx = _rms_free_bwd_op(x, dy, rstd)
    return dx, None, None, None


_rms_free_fwd_op.register_autograd(_rms_free_backward, setup_context=_rms_free_setup)


def nautilus_rms_free_custom(
    x: torch.Tensor, eps: float = 1e-6, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    target = x.dtype if out_dtype is None else out_dtype
    if (
        not x.is_cuda
        or x.shape[-1] % 2 != 0
        or x.dtype not in (torch.float32, torch.bfloat16)
        or target not in (torch.float32, torch.bfloat16)
    ):
        return nautilus_rms_free_torch(x, eps=eps, out_dtype=target)
    orig_shape = x.shape
    d = orig_shape[-1]
    n = x.numel() // d
    need_saved = torch.is_grad_enabled() and x.requires_grad
    with torch.amp.autocast(device_type="cuda", enabled=False):
        y, _ = _rms_free_fwd_op(x.reshape(n, d), float(eps), target == torch.bfloat16, need_saved)
    return y.reshape(orig_shape)
