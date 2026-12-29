"""Blackwell (sm_120) CUDA bindings and torch.compile-clean custom_ops for Archerfish-33M."""

from __future__ import annotations

from pathlib import Path

import torch

from models.archerfish33.kernels.torch_ops import (
    archerfish_convex_anchor_blend_torch,
    archerfish_particle_repel_attn_torch,
    archerfish_qnorm_partial_rope_pack_torch,
    archerfish_rms_free_torch,
    archerfish_smc_tournament_fork_torch,
    archerfish_swiglu_torch,
)
from shared.kernels.cuda_loader import load_cuda_extension

_SRC = str(Path(__file__).resolve().parent / "smc_ops.cu")


def _ext():
    return load_cuda_extension("hula_archerfish33_smc_ops", (_SRC,))


# ============================================================================
# Op 1: archerfish_qnorm_partial_rope_pack
# ============================================================================

@torch.library.custom_op("hula::archerfish_qnorm_partial_rope_pack_fwd", mutates_args=())
def _qnorm_rope_pack_fwd_op(
    q_in: torch.Tensor,
    weight: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    rotary_dim: int,
    eps: float,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().qnorm_partial_rope_pack_fwd(q_in, weight, cos_t, sin_t, rotary_dim, eps, need_saved)
    return out[0], out[1]


@_qnorm_rope_pack_fwd_op.register_fake
def _qnorm_rope_pack_fwd_fake(
    q_in: torch.Tensor,
    weight: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    rotary_dim: int,
    eps: float,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, t, p, h, d = q_in.shape
    r = torch.empty((b * t * p * h,), device=q_in.device, dtype=torch.float32) if need_saved else torch.empty((0,), device=q_in.device, dtype=torch.float32)
    return torch.empty((b * p, h, t, d), device=q_in.device, dtype=q_in.dtype), r


@torch.library.custom_op("hula::archerfish_qnorm_partial_rope_pack_bwd", mutates_args=())
def _qnorm_rope_pack_bwd_op(
    q_in: torch.Tensor,
    weight: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    rstd: torch.Tensor,
    d_q_out: torch.Tensor,
    rotary_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().qnorm_partial_rope_pack_bwd(q_in, weight, cos_t, sin_t, rstd, d_q_out, rotary_dim)
    return out[0], out[1]


@_qnorm_rope_pack_bwd_op.register_fake
def _qnorm_rope_pack_bwd_fake(
    q_in: torch.Tensor,
    weight: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    rstd: torch.Tensor,
    d_q_out: torch.Tensor,
    rotary_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(q_in), torch.empty_like(weight, dtype=torch.float32)


def _qnorm_rope_pack_setup(ctx, inputs, output):
    q_in, weight, cos_t, sin_t, rotary_dim, _eps, _need_saved = inputs
    _q_out, rstd = output
    ctx.save_for_backward(q_in, weight, cos_t, sin_t, rstd)
    ctx.rotary_dim = int(rotary_dim)


def _qnorm_rope_pack_backward(ctx, d_q_out, *_unused):
    q_in, weight, cos_t, sin_t, rstd = ctx.saved_tensors
    with torch.amp.autocast(device_type="cuda", enabled=False):
        d_q, d_w = _qnorm_rope_pack_bwd_op(q_in, weight, cos_t, sin_t, rstd, d_q_out, ctx.rotary_dim)
    return d_q, d_w.to(weight.dtype), None, None, None, None, None


_qnorm_rope_pack_fwd_op.register_autograd(_qnorm_rope_pack_backward, setup_context=_qnorm_rope_pack_setup)


def archerfish_qnorm_partial_rope_pack_custom(
    q_in: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    if (
        not q_in.is_cuda
        or q_in.ndim != 5
        or q_in.shape[-1] > 256
        or (q_in.shape[-1] % 2 != 0)
        or (rotary_dim % 2 != 0)
        or q_in.dtype not in (torch.float32, torch.bfloat16)
    ):
        return archerfish_qnorm_partial_rope_pack_torch(q_in, weight, cos, sin, rotary_dim, eps=eps)
    half_rot = rotary_dim // 2
    cos_t = cos[0, 0, :, :half_rot].float().contiguous() if half_rot > 0 else cos.new_empty((q_in.shape[1], 0), dtype=torch.float32)
    sin_t = sin[0, 0, :, :half_rot].float().contiguous() if half_rot > 0 else sin.new_empty((q_in.shape[1], 0), dtype=torch.float32)
    need_saved = bool(torch.is_grad_enabled() and (q_in.requires_grad or weight.requires_grad))
    with torch.amp.autocast(device_type="cuda", enabled=False):
        q_out, _ = _qnorm_rope_pack_fwd_op(q_in, weight.float(), cos_t, sin_t, int(rotary_dim), float(eps), need_saved)
    return q_out


# ============================================================================
# Op 2: archerfish_rms_free
# ============================================================================

@torch.library.custom_op("hula::archerfish_rms_free_fwd", mutates_args=())
def _rms_free_fwd_op(x: torch.Tensor, eps: float, need_saved: bool) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().rms_free_fwd(x, eps, need_saved)
    return out[0], out[1]


@_rms_free_fwd_op.register_fake
def _rms_free_fwd_fake(x: torch.Tensor, eps: float, need_saved: bool) -> tuple[torch.Tensor, torch.Tensor]:
    r = torch.empty((x.shape[0],), device=x.device, dtype=torch.float32) if need_saved else torch.empty((0,), device=x.device, dtype=torch.float32)
    return torch.empty_like(x), r


@torch.library.custom_op("hula::archerfish_rms_free_bwd", mutates_args=())
def _rms_free_bwd_op(x: torch.Tensor, rstd: torch.Tensor, d_y: torch.Tensor) -> torch.Tensor:
    return _ext().rms_free_bwd(x, rstd, d_y)


@_rms_free_bwd_op.register_fake
def _rms_free_bwd_fake(x: torch.Tensor, rstd: torch.Tensor, d_y: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


def _rms_free_setup(ctx, inputs, output):
    x, _eps, _need_saved = inputs
    _y, rstd = output
    ctx.save_for_backward(x, rstd)


def _rms_free_backward(ctx, d_y, *_unused):
    x, rstd = ctx.saved_tensors
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _rms_free_bwd_op(x, rstd, d_y), None, None


_rms_free_fwd_op.register_autograd(_rms_free_backward, setup_context=_rms_free_setup)


def archerfish_rms_free_custom(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    d = x.shape[-1]
    if not x.is_cuda or (d % 4 != 0) or x.dtype not in (torch.float32, torch.bfloat16):
        return archerfish_rms_free_torch(x, eps=eps)
    orig_shape = x.shape
    x2 = x.reshape(-1, d)
    need_saved = bool(torch.is_grad_enabled() and x.requires_grad)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        y, _ = _rms_free_fwd_op(x2, float(eps), need_saved)
    return y.view(orig_shape)


# ============================================================================
# Op 3: archerfish_convex_anchor_blend
# ============================================================================

@torch.library.custom_op("hula::archerfish_convex_anchor_blend_fwd", mutates_args=())
def _convex_blend_fwd_op(h: torch.Tensor, anchor: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    return _ext().convex_anchor_blend_fwd(h, anchor, logits)


@_convex_blend_fwd_op.register_fake
def _convex_blend_fwd_fake(h: torch.Tensor, anchor: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(h)


@torch.library.custom_op("hula::archerfish_convex_anchor_blend_bwd", mutates_args=())
def _convex_blend_bwd_op(
    h: torch.Tensor, anchor: torch.Tensor, logits: torch.Tensor, d_out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().convex_anchor_blend_bwd(h, anchor, logits, d_out)
    return out[0], out[1], out[2]


@_convex_blend_bwd_op.register_fake
def _convex_blend_bwd_fake(
    h: torch.Tensor, anchor: torch.Tensor, logits: torch.Tensor, d_out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty_like(h), torch.empty_like(anchor), torch.empty_like(logits)


def _convex_blend_setup(ctx, inputs, output):
    h, anchor, logits = inputs
    del output
    ctx.save_for_backward(h, anchor, logits)


def _convex_blend_backward(ctx, d_out):
    h, anchor, logits = ctx.saved_tensors
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _convex_blend_bwd_op(h, anchor, logits, d_out)


_convex_blend_fwd_op.register_autograd(_convex_blend_backward, setup_context=_convex_blend_setup)


def archerfish_convex_anchor_blend_custom(
    h: torch.Tensor, anchor: torch.Tensor, gate_logits: torch.Tensor
) -> torch.Tensor:
    if (
        not h.is_cuda
        or h.ndim != 4
        or anchor.ndim != 3
        or (h.shape[-1] % 4 != 0)
        or h.dtype not in (torch.float32, torch.bfloat16)
    ):
        return archerfish_convex_anchor_blend_torch(h, anchor, gate_logits)
    b, t, p, d = h.shape
    dt = h.dtype
    h3 = h.reshape(b * t, p, d)
    a2 = anchor.to(dt).reshape(b * t, d)
    l3 = gate_logits.to(dt).reshape(b * t, p, d)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        out = _convex_blend_fwd_op(h3, a2, l3)
    return out.view(b, t, p, d)


# ============================================================================
# Op 4: archerfish_smc_tournament_fork
# ============================================================================

@torch.library.custom_op("hula::archerfish_smc_tournament_fork_fwd", mutates_args=())
def _smc_fork_fwd_op(
    h_in: torch.Tensor,
    df_in: torch.Tensor,
    f_logits: torch.Tensor,
    tau: float,
    save_soft: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().smc_tournament_fork_fwd(h_in, df_in, f_logits, tau, save_soft)
    return out[0], out[1], out[2]


@_smc_fork_fwd_op.register_fake
def _smc_fork_fwd_fake(
    h_in: torch.Tensor,
    df_in: torch.Tensor,
    f_logits: torch.Tensor,
    tau: float,
    save_soft: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, p, _ = h_in.shape
    k = p // 2
    tk = torch.empty((n, k), device=h_in.device, dtype=torch.int64)
    ps = torch.empty((n, k, p), device=h_in.device, dtype=torch.float32) if save_soft else torch.empty((0,), device=h_in.device, dtype=torch.float32)
    return torch.empty_like(h_in), tk, ps


@torch.library.custom_op("hula::archerfish_smc_tournament_fork_bwd", mutates_args=())
def _smc_fork_bwd_op(
    h_in: torch.Tensor,
    df_in: torch.Tensor,
    topk: torch.Tensor,
    p_soft: torch.Tensor,
    d_h_out: torch.Tensor,
    tau: float,
    need_df_logits: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().smc_tournament_fork_bwd(h_in, df_in, topk, p_soft, d_h_out, tau, need_df_logits)
    return out[0], out[1], out[2]


@_smc_fork_bwd_op.register_fake
def _smc_fork_bwd_fake(
    h_in: torch.Tensor,
    df_in: torch.Tensor,
    topk: torch.Tensor,
    p_soft: torch.Tensor,
    d_h_out: torch.Tensor,
    tau: float,
    need_df_logits: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, p, _ = h_in.shape
    return torch.empty_like(h_in), torch.empty_like(df_in), torch.empty((n, p), device=h_in.device, dtype=torch.float32)


def _smc_fork_setup(ctx, inputs, output):
    h_in, df_in, _f_logits, tau, save_soft = inputs
    _h_out, topk, p_soft = output
    ctx.save_for_backward(h_in, df_in, topk, p_soft)
    ctx.tau = float(tau)
    ctx.save_soft = bool(save_soft)


def _smc_fork_backward(ctx, d_h_out, *_unused):
    h_in, df_in, topk, p_soft = ctx.saved_tensors
    need_df = bool(ctx.save_soft and ctx.needs_input_grad[2])
    with torch.amp.autocast(device_type="cuda", enabled=False):
        d_h, d_df, d_f = _smc_fork_bwd_op(h_in, df_in, topk, p_soft, d_h_out, ctx.tau, need_df)
    return d_h, d_df, (d_f if need_df else None), None, None


_smc_fork_fwd_op.register_autograd(_smc_fork_backward, setup_context=_smc_fork_setup)


def archerfish_smc_tournament_fork_custom(
    h_particles: torch.Tensor,
    delta_fork: torch.Tensor,
    f_logits: torch.Tensor,
    tau: float = 0.75,
    is_training: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        not h_particles.is_cuda
        or h_particles.ndim != 4
        or h_particles.shape[2] not in (2, 4, 8)
        or (h_particles.shape[3] % 4 != 0)
        or h_particles.dtype not in (torch.float32, torch.bfloat16)
    ):
        return archerfish_smc_tournament_fork_torch(
            h_particles, delta_fork, f_logits, tau=tau, is_training=is_training
        )
    b, t, p, d = h_particles.shape
    dt = h_particles.dtype
    h3 = h_particles.reshape(b * t, p, d)
    df3 = delta_fork.to(dt).reshape(b * t, p, d)
    f2 = f_logits.float().reshape(b * t, p)
    save_soft = bool(is_training and torch.is_grad_enabled() and f_logits.requires_grad)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        h_next, topk, _ = _smc_fork_fwd_op(h3, df3, f2, float(tau), save_soft)
    return h_next.view(b, t, p, d), topk.view(b, t, p // 2)


# ============================================================================
# Op 5: archerfish_particle_repel_attn
# ============================================================================

@torch.library.custom_op("hula::archerfish_particle_repel_attn_fwd", mutates_args=())
def _repel_attn_fwd_op(
    h: torch.Tensor, q_r: torch.Tensor, k_r: torch.Tensor, v_r: torch.Tensor, scale: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().particle_repel_attn_fwd(h, q_r, k_r, v_r, scale, need_saved)
    return out[0], out[1]


@_repel_attn_fwd_op.register_fake
def _repel_attn_fwd_fake(
    h: torch.Tensor, q_r: torch.Tensor, k_r: torch.Tensor, v_r: torch.Tensor, scale: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    n, p, _ = h.shape
    a = torch.empty((n, p, p), device=h.device, dtype=torch.float32) if need_saved else torch.empty((0,), device=h.device, dtype=torch.float32)
    return torch.empty_like(h), a


@torch.library.custom_op("hula::archerfish_particle_repel_attn_bwd", mutates_args=())
def _repel_attn_bwd_op(
    q_r: torch.Tensor, k_r: torch.Tensor, v_r: torch.Tensor, attn: torch.Tensor, d_out: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().particle_repel_attn_bwd(q_r, k_r, v_r, attn, d_out, scale)
    return out[0], out[1], out[2]


@_repel_attn_bwd_op.register_fake
def _repel_attn_bwd_fake(
    q_r: torch.Tensor, k_r: torch.Tensor, v_r: torch.Tensor, attn: torch.Tensor, d_out: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty_like(q_r), torch.empty_like(k_r), torch.empty_like(v_r)


def _repel_attn_setup(ctx, inputs, output):
    _h, q_r, k_r, v_r, scale, _need_saved = inputs
    _out, attn = output
    ctx.save_for_backward(q_r, k_r, v_r, attn)
    ctx.scale = float(scale)


def _repel_attn_backward(ctx, d_out, *_unused):
    q_r, k_r, v_r, attn = ctx.saved_tensors
    with torch.amp.autocast(device_type="cuda", enabled=False):
        d_q, d_k, d_v = _repel_attn_bwd_op(q_r, k_r, v_r, attn, d_out, ctx.scale)
    # Zero-copy d_h = d_out!
    return d_out, d_q, d_k, d_v, None, None


_repel_attn_fwd_op.register_autograd(_repel_attn_backward, setup_context=_repel_attn_setup)


def archerfish_particle_repel_attn_custom(
    h: torch.Tensor, q_r: torch.Tensor, k_r: torch.Tensor, v_r: torch.Tensor, scale: float
) -> torch.Tensor:
    if (
        not h.is_cuda
        or h.ndim != 4
        or h.shape[2] not in (2, 4, 8)
        or (h.shape[3] % 4 != 0)
        or q_r.shape[3] > 256
        or h.dtype not in (torch.float32, torch.bfloat16)
    ):
        return archerfish_particle_repel_attn_torch(h, q_r, k_r, v_r, scale=scale)
    b, t, p, d = h.shape
    r = q_r.shape[3]
    dt = h.dtype
    h3 = h.reshape(b * t, p, d)
    q3 = q_r.to(dt).reshape(b * t, p, r)
    k3 = k_r.to(dt).reshape(b * t, p, r)
    v3 = v_r.to(dt).reshape(b * t, p, d)
    need_saved = bool(torch.is_grad_enabled() and any(x.requires_grad for x in (h, q_r, k_r, v_r)))
    with torch.amp.autocast(device_type="cuda", enabled=False):
        out, _ = _repel_attn_fwd_op(h3, q3, k3, v3, float(scale), need_saved)
    return out.view(b, t, p, d)


# ============================================================================
# Op 6: archerfish_swiglu
# ============================================================================

@torch.library.custom_op("hula::archerfish_swiglu_fwd", mutates_args=())
def _swiglu_fwd_op(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _ext().swiglu_fwd(gate, up)


@_swiglu_fwd_op.register_fake
def _swiglu_fwd_fake(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(gate)


@torch.library.custom_op("hula::archerfish_swiglu_bwd", mutates_args=())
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


def archerfish_swiglu_custom(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if not gate.is_cuda or gate.dtype not in (torch.float32, torch.bfloat16) or gate.dtype != up.dtype:
        return archerfish_swiglu_torch(gate, up)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _swiglu_fwd_op(gate, up)
