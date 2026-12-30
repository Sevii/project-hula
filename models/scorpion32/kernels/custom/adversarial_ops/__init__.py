"""Blackwell (sm_120) CUDA bindings and torch.compile-clean custom_ops for Scorpion-32M."""

from __future__ import annotations

from pathlib import Path

import torch

from models.scorpion32.kernels.torch_ops import (
    scorpion_belief_orth_norm_torch,
    scorpion_belief_probe_orth_decode_torch,
    scorpion_lane_pool_torch,
    scorpion_mhc_read_norm_torch,
    scorpion_mlp_norm_delta_cat_torch,
    scorpion_moe_permute_torch,
    scorpion_moe_unpermute_add_torch,
    scorpion_q_norm_rope_torch,
    scorpion_referee_decode_torch,
    scorpion_referee_merge_delta_torch,
    scorpion_referee_rms_cat_torch,
    scorpion_skeptic_moe_decode_torch,
    scorpion_swiglu_interleaved_torch,
)
from shared.kernels.cuda_loader import load_cuda_extension

_SRC = str(Path(__file__).resolve().parent / "adversarial_ops.cu")


def _ext():
    return load_cuda_extension("hula_scorpion32_adversarial_ops", (_SRC,))


def _active_dtype(x: torch.Tensor) -> torch.dtype:
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


# ============================================================================
# Op 1: scorpion_mhc_read_norm
# ============================================================================

@torch.library.custom_op("hula::scorpion_mhc_read_norm_fwd", mutates_args=())
def _mhc_rn_fwd_op(
    lanes: torch.Tensor, alpha_a: torch.Tensor, norm_w: torch.Tensor, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().mhc_read_norm_fwd(lanes, alpha_a, norm_w, eps, need_saved)
    return out[0], out[1], out[2]


@_mhc_rn_fwd_op.register_fake
def _mhc_rn_fwd_fake(
    lanes: torch.Tensor, alpha_a: torch.Tensor, norm_w: torch.Tensor, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del alpha_a, norm_w, eps
    n, _, d = lanes.shape
    ua = torch.empty((n, d), device=lanes.device, dtype=lanes.dtype) if need_saved else torch.empty((0,), device=lanes.device, dtype=lanes.dtype)
    r = torch.empty((n,), device=lanes.device, dtype=torch.float32) if need_saved else torch.empty((0,), device=lanes.device, dtype=torch.float32)
    return torch.empty((n, d), device=lanes.device, dtype=lanes.dtype), ua, r


@torch.library.custom_op("hula::scorpion_mhc_read_norm_bwd", mutates_args=())
def _mhc_rn_bwd_op(
    lanes: torch.Tensor, alpha_a: torch.Tensor, norm_w: torch.Tensor,
    ua: torch.Tensor, r: torch.Tensor, dz: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().mhc_read_norm_bwd(lanes, alpha_a, norm_w, ua, r, dz)
    return out[0], out[1], out[2]


@_mhc_rn_bwd_op.register_fake
def _mhc_rn_bwd_fake(
    lanes: torch.Tensor, alpha_a: torch.Tensor, norm_w: torch.Tensor,
    ua: torch.Tensor, r: torch.Tensor, dz: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del ua, r, dz
    return (
        torch.empty_like(lanes),
        torch.empty_like(alpha_a, dtype=torch.float32),
        torch.empty_like(norm_w, dtype=torch.float32),
    )


def _mhc_rn_setup(ctx, inputs, output):
    lanes, alpha_a, norm_w, _eps, _ns = inputs
    _z, ua, r = output
    ctx.a_dtype = alpha_a.dtype
    ctx.w_dtype = norm_w.dtype
    ctx.save_for_backward(lanes, alpha_a, norm_w, ua, r)


def _mhc_rn_bwd(ctx, dz, _dua, _dr):
    lanes, alpha_a, norm_w, ua, r = ctx.saved_tensors
    if not any(ctx.needs_input_grad[:3]) or dz is None:
        return None, None, None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dl, da, dw = _mhc_rn_bwd_op(lanes, alpha_a, norm_w, ua, r, dz.to(lanes.dtype))
    return (
        dl if ctx.needs_input_grad[0] else None,
        da.to(ctx.a_dtype) if ctx.needs_input_grad[1] else None,
        dw.to(ctx.w_dtype) if ctx.needs_input_grad[2] else None,
        None,
        None,
    )


_mhc_rn_fwd_op.register_autograd(_mhc_rn_bwd, setup_context=_mhc_rn_setup)


def scorpion_mhc_read_norm_custom(
    lanes: torch.Tensor, alpha_a: torch.Tensor, norm_w: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    if (
        not lanes.is_cuda
        or lanes.shape[-2] != 4
        or lanes.shape[-1] != 512
        or alpha_a.shape[-1] != 4
        or norm_w.numel() != 512
        or lanes.dtype not in (torch.float32, torch.bfloat16)
    ):
        return scorpion_mhc_read_norm_torch(lanes, alpha_a, norm_w, eps=eps)
    lead = lanes.shape[:-2]
    n = lanes.numel() // (4 * 512)
    l3 = lanes.reshape(n, 4, 512)
    a2 = alpha_a.reshape(n, 4)
    need_saved = torch.is_grad_enabled() and (l3.requires_grad or a2.requires_grad or norm_w.requires_grad)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        z, _, _ = _mhc_rn_fwd_op(l3, a2, norm_w, float(eps), need_saved)
    return z.reshape(*lead, 512)


# ============================================================================
# Op 2: scorpion_q_norm_rope
# ============================================================================

@torch.library.custom_op("hula::scorpion_q_norm_rope_fwd", mutates_args=())
def _q_rope_fwd_op(
    q_proj: torch.Tensor, qw: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    rotary_dim: int, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().q_norm_rope_fwd(q_proj, qw, cos, sin, rotary_dim, eps, need_saved)
    return out[0], out[1]


@_q_rope_fwd_op.register_fake
def _q_rope_fwd_fake(
    q_proj: torch.Tensor, qw: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    rotary_dim: int, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    del qw, cos, sin, rotary_dim, eps
    b, t, h, hd = q_proj.shape
    r = torch.empty((b * h * t,), device=q_proj.device, dtype=torch.float32) if need_saved else torch.empty((0,), device=q_proj.device, dtype=torch.float32)
    return torch.empty((b, h, t, hd), device=q_proj.device, dtype=q_proj.dtype), r


@torch.library.custom_op("hula::scorpion_q_norm_rope_bwd", mutates_args=())
def _q_rope_bwd_op(
    q_proj: torch.Tensor, qw: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    qr: torch.Tensor, dq_out: torch.Tensor, rotary_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().q_norm_rope_bwd(q_proj, qw, cos, sin, qr, dq_out, rotary_dim)
    return out[0], out[1]


@_q_rope_bwd_op.register_fake
def _q_rope_bwd_fake(
    q_proj: torch.Tensor, qw: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    qr: torch.Tensor, dq_out: torch.Tensor, rotary_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    del cos, sin, qr, dq_out, rotary_dim
    return torch.empty_like(q_proj), torch.empty_like(qw, dtype=torch.float32)


def _q_rope_setup(ctx, inputs, output):
    q_proj, qw, cos, sin, rotary_dim, _eps, _ns = inputs
    _qo, qr = output
    ctx.rotary_dim = rotary_dim
    ctx.qw_dtype = qw.dtype
    ctx.save_for_backward(q_proj, qw, cos, sin, qr)


def _q_rope_bwd(ctx, dq_out, _dqr):
    q_proj, qw, cos, sin, qr = ctx.saved_tensors
    if not any(ctx.needs_input_grad[:2]) or dq_out is None:
        return (None,) * 7
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dq, dqw = _q_rope_bwd_op(q_proj, qw, cos, sin, qr, dq_out.to(q_proj.dtype), ctx.rotary_dim)
    return (
        dq if ctx.needs_input_grad[0] else None,
        dqw.to(ctx.qw_dtype) if ctx.needs_input_grad[1] else None,
        None,
        None,
        None,
        None,
        None,
    )


_q_rope_fwd_op.register_autograd(_q_rope_bwd, setup_context=_q_rope_setup)


def scorpion_q_norm_rope_custom(
    q_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int = 32,
    eps: float = 1e-6,
) -> torch.Tensor:
    if (
        not q_proj.is_cuda
        or q_proj.ndim != 4
        or q_proj.shape[3] != 64
        or cos.numel() != q_proj.shape[1] * 32
        or sin.numel() != q_proj.shape[1] * 32
        or rotary_dim % 2 != 0
        or rotary_dim > 64
        or q_proj.dtype not in (torch.float32, torch.bfloat16)
    ):
        return scorpion_q_norm_rope_torch(q_proj, q_norm_w, cos, sin, rotary_dim=rotary_dim, eps=eps)
    need_saved = torch.is_grad_enabled() and (q_proj.requires_grad or q_norm_w.requires_grad)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        qo, _ = _q_rope_fwd_op(q_proj, q_norm_w, cos, sin, int(rotary_dim), float(eps), need_saved)
    return qo


# ============================================================================
# Op 3: scorpion_belief_orth_norm
# ============================================================================

@torch.library.custom_op("hula::scorpion_belief_orth_norm_fwd", mutates_args=())
def _belief_orth_fwd_op(
    u_pos: torch.Tensor, tok_emb: torch.Tensor, top1_ids: torch.Tensor,
    norm_w: torch.Tensor, mode_id: int, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().belief_orth_norm_fwd(u_pos, tok_emb, top1_ids, norm_w, mode_id, eps, need_saved)
    return out[0], out[1], out[2]


@_belief_orth_fwd_op.register_fake
def _belief_orth_fwd_fake(
    u_pos: torch.Tensor, tok_emb: torch.Tensor, top1_ids: torch.Tensor,
    norm_w: torch.Tensor, mode_id: int, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del tok_emb, top1_ids, norm_w, mode_id, eps
    r = torch.empty((u_pos.shape[0],), device=u_pos.device, dtype=torch.float32) if need_saved else torch.empty((0,), device=u_pos.device, dtype=torch.float32)
    return torch.empty_like(u_pos), torch.empty_like(u_pos), r


@torch.library.custom_op("hula::scorpion_belief_orth_norm_bwd", mutates_args=())
def _belief_orth_bwd_op(
    u_orth: torch.Tensor, tok_emb: torch.Tensor, top1_ids: torch.Tensor,
    norm_w: torch.Tensor, r: torch.Tensor, du_orth: torch.Tensor, dza: torch.Tensor, mode_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().belief_orth_norm_bwd(u_orth, tok_emb, top1_ids, norm_w, r, du_orth, dza, mode_id)
    return out[0], out[1]


@_belief_orth_bwd_op.register_fake
def _belief_orth_bwd_fake(
    u_orth: torch.Tensor, tok_emb: torch.Tensor, top1_ids: torch.Tensor,
    norm_w: torch.Tensor, r: torch.Tensor, du_orth: torch.Tensor, dza: torch.Tensor, mode_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    del tok_emb, top1_ids, r, du_orth, dza, mode_id
    return torch.empty_like(u_orth), torch.empty_like(norm_w, dtype=torch.float32)


def _belief_orth_setup(ctx, inputs, output):
    _up, tok_emb, top1_ids, norm_w, mode_id, _eps, _ns = inputs
    u_orth, _za, r = output
    ctx.mode_id = mode_id
    ctx.w_dtype = norm_w.dtype
    ctx.save_for_backward(u_orth, tok_emb, top1_ids, norm_w, r)


def _belief_orth_bwd(ctx, du_orth, dza, _dr):
    u_orth, tok_emb, top1_ids, norm_w, r = ctx.saved_tensors
    if not (ctx.needs_input_grad[0] or ctx.needs_input_grad[3]):
        return (None,) * 7
    do_t = du_orth.to(u_orth.dtype) if du_orth is not None else torch.empty((0,), device=u_orth.device, dtype=u_orth.dtype)
    dz_t = dza.to(u_orth.dtype) if dza is not None else torch.empty((0,), device=u_orth.device, dtype=u_orth.dtype)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dup, dw = _belief_orth_bwd_op(u_orth, tok_emb, top1_ids, norm_w, r, do_t, dz_t, ctx.mode_id)
    return (
        dup if ctx.needs_input_grad[0] else None,
        None,
        None,
        dw.to(ctx.w_dtype) if ctx.needs_input_grad[3] else None,
        None,
        None,
        None,
    )


_belief_orth_fwd_op.register_autograd(_belief_orth_bwd, setup_context=_belief_orth_setup)


def scorpion_belief_orth_norm_custom(
    u_pos: torch.Tensor,
    tok_emb_w: torch.Tensor,
    top1_ids: torch.Tensor,
    attn_norm_w: torch.Tensor,
    mode_id: int = 0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        not u_pos.is_cuda
        or u_pos.shape[-1] != 512
        or tok_emb_w.shape[1] != 512
        or attn_norm_w.numel() != 512
        or u_pos.dtype not in (torch.float32, torch.bfloat16)
        or tok_emb_w.dtype not in (torch.float32, torch.bfloat16)
    ):
        return scorpion_belief_orth_norm_torch(u_pos, tok_emb_w, top1_ids, attn_norm_w, mode_id=mode_id, eps=eps)
    lead = u_pos.shape[:-1]
    n = u_pos.numel() // 512
    u2 = u_pos.reshape(n, 512)
    t1 = top1_ids.reshape(n)
    need_saved = torch.is_grad_enabled() and (u2.requires_grad or attn_norm_w.requires_grad)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        uo, za, _ = _belief_orth_fwd_op(u2, tok_emb_w.detach(), t1, attn_norm_w, int(mode_id), float(eps), need_saved)
    return uo.reshape(*lead, 512), za.reshape(*lead, 512)


# ============================================================================
# Op 4: scorpion_mlp_norm_delta_cat
# ============================================================================

@torch.library.custom_op("hula::scorpion_mlp_norm_delta_cat_fwd", mutates_args=())
def _mlp_ndc_fwd_op(
    h: torch.Tensor, h_sync: torch.Tensor, norm_w: torch.Tensor, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().mlp_norm_delta_cat_fwd(h, h_sync, norm_w, eps, need_saved)
    return out[0], out[1], out[2], out[3]


@_mlp_ndc_fwd_op.register_fake
def _mlp_ndc_fwd_fake(
    h: torch.Tensor, h_sync: torch.Tensor, norm_w: torch.Tensor, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del h_sync, norm_w, eps
    n, d = h.shape
    f32 = dict(device=h.device, dtype=torch.float32)
    rh = torch.empty((n,), **f32) if need_saved else torch.empty((0,), **f32)
    rd = torch.empty((n,), **f32) if need_saved else torch.empty((0,), **f32)
    return torch.empty_like(h), torch.empty((n, 2 * d), device=h.device, dtype=h.dtype), rh, rd


@torch.library.custom_op("hula::scorpion_mlp_norm_delta_cat_bwd", mutates_args=())
def _mlp_ndc_bwd_op(
    h: torch.Tensor, h_sync: torch.Tensor, norm_w: torch.Tensor,
    rh: torch.Tensor, rd: torch.Tensor, dzm: torch.Tensor, dri: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().mlp_norm_delta_cat_bwd(h, h_sync, norm_w, rh, rd, dzm, dri)
    return out[0], out[1], out[2]


@_mlp_ndc_bwd_op.register_fake
def _mlp_ndc_bwd_fake(
    h: torch.Tensor, h_sync: torch.Tensor, norm_w: torch.Tensor,
    rh: torch.Tensor, rd: torch.Tensor, dzm: torch.Tensor, dri: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del rh, rd, dzm, dri
    return torch.empty_like(h), torch.empty_like(h_sync), torch.empty_like(norm_w, dtype=torch.float32)


def _mlp_ndc_setup(ctx, inputs, output):
    h, h_sync, norm_w, _eps, _ns = inputs
    _zm, _ri, rh, rd = output
    ctx.w_dtype = norm_w.dtype
    ctx.save_for_backward(h, h_sync, norm_w, rh, rd)


def _mlp_ndc_bwd(ctx, dzm, dri, _grh, _grd):
    h, h_sync, norm_w, rh, rd = ctx.saved_tensors
    if not any(ctx.needs_input_grad[:3]):
        return None, None, None, None, None
    dz_t = dzm.to(h.dtype) if dzm is not None else torch.empty((0,), device=h.device, dtype=h.dtype)
    dr_t = dri.to(h.dtype) if dri is not None else torch.empty((0,), device=h.device, dtype=h.dtype)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dh, ds, dw = _mlp_ndc_bwd_op(h, h_sync, norm_w, rh, rd, dz_t, dr_t)
    return (
        dh if ctx.needs_input_grad[0] else None,
        ds if ctx.needs_input_grad[1] else None,
        dw.to(ctx.w_dtype) if ctx.needs_input_grad[2] else None,
        None,
        None,
    )


_mlp_ndc_fwd_op.register_autograd(_mlp_ndc_bwd, setup_context=_mlp_ndc_setup)


def scorpion_mlp_norm_delta_cat_custom(
    h: torch.Tensor, h_sync: torch.Tensor, norm_w: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        not h.is_cuda
        or h.shape != h_sync.shape
        or h.shape[-1] != 512
        or norm_w.numel() != 512
        or h.dtype not in (torch.float32, torch.bfloat16)
    ):
        return scorpion_mlp_norm_delta_cat_torch(h, h_sync, norm_w, eps=eps)
    lead = h.shape[:-1]
    n = h.numel() // 512
    h2 = h.reshape(n, 512)
    s2 = h_sync.to(h.dtype).reshape(n, 512)
    need_saved = torch.is_grad_enabled() and (h2.requires_grad or s2.requires_grad or norm_w.requires_grad)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        zm, ri, _, _ = _mlp_ndc_fwd_op(h2, s2, norm_w, float(eps), need_saved)
    return zm.reshape(*lead, 512), ri.reshape(*lead, 1024)


# ============================================================================
# Op 5: scorpion_moe_permute (K in {1, 2}, E <= 32)
# ============================================================================

@torch.library.custom_op("hula::scorpion_moe_permute_fwd", mutates_args=())
def _moe_perm_fwd_op(
    z: torch.Tensor, idx: torch.Tensor, n_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().moe_permute_fwd(z, idx, n_experts)
    return out[0], out[1], out[2], out[3]


@_moe_perm_fwd_op.register_fake
def _moe_perm_fwd_fake(
    z: torch.Tensor, idx: torch.Tensor, n_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n, d = z.shape
    k = idx.shape[1]
    i32 = dict(device=z.device, dtype=torch.int32)
    return (
        torch.empty((k * n, d), device=z.device, dtype=z.dtype),
        torch.empty((n_experts,), **i32),
        torch.empty((k * n,), **i32),
        torch.empty((n, k), **i32),
    )


@torch.library.custom_op("hula::scorpion_moe_permute_bwd", mutates_args=())
def _moe_perm_bwd_op(dsorted_z: torch.Tensor, tok_to_sorted: torch.Tensor) -> torch.Tensor:
    return _ext().moe_permute_bwd(dsorted_z, tok_to_sorted)


@_moe_perm_bwd_op.register_fake
def _moe_perm_bwd_fake(dsorted_z: torch.Tensor, tok_to_sorted: torch.Tensor) -> torch.Tensor:
    return torch.empty((tok_to_sorted.shape[0], dsorted_z.shape[1]), device=dsorted_z.device, dtype=dsorted_z.dtype)


def _moe_perm_setup(ctx, inputs, output):
    z, _idx, _ne = inputs
    _sz, _offs, _st, t2s = output
    ctx.z_dtype = z.dtype
    ctx.save_for_backward(t2s)


def _moe_perm_bwd(ctx, dsorted_z, _goffs, _gst, _gt2s):
    (t2s,) = ctx.saved_tensors
    if not ctx.needs_input_grad[0] or dsorted_z is None:
        return None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _moe_perm_bwd_op(dsorted_z.to(ctx.z_dtype), t2s), None, None


_moe_perm_fwd_op.register_autograd(_moe_perm_bwd, setup_context=_moe_perm_setup)


def scorpion_moe_permute_custom(
    z_flat: torch.Tensor, idx: torch.Tensor, n_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        not z_flat.is_cuda
        or z_flat.ndim != 2
        or z_flat.shape[1] != 512
        or idx.ndim != 2
        or idx.shape[1] not in (1, 2)
        or n_experts > 32
        or z_flat.dtype not in (torch.float32, torch.bfloat16)
    ):
        return scorpion_moe_permute_torch(z_flat, idx, n_experts)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _moe_perm_fwd_op(z_flat, idx, int(n_experts))


# ============================================================================
# Op 6: scorpion_swiglu_interleaved
# ============================================================================

@torch.library.custom_op("hula::scorpion_swiglu_interleaved_fwd", mutates_args=())
def _swiglu_int_fwd_op(gu: torch.Tensor) -> torch.Tensor:
    return _ext().swiglu_interleaved_fwd(gu)


@_swiglu_int_fwd_op.register_fake
def _swiglu_int_fwd_fake(gu: torch.Tensor) -> torch.Tensor:
    return torch.empty((gu.shape[0], gu.shape[1] // 2), device=gu.device, dtype=gu.dtype)


@torch.library.custom_op("hula::scorpion_swiglu_interleaved_bwd", mutates_args=())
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


def _swiglu_int_bwd(ctx, dout):
    (gu,) = ctx.saved_tensors
    if not ctx.needs_input_grad[0] or dout is None:
        return None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _swiglu_int_bwd_op(gu, dout.to(gu.dtype))


_swiglu_int_fwd_op.register_autograd(_swiglu_int_bwd, setup_context=_swiglu_int_setup)


def scorpion_swiglu_interleaved_custom(gu: torch.Tensor) -> torch.Tensor:
    if not gu.is_cuda or gu.ndim != 2 or gu.shape[1] % 16 != 0 or gu.dtype not in (torch.float32, torch.bfloat16):
        return scorpion_swiglu_interleaved_torch(gu)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _swiglu_int_fwd_op(gu)


# ============================================================================
# Op 7: scorpion_moe_unpermute_add (K in {1, 2}, optional y_shared)
# ============================================================================

@torch.library.custom_op("hula::scorpion_moe_unpermute_add_fwd", mutates_args=())
def _moe_unperm_fwd_op(
    sorted_out: torch.Tensor, weights: torch.Tensor, tok_to_sorted: torch.Tensor,
    h_resid: torch.Tensor, y_shared: torch.Tensor
) -> torch.Tensor:
    return _ext().moe_unpermute_add_fwd(sorted_out, weights, tok_to_sorted, h_resid, y_shared)


@_moe_unperm_fwd_op.register_fake
def _moe_unperm_fwd_fake(
    sorted_out: torch.Tensor, weights: torch.Tensor, tok_to_sorted: torch.Tensor,
    h_resid: torch.Tensor, y_shared: torch.Tensor
) -> torch.Tensor:
    del sorted_out, weights, tok_to_sorted, y_shared
    return torch.empty_like(h_resid)


@torch.library.custom_op("hula::scorpion_moe_unpermute_add_bwd", mutates_args=())
def _moe_unperm_bwd_op(
    sorted_out: torch.Tensor, weights: torch.Tensor, tok_to_sorted: torch.Tensor, dy: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().moe_unpermute_add_bwd(sorted_out, weights, tok_to_sorted, dy)
    return out[0], out[1]


@_moe_unperm_bwd_op.register_fake
def _moe_unperm_bwd_fake(
    sorted_out: torch.Tensor, weights: torch.Tensor, tok_to_sorted: torch.Tensor, dy: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    del tok_to_sorted, dy
    return torch.empty_like(sorted_out), torch.empty_like(weights, dtype=torch.float32)


def _moe_unperm_setup(ctx, inputs, output):
    sorted_out, weights, t2s, h_resid, y_shared = inputs
    del output
    ctx.w_dtype = weights.dtype
    ctx.h_dtype = h_resid.dtype
    ctx.ys_dtype = y_shared.dtype
    ctx.has_ys = y_shared.numel() > 0
    ctx.save_for_backward(sorted_out, weights, t2s)


def _moe_unperm_bwd(ctx, dy):
    sorted_out, weights, t2s = ctx.saved_tensors
    if not any(ctx.needs_input_grad) or dy is None:
        return None, None, None, None, None
    dso = dw = None
    if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
        with torch.amp.autocast(device_type="cuda", enabled=False):
            dso_c, dw_c = _moe_unperm_bwd_op(sorted_out, weights, t2s, dy.to(sorted_out.dtype))
        if ctx.needs_input_grad[0]:
            dso = dso_c
        if ctx.needs_input_grad[1]:
            dw = dw_c.to(ctx.w_dtype)
    dh = dy.to(ctx.h_dtype) if ctx.needs_input_grad[3] else None
    dys = dy.to(ctx.ys_dtype) if (ctx.has_ys and ctx.needs_input_grad[4]) else None
    return dso, dw, None, dh, dys


_moe_unperm_fwd_op.register_autograd(_moe_unperm_bwd, setup_context=_moe_unperm_setup)


def scorpion_moe_unpermute_add_custom(
    sorted_out: torch.Tensor,
    weights: torch.Tensor,
    tok_to_sorted: torch.Tensor,
    sorted_tok: torch.Tensor,
    h_resid: torch.Tensor,
    y_shared: torch.Tensor | None = None,
) -> torch.Tensor:
    if (
        not h_resid.is_cuda
        or h_resid.ndim != 2
        or h_resid.shape[1] != 512
        or tok_to_sorted.ndim != 2
        or tok_to_sorted.shape[1] not in (1, 2)
        or h_resid.dtype not in (torch.float32, torch.bfloat16)
    ):
        return scorpion_moe_unpermute_add_torch(sorted_out, weights, tok_to_sorted, sorted_tok, h_resid, y_shared)
    dt = h_resid.dtype
    ys = y_shared.to(dt) if y_shared is not None else torch.empty((0,), device=h_resid.device, dtype=dt)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _moe_unperm_fwd_op(sorted_out.to(dt), weights, tok_to_sorted.to(torch.int32), h_resid, ys)


# ============================================================================
# Op 8: scorpion_referee_rms_cat
# ============================================================================

@torch.library.custom_op("hula::scorpion_referee_rms_cat_fwd", mutates_args=())
def _ref_rms_fwd_op(
    u_pos: torch.Tensor, u_neg: torch.Tensor, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().referee_rms_cat_fwd(u_pos, u_neg, eps, need_saved)
    return out[0], out[1]


@_ref_rms_fwd_op.register_fake
def _ref_rms_fwd_fake(
    u_pos: torch.Tensor, u_neg: torch.Tensor, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    del u_neg, eps
    n, d = u_pos.shape
    rs = torch.empty((n, 3), device=u_pos.device, dtype=torch.float32) if need_saved else torch.empty((0,), device=u_pos.device, dtype=torch.float32)
    return torch.empty((n, 3 * d), device=u_pos.device, dtype=u_pos.dtype), rs


@torch.library.custom_op("hula::scorpion_referee_rms_cat_bwd", mutates_args=())
def _ref_rms_bwd_op(
    u_pos: torch.Tensor, u_neg: torch.Tensor, rs: torch.Tensor, dref: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().referee_rms_cat_bwd(u_pos, u_neg, rs, dref)
    return out[0], out[1]


@_ref_rms_bwd_op.register_fake
def _ref_rms_bwd_fake(
    u_pos: torch.Tensor, u_neg: torch.Tensor, rs: torch.Tensor, dref: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    del rs, dref
    return torch.empty_like(u_pos), torch.empty_like(u_neg)


def _ref_rms_setup(ctx, inputs, output):
    u_pos, u_neg, _eps, _ns = inputs
    _ri, rs = output
    ctx.save_for_backward(u_pos, u_neg, rs)


def _ref_rms_bwd(ctx, dref, _drs):
    u_pos, u_neg, rs = ctx.saved_tensors
    if not any(ctx.needs_input_grad[:2]) or dref is None:
        return None, None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dp, dn = _ref_rms_bwd_op(u_pos, u_neg, rs, dref.to(u_pos.dtype))
    return (dp if ctx.needs_input_grad[0] else None), (dn if ctx.needs_input_grad[1] else None), None, None


_ref_rms_fwd_op.register_autograd(_ref_rms_bwd, setup_context=_ref_rms_setup)


def scorpion_referee_rms_cat_custom(u_pos: torch.Tensor, u_neg: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if (
        not u_pos.is_cuda
        or u_pos.shape != u_neg.shape
        or u_pos.shape[-1] != 512
        or u_pos.dtype not in (torch.float32, torch.bfloat16)
    ):
        return scorpion_referee_rms_cat_torch(u_pos, u_neg, eps=eps)
    lead = u_pos.shape[:-1]
    n = u_pos.numel() // 512
    p2 = u_pos.reshape(n, 512)
    n2 = u_neg.to(u_pos.dtype).reshape(n, 512)
    need_saved = torch.is_grad_enabled() and (p2.requires_grad or n2.requires_grad)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        ri, _ = _ref_rms_fwd_op(p2, n2, float(eps), need_saved)
    return ri.reshape(*lead, 1536)


# ============================================================================
# Op 9: scorpion_referee_merge_delta
# ============================================================================

@torch.library.custom_op("hula::scorpion_referee_merge_delta_fwd", mutates_args=())
def _ref_merge_fwd_op(
    gate_raw: torch.Tensor, u_pos: torch.Tensor, u_neg: torch.Tensor, u_m: torch.Tensor, veto: bool
) -> torch.Tensor:
    return _ext().referee_merge_delta_fwd(gate_raw, u_pos, u_neg, u_m, veto)


@_ref_merge_fwd_op.register_fake
def _ref_merge_fwd_fake(
    gate_raw: torch.Tensor, u_pos: torch.Tensor, u_neg: torch.Tensor, u_m: torch.Tensor, veto: bool
) -> torch.Tensor:
    del gate_raw, u_neg, u_m, veto
    return torch.empty_like(u_pos)


@torch.library.custom_op("hula::scorpion_referee_merge_delta_bwd", mutates_args=())
def _ref_merge_bwd_op(
    gate_raw: torch.Tensor, u_pos: torch.Tensor, u_neg: torch.Tensor, dout: torch.Tensor, veto: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().referee_merge_delta_bwd(gate_raw, u_pos, u_neg, dout, veto)
    return out[0], out[1], out[2], out[3]


@_ref_merge_bwd_op.register_fake
def _ref_merge_bwd_fake(
    gate_raw: torch.Tensor, u_pos: torch.Tensor, u_neg: torch.Tensor, dout: torch.Tensor, veto: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del dout, veto
    return torch.empty_like(gate_raw), torch.empty_like(u_pos), torch.empty_like(u_neg), torch.empty_like(u_pos)


def _ref_merge_setup(ctx, inputs, output):
    gate_raw, u_pos, u_neg, _u_m, veto = inputs
    del output
    ctx.veto = veto
    ctx.save_for_backward(gate_raw, u_pos, u_neg)


def _ref_merge_bwd(ctx, dout):
    gate_raw, u_pos, u_neg = ctx.saved_tensors
    if not any(ctx.needs_input_grad[:4]) or dout is None:
        return None, None, None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dg, dp, dn, dm = _ref_merge_bwd_op(gate_raw, u_pos, u_neg, dout.to(u_pos.dtype), ctx.veto)
    return (
        dg if ctx.needs_input_grad[0] else None,
        dp if ctx.needs_input_grad[1] else None,
        dn if ctx.needs_input_grad[2] else None,
        dm if ctx.needs_input_grad[3] else None,
        None,
    )


_ref_merge_fwd_op.register_autograd(_ref_merge_bwd, setup_context=_ref_merge_setup)


def scorpion_referee_merge_delta_custom(
    gate_raw: torch.Tensor, u_pos: torch.Tensor, u_neg: torch.Tensor, u_m: torch.Tensor, veto: bool = False
) -> torch.Tensor:
    if (
        not u_pos.is_cuda
        or gate_raw.shape != u_pos.shape
        or u_neg.shape != u_pos.shape
        or u_m.shape != u_pos.shape
        or u_pos.numel() % 8 != 0
        or u_pos.dtype not in (torch.float32, torch.bfloat16)
    ):
        return scorpion_referee_merge_delta_torch(gate_raw, u_pos, u_neg, u_m, veto=veto)
    dt = u_pos.dtype
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _ref_merge_fwd_op(gate_raw.to(dt), u_pos, u_neg.to(dt), u_m.to(dt), bool(veto))


# ============================================================================
# Op 10: scorpion_lane_pool
# ============================================================================

@torch.library.custom_op("hula::scorpion_lane_pool_fwd", mutates_args=())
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
    n, k, d = lanes.shape
    f32 = dict(device=lanes.device, dtype=torch.float32)
    rk = torch.empty((n, k), **f32) if need_saved else torch.empty((0,), **f32)
    wo = torch.empty((n, k), **f32) if need_saved else torch.empty((0,), **f32)
    return torch.empty((n, d), device=lanes.device, dtype=lanes.dtype), rk, wo


@torch.library.custom_op("hula::scorpion_lane_pool_bwd", mutates_args=())
def _lane_pool_bwd_op(
    lanes: torch.Tensor, w_ro: torch.Tensor, rk: torch.Tensor, wo: torch.Tensor, dy: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().lane_pool_bwd(lanes, w_ro, rk, wo, dy)
    return out[0], out[1], out[2]


@_lane_pool_bwd_op.register_fake
def _lane_pool_bwd_fake(
    lanes: torch.Tensor, w_ro: torch.Tensor, rk: torch.Tensor, wo: torch.Tensor, dy: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del rk, wo, dy
    return (
        torch.empty_like(lanes),
        torch.empty_like(w_ro, dtype=torch.float32),
        torch.empty((lanes.shape[1],), device=lanes.device, dtype=torch.float32),
    )


def _lane_pool_setup(ctx, inputs, output):
    lanes, w_ro, b_ro, _eps, _ns = inputs
    _out, rk, wo = output
    ctx.w_dtype = w_ro.dtype
    ctx.b_dtype = b_ro.dtype
    ctx.save_for_backward(lanes, w_ro, rk, wo)


def _lane_pool_bwd(ctx, dy, _drk, _dwo):
    lanes, w_ro, rk, wo = ctx.saved_tensors
    if not any(ctx.needs_input_grad[:3]) or dy is None:
        return None, None, None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dl, dw, db = _lane_pool_bwd_op(lanes, w_ro, rk, wo, dy.to(lanes.dtype))
    return (
        dl if ctx.needs_input_grad[0] else None,
        dw.to(ctx.w_dtype) if ctx.needs_input_grad[1] else None,
        db.to(ctx.b_dtype) if ctx.needs_input_grad[2] else None,
        None,
        None,
    )


_lane_pool_fwd_op.register_autograd(_lane_pool_bwd, setup_context=_lane_pool_setup)


def scorpion_lane_pool_custom(
    lanes: torch.Tensor, w_ro: torch.Tensor, b_ro: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    if (
        not lanes.is_cuda
        or lanes.shape[-2] != 4
        or lanes.shape[-1] != 512
        or w_ro.shape != (4, 512)
        or b_ro.numel() != 4
        or lanes.dtype not in (torch.float32, torch.bfloat16)
    ):
        return scorpion_lane_pool_torch(lanes, w_ro, b_ro, eps=eps)
    lead = lanes.shape[:-2]
    n = lanes.numel() // (4 * 512)
    l3 = lanes.reshape(n, 4, 512)
    need_saved = torch.is_grad_enabled() and (l3.requires_grad or w_ro.requires_grad or b_ro.requires_grad)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        out, _, _ = _lane_pool_fwd_op(l3, w_ro, b_ro.reshape(4), float(eps), need_saved)
    return out.reshape(*lead, 512)


# ============================================================================
# Ops 11-13: B=1 1-Wave 64-CTA Decode Kernels
# ============================================================================

def scorpion_belief_probe_orth_decode_custom(
    u_pos: torch.Tensor,
    final_norm_w: torch.Tensor,
    tok_emb_w: torch.Tensor,
    sk_attn_norm_w: torch.Tensor,
    mode_id: int = 0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        not u_pos.is_cuda
        or torch.is_grad_enabled()
        or u_pos.shape != (1, 512)
        or final_norm_w.numel() != 512
        or tok_emb_w.shape[1] != 512
        or sk_attn_norm_w.numel() != 512
        or u_pos.dtype not in (torch.float32, torch.bfloat16)
        or not _ext().has_wave_sm64()
    ):
        return scorpion_belief_probe_orth_decode_torch(
            u_pos, final_norm_w, tok_emb_w, sk_attn_norm_w, mode_id=mode_id, eps=eps
        )
    dt = _active_dtype(u_pos)
    uc = u_pos if u_pos.dtype == dt else u_pos.to(dt)
    out = _ext().belief_probe_orth_decode(uc, final_norm_w, tok_emb_w, sk_attn_norm_w, int(mode_id), float(eps))
    return out[0], out[1], out[2]


def scorpion_skeptic_moe_decode_custom(
    e_neg: torch.Tensor,
    h_sync: torch.Tensor,
    mlp_norm_w: torch.Tensor,
    router_w: torch.Tensor,
    lb_bias: torch.Tensor,
    r_gate: torch.Tensor,
    r_up: torch.Tensor,
    r_down: torch.Tensor,
    frozen_e: int = -1,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        not e_neg.is_cuda
        or torch.is_grad_enabled()
        or e_neg.shape != (1, 512)
        or h_sync.shape != (1, 512)
        or router_w.shape != (16, 1024)
        or r_gate.shape != (16, 256, 512)
        or r_up.shape != (16, 256, 512)
        or r_down.shape != (16, 512, 256)
        or e_neg.dtype not in (torch.float32, torch.bfloat16)
        or not _ext().has_wave_sm64()
    ):
        return scorpion_skeptic_moe_decode_torch(
            e_neg, h_sync, mlp_norm_w, router_w, lb_bias, r_gate, r_up, r_down, frozen_e=frozen_e, eps=eps
        )
    dt = _active_dtype(e_neg)
    ec = e_neg if e_neg.dtype == dt else e_neg.to(dt)
    sc = h_sync if h_sync.dtype == dt else h_sync.to(dt)
    out = _ext().skeptic_moe_decode(ec, sc, mlp_norm_w, router_w, lb_bias, r_gate, r_up, r_down, int(frozen_e), float(eps))
    return out[0], out[1]


def scorpion_referee_decode_custom(
    u_pos: torch.Tensor,
    u_neg: torch.Tensor,
    u_m: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    b_up: torch.Tensor,
    veto: bool = False,
    eps: float = 1e-6,
) -> torch.Tensor:
    if (
        not u_pos.is_cuda
        or torch.is_grad_enabled()
        or u_pos.shape != (1, 512)
        or u_neg.shape != (1, 512)
        or u_m.shape != (1, 512)
        or w_down.shape != (256, 1536)
        or w_up.shape != (512, 256)
        or b_up.numel() != 512
        or u_pos.dtype not in (torch.float32, torch.bfloat16)
        or not _ext().has_wave_sm64()
    ):
        return scorpion_referee_decode_torch(u_pos, u_neg, u_m, w_down, w_up, b_up, veto=veto, eps=eps)
    dt = _active_dtype(u_pos)
    pc = u_pos if u_pos.dtype == dt else u_pos.to(dt)
    nc = u_neg if u_neg.dtype == dt else u_neg.to(dt)
    mc = u_m if u_m.dtype == dt else u_m.to(dt)
    return _ext().referee_decode(pc, nc, mc, w_down, w_up, b_up, bool(veto), float(eps))
