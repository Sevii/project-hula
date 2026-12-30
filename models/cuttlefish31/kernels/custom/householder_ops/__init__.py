"""Blackwell (sm_120) CUDA bindings and torch.compile-clean custom_ops for Cuttlefish-31M."""

from __future__ import annotations

from pathlib import Path

import torch

from models.cuttlefish31.kernels.torch_ops import (
    cuttlefish_comp_rms_cat_torch,
    cuttlefish_householder_step_torch,
    cuttlefish_lane_pool_torch,
    cuttlefish_lane_scatter_add_torch,
    cuttlefish_rms_free_torch,
    cuttlefish_swiglu_torch,
)
from shared.kernels.cuda_loader import load_cuda_extension

_SRC = str(Path(__file__).resolve().parent / "householder_ops.cu")


def _ext():
    return load_cuda_extension("hula_cuttlefish31_householder_ops", (_SRC,))


# ============================================================================
# Op 1: cuttlefish_householder_step
# ============================================================================

@torch.library.custom_op("hula::cuttlefish_householder_step_fwd", mutates_args=())
def _householder_step_fwd_op(
    m_ops: torch.Tensor, raw_comp: torch.Tensor, z0_proj: torch.Tensor, mode_id: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().householder_step_fwd(m_ops, raw_comp, z0_proj, mode_id)
    return out[0], out[1], out[2]


@_householder_step_fwd_op.register_fake
def _householder_step_fwd_fake(
    m_ops: torch.Tensor, raw_comp: torch.Tensor, z0_proj: torch.Tensor, mode_id: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del raw_comp, z0_proj, mode_id
    ng = m_ops.shape[0]
    opts = dict(device=m_ops.device, dtype=torch.float32)
    return torch.empty_like(m_ops, dtype=torch.float32), torch.empty((ng, 64), **opts), torch.empty((ng,), **opts)


@torch.library.custom_op("hula::cuttlefish_householder_step_bwd", mutates_args=())
def _householder_step_bwd_op(
    m_ops: torch.Tensor,
    raw_comp: torch.Tensor,
    z0_proj: torch.Tensor,
    g_m_next: torch.Tensor,
    g_z_exec: torch.Tensor,
    g_beta_grp: torch.Tensor,
    mode_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().householder_step_bwd(m_ops, raw_comp, z0_proj, g_m_next, g_z_exec, g_beta_grp, mode_id)
    return out[0], out[1], out[2]


@_householder_step_bwd_op.register_fake
def _householder_step_bwd_fake(
    m_ops: torch.Tensor,
    raw_comp: torch.Tensor,
    z0_proj: torch.Tensor,
    g_m_next: torch.Tensor,
    g_z_exec: torch.Tensor,
    g_beta_grp: torch.Tensor,
    mode_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del g_m_next, g_z_exec, g_beta_grp, mode_id
    return torch.empty_like(m_ops), torch.empty_like(raw_comp), torch.empty_like(z0_proj)


def _householder_step_setup(ctx, inputs, output):
    m_ops, raw_comp, z0_proj, mode_id = inputs
    del output
    ctx.mode_id = int(mode_id)
    ctx.save_for_backward(m_ops, raw_comp, z0_proj)


def _householder_step_backward(ctx, g_m_next, g_z_exec, g_beta_grp):
    m_ops, raw_comp, z0_proj = ctx.saved_tensors
    if not any(ctx.needs_input_grad[:3]):
        return None, None, None, None
    dev = m_ops.device
    gm = torch.empty((0,), device=dev, dtype=torch.float32) if g_m_next is None else g_m_next.float()
    gz = torch.empty((0,), device=dev, dtype=torch.float32) if g_z_exec is None else g_z_exec.float()
    gb = torch.empty((0,), device=dev, dtype=torch.float32) if g_beta_grp is None else g_beta_grp.float()
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dm, dr, dz = _householder_step_bwd_op(m_ops, raw_comp, z0_proj, gm, gz, gb, ctx.mode_id)
    return (
        dm if ctx.needs_input_grad[0] else None,
        dr if ctx.needs_input_grad[1] else None,
        dz if ctx.needs_input_grad[2] else None,
        None,
    )


_householder_step_fwd_op.register_autograd(_householder_step_backward, setup_context=_householder_step_setup)


def cuttlefish_householder_step_custom(
    m_ops: torch.Tensor,
    raw_comp: torch.Tensor,
    z0_proj: torch.Tensor,
    op_rank: int = 2,
    mode_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        not m_ops.is_cuda
        or op_rank != 2
        or m_ops.ndim < 3
        or m_ops.shape[-2:] != (64, 64)
        or raw_comp.shape[-1] != 258
        or z0_proj.shape[-1] != 64
        or raw_comp.dtype not in (torch.float32, torch.bfloat16)
        or z0_proj.dtype not in (torch.float32, torch.bfloat16)
    ):
        return cuttlefish_householder_step_torch(m_ops, raw_comp, z0_proj, op_rank=op_rank, mode_id=mode_id)
    lead = m_ops.shape[:-2]  # (B, T, G)
    ng = m_ops.numel() // (64 * 64)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        m_n, z_e, b_g = _householder_step_fwd_op(
            m_ops.float().reshape(ng, 64, 64),
            raw_comp.reshape(ng, 258),
            z0_proj.reshape(ng, 64),
            int(mode_id),
        )
    return m_n.reshape(*lead, 64, 64), z_e.reshape(*lead, 64), b_g.reshape(*lead)


# ============================================================================
# Op 2: cuttlefish_lane_pool
# ============================================================================

@torch.library.custom_op("hula::cuttlefish_lane_pool_fwd", mutates_args=())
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


@torch.library.custom_op("hula::cuttlefish_lane_pool_bwd", mutates_args=())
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
    lanes, w_ro, _b_ro, _eps, _need_saved = inputs
    _pooled, rstd, wout = output
    ctx.w_dtype = w_ro.dtype
    ctx.b_dtype = inputs[2].dtype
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


def cuttlefish_lane_pool_custom(
    lanes: torch.Tensor, w_ro: torch.Tensor, b_ro: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    if (
        not lanes.is_cuda
        or lanes.ndim < 2
        or lanes.shape[-2] != 4
        or lanes.shape[-1] % 2 != 0
        or lanes.dtype not in (torch.float32, torch.bfloat16)
    ):
        return cuttlefish_lane_pool_torch(lanes, w_ro, b_ro, eps=eps)
    lead = lanes.shape[:-2]
    d = lanes.shape[-1]
    n = lanes.numel() // (4 * d)
    l3 = lanes.reshape(n, 4, d)
    need_saved = torch.is_grad_enabled() and (l3.requires_grad or w_ro.requires_grad or b_ro.requires_grad)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        pooled, _, _ = _lane_pool_fwd_op(l3, w_ro, b_ro, float(eps), need_saved)
    return pooled.reshape(*lead, d)


# ============================================================================
# Op 3: cuttlefish_lane_scatter_add
# ============================================================================

@torch.library.custom_op("hula::cuttlefish_lane_scatter_add_fwd", mutates_args=())
def _lane_scatter_fwd_op(
    lanes: torch.Tensor,
    h_op: torch.Tensor,
    u_op: torch.Tensor,
    w_wr: torch.Tensor,
    b_wr: torch.Tensor,
    eps: float,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().lane_scatter_add_fwd(lanes, h_op, u_op, w_wr, b_wr, eps, need_saved)
    return out[0], out[1], out[2]


@_lane_scatter_fwd_op.register_fake
def _lane_scatter_fwd_fake(
    lanes: torch.Tensor,
    h_op: torch.Tensor,
    u_op: torch.Tensor,
    w_wr: torch.Tensor,
    b_wr: torch.Tensor,
    eps: float,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del h_op, u_op, w_wr, b_wr, eps
    n = lanes.shape[0]
    opts = dict(device=lanes.device, dtype=torch.float32)
    rstd = torch.empty((n,), **opts) if need_saved else torch.empty((0,), **opts)
    wl = torch.empty((n, 4), **opts) if need_saved else torch.empty((0,), **opts)
    return torch.empty_like(lanes), rstd, wl


@torch.library.custom_op("hula::cuttlefish_lane_scatter_add_bwd", mutates_args=())
def _lane_scatter_bwd_op(
    h_op: torch.Tensor,
    u_op: torch.Tensor,
    w_wr: torch.Tensor,
    rstd: torch.Tensor,
    w_lane: torch.Tensor,
    dout: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().lane_scatter_add_bwd(h_op, u_op, w_wr, rstd, w_lane, dout)
    return out[0], out[1], out[2], out[3]


@_lane_scatter_bwd_op.register_fake
def _lane_scatter_bwd_fake(
    h_op: torch.Tensor,
    u_op: torch.Tensor,
    w_wr: torch.Tensor,
    rstd: torch.Tensor,
    w_lane: torch.Tensor,
    dout: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del rstd, w_lane, dout
    return (
        torch.empty_like(h_op),
        torch.empty_like(u_op),
        torch.empty_like(w_wr, dtype=torch.float32),
        torch.empty((4,), device=h_op.device, dtype=torch.float32),
    )


def _lane_scatter_setup(ctx, inputs, output):
    lanes, h_op, u_op, w_wr, b_wr, _eps, _need_saved = inputs
    _out, rstd, wl = output
    ctx.l_dtype = lanes.dtype
    ctx.w_dtype = w_wr.dtype
    ctx.b_dtype = b_wr.dtype
    ctx.save_for_backward(h_op, u_op, w_wr, rstd, wl)


def _lane_scatter_backward(ctx, dout, _gr, _gwl):
    h_op, u_op, w_wr, rstd, wl = ctx.saved_tensors
    dl = dout.to(ctx.l_dtype) if ctx.needs_input_grad[0] else None
    need_rest = any(ctx.needs_input_grad[1:5])
    if not need_rest:
        return dl, None, None, None, None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dh, du, dw, db = _lane_scatter_bwd_op(h_op, u_op, w_wr, rstd, wl, dout.to(h_op.dtype))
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


def cuttlefish_lane_scatter_add_custom(
    lanes: torch.Tensor,
    h_op: torch.Tensor,
    u_op: torch.Tensor,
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
        return cuttlefish_lane_scatter_add_torch(lanes, h_op, u_op, w_write, b_write, eps=eps)
    lead = lanes.shape[:-2]
    d = lanes.shape[-1]
    n = lanes.numel() // (4 * d)
    l3 = lanes.reshape(n, 4, d)
    h2 = h_op.to(lanes.dtype).reshape(n, d)
    u2 = u_op.to(lanes.dtype).reshape(n, d)
    need_saved = torch.is_grad_enabled() and any(
        t.requires_grad for t in (l3, h2, u2, w_write, b_write)
    )
    with torch.amp.autocast(device_type="cuda", enabled=False):
        out, _, _ = _lane_scatter_fwd_op(l3, h2, u2, w_write, b_write, float(eps), need_saved)
    return out.reshape(*lead, 4, d)


# ============================================================================
# Op 4: cuttlefish_comp_rms_cat
# ============================================================================

@torch.library.custom_op("hula::cuttlefish_comp_rms_cat_fwd", mutates_args=())
def _comp_rms_cat_fwd_op(
    p_a: torch.Tensor, h_sync: torch.Tensor, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().comp_rms_cat_fwd(p_a, h_sync, eps, need_saved)
    return out[0], out[1], out[2]


@_comp_rms_cat_fwd_op.register_fake
def _comp_rms_cat_fwd_fake(
    p_a: torch.Tensor, h_sync: torch.Tensor, eps: float, need_saved: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del h_sync, eps
    n, d = p_a.shape
    opts = dict(device=p_a.device, dtype=torch.float32)
    rp = torch.empty((n,), **opts) if need_saved else torch.empty((0,), **opts)
    rd = torch.empty((n,), **opts) if need_saved else torch.empty((0,), **opts)
    return torch.empty((n, 2 * d), device=p_a.device, dtype=p_a.dtype), rp, rd


@torch.library.custom_op("hula::cuttlefish_comp_rms_cat_bwd", mutates_args=())
def _comp_rms_cat_bwd_op(
    p_a: torch.Tensor, h_sync: torch.Tensor, rp: torch.Tensor, rd: torch.Tensor, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().comp_rms_cat_bwd(p_a, h_sync, rp, rd, dout)
    return out[0], out[1]


@_comp_rms_cat_bwd_op.register_fake
def _comp_rms_cat_bwd_fake(
    p_a: torch.Tensor, h_sync: torch.Tensor, rp: torch.Tensor, rd: torch.Tensor, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    del rp, rd, dout
    return torch.empty_like(p_a), torch.empty_like(h_sync)


def _comp_rms_cat_setup(ctx, inputs, output):
    p_a, h_sync, _eps, _need_saved = inputs
    _out, rp, rd = output
    ctx.save_for_backward(p_a, h_sync, rp, rd)


def _comp_rms_cat_backward(ctx, dout, _grp, _grd):
    p_a, h_sync, rp, rd = ctx.saved_tensors
    if not ctx.needs_input_grad[0] and not ctx.needs_input_grad[1]:
        return None, None, None, None
    with torch.amp.autocast(device_type="cuda", enabled=False):
        dp, dh = _comp_rms_cat_bwd_op(p_a, h_sync, rp, rd, dout.to(p_a.dtype))
    return (
        dp if ctx.needs_input_grad[0] else None,
        dh if ctx.needs_input_grad[1] else None,
        None,
        None,
    )


_comp_rms_cat_fwd_op.register_autograd(_comp_rms_cat_backward, setup_context=_comp_rms_cat_setup)


def cuttlefish_comp_rms_cat_custom(
    p_a: torch.Tensor, h_sync: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    if (
        not p_a.is_cuda
        or p_a.shape != h_sync.shape
        or p_a.shape[-1] % 2 != 0
        or p_a.dtype not in (torch.float32, torch.bfloat16)
    ):
        return cuttlefish_comp_rms_cat_torch(p_a, h_sync, eps=eps)
    lead = p_a.shape[:-1]
    d = p_a.shape[-1]
    n = p_a.numel() // d
    p2 = p_a.reshape(n, d)
    h2 = h_sync.to(p_a.dtype).reshape(n, d)
    need_saved = torch.is_grad_enabled() and (p2.requires_grad or h2.requires_grad)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        out, _, _ = _comp_rms_cat_fwd_op(p2, h2, float(eps), need_saved)
    return out.reshape(*lead, 2 * d)


# ============================================================================
# Op 5: cuttlefish_rms_free
# ============================================================================

@torch.library.custom_op("hula::cuttlefish_rms_free_fwd", mutates_args=())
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


@torch.library.custom_op("hula::cuttlefish_rms_free_bwd", mutates_args=())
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


def cuttlefish_rms_free_custom(
    x: torch.Tensor, eps: float = 1e-6, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    target = x.dtype if out_dtype is None else out_dtype
    if (
        not x.is_cuda
        or x.shape[-1] % 2 != 0
        or x.dtype not in (torch.float32, torch.bfloat16)
        or target not in (torch.float32, torch.bfloat16)
    ):
        return cuttlefish_rms_free_torch(x, eps=eps, out_dtype=target)
    orig_shape = x.shape
    d = orig_shape[-1]
    n = x.numel() // d
    need_saved = torch.is_grad_enabled() and x.requires_grad
    with torch.amp.autocast(device_type="cuda", enabled=False):
        y, _ = _rms_free_fwd_op(x.reshape(n, d), float(eps), target == torch.bfloat16, need_saved)
    return y.reshape(orig_shape)


# ============================================================================
# Op 6: cuttlefish_swiglu
# ============================================================================

@torch.library.custom_op("hula::cuttlefish_swiglu_fwd", mutates_args=())
def _swiglu_fwd_op(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _ext().swiglu_fwd(gate, up)


@_swiglu_fwd_op.register_fake
def _swiglu_fwd_fake(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    del up
    return torch.empty_like(gate)


@torch.library.custom_op("hula::cuttlefish_swiglu_bwd", mutates_args=())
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


def cuttlefish_swiglu_custom(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if (
        not gate.is_cuda
        or gate.dtype != up.dtype
        or gate.dtype not in (torch.float32, torch.bfloat16)
    ):
        return cuttlefish_swiglu_torch(gate, up)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _swiglu_fwd_op(gate, up)
