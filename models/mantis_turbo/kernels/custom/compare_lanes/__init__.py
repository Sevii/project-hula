"""Blackwell (sm_120) CUDA kernels for Mantis-Turbo Gear B (CompareLanes)."""

from __future__ import annotations

from pathlib import Path

import torch

from models.mantis_turbo.kernels.reference import MODE_COMPARE
from models.mantis_turbo.kernels.torch_ops import (
    compare_decode_torch,
    compare_prep_torch,
    compare_writeback_torch,
)
from shared.kernels.cuda_loader import load_cuda_extension
from shared.kernels.registry import register_custom_kernel

_SRC = str(Path(__file__).resolve().parent / "compare_lanes.cu")


def _ext():
    return load_cuda_extension("hula_mantis_turbo_compare_lanes", (_SRC,))


# ---------------- Op 1: mantis_compare_prep ----------------

@torch.library.custom_op("hula::mantis_compare_prep_fwd", mutates_args=())
def _compare_prep_fwd_op(
    lanes: torch.Tensor,
    qk_raw: torch.Tensor,
    w_read: torch.Tensor,
    w_write: torch.Tensor,
    read_bias: torch.Tensor,
    write_bias: torch.Tensor,
    diff_floor: float,
    eps: float,
    mode_id: int,
    out_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().compare_prep_fwd(
        lanes, qk_raw, w_read, w_write, read_bias, write_bias, diff_floor, eps, mode_id, out_bf16
    )
    return out[0], out[1], out[2]


@_compare_prep_fwd_op.register_fake
def _compare_prep_fwd_fake(
    lanes: torch.Tensor,
    qk_raw: torch.Tensor,
    w_read: torch.Tensor,
    w_write: torch.Tensor,
    read_bias: torch.Tensor,
    write_bias: torch.Tensor,
    diff_floor: float,
    eps: float,
    mode_id: int,
    out_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, _, d = lanes.shape
    out_dt = torch.bfloat16 if out_bf16 else torch.float32
    return (
        torch.empty((n, d), device=lanes.device, dtype=out_dt),
        torch.empty((n, d), device=lanes.device, dtype=out_dt),
        torch.empty((n, 4), device=lanes.device, dtype=torch.float32),
    )


@torch.library.custom_op("hula::mantis_compare_prep_bwd", mutates_args=())
def _compare_prep_bwd_op(
    lanes: torch.Tensor,
    qk_raw: torch.Tensor,
    w_read: torch.Tensor,
    w_write: torch.Tensor,
    read_bias: torch.Tensor,
    write_bias: torch.Tensor,
    d_g_in: torch.Tensor,
    d_u_in: torch.Tensor,
    d_write: torch.Tensor,
    diff_floor: float,
    eps: float,
    mode_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().compare_prep_bwd(
        lanes, qk_raw, w_read, w_write, read_bias, write_bias,
        d_g_in, d_u_in, d_write, diff_floor, eps, mode_id,
    )
    return out[0], out[1], out[2], out[3], out[4], out[5]


@_compare_prep_bwd_op.register_fake
def _compare_prep_bwd_fake(
    lanes: torch.Tensor,
    qk_raw: torch.Tensor,
    w_read: torch.Tensor,
    w_write: torch.Tensor,
    read_bias: torch.Tensor,
    write_bias: torch.Tensor,
    d_g_in: torch.Tensor,
    d_u_in: torch.Tensor,
    d_write: torch.Tensor,
    diff_floor: float,
    eps: float,
    mode_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(lanes),
        torch.empty_like(qk_raw),
        torch.empty_like(w_read),
        torch.empty_like(w_write),
        torch.empty_like(read_bias),
        torch.empty_like(write_bias),
    )


def _prep_setup(ctx, inputs, output):
    lanes, qk_raw, w_read, w_write, read_bias, write_bias, diff_floor, eps, mode_id, out_bf16 = inputs
    ctx.save_for_backward(lanes, qk_raw, w_read, w_write, read_bias, write_bias)
    ctx.diff_floor = float(diff_floor)
    ctx.eps = float(eps)
    ctx.mode_id = int(mode_id)
    ctx.out_bf16 = bool(out_bf16)


def _prep_bwd(ctx, d_g_in, d_u_in, d_write):
    lanes, qk_raw, w_read, w_write, read_bias, write_bias = ctx.saved_tensors
    n, _, d = lanes.shape
    out_dt = torch.bfloat16 if ctx.out_bf16 else torch.float32
    if d_g_in is None:
        d_g_in = torch.zeros((n, d), device=lanes.device, dtype=out_dt)
    else:
        d_g_in = d_g_in.to(out_dt)
    if d_u_in is None:
        d_u_in = torch.zeros((n, d), device=lanes.device, dtype=out_dt)
    else:
        d_u_in = d_u_in.to(out_dt)
    if d_write is None:
        d_write = torch.zeros((n, 4), device=lanes.device, dtype=torch.float32)
    else:
        d_write = d_write.float()

    d_lanes, d_qk_raw, d_wr, d_ww, d_rb, d_wb = _compare_prep_bwd_op(
        lanes, qk_raw, w_read, w_write, read_bias, write_bias,
        d_g_in, d_u_in, d_write, ctx.diff_floor, ctx.eps, ctx.mode_id,
    )
    return d_lanes, d_qk_raw, d_wr, d_ww, d_rb, d_wb, None, None, None, None


_compare_prep_fwd_op.register_autograd(_prep_bwd, setup_context=_prep_setup)


def compare_prep_custom(
    lanes: torch.Tensor,
    qk_raw: torch.Tensor,
    w_read: torch.Tensor,
    w_write: torch.Tensor,
    read_bias: torch.Tensor,
    write_bias: torch.Tensor,
    diff_floor: float = 0.01,
    eps: float = 1e-6,
    mode_id: int = MODE_COMPARE,
    out_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        (not lanes.is_cuda)
        or lanes.shape[-2] != 4
        or lanes.dtype not in (torch.bfloat16, torch.float32)
        or qk_raw.dtype not in (torch.bfloat16, torch.float32)
    ):
        return compare_prep_torch(
            lanes, qk_raw, w_read, w_write, read_bias, write_bias,
            diff_floor=diff_floor, eps=eps, mode_id=mode_id, out_bf16=out_bf16,
        )

    lead = lanes.shape[:-2]
    d = lanes.shape[-1]
    r = w_read.shape[-1]
    n = lanes.numel() // (4 * d)

    l3 = lanes.reshape(n, 4, d)
    qk3 = qk_raw.reshape(n, 4, 2 * r)
    wr1 = w_read.float().reshape(r)
    ww1 = w_write.float().reshape(r)
    rb1 = read_bias.float().reshape(4)
    wb1 = write_bias.float().reshape(4)

    if (not torch.is_grad_enabled()) and (not torch.compiler.is_compiling()):
        g_in, u_in, write = _ext().compare_prep_fwd(
            l3, qk3, wr1, ww1, rb1, wb1, float(diff_floor), float(eps), int(mode_id), bool(out_bf16)
        )
    else:
        g_in, u_in, write = _compare_prep_fwd_op(
            l3, qk3, wr1, ww1, rb1, wb1, float(diff_floor), float(eps), int(mode_id), bool(out_bf16)
        )
    return g_in.view(*lead, d), u_in.view(*lead, d), write.view(*lead, 4)


# ---------------- Op 2: mantis_compare_writeback ----------------

@torch.library.custom_op("hula::mantis_compare_writeback_fwd", mutates_args=())
def _compare_writeback_fwd_op(
    lanes: torch.Tensor, update: torch.Tensor, write: torch.Tensor
) -> torch.Tensor:
    return _ext().compare_writeback_fwd(lanes, update, write)


@_compare_writeback_fwd_op.register_fake
def _compare_writeback_fwd_fake(
    lanes: torch.Tensor, update: torch.Tensor, write: torch.Tensor
) -> torch.Tensor:
    return torch.empty_like(lanes)


@torch.library.custom_op("hula::mantis_compare_writeback_bwd", mutates_args=())
def _compare_writeback_bwd_op(
    update: torch.Tensor, write: torch.Tensor, d_lanes_next: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().compare_writeback_bwd(update, write, d_lanes_next)
    return out[0], out[1]


@_compare_writeback_bwd_op.register_fake
def _compare_writeback_bwd_fake(
    update: torch.Tensor, write: torch.Tensor, d_lanes_next: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(update), torch.empty_like(write)


def _wb_setup(ctx, inputs, output):
    lanes, update, write = inputs
    ctx.save_for_backward(update, write)
    ctx.lanes_dtype = lanes.dtype


def _wb_bwd(ctx, d_lanes_next):
    update, write = ctx.saved_tensors
    if d_lanes_next is None:
        return None, None, None
    dl = d_lanes_next.to(ctx.lanes_dtype)
    d_update, d_write = _compare_writeback_bwd_op(update, write, dl)
    # Exact identity: d(lanes + write * update)/d(lanes) == d_lanes_next (zero copy!)
    return dl, d_update, d_write


_compare_writeback_fwd_op.register_autograd(_wb_bwd, setup_context=_wb_setup)


def compare_writeback_custom(
    lanes: torch.Tensor,
    update: torch.Tensor,
    write: torch.Tensor,
) -> torch.Tensor:
    if (
        (not lanes.is_cuda)
        or lanes.shape[-2] != 4
        or lanes.dtype not in (torch.bfloat16, torch.float32)
        or update.dtype not in (torch.bfloat16, torch.float32)
    ):
        return compare_writeback_torch(lanes, update, write)

    lead = lanes.shape[:-2]
    d = lanes.shape[-1]
    n = lanes.numel() // (4 * d)

    l3 = lanes.reshape(n, 4, d)
    u2 = update.reshape(n, d)
    w2 = write.float().reshape(n, 4)

    if (not torch.is_grad_enabled()) and (not torch.compiler.is_compiling()):
        out = _ext().compare_writeback_fwd(l3, u2, w2)
    else:
        out = _compare_writeback_fwd_op(l3, u2, w2)
    return out.view(*lead, 4, d)


# ---------------- Op 3: mantis_compare_decode (1-wave N=1 single-launch) ----------------

def compare_decode_custom(
    lanes: torch.Tensor,
    w_qk: torch.Tensor,
    w_read: torch.Tensor,
    w_write: torch.Tensor,
    read_bias: torch.Tensor,
    write_bias: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    diff_floor: float = 0.01,
    eps: float = 1e-6,
    mode_id: int = MODE_COMPARE,
) -> torch.Tensor:
    d = lanes.shape[-1]
    r = w_read.shape[-1]
    n = lanes.numel() // (4 * d)
    ext = _ext()
    if (
        lanes.is_cuda
        and (not torch.is_grad_enabled())
        and (not torch.compiler.is_compiling())
        and n == 1
        and lanes.shape[-2] == 4
        and d == 512
        and r == 32
        and lanes.dtype in (torch.bfloat16, torch.float32)
        and w_gate.dtype in (torch.bfloat16, torch.float32)
        and w_qk.dtype == w_gate.dtype == w_up.dtype == w_down.dtype
        and ext.supports_1wave_64()
    ):
        lead = lanes.shape[:-2]
        out = ext.compare_decode_1wave(
            lanes.reshape(4, 512),
            w_qk,
            w_read.float(),
            w_write.float(),
            read_bias.float(),
            write_bias.float(),
            w_gate,
            w_up,
            w_down,
            float(diff_floor),
            float(eps),
            int(mode_id),
        )
        return out.view(*lead, 4, 512)

    return compare_decode_torch(
        lanes, w_qk, w_read, w_write, read_bias, write_bias,
        w_gate, w_up, w_down, diff_floor=diff_floor, eps=eps, mode_id=mode_id,
    )


register_custom_kernel("mantis_compare_prep", compare_prep_custom)
register_custom_kernel("mantis_compare_writeback", compare_writeback_custom)
register_custom_kernel("mantis_compare_decode", compare_decode_custom)
