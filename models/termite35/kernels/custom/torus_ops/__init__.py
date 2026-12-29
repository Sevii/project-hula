"""Blackwell (sm_120) CUDA bindings and torch.compile-clean custom_ops for Termite-35M."""

from __future__ import annotations

from pathlib import Path

import torch

from models.termite35.kernels.reference import MODE_NORMAL
from models.termite35.kernels.torch_ops import (
    termite_cell_ffn_torch,
    termite_torus_wave_torch,
)
from shared.kernels.cuda_loader import load_cuda_extension

_SRC = str(Path(__file__).resolve().parent / "torus_ops.cu")


def _ext():
    return load_cuda_extension("hula_termite35_torus_ops", (_SRC,))


# ============================================================================
# Op 1: termite_torus_wave
# ============================================================================

@torch.library.custom_op("hula::termite_torus_wave_fwd", mutates_args=())
def _torus_wave_fwd_op(
    c_state: torch.Tensor,
    sense_upd: torch.Tensor,
    c_seed: torch.Tensor,
    w_send: torch.Tensor,
    w_recv: torch.Tensor,
    g_self: torch.Tensor,
    g_seed: torch.Tensor,
    cell_norm2: torch.Tensor,
    nbr_idx: torch.Tensor,
    opp_dir: torch.Tensor,
    eps: float,
    mode_id: int,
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
]:
    out = _ext().termite_torus_wave_fwd(
        c_state,
        sense_upd,
        c_seed,
        w_send,
        w_recv,
        g_self,
        g_seed,
        cell_norm2,
        nbr_idx,
        opp_dir,
        eps,
        mode_id,
        need_saved,
    )
    return out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7]


@_torus_wave_fwd_op.register_fake
def _torus_wave_fwd_fake(
    c_state: torch.Tensor,
    sense_upd: torch.Tensor,
    c_seed: torch.Tensor,
    w_send: torch.Tensor,
    w_recv: torch.Tensor,
    g_self: torch.Tensor,
    g_seed: torch.Tensor,
    cell_norm2: torch.Tensor,
    nbr_idx: torch.Tensor,
    opp_dir: torch.Tensor,
    eps: float,
    mode_id: int,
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
]:
    n, nc, dc = c_state.shape
    dev = c_state.device
    dt = c_state.dtype
    c_mid = torch.empty((n, nc, dc), device=dev, dtype=dt)
    z_ffn = torch.empty((nc, n, dc), device=dev, dtype=dt)
    c_sensed = torch.empty((n, nc, dc), device=dev, dtype=dt)
    unit_c_t = torch.empty((nc, n, dc), device=dev, dtype=torch.float32)
    rstd1 = torch.empty((n, nc), device=dev, dtype=torch.float32)
    msgs_in_t = torch.empty((nc, n, dc), device=dev, dtype=torch.float32)
    wave_t = torch.empty((nc, n, dc), device=dev, dtype=torch.float32)
    rstd2 = torch.empty((n, nc), device=dev, dtype=torch.float32)
    return c_mid, z_ffn, c_sensed, unit_c_t, rstd1, msgs_in_t, wave_t, rstd2


@torch.library.custom_op("hula::termite_torus_wave_bwd", mutates_args=())
def _torus_wave_bwd_op(
    c_sensed: torch.Tensor,
    c_seed: torch.Tensor,
    c_mid: torch.Tensor,
    unit_c_t: torch.Tensor,
    rstd1: torch.Tensor,
    msgs_in_t: torch.Tensor,
    wave_t: torch.Tensor,
    rstd2: torch.Tensor,
    w_send: torch.Tensor,
    w_recv: torch.Tensor,
    g_self: torch.Tensor,
    g_seed: torch.Tensor,
    cell_norm2: torch.Tensor,
    nbr_idx: torch.Tensor,
    opp_dir: torch.Tensor,
    d_c_mid: torch.Tensor,
    d_z_ffn: torch.Tensor,
    n_sense: int,
    mode_id: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    out = _ext().termite_torus_wave_bwd(
        c_sensed,
        c_seed,
        c_mid,
        unit_c_t,
        rstd1,
        msgs_in_t,
        wave_t,
        rstd2,
        w_send,
        w_recv,
        g_self,
        g_seed,
        cell_norm2,
        nbr_idx,
        opp_dir,
        d_c_mid,
        d_z_ffn,
        n_sense,
        mode_id,
    )
    return out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7]


@_torus_wave_bwd_op.register_fake
def _torus_wave_bwd_fake(
    c_sensed: torch.Tensor,
    c_seed: torch.Tensor,
    c_mid: torch.Tensor,
    unit_c_t: torch.Tensor,
    rstd1: torch.Tensor,
    msgs_in_t: torch.Tensor,
    wave_t: torch.Tensor,
    rstd2: torch.Tensor,
    w_send: torch.Tensor,
    w_recv: torch.Tensor,
    g_self: torch.Tensor,
    g_seed: torch.Tensor,
    cell_norm2: torch.Tensor,
    nbr_idx: torch.Tensor,
    opp_dir: torch.Tensor,
    d_c_mid: torch.Tensor,
    d_z_ffn: torch.Tensor,
    n_sense: int,
    mode_id: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    n, _, dc = c_sensed.shape
    return (
        torch.empty_like(c_sensed),
        torch.empty((n, n_sense, dc), device=c_sensed.device, dtype=c_sensed.dtype),
        torch.empty_like(c_seed),
        torch.empty_like(w_send, dtype=torch.float32),
        torch.empty_like(w_recv, dtype=torch.float32),
        torch.empty_like(g_self, dtype=torch.float32),
        torch.empty_like(g_seed, dtype=torch.float32),
        torch.empty_like(cell_norm2, dtype=torch.float32),
    )


def _wave_setup(ctx, inputs, output):
    (
        _c_state,
        sense_upd,
        c_seed,
        w_send,
        w_recv,
        g_self,
        g_seed,
        cell_norm2,
        nbr_idx,
        opp_dir,
        _eps,
        mode_id,
        _need_saved,
    ) = inputs
    c_mid, _z_ffn, c_sensed, unit_c_t, rstd1, msgs_in_t, wave_t, rstd2 = output
    ctx.save_for_backward(
        c_sensed,
        c_seed,
        c_mid,
        unit_c_t,
        rstd1,
        msgs_in_t,
        wave_t,
        rstd2,
        w_send,
        w_recv,
        g_self,
        g_seed,
        cell_norm2,
        nbr_idx,
        opp_dir,
    )
    ctx.n_sense = int(sense_upd.shape[1])
    ctx.mode_id = int(mode_id)


def _wave_backward(ctx, d_c_mid, d_z_ffn, *_unused):
    (
        c_sensed,
        c_seed,
        c_mid,
        unit_c_t,
        rstd1,
        msgs_in_t,
        wave_t,
        rstd2,
        w_send,
        w_recv,
        g_self,
        g_seed,
        cell_norm2,
        nbr_idx,
        opp_dir,
    ) = ctx.saved_tensors
    if d_c_mid is None:
        d_c_mid = torch.zeros_like(c_mid)
    if d_z_ffn is None:
        n, nc, dc = c_mid.shape
        d_z_ffn = torch.zeros((nc, n, dc), device=c_mid.device, dtype=c_mid.dtype)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        (
            d_c_state,
            d_sense_upd,
            d_c_seed,
            d_w_send,
            d_w_recv,
            d_g_self,
            d_g_seed,
            d_cell_norm2,
        ) = _torus_wave_bwd_op(
            c_sensed,
            c_seed,
            c_mid,
            unit_c_t,
            rstd1,
            msgs_in_t,
            wave_t,
            rstd2,
            w_send,
            w_recv,
            g_self,
            g_seed,
            cell_norm2,
            nbr_idx,
            opp_dir,
            d_c_mid,
            d_z_ffn,
            ctx.n_sense,
            ctx.mode_id,
        )
    return (
        d_c_state,
        d_sense_upd,
        d_c_seed,
        d_w_send,
        d_w_recv,
        d_g_self,
        d_g_seed,
        d_cell_norm2,
        None,
        None,
        None,
        None,
        None,
    )


_torus_wave_fwd_op.register_autograd(_wave_backward, setup_context=_wave_setup)


def termite_torus_wave_custom(
    c_state: torch.Tensor,
    sense_upd: torch.Tensor,
    c_seed: torch.Tensor,
    w_send: torch.Tensor,
    w_recv: torch.Tensor,
    g_self: torch.Tensor,
    g_seed: torch.Tensor,
    cell_norm2: torch.Tensor,
    nbr_idx: torch.Tensor,
    opp_dir: torch.Tensor,
    eps: float = 1e-6,
    mode_id: int = MODE_NORMAL,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not c_state.is_cuda or c_state.dtype not in (torch.float32, torch.bfloat16) or c_state.shape[-1] > 512:
        return termite_torus_wave_torch(
            c_state,
            sense_upd,
            c_seed,
            w_send,
            w_recv,
            g_self,
            g_seed,
            cell_norm2,
            nbr_idx,
            opp_dir,
            eps=eps,
            mode_id=mode_id,
        )
    target_dt = torch.bfloat16 if torch.is_autocast_enabled("cuda") else c_state.dtype
    if c_state.dtype != target_dt:
        c_state = c_state.to(target_dt)
    if sense_upd.dtype != target_dt:
        sense_upd = sense_upd.to(target_dt)
    if c_seed.dtype != target_dt:
        c_seed = c_seed.to(target_dt)

    need_saved = bool(
        torch.is_grad_enabled()
        and any(
            t.requires_grad
            for t in (c_state, sense_upd, c_seed, w_send, w_recv, g_self, g_seed, cell_norm2)
        )
    )
    with torch.amp.autocast(device_type="cuda", enabled=False):
        out = _torus_wave_fwd_op(
            c_state,
            sense_upd,
            c_seed,
            w_send,
            w_recv,
            g_self,
            g_seed,
            cell_norm2,
            nbr_idx,
            opp_dir,
            float(eps),
            int(mode_id),
            need_saved,
        )
    return out[0], out[1]


# ============================================================================
# Op 2: termite_cell_ffn
# ============================================================================

@torch.library.custom_op("hula::termite_cell_ffn_fwd", mutates_args=())
def _cell_ffn_fwd_op(
    z_ffn: torch.Tensor,
    c_mid: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().termite_cell_ffn_fwd(z_ffn, c_mid, w_gate, w_up, w_down, need_saved)
    return out[0], out[1], out[2], out[3]


@_cell_ffn_fwd_op.register_fake
def _cell_ffn_fwd_fake(
    z_ffn: torch.Tensor,
    c_mid: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    need_saved: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    nc, n, _ = z_ffn.shape
    fc = w_gate.shape[1]
    dev = z_ffn.device
    dt = z_ffn.dtype
    return (
        torch.empty_like(c_mid, dtype=dt),
        torch.empty((nc, n, fc), device=dev, dtype=dt),
        torch.empty((nc, n, fc), device=dev, dtype=dt),
        torch.empty((nc, n, fc), device=dev, dtype=dt),
    )


@torch.library.custom_op("hula::termite_cell_ffn_bwd", mutates_args=())
def _cell_ffn_bwd_op(
    z_ffn: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    act: torch.Tensor,
    d_c_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().termite_cell_ffn_bwd(z_ffn, w_gate, w_up, w_down, gate, up, act, d_c_out)
    return out[0], out[1], out[2], out[3]


@_cell_ffn_bwd_op.register_fake
def _cell_ffn_bwd_fake(
    z_ffn: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    act: torch.Tensor,
    d_c_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dt = z_ffn.dtype
    return (
        torch.empty_like(z_ffn),
        torch.empty_like(w_gate, dtype=dt),
        torch.empty_like(w_up, dtype=dt),
        torch.empty_like(w_down, dtype=dt),
    )


def _ffn_setup(ctx, inputs, output):
    z_ffn, _c_mid, w_gate, w_up, w_down, _need_saved = inputs
    _c_out, gate, up, act = output
    ctx.save_for_backward(z_ffn, w_gate, w_up, w_down, gate, up, act)


def _ffn_backward(ctx, d_c_out, *_unused):
    z_ffn, w_gate, w_up, w_down, gate, up, act = ctx.saved_tensors
    if d_c_out is None:
        nc, n, dc = z_ffn.shape
        d_c_out = torch.zeros((n, nc, dc), device=z_ffn.device, dtype=z_ffn.dtype)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        d_z, d_w_gate, d_w_up, d_w_down = _cell_ffn_bwd_op(
            z_ffn, w_gate, w_up, w_down, gate, up, act, d_c_out
        )
    return d_z, d_c_out, d_w_gate, d_w_up, d_w_down, None


_cell_ffn_fwd_op.register_autograd(_ffn_backward, setup_context=_ffn_setup)


def termite_cell_ffn_custom(
    z_ffn: torch.Tensor,
    c_mid: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    if not z_ffn.is_cuda or z_ffn.dtype not in (torch.float32, torch.bfloat16):
        return termite_cell_ffn_torch(z_ffn, c_mid, w_gate, w_up, w_down)

    target_dt = torch.bfloat16 if torch.is_autocast_enabled("cuda") else z_ffn.dtype
    if z_ffn.dtype != target_dt:
        z_ffn = z_ffn.to(target_dt)
    if c_mid.dtype != target_dt:
        c_mid = c_mid.to(target_dt)
    if w_gate.dtype != target_dt:
        w_gate = w_gate.to(target_dt)
    if w_up.dtype != target_dt:
        w_up = w_up.to(target_dt)
    if w_down.dtype != target_dt:
        w_down = w_down.to(target_dt)

    need_saved = bool(
        torch.is_grad_enabled()
        and any(t.requires_grad for t in (z_ffn, c_mid, w_gate, w_up, w_down))
    )
    with torch.amp.autocast(device_type="cuda", enabled=False):
        out = _cell_ffn_fwd_op(z_ffn, c_mid, w_gate, w_up, w_down, need_saved)
    return out[0]
