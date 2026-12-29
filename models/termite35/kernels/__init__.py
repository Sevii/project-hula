"""Termite-35M (`termite35`) operator registry and Blackwell (sm_120) CUDA kernels."""

from __future__ import annotations

import torch

from models.termite35.kernels import reference, torch_ops
from models.termite35.kernels.custom.torus_ops import (
    termite_cell_ffn_custom as _cell_ffn_cuda,
    termite_torus_wave_custom as _torus_wave_cuda,
)
from shared.kernels.registry import register_custom_kernel, register_op

register_op("termite_torus_wave", reference.termite_torus_wave_ref, torch_ops.termite_torus_wave_torch)
register_op("termite_cell_ffn", reference.termite_cell_ffn_ref, torch_ops.termite_cell_ffn_torch)


def termite_torus_wave_dispatch(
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
    mode_id: int = reference.MODE_NORMAL,
) -> tuple[torch.Tensor, torch.Tensor]:
    if c_state.is_cuda:
        return _torus_wave_cuda(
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
    return torch_ops.termite_torus_wave_torch(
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


def termite_cell_ffn_dispatch(
    z_ffn: torch.Tensor,
    c_mid: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    if z_ffn.is_cuda:
        return _cell_ffn_cuda(z_ffn, c_mid, w_gate, w_up, w_down)
    return torch_ops.termite_cell_ffn_torch(z_ffn, c_mid, w_gate, w_up, w_down)


register_custom_kernel("termite_torus_wave", termite_torus_wave_dispatch)
register_custom_kernel("termite_cell_ffn", termite_cell_ffn_dispatch)
