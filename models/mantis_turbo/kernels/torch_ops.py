"""PyTorch baseline implementations for Mantis-Turbo Gear B operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from models.mantis_turbo.kernels.reference import (
    MODE_COMPARE,
    compare_decode_ref,
    compare_prep_ref,
    compare_writeback_ref,
)


def compare_prep_torch(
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
    return compare_prep_ref(
        lanes, qk_raw, w_read, w_write, read_bias, write_bias,
        diff_floor=diff_floor, eps=eps, mode_id=mode_id, out_bf16=out_bf16,
    )


def compare_writeback_torch(
    lanes: torch.Tensor,
    update: torch.Tensor,
    write: torch.Tensor,
) -> torch.Tensor:
    return compare_writeback_ref(lanes, update, write)


def compare_decode_torch(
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
    if lanes.dtype == torch.bfloat16 and w_gate.dtype == torch.bfloat16:
        # Match autocast-free BF16 path
        qk_raw = F.linear(lanes, w_qk)
        g_in, u_in, write = compare_prep_ref(
            lanes, qk_raw, w_read, w_write, read_bias, write_bias,
            diff_floor=diff_floor, eps=eps, mode_id=mode_id, out_bf16=True,
        )
        act = F.silu(F.linear(g_in, w_gate)) * F.linear(u_in, w_up)
        update = F.linear(act, w_down)
        return compare_writeback_ref(lanes, update, write)
    return compare_decode_ref(
        lanes, w_qk, w_read, w_write, read_bias, write_bias,
        w_gate, w_up, w_down, diff_floor=diff_floor, eps=eps, mode_id=mode_id,
    )
