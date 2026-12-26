"""Mantis-Turbo (`mantis_turbo`) operator registry and Blackwell (sm_120) CUDA kernels."""

from __future__ import annotations

import torch

from models.mantis_turbo.kernels import reference, torch_ops
from shared.kernels.registry import register_custom_kernel, register_op

register_op("mantis_compare_prep", reference.compare_prep_ref, torch_ops.compare_prep_torch)
register_op("mantis_compare_writeback", reference.compare_writeback_ref, torch_ops.compare_writeback_torch)
register_op("mantis_compare_decode", reference.compare_decode_ref, torch_ops.compare_decode_torch)

# Auto-register verified Blackwell CUDA kernels (compilation is strictly lazy on first CUDA call!)
from models.mantis_turbo.kernels.custom.compare_lanes import (
    compare_decode_custom as _compare_decode_cuda,
    compare_prep_custom as _compare_prep_cuda,
    compare_writeback_custom as _compare_writeback_cuda,
)


def compare_prep_dispatch(
    lanes: torch.Tensor,
    qk_raw: torch.Tensor,
    w_read: torch.Tensor,
    w_write: torch.Tensor,
    read_bias: torch.Tensor,
    write_bias: torch.Tensor,
    diff_floor: float = 0.01,
    eps: float = 1e-6,
    mode_id: int = reference.MODE_COMPARE,
    out_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if lanes.is_cuda:
        return _compare_prep_cuda(
            lanes, qk_raw, w_read, w_write, read_bias, write_bias,
            diff_floor=diff_floor, eps=eps, mode_id=mode_id, out_bf16=out_bf16,
        )
    return torch_ops.compare_prep_torch(
        lanes, qk_raw, w_read, w_write, read_bias, write_bias,
        diff_floor=diff_floor, eps=eps, mode_id=mode_id, out_bf16=out_bf16,
    )


def compare_writeback_dispatch(
    lanes: torch.Tensor,
    update: torch.Tensor,
    write: torch.Tensor,
) -> torch.Tensor:
    if lanes.is_cuda:
        return _compare_writeback_cuda(lanes, update, write)
    return torch_ops.compare_writeback_torch(lanes, update, write)


def compare_decode_dispatch(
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
    mode_id: int = reference.MODE_COMPARE,
) -> torch.Tensor:
    if lanes.is_cuda:
        return _compare_decode_cuda(
            lanes, w_qk, w_read, w_write, read_bias, write_bias,
            w_gate, w_up, w_down, diff_floor=diff_floor, eps=eps, mode_id=mode_id,
        )
    return torch_ops.compare_decode_torch(
        lanes, w_qk, w_read, w_write, read_bias, write_bias,
        w_gate, w_up, w_down, diff_floor=diff_floor, eps=eps, mode_id=mode_id,
    )


register_custom_kernel("mantis_compare_prep", compare_prep_dispatch)
register_custom_kernel("mantis_compare_writeback", compare_writeback_dispatch)
register_custom_kernel("mantis_compare_decode", compare_decode_dispatch)
