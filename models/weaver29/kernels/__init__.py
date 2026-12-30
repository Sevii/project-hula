"""Weaver-29M (`weaver29`) operator registry and Blackwell (sm_120) CUDA kernels."""

from __future__ import annotations

import torch

from models.weaver29.kernels import reference, torch_ops
from models.weaver29.kernels.custom.tape_ops import (
    weaver_fsq_quant_custom,
    weaver_lane_pool_custom,
    weaver_lane_scatter_add_custom,
    weaver_rms_free_custom,
    weaver_swiglu_custom,
    weaver_tape_attn_custom,
)
from shared.kernels.registry import register_custom_kernel, register_op

register_op(
    "weaver_tape_attn",
    reference.weaver_tape_attn_ref,
    torch_ops.weaver_tape_attn_torch,
)
register_op(
    "weaver_fsq_quant",
    reference.weaver_fsq_quant_ref,
    torch_ops.weaver_fsq_quant_torch,
)
register_op(
    "weaver_lane_pool",
    reference.weaver_lane_pool_ref,
    torch_ops.weaver_lane_pool_torch,
)
register_op(
    "weaver_lane_scatter_add",
    reference.weaver_lane_scatter_add_ref,
    torch_ops.weaver_lane_scatter_add_torch,
)
register_op(
    "weaver_rms_free",
    reference.weaver_rms_free_ref,
    torch_ops.weaver_rms_free_torch,
)
register_op(
    "weaver_swiglu",
    reference.weaver_swiglu_ref,
    torch_ops.weaver_swiglu_torch,
)


def _tape_attn_dispatch(
    q: torch.Tensor, k_tape: torch.Tensor, v_tape: torch.Tensor
) -> torch.Tensor:
    if q.is_cuda:
        return weaver_tape_attn_custom(q, k_tape, v_tape)
    return torch_ops.weaver_tape_attn_torch(q, k_tape, v_tape)


def _fsq_quant_dispatch(
    z_lin: torch.Tensor,
    fsq_scale: torch.Tensor,
    fsq_shift: torch.Tensor,
    mode_id: int = 0,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if z_lin.is_cuda:
        return weaver_fsq_quant_custom(
            z_lin, fsq_scale, fsq_shift, mode_id=mode_id, out_dtype=out_dtype
        )
    return torch_ops.weaver_fsq_quant_torch(
        z_lin, fsq_scale, fsq_shift, mode_id=mode_id, out_dtype=out_dtype
    )


def _lane_pool_dispatch(
    lanes: torch.Tensor, w_ro: torch.Tensor, b_ro: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    if lanes.is_cuda:
        return weaver_lane_pool_custom(lanes, w_ro, b_ro, eps=eps)
    return torch_ops.weaver_lane_pool_torch(lanes, w_ro, b_ro, eps=eps)


def _lane_scatter_add_dispatch(
    lanes: torch.Tensor,
    ctx_sym: torch.Tensor,
    u_sym: torch.Tensor,
    w_write: torch.Tensor,
    b_write: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    if lanes.is_cuda:
        return weaver_lane_scatter_add_custom(lanes, ctx_sym, u_sym, w_write, b_write, eps=eps)
    return torch_ops.weaver_lane_scatter_add_torch(lanes, ctx_sym, u_sym, w_write, b_write, eps=eps)


def _rms_free_dispatch(
    x: torch.Tensor, eps: float = 1e-6, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    if x.is_cuda:
        return weaver_rms_free_custom(x, eps=eps, out_dtype=out_dtype)
    return torch_ops.weaver_rms_free_torch(x, eps=eps, out_dtype=out_dtype)


def _swiglu_dispatch(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if gate.is_cuda:
        return weaver_swiglu_custom(gate, up)
    return torch_ops.weaver_swiglu_torch(gate, up)


register_custom_kernel("weaver_tape_attn", _tape_attn_dispatch)
register_custom_kernel("weaver_fsq_quant", _fsq_quant_dispatch)
register_custom_kernel("weaver_lane_pool", _lane_pool_dispatch)
register_custom_kernel("weaver_lane_scatter_add", _lane_scatter_add_dispatch)
register_custom_kernel("weaver_rms_free", _rms_free_dispatch)
register_custom_kernel("weaver_swiglu", _swiglu_dispatch)
