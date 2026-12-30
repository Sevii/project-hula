"""Nautilus-24M (`nautilus24`) operator registry and Blackwell (sm_120) CUDA kernels."""

from __future__ import annotations

import torch

from models.nautilus24.kernels import reference, torch_ops
from models.nautilus24.kernels.custom.stack_ops import (
    nautilus_convex_anchor_blend_custom,
    nautilus_dual_rms_cat_custom,
    nautilus_moe_decode_custom,
    nautilus_qnorm_partial_rope_pack_custom,
    nautilus_rms_free_custom,
    nautilus_stack_read_top_custom,
    nautilus_stack_update_custom,
)
from shared.kernels.registry import register_custom_kernel, register_op

register_op(
    "nautilus_stack_read_top",
    reference.nautilus_stack_read_top_ref,
    torch_ops.nautilus_stack_read_top_torch,
)
register_op(
    "nautilus_stack_update",
    reference.nautilus_stack_update_ref,
    torch_ops.nautilus_stack_update_torch,
)
register_op(
    "nautilus_moe_decode",
    reference.nautilus_moe_decode_ref,
    torch_ops.nautilus_moe_decode_torch,
)
register_op(
    "nautilus_qnorm_partial_rope_pack",
    reference.nautilus_qnorm_partial_rope_pack_ref,
    torch_ops.nautilus_qnorm_partial_rope_pack_torch,
)
register_op(
    "nautilus_dual_rms_cat",
    reference.nautilus_dual_rms_cat_ref,
    torch_ops.nautilus_dual_rms_cat_torch,
)
register_op(
    "nautilus_convex_anchor_blend",
    reference.nautilus_convex_anchor_blend_ref,
    torch_ops.nautilus_convex_anchor_blend_torch,
)
register_op(
    "nautilus_rms_free",
    reference.nautilus_rms_free_ref,
    torch_ops.nautilus_rms_free_torch,
)


def _stack_read_top_dispatch(chambers: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    if chambers.is_cuda:
        return nautilus_stack_read_top_custom(chambers, alpha)
    return torch_ops.nautilus_stack_read_top_torch(chambers, alpha)


def _stack_update_dispatch(
    chambers: torch.Tensor,
    alpha: torch.Tensor,
    logits: torch.Tensor,
    v_new: torch.Tensor,
    tau: torch.Tensor,
    mode_id: int = 0,
    use_ste: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if chambers.is_cuda:
        return nautilus_stack_update_custom(
            chambers, alpha, logits, v_new, tau, mode_id=mode_id, use_ste=use_ste
        )
    return torch_ops.nautilus_stack_update_torch(
        chambers, alpha, logits, v_new, tau, mode_id=mode_id, use_ste=use_ste
    )


def _moe_decode_dispatch(
    z: torch.Tensor,
    idx: torch.Tensor,
    weights: torch.Tensor,
    r_gate: torch.Tensor,
    r_up: torch.Tensor,
    r_down: torch.Tensor,
) -> torch.Tensor:
    if z.is_cuda:
        return nautilus_moe_decode_custom(z, idx, weights, r_gate, r_up, r_down)
    return torch_ops.nautilus_moe_decode_torch(z, idx, weights, r_gate, r_up, r_down)


def _qnorm_rope_dispatch(
    q_in: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    if q_in.is_cuda:
        return nautilus_qnorm_partial_rope_pack_custom(q_in, weight, cos, sin, rotary_dim, eps=eps)
    return torch_ops.nautilus_qnorm_partial_rope_pack_torch(q_in, weight, cos, sin, rotary_dim, eps=eps)


def _dual_rms_cat_dispatch(
    a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    if a.is_cuda:
        return nautilus_dual_rms_cat_custom(a, b, eps=eps, out_dtype=out_dtype)
    return torch_ops.nautilus_dual_rms_cat_torch(a, b, eps=eps, out_dtype=out_dtype)


def _convex_anchor_blend_dispatch(
    h: torch.Tensor, anchor: torch.Tensor, gate_logits: torch.Tensor
) -> torch.Tensor:
    if h.is_cuda:
        return nautilus_convex_anchor_blend_custom(h, anchor, gate_logits)
    return torch_ops.nautilus_convex_anchor_blend_torch(h, anchor, gate_logits)


def _rms_free_dispatch(
    x: torch.Tensor, eps: float = 1e-6, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    if x.is_cuda:
        return nautilus_rms_free_custom(x, eps=eps, out_dtype=out_dtype)
    return torch_ops.nautilus_rms_free_torch(x, eps=eps, out_dtype=out_dtype)


register_custom_kernel("nautilus_stack_read_top", _stack_read_top_dispatch)
register_custom_kernel("nautilus_stack_update", _stack_update_dispatch)
register_custom_kernel("nautilus_moe_decode", _moe_decode_dispatch)
register_custom_kernel("nautilus_qnorm_partial_rope_pack", _qnorm_rope_dispatch)
register_custom_kernel("nautilus_dual_rms_cat", _dual_rms_cat_dispatch)
register_custom_kernel("nautilus_convex_anchor_blend", _convex_anchor_blend_dispatch)
register_custom_kernel("nautilus_rms_free", _rms_free_dispatch)
