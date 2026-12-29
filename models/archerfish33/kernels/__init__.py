"""Archerfish-33M (`archerfish33`) operator registry and Blackwell (sm_120) CUDA kernels."""

from __future__ import annotations

import torch

from models.archerfish33.kernels import reference, torch_ops
from models.archerfish33.kernels.custom.smc_ops import (
    archerfish_convex_anchor_blend_custom,
    archerfish_particle_repel_attn_custom,
    archerfish_qnorm_partial_rope_pack_custom,
    archerfish_rms_free_custom,
    archerfish_smc_tournament_fork_custom,
    archerfish_swiglu_custom,
)
from shared.kernels.registry import register_custom_kernel, register_op

register_op(
    "archerfish_qnorm_partial_rope_pack",
    reference.archerfish_qnorm_partial_rope_pack_ref,
    torch_ops.archerfish_qnorm_partial_rope_pack_torch,
)
register_op("archerfish_rms_free", reference.archerfish_rms_free_ref, torch_ops.archerfish_rms_free_torch)
register_op(
    "archerfish_convex_anchor_blend",
    reference.archerfish_convex_anchor_blend_ref,
    torch_ops.archerfish_convex_anchor_blend_torch,
)
register_op(
    "archerfish_smc_tournament_fork",
    reference.archerfish_smc_tournament_fork_ref,
    torch_ops.archerfish_smc_tournament_fork_torch,
)
register_op(
    "archerfish_particle_repel_attn",
    reference.archerfish_particle_repel_attn_ref,
    torch_ops.archerfish_particle_repel_attn_torch,
)
register_op("archerfish_swiglu", reference.archerfish_swiglu_ref, torch_ops.archerfish_swiglu_torch)


def _qnorm_rope_pack_dispatch(
    q_in: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    if q_in.is_cuda:
        return archerfish_qnorm_partial_rope_pack_custom(q_in, weight, cos, sin, rotary_dim, eps=eps)
    return torch_ops.archerfish_qnorm_partial_rope_pack_torch(q_in, weight, cos, sin, rotary_dim, eps=eps)


def _rms_free_dispatch(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if x.is_cuda:
        return archerfish_rms_free_custom(x, eps=eps)
    return torch_ops.archerfish_rms_free_torch(x, eps=eps)


def _convex_anchor_blend_dispatch(
    h: torch.Tensor, anchor: torch.Tensor, gate_logits: torch.Tensor
) -> torch.Tensor:
    if h.is_cuda:
        return archerfish_convex_anchor_blend_custom(h, anchor, gate_logits)
    return torch_ops.archerfish_convex_anchor_blend_torch(h, anchor, gate_logits)


def _smc_tournament_fork_dispatch(
    h_particles: torch.Tensor,
    delta_fork: torch.Tensor,
    f_logits: torch.Tensor,
    tau: float = 0.75,
    is_training: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    if h_particles.is_cuda:
        return archerfish_smc_tournament_fork_custom(
            h_particles, delta_fork, f_logits, tau=tau, is_training=is_training
        )
    return torch_ops.archerfish_smc_tournament_fork_torch(
        h_particles, delta_fork, f_logits, tau=tau, is_training=is_training
    )


def _particle_repel_attn_dispatch(
    h: torch.Tensor,
    q_r: torch.Tensor,
    k_r: torch.Tensor,
    v_r: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    if h.is_cuda:
        return archerfish_particle_repel_attn_custom(h, q_r, k_r, v_r, scale=scale)
    return torch_ops.archerfish_particle_repel_attn_torch(h, q_r, k_r, v_r, scale=scale)


def _swiglu_dispatch(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if gate.is_cuda:
        return archerfish_swiglu_custom(gate, up)
    return torch_ops.archerfish_swiglu_torch(gate, up)


register_custom_kernel("archerfish_qnorm_partial_rope_pack", _qnorm_rope_pack_dispatch)
register_custom_kernel("archerfish_rms_free", _rms_free_dispatch)
register_custom_kernel("archerfish_convex_anchor_blend", _convex_anchor_blend_dispatch)
register_custom_kernel("archerfish_smc_tournament_fork", _smc_tournament_fork_dispatch)
register_custom_kernel("archerfish_particle_repel_attn", _particle_repel_attn_dispatch)
register_custom_kernel("archerfish_swiglu", _swiglu_dispatch)
