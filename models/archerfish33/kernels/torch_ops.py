"""PyTorch fallback implementations for Archerfish-33M operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from models.archerfish33.kernels.reference import (
    archerfish_convex_anchor_blend_ref,
    archerfish_particle_repel_attn_ref,
    archerfish_qnorm_partial_rope_pack_ref,
    archerfish_rms_free_ref,
    archerfish_smc_tournament_fork_ref,
)


def archerfish_qnorm_partial_rope_pack_torch(
    q_in: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    return archerfish_qnorm_partial_rope_pack_ref(q_in, weight, cos, sin, rotary_dim, eps=eps)


def archerfish_rms_free_torch(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return archerfish_rms_free_ref(x, eps=eps)


def archerfish_convex_anchor_blend_torch(
    h: torch.Tensor,
    anchor: torch.Tensor,
    gate_logits: torch.Tensor,
) -> torch.Tensor:
    return archerfish_convex_anchor_blend_ref(h, anchor, gate_logits)


def archerfish_smc_tournament_fork_torch(
    h_particles: torch.Tensor,
    delta_fork: torch.Tensor,
    f_logits: torch.Tensor,
    tau: float = 0.75,
    is_training: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    return archerfish_smc_tournament_fork_ref(
        h_particles, delta_fork, f_logits, tau=tau, is_training=is_training
    )


def archerfish_particle_repel_attn_torch(
    h: torch.Tensor,
    q_r: torch.Tensor,
    k_r: torch.Tensor,
    v_r: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    return archerfish_particle_repel_attn_ref(h, q_r, k_r, v_r, scale=scale)


def archerfish_swiglu_torch(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up
