"""PyTorch baseline implementations for Nautilus-24M (`nautilus24`) operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from models.nautilus24.kernels.reference import (
    nautilus_convex_anchor_blend_ref,
    nautilus_dual_rms_cat_ref,
    nautilus_qnorm_partial_rope_pack_ref,
    nautilus_rms_free_ref,
    nautilus_stack_read_top_ref,
    nautilus_stack_update_ref,
)


def nautilus_stack_read_top_torch(chambers: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    return nautilus_stack_read_top_ref(chambers, alpha)


def nautilus_stack_update_torch(
    chambers: torch.Tensor,
    alpha: torch.Tensor,
    logits: torch.Tensor,
    v_new: torch.Tensor,
    tau: torch.Tensor,
    mode_id: int = 0,
    use_ste: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return nautilus_stack_update_ref(chambers, alpha, logits, v_new, tau, mode_id=mode_id, use_ste=use_ste)


def nautilus_moe_decode_torch(
    z: torch.Tensor,
    idx: torch.Tensor,
    weights: torch.Tensor,
    r_gate: torch.Tensor,
    r_up: torch.Tensor,
    r_down: torch.Tensor,
) -> torch.Tensor:
    """Vectorized PyTorch decode baseline for Nautilus-24M routed-only Micro-MoE."""
    n_tok, d = z.shape
    k = idx.shape[1]
    sel = idx.reshape(-1)
    z_k = z.repeat_interleave(k, dim=0).unsqueeze(-1)
    g_k = torch.bmm(r_gate.index_select(0, sel).to(z.dtype), z_k).squeeze(-1)
    u_k = torch.bmm(r_up.index_select(0, sel).to(z.dtype), z_k).squeeze(-1)
    act_k = F.silu(g_k) * u_k
    out_k = torch.bmm(r_down.index_select(0, sel).to(z.dtype), act_k.unsqueeze(-1)).squeeze(-1)
    return (out_k.view(n_tok, k, d) * weights.unsqueeze(-1).to(out_k.dtype)).sum(dim=1)


def nautilus_qnorm_partial_rope_pack_torch(
    q_in: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    return nautilus_qnorm_partial_rope_pack_ref(q_in, weight, cos, sin, rotary_dim, eps=eps)


def nautilus_dual_rms_cat_torch(
    a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    return nautilus_dual_rms_cat_ref(a, b, eps=eps, out_dtype=out_dtype)


def nautilus_convex_anchor_blend_torch(
    h: torch.Tensor, anchor: torch.Tensor, gate_logits: torch.Tensor
) -> torch.Tensor:
    return nautilus_convex_anchor_blend_ref(h, anchor, gate_logits)


def nautilus_rms_free_torch(
    x: torch.Tensor, eps: float = 1e-6, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    return nautilus_rms_free_ref(x, eps=eps, out_dtype=out_dtype)
