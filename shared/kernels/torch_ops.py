"""Fast PyTorch baseline operators shared across Project Hula models."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from shared.kernels.reference import (
    apply_rope_ref,
    apply_rope_single_ref,
    swiglu_ref,
)


def rmsnorm_torch(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), weight, eps)


def swiglu_torch(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return swiglu_ref(gate, up)


def apply_rope_single_torch(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    return apply_rope_single_ref(x, cos, sin)


def apply_rope_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return apply_rope_ref(q, k, cos, sin)


def cross_entropy_torch(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_tokens: int = 4096,
) -> torch.Tensor:
    """Memory-efficient chunked LM-head + cross-entropy loss (avoids full FP32 [B*T, V] alloc)."""
    flat_h = hidden.reshape(-1, hidden.shape[-1])
    flat_t = targets.reshape(-1)
    n_toks = flat_h.shape[0]
    if n_toks <= chunk_tokens:
        logits = F.linear(flat_h, lm_head_weight)
        return F.cross_entropy(logits.float(), flat_t)

    total_loss = flat_h.new_zeros((), dtype=torch.float32)
    valid_count = (flat_t != -100).sum().to(dtype=torch.float32)
    for start in range(0, n_toks, chunk_tokens):
        end = min(n_toks, start + chunk_tokens)
        logits_c = F.linear(flat_h[start:end], lm_head_weight)
        total_loss = total_loss + F.cross_entropy(
            logits_c.float(), flat_t[start:end], ignore_index=-100, reduction="sum"
        )
    return total_loss / valid_count
