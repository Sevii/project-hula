"""Fast PyTorch / FlexAttention baseline operators for Loop30.

Primary Pass-2 attention uses PyTorch FlexAttention with exact full backward
gradients. Never uses detached LSE merges.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from hula.kernels.reference import (
    apply_rope_ref,
    pass2_attention_ref,
    swiglu_ref,
)

try:
    from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention

    _HAS_FLEX_ATTENTION = True
except Exception:
    BlockMask = None  # type: ignore[assignment]
    create_block_mask = None  # type: ignore[assignment]
    flex_attention = None  # type: ignore[assignment]
    _HAS_FLEX_ATTENTION = False


_COMPILED_FLEX_ATTN = None


def _get_flex_attention():
    global _COMPILED_FLEX_ATTN
    if _COMPILED_FLEX_ATTN is None:
        # Dynamic=False keeps block masks specialization fast for fixed training T=4096
        _COMPILED_FLEX_ATTN = torch.compile(flex_attention)
    return _COMPILED_FLEX_ATTN


_BLOCK_MASK_CACHE: dict[tuple[int, int, str], Any] = {}


@torch.compiler.disable
def _get_pass2_block_mask(seq_len: int, window: int, device_str: str):
    """Build and cache FlexAttention BlockMask for Loop30 Pass-2 hybrid attention."""
    key = (seq_len, window, device_str)
    bm = _BLOCK_MASK_CACHE.get(key)
    if bm is not None:
        return bm

    def mask_mod(b, h, q_idx, kv_idx):
        is_p1 = kv_idx < seq_len
        p1_ok = kv_idx <= q_idx
        s = kv_idx - seq_len
        p2_ok = (s <= q_idx) & ((q_idx - s) < window)
        return torch.where(is_p1, p1_ok, p2_ok)

    bm = create_block_mask(
        mask_mod,
        B=None,
        H=None,
        Q_LEN=seq_len,
        KV_LEN=2 * seq_len,
        device=device_str,
    )
    _BLOCK_MASK_CACHE[key] = bm
    return bm


def rmsnorm_torch(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), weight, eps)


def rmsnorm_gate_torch(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    gate_w: torch.Tensor,
    gate_b: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    z = F.rms_norm(x, (x.shape[-1],), norm_weight, eps)
    logits = F.linear(z, gate_w.unsqueeze(0), gate_b)
    g = torch.sigmoid(logits.float()).to(x.dtype)
    return z, g


def swiglu_torch(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return swiglu_ref(gate, up)


def apply_rope_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return apply_rope_ref(q, k, cos, sin)


def pass2_attention_torch(
    q: torch.Tensor,
    k1: torch.Tensor,
    v1: torch.Tensor,
    k2: torch.Tensor,
    v2: torch.Tensor,
    window: int = 256,
    local_head_bias: torch.Tensor | None = None,
    q_positions: torch.Tensor | None = None,
    k1_positions: torch.Tensor | None = None,
    k2_positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fast exact single-softmax Pass-2 hybrid attention.

    - Incremental single-token decode (Tq == 1): exact SDPA over [k1, k2] (no mask needed).
    - Training / Prefill on CUDA (Tq == T1 == T2 >= 128): FlexAttention with cached BlockMask.
    - Small shapes / CPU / arbitrary position tests: exact single-softmax reference.
    """
    t_q = q.shape[2]
    t1 = k1.shape[2]
    t2 = k2.shape[2]

    # Single-token decode fast path: all keys in k1 (0..t) and k2 (ring buffer) are valid
    if t_q == 1 and q_positions is None and local_head_bias is None:
        k_cat = torch.cat([k1, k2], dim=2)
        v_cat = torch.cat([v1, v2], dim=2)
        return F.scaled_dot_product_attention(q, k_cat, v_cat, is_causal=False, enable_gqa=True)

    # CUDA FlexAttention fast path for aligned training / prefill sequences
    if (
        _HAS_FLEX_ATTENTION
        and q.device.type == "cuda"
        and q_positions is None
        and t_q == t1 == t2
        and t_q >= 128
    ):
        k_cat = torch.cat([k1, k2], dim=2)
        v_cat = torch.cat([v1, v2], dim=2)
        block_mask = _get_pass2_block_mask(t_q, window, str(q.device))

        score_mod = None
        if local_head_bias is not None:
            bias_vec = local_head_bias

            def score_mod(score, b, h, q_idx, kv_idx):
                return torch.where(kv_idx >= t_q, score + bias_vec[h], score)

        fa = _get_flex_attention()
        return fa(q, k_cat, v_cat, score_mod=score_mod, block_mask=block_mask, enable_gqa=True)

    # Exact dense single-softmax fallback for tiny unit-test shapes or CPU/MPS
    return pass2_attention_ref(
        q,
        k1,
        v1,
        k2,
        v2,
        window=window,
        local_head_bias=local_head_bias,
        q_positions=q_positions,
        k1_positions=k1_positions,
        k2_positions=k2_positions,
    )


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
    for start in range(0, n_toks, chunk_tokens):
        end = min(n_toks, start + chunk_tokens)
        logits_c = F.linear(flat_h[start:end], lm_head_weight)
        total_loss = total_loss + F.cross_entropy(logits_c.float(), flat_t[start:end], reduction="sum")
    return total_loss / float(n_toks)
