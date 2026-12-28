"""Shared transformer building blocks (RMSNorm, RoPE/Partial-RoPE, intra-doc attention, TransformerBlock)."""

from __future__ import annotations

from functools import cache
from typing import Any, Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F

from shared.kernels.registry import get_op


class BlockConfigProtocol(Protocol):
    d_model: int
    d_ff: int
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    rmsnorm_eps: float


def tensor_rms(x: torch.Tensor) -> float:
    return float(x.detach().float().pow(2).mean().sqrt().item())


def build_rope_cache(
    max_seq_len: int,
    head_dim: int,
    base: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, D//2]
    cos = freqs.cos().view(1, 1, max_seq_len, head_dim // 2)
    sin = freqs.sin().view(1, 1, max_seq_len, head_dim // 2)
    return cos, sin


def apply_partial_rope_single(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
) -> torch.Tensor:
    """Apply RoPE to the first `rotary_dim` channels of `[B, H, T, D]` and leave remaining channels unrotated."""
    if rotary_dim == 0:
        return x
    x_rot = x[..., :rotary_dim]
    x_pass = x[..., rotary_dim:]
    orig_dtype = x_rot.dtype
    x1 = x_rot[..., 0::2].float()
    x2 = x_rot[..., 1::2].float()
    c = cos[..., : rotary_dim // 2].float()
    s = sin[..., : rotary_dim // 2].float()
    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c
    y_rot = torch.stack((y1, y2), dim=-1).flatten(-2).to(orig_dtype)
    if rotary_dim == x.shape[-1]:
        return y_rot
    return torch.cat((y_rot, x_pass), dim=-1)


def compute_doc_ids(input_ids: torch.Tensor, eos_id: int) -> torch.Tensor:
    """Assign monotonically increasing document IDs; `<|eos|>` belongs to the document it terminates."""
    is_eos = (input_ids == int(eos_id)).to(torch.long)
    return is_eos.cumsum(dim=-1) - is_eos


def build_intra_doc_dense_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """Build a 4D `[B, 1, T, T]` boolean causal intra-document attention mask safe for any `(B, H)`."""
    if doc_ids.ndim != 2:
        raise ValueError(f"doc_ids must have shape [B, T], got {tuple(doc_ids.shape)}")
    t = doc_ids.shape[1]
    same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
    causal = torch.tril(torch.ones((t, t), dtype=torch.bool, device=doc_ids.device))
    return (same_doc & causal)[:, None, :, :]


def build_intra_doc_block_mask(doc_ids: torch.Tensor) -> Any:
    """Build a reusable `flex_attention` BlockMask once per microbatch for fast tile-sparse CUDA attention."""
    from torch.nn.attention.flex_attention import create_block_mask

    b, t = doc_ids.shape

    def mask_mod(batch_idx: Any, _head_idx: Any, q_idx: Any, kv_idx: Any) -> Any:
        return (doc_ids[batch_idx, q_idx] == doc_ids[batch_idx, kv_idx]) & (q_idx >= kv_idx)

    return create_block_mask(mask_mod, B=b, H=None, Q_LEN=t, KV_LEN=t, device=doc_ids.device)


class CompiledFlexAttention:
    """Bind a per-batch document mask to fused attention in an otherwise eager model."""

    def __init__(self, block_mask: Any) -> None:
        self.block_mask = block_mask

    @staticmethod
    @cache
    def kernel():
        from torch.nn.attention.flex_attention import flex_attention

        return torch.compile(flex_attention, dynamic=False)


def intra_doc_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    block_mask: Any = None,
    dense_mask: torch.Tensor | None = None,
    is_causal: bool = True,
) -> torch.Tensor:
    """Causal attention with optional intra-document isolation (`flex_attention` BlockMask or `[B,1,T,T]` SDPA)."""
    enable_gqa = q.shape[1] != k.shape[1]
    if isinstance(block_mask, CompiledFlexAttention):
        return block_mask.kernel()(q, k, v, block_mask=block_mask.block_mask, enable_gqa=enable_gqa)
    if block_mask is not None:
        from torch.nn.attention.flex_attention import flex_attention

        return flex_attention(q, k, v, block_mask=block_mask, enable_gqa=enable_gqa)

    if dense_mask is not None or doc_ids is not None:
        mask = dense_mask if dense_mask is not None else build_intra_doc_dense_mask(doc_ids)  # type: ignore[arg-type]
        if mask.ndim != 4 or mask.shape[1] != 1:
            raise ValueError(f"dense_mask must have shape [B, 1, T, T], got {tuple(mask.shape)}")
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            is_causal=False,
            enable_gqa=enable_gqa,
        )

    return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, enable_gqa=enable_gqa)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor, backend: str = "torch") -> torch.Tensor:
        fn = get_op("rmsnorm", backend)  # type: ignore[arg-type]
        return fn(x, self.weight, self.eps)


class TransformerBlock(nn.Module):
    """Bias-free GQA + SwiGLU Pre-RMSNorm block supporting both self- and cross-attention."""

    def __init__(self, cfg: BlockConfigProtocol) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_q_heads = cfg.n_q_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        kv_dim = cfg.n_kv_heads * cfg.head_dim

        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wk = nn.Linear(cfg.d_model, kv_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, kv_dim, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.mlp_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def project_qkv(
        self,
        z: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        rope_backend: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, _ = z.shape
        q = self.wq(z).view(b, t, self.n_q_heads, self.head_dim).transpose(1, 2)
        k = self.wk(z).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(z).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        rope_fn = get_op("rope", rope_backend)  # type: ignore[arg-type]
        q, k = rope_fn(q, k, cos, sin)
        return q, k, v

    def project_q(
        self,
        z: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        rope_backend: str,
    ) -> torch.Tensor:
        """Project only queries with RoPE (used by cross-attention cores like ProbeLoop-50M)."""
        b, t, _ = z.shape
        q = self.wq(z).view(b, t, self.n_q_heads, self.head_dim).transpose(1, 2)
        rope_single = get_op("rope_single", rope_backend)  # type: ignore[arg-type]
        return rope_single(q, cos, sin)

    def project_kv(
        self,
        memory: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        rope_backend: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project only keys/values with RoPE from frozen memory C."""
        b, t, _ = memory.shape
        k = self.wk(memory).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(memory).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        rope_single = get_op("rope_single", rope_backend)  # type: ignore[arg-type]
        k = rope_single(k, cos, sin)
        return k, v

    def attn_out_proj(self, attn_out: torch.Tensor) -> torch.Tensor:
        b, h, t, d = attn_out.shape
        return self.wo(attn_out.transpose(1, 2).contiguous().view(b, t, h * d))

    def mlp(self, z: torch.Tensor, swiglu_backend: str) -> torch.Tensor:
        swiglu_fn = get_op("swiglu", swiglu_backend)  # type: ignore[arg-type]
        return self.w_down(swiglu_fn(self.w_gate(z), self.w_up(z)))
