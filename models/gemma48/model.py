"""Gemma-48M (`47,980,548` params) — One Gemma 4 E2B local block shared across four passes.

Forward equations (per docs/model_concepts/gemma48_concept.md):
    u    = x + N_post_attn(Attention(N_in(x)))
    z    = N_pre_ffn(u)
    v    = u + N_post_ffn(Down(GELU_tanh(Gate(z)) * Up(z)))
    B(x) = c * v                                         (fixed scalar buffer c)

    x0   = sqrt(d_model) * E[token_ids]
    x1   = B(x0)
    xr   = x(r-1) + sigmoid(a_r) * (B(x(r-1)) - x(r-1))  for r = 2..n_passes
    logits = cap * tanh(exp(b) * (N_final(x_P) @ E^T) / cap)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from models.gemma48.config import Gemma48ModelConfig
from shared.blocks import CompiledFlexAttention, compute_doc_ids, tensor_rms
from shared.kernels.registry import KernelConfig

FRESH_MATRIX_ORDER: tuple[str, ...] = (
    "mlp.down_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "self_attn.k_proj",
    "self_attn.o_proj",
    "self_attn.q_proj",
    "self_attn.v_proj",
)


def compute_doc_position_ids(doc_ids: torch.Tensor) -> torch.Tensor:
    """Compute 0-based token positions within each document (resets to 0 after each EOS)."""
    if doc_ids.ndim != 2:
        raise ValueError(f"doc_ids must have shape [B, T], got {tuple(doc_ids.shape)}")
    b, t = doc_ids.shape
    idx = torch.arange(t, device=doc_ids.device, dtype=torch.long).unsqueeze(0).expand(b, t)
    if t <= 1:
        return torch.zeros_like(idx)
    doc_start = torch.zeros((b, t), device=doc_ids.device, dtype=torch.bool)
    doc_start[:, 0] = True
    doc_start[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
    start_pos = torch.where(doc_start, idx, torch.zeros_like(idx)).cummax(dim=1).values
    return idx - start_pos


def build_gemma_rope_cache(
    max_seq_len: int,
    head_dim: int,
    base: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build HuggingFace Gemma-4 half-split RoPE `[max_seq_len, head_dim]` cos/sin tables in FP32."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, D // 2]
    emb = torch.cat((freqs, freqs), dim=-1)  # [T, D]
    return emb.cos(), emb.sin()


def apply_gemma_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply Gemma-4 half-split rotary embedding (`rotate_half`) in FP32, returning `x.dtype`."""
    orig_dtype = x.dtype
    xf = x.float()
    half = xf.shape[-1] // 2
    rot = torch.cat((-xf[..., half:], xf[..., :half]), dim=-1)
    return (xf * cos + rot * sin).to(orig_dtype)


def build_sliding_window_dense_mask(
    seq_len: int,
    window: int,
    device: torch.device,
    doc_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build `[B, 1, T, T]` (or `[1, 1, T, T]`) boolean causal sliding-window (+ intra-doc) mask."""
    idx = torch.arange(seq_len, device=device)
    diff = idx[:, None] - idx[None, :]
    win_causal = (diff >= 0) & (diff < window)
    if doc_ids is not None:
        same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
        return (same_doc & win_causal.unsqueeze(0)).unsqueeze(1)
    return win_causal.view(1, 1, seq_len, seq_len)


def build_sliding_window_block_mask(
    seq_len: int,
    window: int,
    device: torch.device,
    doc_ids: torch.Tensor | None = None,
) -> Any:
    """Build a reusable `flex_attention` BlockMask for causal sliding-window (+ intra-doc) attention."""
    from torch.nn.attention.flex_attention import create_block_mask

    if doc_ids is not None:
        b = doc_ids.shape[0]

        def mask_mod(bi: Any, _h: Any, qi: Any, ki: Any) -> Any:
            return (doc_ids[bi, qi] == doc_ids[bi, ki]) & (qi >= ki) & ((qi - ki) < window)

        return create_block_mask(mask_mod, B=b, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=device)

    def mask_mod(_bi: Any, _h: Any, qi: Any, ki: Any) -> Any:
        return (qi >= ki) & ((qi - ki) < window)

    return create_block_mask(mask_mod, B=None, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=device)


class Gemma4RMSNorm(nn.Module):
    """Gemma-4 RMSNorm: FP32 RMS with direct stored gain (or gain-free when `with_scale=False`)."""

    def __init__(self, dim: int, eps: float = 1e-6, *, with_scale: bool = True, init_val: float = 1.0) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.with_scale = bool(with_scale)
        if self.with_scale:
            self.weight: nn.Parameter | None = nn.Parameter(torch.full((self.dim,), float(init_val)))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        if self.weight is not None:
            y = y * self.weight.float()
        return y.to(orig_dtype)


class Gemma48KVCache:
    """Four independent rolling sliding-window KV caches (2.00 MiB @ W=512, B=1, 4 passes, BF16)."""

    def __init__(
        self,
        cfg: Gemma48ModelConfig,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
        *,
        passes: int | None = None,
    ) -> None:
        p = cfg.n_passes if passes is None else int(passes)
        if not 1 <= p <= cfg.n_passes:
            raise ValueError(f"passes must be in [1, {cfg.n_passes}], got {p}")
        self.cfg = cfg
        self.batch_size = int(batch_size)
        self.max_seq_len = cfg.max_seq_len if max_seq_len is None else int(max_seq_len)
        self.sliding_window = int(cfg.sliding_window)
        self.n_passes = p
        self.seq_len = 0

        shape = (self.batch_size, cfg.n_kv_heads, self.sliding_window, cfg.head_dim)
        self.k = [torch.empty(shape, dtype=dtype, device=device) for _ in range(p)]
        self.v = [torch.empty(shape, dtype=dtype, device=device) for _ in range(p)]

    def persistent_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k) + sum(
            t.numel() * t.element_size() for t in self.v
        )

    def update(
        self,
        pass_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Update rolling window for `pass_idx` and return `(k_att, v_att, kv_start_pos)`.

        For single-token decode (`t == 1`), returns the active chronological slice of length
        `min(start_pos + 1, sliding_window)` directly from the rolling buffer.
        For multi-token chunks (`t > 1`), prepends up to `min(start_pos, sliding_window - 1)`
        retained prior tokens so every query in the chunk sees its exact full sliding window,
        while storing only the latest `min(start_pos + t, sliding_window)` tokens in the cache.
        """
        t = k.shape[2]
        w = self.sliding_window
        k_buf = self.k[pass_idx]
        v_buf = self.v[pass_idx]
        k_cast = k.to(k_buf.dtype)
        v_cast = v.to(v_buf.dtype)

        if t == 1:
            cur_len = min(start_pos, w)
            if cur_len < w:
                k_buf[:, :, cur_len : cur_len + 1, :] = k_cast
                v_buf[:, :, cur_len : cur_len + 1, :] = v_cast
                new_len = cur_len + 1
                return k_buf[:, :, :new_len, :], v_buf[:, :, :new_len, :], 0
            if w > 1:
                k_buf[:, :, :-1, :].copy_(k_buf[:, :, 1:, :].clone())
                v_buf[:, :, :-1, :].copy_(v_buf[:, :, 1:, :].clone())
            k_buf[:, :, -1:, :] = k_cast
            v_buf[:, :, -1:, :] = v_cast
            return k_buf, v_buf, start_pos - w + 1

        prev_len = min(start_pos, w)
        prev_keep = min(start_pos, w - 1)
        if prev_keep > 0:
            k_prev = k_buf[:, :, prev_len - prev_keep : prev_len, :]
            v_prev = v_buf[:, :, prev_len - prev_keep : prev_len, :]
            k_att = torch.cat((k_prev, k_cast), dim=2)
            v_att = torch.cat((v_prev, v_cast), dim=2)
        else:
            k_att = k_cast
            v_att = v_cast

        new_len = min(start_pos + t, w)
        k_buf[:, :, :new_len, :].copy_(k_att[:, :, -new_len:, :])
        v_buf[:, :, :new_len, :].copy_(v_att[:, :, -new_len:, :])
        return k_att, v_att, start_pos - prev_keep


class Gemma48Attention(nn.Module):
    """Gemma 4 E2B layer-0 local GQA (8Q / 1KV, head_dim=256, Q/K/V RMSNorm, explicit scale=1.0)."""

    def __init__(self, cfg: Gemma48ModelConfig) -> None:
        super().__init__()
        self.n_q_heads = int(cfg.n_q_heads)
        self.n_kv_heads = int(cfg.n_kv_heads)
        self.head_dim = int(cfg.head_dim)
        self.q_dim = int(cfg.q_dim)
        self.kv_dim = int(cfg.kv_dim)
        self.sliding_window = int(cfg.sliding_window)
        self.attn_scale = float(cfg.attn_scale)

        self.q_proj = nn.Linear(cfg.d_model, self.q_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, cfg.d_model, bias=False)

        self.q_norm = Gemma4RMSNorm(
            self.head_dim, eps=cfg.rmsnorm_eps, with_scale=True, init_val=cfg.init_qk_norm_gain
        )
        self.k_norm = Gemma4RMSNorm(
            self.head_dim, eps=cfg.rmsnorm_eps, with_scale=True, init_val=cfg.init_qk_norm_gain
        )
        self.v_norm = Gemma4RMSNorm(self.head_dim, eps=cfg.rmsnorm_eps, with_scale=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        block_mask: Any = None,
        dense_mask: torch.Tensor | None = None,
        cache: Gemma48KVCache | None = None,
        pass_idx: int = 0,
        start_pos: int = 0,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_q_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_gemma_rope(self.q_norm(q), cos, sin)
        k = apply_gemma_rope(self.k_norm(k), cos, sin)
        v = self.v_norm(v)

        enable_gqa = self.n_q_heads != self.n_kv_heads

        if cache is not None:
            k_att, v_att, kv_start_pos = cache.update(pass_idx, k, v, start_pos)
            k_att = k_att.to(q.dtype)
            v_att = v_att.to(q.dtype)
            if t == 1:
                attn_out = F.scaled_dot_product_attention(
                    q,
                    k_att,
                    v_att,
                    attn_mask=None,
                    is_causal=False,
                    scale=self.attn_scale,
                    enable_gqa=enable_gqa,
                )
            else:
                k_len = k_att.shape[2]
                q_pos = torch.arange(start_pos, start_pos + t, device=q.device)
                kv_pos = torch.arange(kv_start_pos, kv_start_pos + k_len, device=q.device)
                diff = q_pos[:, None] - kv_pos[None, :]
                chunk_mask = ((diff >= 0) & (diff < self.sliding_window)).view(1, 1, t, k_len)
                attn_out = F.scaled_dot_product_attention(
                    q,
                    k_att,
                    v_att,
                    attn_mask=chunk_mask,
                    is_causal=False,
                    scale=self.attn_scale,
                    enable_gqa=enable_gqa,
                )
        elif block_mask is not None:
            if torch.compiler.is_compiling():
                from torch.nn.attention.flex_attention import flex_attention

                attn_out = flex_attention(
                    q,
                    k,
                    v,
                    block_mask=block_mask,
                    scale=self.attn_scale,
                    enable_gqa=enable_gqa,
                )
            else:
                attn_out = CompiledFlexAttention.kernel()(
                    q,
                    k,
                    v,
                    block_mask=block_mask,
                    scale=self.attn_scale,
                    enable_gqa=enable_gqa,
                )
        elif dense_mask is not None:
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=dense_mask,
                is_causal=False,
                scale=self.attn_scale,
                enable_gqa=enable_gqa,
            )
        else:
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                is_causal=True,
                scale=self.attn_scale,
                enable_gqa=enable_gqa,
            )

        attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, self.q_dim)
        return self.o_proj(attn_out)


class Gemma48MLP(nn.Module):
    """Bias-free gated GELU (tanh approximation) FFN: `down(gelu_tanh(gate(z)) * up(z))`."""

    def __init__(self, cfg: Gemma48ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.gelu(self.gate_proj(z), approximate="tanh") * self.up_proj(z))


class Gemma48Block(nn.Module):
    """Retained Gemma 4 E2B layer-0 block (without per-layer token input branch)."""

    def __init__(self, cfg: Gemma48ModelConfig) -> None:
        super().__init__()
        self.input_layernorm = Gemma4RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.self_attn = Gemma48Attention(cfg)
        self.post_attention_layernorm = Gemma4RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.pre_feedforward_layernorm = Gemma4RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.mlp = Gemma48MLP(cfg)
        self.post_feedforward_layernorm = Gemma4RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.register_buffer(
            "layer_scalar",
            torch.tensor(float(cfg.init_layer_scalar), dtype=torch.float32),
            persistent=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        block_mask: Any = None,
        dense_mask: torch.Tensor | None = None,
        cache: Gemma48KVCache | None = None,
        pass_idx: int = 0,
        start_pos: int = 0,
    ) -> torch.Tensor:
        attn_in = self.input_layernorm(x)
        attn_out = self.self_attn(
            attn_in,
            cos,
            sin,
            block_mask=block_mask,
            dense_mask=dense_mask,
            cache=cache,
            pass_idx=pass_idx,
            start_pos=start_pos,
        )
        u = x + self.post_attention_layernorm(attn_out)
        z = self.pre_feedforward_layernorm(u)
        v = u + self.post_feedforward_layernorm(self.mlp(z))
        return v * self.layer_scalar.to(v.dtype)


@torch.no_grad()
def init_fresh_weights(
    model: "Gemma48Transformer",
    *,
    embed_seed: int | None = 1729,
    block_seed: int | None = 1730,
) -> None:
    """Initialize Gemma-48M fresh weights matching `docs/audits/gemma48_initialization_probe_v1.json`.

    - Tied embeddings: unit Euclidean norm Gaussian rows (`default_rng(embed_seed)`).
    - Block projections: `N(0, 1) / sqrt(fan_in)` in `FRESH_MATRIX_ORDER` (`default_rng(block_seed)`).
    - Q/K norm gains: `cfg.init_qk_norm_gain` (0.25); other norm gains: 1.0; `layer_scalar`: `cfg.init_layer_scalar` (1.0).
    - Repeat gate logits: `log(p / (1 - p))`; logit log-scale: `log(init_logit_scale)`.
    """
    cfg = model.cfg
    device = model.tok_emb.weight.device
    dtype = model.tok_emb.weight.dtype

    if embed_seed is not None:
        rng_e = np.random.default_rng(int(embed_seed))
        emb_np = rng_e.standard_normal((cfg.vocab_size, cfg.d_model), dtype=np.float32)
        emb_np /= np.linalg.norm(emb_np, axis=-1, keepdims=True)
        model.tok_emb.weight.copy_(torch.from_numpy(emb_np).to(device=device, dtype=dtype))
    else:
        emb = torch.randn((cfg.vocab_size, cfg.d_model), device=device, dtype=torch.float32)
        emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        model.tok_emb.weight.copy_(emb.to(dtype))

    proj_map: dict[str, nn.Linear] = {
        "mlp.down_proj": model.block.mlp.down_proj,
        "mlp.gate_proj": model.block.mlp.gate_proj,
        "mlp.up_proj": model.block.mlp.up_proj,
        "self_attn.k_proj": model.block.self_attn.k_proj,
        "self_attn.o_proj": model.block.self_attn.o_proj,
        "self_attn.q_proj": model.block.self_attn.q_proj,
        "self_attn.v_proj": model.block.self_attn.v_proj,
    }

    if block_seed is not None:
        rng_w = np.random.default_rng(int(block_seed))
        for name in FRESH_MATRIX_ORDER:
            mod = proj_map[name]
            out_f, in_f = mod.weight.shape
            w_np = rng_w.standard_normal((out_f, in_f), dtype=np.float32) / np.float32(math.sqrt(in_f))
            mod.weight.copy_(torch.from_numpy(w_np).to(device=device, dtype=dtype))
    else:
        for name in FRESH_MATRIX_ORDER:
            mod = proj_map[name]
            out_f, in_f = mod.weight.shape
            w = torch.randn((out_f, in_f), device=device, dtype=torch.float32) / math.sqrt(in_f)
            mod.weight.copy_(w.to(dtype))

    for norm in (
        model.block.input_layernorm,
        model.block.post_attention_layernorm,
        model.block.pre_feedforward_layernorm,
        model.block.post_feedforward_layernorm,
        model.final_norm,
    ):
        assert norm.weight is not None
        norm.weight.fill_(1.0)

    assert model.block.self_attn.q_norm.weight is not None
    assert model.block.self_attn.k_norm.weight is not None
    model.block.self_attn.q_norm.weight.fill_(float(cfg.init_qk_norm_gain))
    model.block.self_attn.k_norm.weight.fill_(float(cfg.init_qk_norm_gain))

    model.block.layer_scalar.fill_(float(cfg.init_layer_scalar))
    if model.repeat_gate_logits.numel() > 0:
        model.repeat_gate_logits.fill_(cfg.init_gate_logit)
    model.logit_log_scale.fill_(cfg.init_logit_log_scale)


class Gemma48Transformer(nn.Module):
    """Exact Gemma-48M recipient architecture (one shared Gemma-4 layer-0 block, four passes)."""

    ARCH = "gemma48"

    def __init__(
        self,
        cfg: Gemma48ModelConfig,
        kernels: KernelConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.kernels = KernelConfig() if kernels is None else kernels

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.block = Gemma48Block(cfg)
        self.final_norm = Gemma4RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)

        self.repeat_gate_logits = nn.Parameter(
            torch.full((cfg.n_passes - 1,), cfg.init_gate_logit, dtype=torch.float32)
        )
        self.logit_log_scale = nn.Parameter(
            torch.tensor(cfg.init_logit_log_scale, dtype=torch.float32)
        )

        cos, sin = build_gemma_rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_base, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        if cfg.init_seed is not None:
            init_fresh_weights(self, embed_seed=cfg.init_seed, block_seed=cfg.init_seed + 1)
        else:
            init_fresh_weights(self, embed_seed=None, block_seed=None)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def make_cache(
        self,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
        *,
        passes: int | None = None,
        intra_doc_mask: bool | None = None,
    ) -> Gemma48KVCache:
        del intra_doc_mask  # Accepted for evaluation_kwargs() compatibility.
        return Gemma48KVCache(
            self.cfg,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            dtype=dtype,
            device=device,
            passes=passes,
        )

    def param_groups(self, weight_decay: float) -> list[dict[str, Any]]:
        """Apply weight decay strictly to the 7 hidden projection matrices; one entry for tied table."""
        decay_names = {f"block.{name}.weight" for name in FRESH_MATRIX_ORDER}
        decay_params: list[nn.Parameter] = []
        no_decay_params: list[nn.Parameter] = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name in decay_names:
                decay_params.append(param)
            else:
                no_decay_params.append(param)
        return [
            {"params": decay_params, "weight_decay": float(weight_decay), "lr_mult": 1.0, "group": "decay"},
            {"params": no_decay_params, "weight_decay": 0.0, "lr_mult": 1.0, "group": "no_decay"},
        ]

    def project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Apply tied unscaled embedding readout, positive multiplier exp(b), and FP32 tanh softcap."""
        raw = F.linear(hidden, self.tok_emb.weight)
        scale = torch.exp(self.logit_log_scale.float())
        cap = float(self.cfg.logit_softcap)
        return cap * torch.tanh((raw.float() * scale) / cap)

    def _resolve_passes(self, passes: int | None, cache: Gemma48KVCache | None) -> int:
        p = self.cfg.n_passes if passes is None else int(passes)
        if not 1 <= p <= self.cfg.n_passes:
            raise ValueError(f"passes must be in [1, {self.cfg.n_passes}], got {p}")
        if cache is not None and p != cache.n_passes:
            raise ValueError(f"passes={p} does not match cache.n_passes={cache.n_passes}")
        return p

    def _repeat_gate(self, pass_idx: int, gate_override: dict[str, Any] | None) -> torch.Tensor:
        """Return scalar gate sigmoid(a_r) for repeat pass `pass_idx` (1-based index into repeat passes: 1..P-1)."""
        g = torch.sigmoid(self.repeat_gate_logits[pass_idx - 1].float())
        if gate_override is None:
            return g
        mode = gate_override.get("mode")
        if mode in ("disable_repeat", "zero"):
            return torch.zeros_like(g)
        if mode == "constant":
            return torch.full_like(g, float(gate_override["value"]))
        raise ValueError(f"Unknown gate_override mode: {mode!r}")

    def _run_block(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        block_mask: Any,
        dense_mask: torch.Tensor | None,
        cache: Gemma48KVCache | None,
        pass_idx: int,
        start_pos: int,
    ) -> torch.Tensor:
        if (
            self.cfg.grad_checkpoint_passes
            and self.training
            and torch.is_grad_enabled()
            and cache is None
        ):
            def _fn(h: torch.Tensor) -> torch.Tensor:
                return self.block(
                    h,
                    cos,
                    sin,
                    block_mask=block_mask,
                    dense_mask=dense_mask,
                    cache=None,
                    pass_idx=pass_idx,
                    start_pos=start_pos,
                )

            return checkpoint(_fn, x, use_reentrant=False)  # type: ignore[return-value]
        return self.block(
            x,
            cos,
            sin,
            block_mask=block_mask,
            dense_mask=dense_mask,
            cache=cache,
            pass_idx=pass_idx,
            start_pos=start_pos,
        )

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        passes: int | None = None,
        cache: Gemma48KVCache | None = None,
        gate_override: dict[str, Any] | None = None,
        collect_diagnostics: bool = False,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
        doc_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any] | None]:
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must have shape [B, T], got {tuple(input_ids.shape)}")
        b, t = input_ids.shape
        n_passes = self._resolve_passes(passes, cache)

        start_pos = 0
        if cache is not None:
            if b != cache.batch_size:
                raise ValueError(f"batch size {b} does not match cache.batch_size={cache.batch_size}")
            if doc_ids is not None:
                raise ValueError("doc_ids override is not supported with a rolling KV cache")
            start_pos = cache.seq_len
            end_pos = start_pos + t
            if end_pos > cache.max_seq_len or end_pos > self.cfg.max_seq_len:
                raise ValueError(
                    f"Sequence end_pos {end_pos} exceeds cache/model limit "
                    f"({min(cache.max_seq_len, self.cfg.max_seq_len)})"
                )
            active_doc_ids = None
            if position_ids is None:
                pos_ids = torch.arange(start_pos, end_pos, device=input_ids.device, dtype=torch.long)
                pos_ids = pos_ids.unsqueeze(0).expand(b, t)
            else:
                pos_ids = position_ids.to(device=input_ids.device, dtype=torch.long)
        else:
            if t > self.cfg.max_seq_len:
                raise ValueError(f"Sequence length {t} exceeds max_seq_len {self.cfg.max_seq_len}")
            use_intra = self.cfg.intra_doc_mask if intra_doc_mask is None else bool(intra_doc_mask)
            if doc_ids is not None:
                active_doc_ids = doc_ids.to(device=input_ids.device, dtype=torch.long)
            elif use_intra:
                active_doc_ids = compute_doc_ids(input_ids, eos_id=self.cfg.eos_id)
            else:
                active_doc_ids = None

            if position_ids is not None:
                pos_ids = position_ids.to(device=input_ids.device, dtype=torch.long)
            elif active_doc_ids is not None:
                pos_ids = compute_doc_position_ids(active_doc_ids)
            else:
                pos_ids = torch.arange(t, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(b, t)

        if pos_ids.shape != (b, t):
            raise ValueError(f"position_ids must have shape {(b, t)}, got {tuple(pos_ids.shape)}")
        if t > 0 and (int(pos_ids.max().item()) >= self.cfg.max_seq_len or int(pos_ids.min().item()) < 0):
            raise ValueError("position_ids out of range for RoPE cache")

        cos = self.rope_cos[pos_ids].unsqueeze(1)  # [B, 1, T, head_dim]
        sin = self.rope_sin[pos_ids].unsqueeze(1)

        block_mask: Any = None
        dense_mask: torch.Tensor | None = None
        if cache is None:
            needs_window_mask = t > self.cfg.sliding_window
            needs_mask = active_doc_ids is not None or needs_window_mask
            if needs_mask:
                if use_flex_mask and input_ids.is_cuda and t >= 128:
                    block_mask = build_sliding_window_block_mask(
                        t, self.cfg.sliding_window, input_ids.device, doc_ids=active_doc_ids
                    )
                else:
                    dense_mask = build_sliding_window_dense_mask(
                        t, self.cfg.sliding_window, input_ids.device, doc_ids=active_doc_ids
                    )

        diag: dict[str, Any] | None = None
        if collect_diagnostics:
            diag = {
                "passes": n_passes,
                "layer_scalar": float(self.block.layer_scalar.detach().float().item()),
                "logit_scale": float(torch.exp(self.logit_log_scale.detach().float()).item()),
                "pass_hidden_rms": [],
                "repeat_gates": [],
            }

        x = self.tok_emb(input_ids) * self.cfg.embed_scale
        if diag is not None:
            diag["embed_rms"] = tensor_rms(x)

        x = self._run_block(x, cos, sin, block_mask, dense_mask, cache, 0, start_pos)
        if diag is not None:
            diag["pass_hidden_rms"].append(tensor_rms(x))

        for pass_idx in range(1, n_passes):
            gate = self._repeat_gate(pass_idx, gate_override)
            b_out = self._run_block(x, cos, sin, block_mask, dense_mask, cache, pass_idx, start_pos)
            x = x + gate.to(x.dtype) * (b_out - x)
            if diag is not None:
                diag["repeat_gates"].append(float(gate.detach().item()))
                diag["pass_hidden_rms"].append(tensor_rms(x))

        h = self.final_norm(x)
        if diag is not None:
            diag["final_norm_rms"] = tensor_rms(h)

        if cache is not None:
            cache.seq_len = start_pos + t

        return h, diag

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        passes: int | None = None,
        cache: Gemma48KVCache | None = None,
        gate_override: dict[str, Any] | None = None,
        collect_diagnostics: bool = False,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
        doc_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any] | None]:
        hidden, diag = self.forward_hidden(
            input_ids,
            passes=passes,
            cache=cache,
            gate_override=gate_override,
            collect_diagnostics=collect_diagnostics,
            intra_doc_mask=intra_doc_mask,
            use_flex_mask=use_flex_mask,
            doc_ids=doc_ids,
            position_ids=position_ids,
        )
        logits = self.project_logits(hidden)

        if diag is not None:
            with torch.no_grad():
                lf = logits.detach().float()
                log_p = F.log_softmax(lf, dim=-1)
                probs = log_p.exp()
                p_cur = probs.gather(-1, input_ids.unsqueeze(-1)).squeeze(-1)
                entropy_bits = -(probs * log_p).sum(dim=-1) / math.log(2.0)
                argmax_eq = (lf.argmax(dim=-1) == input_ids).float()
                diag["mean_p_current_token"] = float(p_cur.mean().item())
                diag["argmax_equals_input_frac"] = float(argmax_eq.mean().item())
                diag["mean_entropy_bits"] = float(entropy_bits.mean().item())

        loss: torch.Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
            )
        return logits, loss, diag

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        passes: int | None = None,
        eos_id: int | None = None,
    ) -> torch.Tensor:
        """Greedy decoding using independent rolling KV caches per pass."""
        if prompt_ids.ndim != 2 or prompt_ids.shape[1] < 1:
            raise ValueError("prompt_ids must have shape [B, T >= 1]")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        b, p_len = prompt_ids.shape
        device = prompt_ids.device
        param_dtype = next(self.parameters()).dtype
        use_cuda_bf16 = device.type == "cuda" and param_dtype == torch.float32
        cache_dtype = torch.bfloat16 if use_cuda_bf16 else param_dtype
        n_passes = self.cfg.n_passes if passes is None else int(passes)
        cache = self.make_cache(
            batch_size=b,
            max_seq_len=p_len + max_new_tokens,
            dtype=cache_dtype,
            device=device,
            passes=n_passes,
        )
        stop_eos = self.cfg.eos_id if eos_id is None else int(eos_id)
        generated: list[torch.Tensor] = []

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda_bf16):
            logits, _, _ = self.forward(
                prompt_ids,
                passes=n_passes,
                cache=cache,
                intra_doc_mask=False,
                use_flex_mask=False,
            )
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated.append(next_tok)
            for _ in range(max_new_tokens - 1):
                if b == 1 and int(next_tok.item()) == stop_eos:
                    break
                logits, _, _ = self.forward(
                    next_tok,
                    passes=n_passes,
                    cache=cache,
                    intra_doc_mask=False,
                    use_flex_mask=False,
                )
                next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                generated.append(next_tok)
        return torch.cat(generated, dim=1)


__all__ = [
    "FRESH_MATRIX_ORDER",
    "Gemma4RMSNorm",
    "Gemma48Attention",
    "Gemma48Block",
    "Gemma48KVCache",
    "Gemma48MLP",
    "Gemma48Transformer",
    "apply_gemma_rope",
    "build_gemma_rope_cache",
    "build_sliding_window_block_mask",
    "build_sliding_window_dense_mask",
    "compute_doc_position_ids",
    "init_fresh_weights",
]
