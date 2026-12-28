"""Gecko-50M (Loop-50) depth-recurrent transformer implementation.

Architecture (docs/model_concepts/loop50_concept.md):
  1 stem block -> 6 shared core blocks x (1 or 2 passes) -> 1 output block -> final RMSNorm -> tied LM head.
  Width 640, MHA 10x64, SwiGLU 1,664, 16,384 byte-level BPE, 1,024 context, RoPE 10,000, bias-free.
  Exact trainable parameters: 49,162,880.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from models.gecko50.config import Gecko50ModelConfig
from shared.blocks import RMSNorm, TransformerBlock, build_rope_cache, tensor_rms
from shared.kernels.registry import KernelConfig, get_op


class Gecko50KVCache:
    """Per-logical-layer decoding KV cache for Gecko-50M (1 + 6 * n_passes + 1 banks)."""

    def __init__(
        self,
        cfg: Gecko50ModelConfig,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
        n_passes: int | None = None,
    ) -> None:
        self.cfg = cfg
        self.batch_size = batch_size
        self.max_seq_len = cfg.max_seq_len if max_seq_len is None else max_seq_len
        self.n_passes = cfg.default_eval_passes if n_passes is None else n_passes
        self.n_logical_layers = cfg.n_executed_blocks(self.n_passes)
        self.seq_len = 0
        self.dtype = dtype

        shape = (batch_size, cfg.n_kv_heads, self.max_seq_len, cfg.head_dim)
        self.k_banks = [torch.empty(shape, dtype=dtype, device=device) for _ in range(self.n_logical_layers)]
        self.v_banks = [torch.empty(shape, dtype=dtype, device=device) for _ in range(self.n_logical_layers)]

    def persistent_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (*self.k_banks, *self.v_banks))

    def update(
        self,
        logical_layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        end_pos = start_pos + k.shape[2]
        self.k_banks[logical_layer_idx][:, :, start_pos:end_pos, :] = k.to(self.dtype)
        self.v_banks[logical_layer_idx][:, :, start_pos:end_pos, :] = v.to(self.dtype)
        return (
            self.k_banks[logical_layer_idx][:, :, :end_pos, :],
            self.v_banks[logical_layer_idx][:, :, :end_pos, :],
        )


class Gecko50Transformer(nn.Module):
    """Exact Gecko-50M (Loop-50) depth-recurrent causal transformer."""

    ARCH = "gecko50"

    def __init__(
        self,
        cfg: Gecko50ModelConfig,
        kernels: KernelConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.kernels = KernelConfig() if kernels is None else kernels

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.stem_blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_stem_blocks)])
        self.core_blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_core_blocks)])
        self.output_blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_output_blocks)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)

        cos, sin = build_rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_base, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        std = self.cfg.init_std
        resid_std = self.cfg.residual_init_std  # 0.02 / sqrt(28)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=std)
        for blk in (*self.stem_blocks, *self.core_blocks, *self.output_blocks):
            nn.init.normal_(blk.wq.weight, mean=0.0, std=std)
            nn.init.normal_(blk.wk.weight, mean=0.0, std=std)
            nn.init.normal_(blk.wv.weight, mean=0.0, std=std)
            nn.init.normal_(blk.wo.weight, mean=0.0, std=resid_std)
            nn.init.normal_(blk.w_gate.weight, mean=0.0, std=std)
            nn.init.normal_(blk.w_up.weight, mean=0.0, std=std)
            nn.init.normal_(blk.w_down.weight, mean=0.0, std=resid_std)
            nn.init.ones_(blk.attn_norm.weight)
            nn.init.ones_(blk.mlp_norm.weight)
        nn.init.ones_(self.final_norm.weight)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def make_cache(
        self,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
        n_passes: int | None = None,
    ) -> Gecko50KVCache:
        return Gecko50KVCache(
            self.cfg,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            dtype=dtype,
            device=device,
            n_passes=n_passes,
        )

    def _run_block(
        self,
        blk: TransformerBlock,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: Gecko50KVCache | None,
        logical_layer_idx: int,
        start_pos: int,
    ) -> torch.Tensor:
        norm_b = self.kernels.backend_for("rmsnorm")
        rope_b = self.kernels.backend_for("rope")
        swiglu_b = self.kernels.backend_for("swiglu")

        z = blk.attn_norm(x, backend=norm_b)
        q, k, v = blk.project_qkv(z, cos, sin, rope_backend=rope_b)

        if cache is not None:
            k_all, v_all = cache.update(logical_layer_idx, k, v, start_pos)
            is_causal = q.shape[2] > 1 and start_pos == 0
            if q.shape[2] > 1 and start_pos > 0:
                t_q = q.shape[2]
                t_k = k_all.shape[2]
                q_pos = torch.arange(start_pos, start_pos + t_q, device=q.device).view(t_q, 1)
                k_pos = torch.arange(t_k, device=q.device).view(1, t_k)
                attn_mask = k_pos <= q_pos
                attn_out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask, is_causal=False)
            else:
                attn_out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=is_causal)
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        x = x + blk.attn_out_proj(attn_out)
        z_mlp = blk.mlp_norm(x, backend=norm_b)
        x = x + blk.mlp(z_mlp, swiglu_backend=swiglu_b)
        return x

    def _run_block_train(self, blk: TransformerBlock, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        return self._run_block(blk, x, cos, sin, cache=None, logical_layer_idx=0, start_pos=0)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        n_passes: int | None = None,
        cache: Gecko50KVCache | None = None,
        collect_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any] | None]:
        _, t = input_ids.shape
        start_pos = 0 if cache is None else cache.seq_len
        end_pos = start_pos + t
        if end_pos > self.cfg.max_seq_len:
            raise ValueError(f"Sequence end_pos {end_pos} exceeds max_seq_len {self.cfg.max_seq_len}")

        if cache is not None:
            passes = cache.n_passes if n_passes is None else n_passes
            if passes != cache.n_passes:
                raise ValueError(f"Cache was allocated for n_passes={cache.n_passes}, got n_passes={passes}")
        else:
            passes = self.cfg.default_eval_passes if n_passes is None else n_passes
        if passes < 1:
            raise ValueError(f"n_passes must be >= 1, got {passes}")

        cos = self.rope_cos[:, :, start_pos:end_pos, :]
        sin = self.rope_sin[:, :, start_pos:end_pos, :]

        x = self.tok_emb(input_ids)
        use_ckpt = self.cfg.grad_checkpoint_blocks and self.training and cache is None

        diag: dict[str, Any] | None = {"n_passes": passes, "pass_rms": []} if collect_diagnostics else None

        logical_idx = 0
        for blk in self.stem_blocks:
            if use_ckpt:
                x = grad_checkpoint(self._run_block_train, blk, x, cos, sin, use_reentrant=False)
            else:
                x = self._run_block(blk, x, cos, sin, cache=cache, logical_layer_idx=logical_idx, start_pos=start_pos)
            logical_idx += 1

        h_prev_pass: torch.Tensor | None = None
        for p_idx in range(passes):
            for blk in self.core_blocks:
                if use_ckpt:
                    x = grad_checkpoint(self._run_block_train, blk, x, cos, sin, use_reentrant=False)
                else:
                    x = self._run_block(
                        blk, x, cos, sin, cache=cache, logical_layer_idx=logical_idx, start_pos=start_pos
                    )
                logical_idx += 1

            if diag is not None:
                diag["pass_rms"].append(tensor_rms(x))
                if p_idx == 0:
                    h_prev_pass = x.detach().float()
                elif p_idx == 1 and h_prev_pass is not None:
                    h2 = x.detach().float()
                    diff = h2 - h_prev_pass
                    denom = max(1e-8, float(h_prev_pass.pow(2).mean().sqrt().item()))
                    diag["p2_rel_delta"] = float(diff.pow(2).mean().sqrt().item()) / denom
                    cos_sim = F.cosine_similarity(h_prev_pass.reshape(-1, h2.shape[-1]), h2.reshape(-1, h2.shape[-1]), dim=-1)
                    diag["p2_cosine"] = float(cos_sim.mean().item())

        for blk in self.output_blocks:
            if use_ckpt:
                x = grad_checkpoint(self._run_block_train, blk, x, cos, sin, use_reentrant=False)
            else:
                x = self._run_block(blk, x, cos, sin, cache=cache, logical_layer_idx=logical_idx, start_pos=start_pos)
            logical_idx += 1

        x = self.final_norm(x, backend=self.kernels.backend_for("rmsnorm"))
        if cache is not None:
            cache.seq_len = end_pos
        return x, diag

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        n_passes: int | None = None,
        cache: Gecko50KVCache | None = None,
        collect_diagnostics: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any] | None]:
        hidden, diag = self.forward_hidden(
            input_ids,
            n_passes=n_passes,
            cache=cache,
            collect_diagnostics=collect_diagnostics,
        )
        if targets is not None:
            ce_backend = self.kernels.backend_for("cross_entropy")
            if ce_backend == "torch":
                ce_fn = get_op("cross_entropy", "torch")
                loss = ce_fn(hidden, self.tok_emb.weight, targets)
                return None, loss, diag
            logits = F.linear(hidden, self.tok_emb.weight)
            ce_fn = get_op("cross_entropy", ce_backend)
            loss = ce_fn(logits, targets)
            return logits, loss, diag

        logits = F.linear(hidden, self.tok_emb.weight)
        return logits, None, diag

    def param_groups(self, weight_decay: float) -> list[dict[str, Any]]:
        """Apply weight decay to 2D+ transformer matrices; exclude embeddings and 1D RMSNorm scales."""
        decay: list[nn.Parameter] = []
        no_decay: list[nn.Parameter] = []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or "norm" in name or "tok_emb" in name:
                no_decay.append(p)
            else:
                decay.append(p)
        return [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    def posttrain_param_groups(self, lr: float, weight_decay: float = 0.01) -> list[dict[str, Any]]:
        groups = self.param_groups(weight_decay)
        for g in groups:
            g["lr"] = lr
        return groups

    def posttrain_eval_ablations(self) -> dict[str, dict[str, Any]]:
        if self.cfg.mode == "ctrl_nonlooped":
            return {"pass1": {"n_passes": 1}}
        return {"pass1": {"n_passes": 1}, "pass2": {"n_passes": 2}, "pass3": {"n_passes": 3}}
