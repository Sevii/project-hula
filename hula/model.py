"""Loop30 GLM-inspired looped transformer implementation.

Architecture:
  2 input blocks + (4 shared core blocks x 1 or 2 passes) + 2 output blocks
  Width 512, SwiGLU hidden 1,536, GQA 8Q/4KV (d_head=64), bias-free projections,
  tied 8,192-vocab embeddings, Pre-RMSNorm (eps=1e-6), RoPE base 10,000.

Supports:
  - Stage 1 / Stage 2B / Stage 2C: mode="one_pass" (29,368,832 params)
  - Stage 2A: mode="two_pass_gated" (29,377,040 params, 16 scalar-per-token gates)
  - Exact Pass-2 hybrid attention (global Pass-1 causal KV + local 256-tok Pass-2 KV)
  - Prefill + single-token KV-cached decode (~33.0 MiB at 4K, B=1, BF16)
  - 4-way zero-training gate selectivity ablation & Astra's update/cosine/local-mass diagnostics
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from hula.config import (
    LOOP30_INIT_GATE_BIAS_P1,
    LOOP30_INIT_GATE_BIAS_P2,
    KernelConfig,
    Loop30ModelConfig,
)
from hula.kernels.reference import measure_pass2_local_mass_chunked
from hula.kernels.registry import get_op


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor, backend: str = "torch") -> torch.Tensor:
        fn = get_op("rmsnorm", backend)  # type: ignore[arg-type]
        return fn(x, self.weight, self.eps)


class ScalarGate(nn.Module):
    """Per-token scalar residual gate: sigmoid(w^T z + b)."""

    def __init__(self, dim: int, init_bias: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.bias = nn.Parameter(torch.tensor([init_bias], dtype=torch.float32))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        logits = F.linear(z, self.weight.unsqueeze(0), self.bias)
        return torch.sigmoid(logits.float()).to(z.dtype)


class Loop30KVCache:
    """Exact persistent KV cache for Loop30 prefill & incremental decode.

    At T=4096, B=1, BF16:
      - 8 global KV layers x 4,096 x 4 x 64 x 2 x 2 B = 32.0 MiB
      - 4 pass-2 local KV ring buffers x 256 x 4 x 64 x 2 x 2 B = 1.0 MiB
      - Total persistent KV = 33.0 MiB
    """

    def __init__(
        self,
        cfg: Loop30ModelConfig,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
    ) -> None:
        self.cfg = cfg
        self.batch_size = batch_size
        self.max_seq_len = cfg.max_seq_len if max_seq_len is None else max_seq_len
        self.local_window = cfg.local_window
        self.seq_len = 0

        # Global KV: indexed by distinct block index 0..7 (2 input + 4 core p1 + 2 output)
        shape_g = (batch_size, cfg.n_kv_heads, self.max_seq_len, cfg.head_dim)
        self.global_k = [torch.empty(shape_g, dtype=dtype, device=device) for _ in range(cfg.n_distinct_blocks)]
        self.global_v = [torch.empty(shape_g, dtype=dtype, device=device) for _ in range(cfg.n_distinct_blocks)]

        # Local Pass-2 sliding-window KV for the 4 core layers
        if cfg.mode == "two_pass_gated":
            shape_l = (batch_size, cfg.n_kv_heads, self.local_window, cfg.head_dim)
            self.local_k = [torch.empty(shape_l, dtype=dtype, device=device) for _ in range(cfg.n_core_blocks)]
            self.local_v = [torch.empty(shape_l, dtype=dtype, device=device) for _ in range(cfg.n_core_blocks)]
        else:
            self.local_k = []
            self.local_v = []

    def persistent_bytes(self) -> int:
        total = sum(t.numel() * t.element_size() for t in self.global_k)
        total += sum(t.numel() * t.element_size() for t in self.global_v)
        total += sum(t.numel() * t.element_size() for t in self.local_k)
        total += sum(t.numel() * t.element_size() for t in self.local_v)
        return total

    def update_global(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, start_pos: int) -> tuple[torch.Tensor, torch.Tensor]:
        t = k.shape[2]
        end_pos = start_pos + t
        self.global_k[layer_idx][:, :, start_pos:end_pos, :] = k
        self.global_v[layer_idx][:, :, start_pos:end_pos, :] = v
        return self.global_k[layer_idx][:, :, :end_pos, :], self.global_v[layer_idx][:, :, :end_pos, :]

    def update_local(self, core_idx: int, k: torch.Tensor, v: torch.Tensor, start_pos: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Store latest min(end_pos, local_window) Pass-2 KV entries in contiguous chronological order."""
        t = k.shape[2]
        w = self.local_window
        end_pos = start_pos + t
        if t >= w:
            self.local_k[core_idx].copy_(k[:, :, -w:, :])
            self.local_v[core_idx].copy_(v[:, :, -w:, :])
            return self.local_k[core_idx], self.local_v[core_idx]

        cur_len = min(start_pos, w)
        if cur_len + t <= w:
            self.local_k[core_idx][:, :, cur_len : cur_len + t, :] = k
            self.local_v[core_idx][:, :, cur_len : cur_len + t, :] = v
            new_len = cur_len + t
            return self.local_k[core_idx][:, :, :new_len, :], self.local_v[core_idx][:, :, :new_len, :]

        # Shift left to keep the exact latest `w` tokens
        keep = w - t
        self.local_k[core_idx][:, :, :keep, :] = self.local_k[core_idx][:, :, cur_len - keep : cur_len, :].clone()
        self.local_v[core_idx][:, :, :keep, :] = self.local_v[core_idx][:, :, cur_len - keep : cur_len, :].clone()
        self.local_k[core_idx][:, :, keep:w, :] = k
        self.local_v[core_idx][:, :, keep:w, :] = v
        return self.local_k[core_idx], self.local_v[core_idx]


class TransformerBlock(nn.Module):
    """Bias-free GQA + SwiGLU Pre-RMSNorm block (shared across passes when in core)."""

    def __init__(self, cfg: Loop30ModelConfig) -> None:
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

    def attn_out_proj(self, attn_out: torch.Tensor) -> torch.Tensor:
        b, h, t, d = attn_out.shape
        return self.wo(attn_out.transpose(1, 2).contiguous().view(b, t, h * d))

    def mlp(self, z: torch.Tensor, swiglu_backend: str) -> torch.Tensor:
        swiglu_fn = get_op("swiglu", swiglu_backend)  # type: ignore[arg-type]
        return self.w_down(swiglu_fn(self.w_gate(z), self.w_up(z)))


def _build_rope_cache(max_seq_len: int, head_dim: int, base: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, D//2]
    cos = freqs.cos().view(1, 1, max_seq_len, head_dim // 2)
    sin = freqs.sin().view(1, 1, max_seq_len, head_dim // 2)
    return cos, sin


def _apply_gate_override(
    g: torch.Tensor,
    key: str,
    pass_idx: int,
    gate_override: dict[str, Any] | None,
) -> torch.Tensor:
    if gate_override is None:
        return g
    mode = gate_override.get("mode")
    if mode == "disable_p2":
        return torch.zeros_like(g) if pass_idx == 2 else g
    if mode in ("p2_mean", "p2_shuffle"):
        if pass_idx == 1:
            return g
        if mode == "p2_mean":
            return torch.full_like(g, float(gate_override["values"][key]))
        # A single real prompt per cache. Leave decoded tokens and any
        # reference suffix in a diagnostic likelihood pass untouched.
        n = gate_override["prompt_length"]
        if g.shape[1] == 1:
            return g
        if not 0 < n <= g.shape[1]:
            raise ValueError("Invalid gate shuffle span")
        perm = torch.randperm(n, generator=gate_override["generator"], device=g.device)
        return torch.cat((g[:, perm], g[:, n:]), dim=1)
    if mode == "constant":
        val = float(gate_override["values"][key])
        return torch.full_like(g, val)
    if mode == "shuffle":
        b, t, _ = g.shape
        gen = gate_override.get("generator")
        out = g.clone()
        for bi in range(b):
            perm = torch.randperm(t, generator=gen, device=g.device)
            out[bi] = g[bi, perm]
        return out
    raise ValueError(f"Unknown gate_override mode: {mode}")


def _rms(x: torch.Tensor) -> float:
    return float(x.detach().float().pow(2).mean().sqrt().item())


class Loop30Transformer(nn.Module):
    """Exact Loop30 architecture supporting 1-pass base and 2-pass gated conversion."""

    def __init__(
        self,
        cfg: Loop30ModelConfig,
        kernels: KernelConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.kernels = KernelConfig() if kernels is None else kernels

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.input_blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_input_blocks)])
        self.core_blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_core_blocks)])
        self.output_blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_output_blocks)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)

        # 16 scalar-per-token gates in Stage 2A (4 core x 2 passes x 2 branches)
        self.core_gates = nn.ModuleDict()
        if cfg.mode == "two_pass_gated":
            for l_idx in range(cfg.n_core_blocks):
                for p_idx, bias in ((1, cfg.init_gate_bias_p1), (2, cfg.init_gate_bias_p2)):
                    for branch in ("attn", "mlp"):
                        self.core_gates[f"c{l_idx}_p{p_idx}_{branch}"] = ScalarGate(cfg.d_model, bias)

        # Optional v0.2 ablation: dedicated Pass-2 RMSNorm scales on the 4 core blocks (+4,096 params)
        self.core_p2_norms = nn.ModuleDict()
        if cfg.mode == "two_pass_gated" and cfg.unshare_pass2_norms:
            for l_idx in range(cfg.n_core_blocks):
                self.core_p2_norms[f"c{l_idx}_attn"] = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
                self.core_p2_norms[f"c{l_idx}_mlp"] = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)

        # Optional v0.2 ablation: learned per-head logit bias on Pass-2 local KV scores (+32 params)
        if cfg.mode == "two_pass_gated" and cfg.use_local_kv_head_bias:
            self.local_kv_head_bias = nn.Parameter(torch.zeros(cfg.n_core_blocks, cfg.n_q_heads))
        else:
            self.register_parameter("local_kv_head_bias", None)

        cos, sin = _build_rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_base, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        std = self.cfg.init_std
        # Residual output scaling for 8-block base path: 1 / sqrt(2 * 8) = 0.25
        resid_std = std / math.sqrt(2.0 * self.cfg.n_distinct_blocks)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=std)
        for blocks in (self.input_blocks, self.core_blocks, self.output_blocks):
            for blk in blocks:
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
        # Gates already initialized to w=0, b=+4.59512 / -4.59512 in ScalarGate.__init__

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def param_groups(
        self,
        weight_decay: float,
        gate_lr_mult: float = 1.0,
        gate_bias_lr_mult: float | None = None,
    ) -> list[dict[str, Any]]:
        """Separate AdamW parameter groups: weight decay 0.1 excluding norms & gates.

        Supports optional higher LR multipliers on gate weights and scalar gate biases
        so Pass-2 gates initialized at b=-4.595 (sigmoid=0.01) can open within short
        conversion budgets without destabilizing backbone weights.
        """
        b_mult = gate_lr_mult if gate_bias_lr_mult is None else gate_bias_lr_mult
        decay_params: list[nn.Parameter] = []
        norm_params: list[nn.Parameter] = []
        gate_w_params: list[nn.Parameter] = []
        gate_b_params: list[nn.Parameter] = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if "core_gates" in name:
                if name.endswith(".bias"):
                    gate_b_params.append(param)
                else:
                    gate_w_params.append(param)
            elif "local_kv_head_bias" in name:
                gate_b_params.append(param)
            elif "norm" in name or name.endswith(".bias"):
                norm_params.append(param)
            else:
                decay_params.append(param)

        groups: list[dict[str, Any]] = [
            {"params": decay_params, "weight_decay": weight_decay, "lr_mult": 1.0, "group": "decay"},
            {"params": norm_params, "weight_decay": 0.0, "lr_mult": 1.0, "group": "no_decay_norms"},
        ]
        if gate_w_params:
            groups.append({"params": gate_w_params, "weight_decay": 0.0, "lr_mult": gate_lr_mult, "group": "gates_w"})
        if gate_b_params:
            groups.append({"params": gate_b_params, "weight_decay": 0.0, "lr_mult": b_mult, "group": "gates_b"})
        return groups

    def load_from_one_pass_state(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Convert a trained Stage 1 one-pass checkpoint into Loop30 two-pass gated."""
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        if unexpected:
            raise ValueError(f"Unexpected keys when loading Stage 1 state: {unexpected}")
        for key in missing:
            if not (
                key.startswith("core_gates.")
                or key.startswith("core_p2_norms.")
                or key == "local_kv_head_bias"
            ):
                raise ValueError(f"Missing non-gate key when loading Stage 1 state: {key}")
        # Initialize unshared Pass-2 core norms from the trained Stage 1 core norms
        if self.cfg.unshare_pass2_norms:
            with torch.no_grad():
                for l_idx, blk in enumerate(self.core_blocks):
                    self.core_p2_norms[f"c{l_idx}_attn"].weight.copy_(blk.attn_norm.weight)
                    self.core_p2_norms[f"c{l_idx}_mlp"].weight.copy_(blk.mlp_norm.weight)

    def _causal_block_forward(
        self,
        blk: TransformerBlock,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: Loop30KVCache | None = None,
        global_layer_idx: int = 0,
        start_pos: int = 0,
        return_kv: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        rope_b = self.kernels.backend_for("rope")
        swiglu_b = self.kernels.backend_for("swiglu")

        z_attn = blk.attn_norm(x, backend=rmsnorm_b)
        q, k, v = blk.project_qkv(z_attn, cos, sin, rope_b)
        if cache is not None:
            k_att, v_att = cache.update_global(global_layer_idx, k, v, start_pos)
            is_causal = q.shape[2] > 1 and start_pos == 0
            attn_out = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=is_causal, enable_gqa=True)
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        x = x + blk.attn_out_proj(attn_out)

        z_mlp = blk.mlp_norm(x, backend=rmsnorm_b)
        x = x + blk.mlp(z_mlp, swiglu_b)
        return x, ((k, v) if return_kv else None)

    def _core_gated_forward(
        self,
        core_idx: int,
        pass_idx: int,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        p1_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        cache: Loop30KVCache | None = None,
        start_pos: int = 0,
        gate_override: dict[str, Any] | None = None,
        diag: dict[str, Any] | None = None,
        p1_updates: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        blk = self.core_blocks[core_idx]
        rmsnorm_gate_fn = get_op("rmsnorm_gate", self.kernels.backend_for("rmsnorm_gate"))
        rope_b = self.kernels.backend_for("rope")
        swiglu_b = self.kernels.backend_for("swiglu")
        pass2_fn = get_op("pass2_attn", self.kernels.backend_for("pass2_attn"))

        # --- Attention branch ---
        attn_key = f"c{core_idx}_p{pass_idx}_attn"
        gate_attn: ScalarGate = self.core_gates[attn_key]  # type: ignore[assignment]
        attn_norm = (
            self.core_p2_norms[f"c{core_idx}_attn"]
            if (pass_idx == 2 and self.cfg.unshare_pass2_norms)
            else blk.attn_norm
        )
        z_attn, g_attn = rmsnorm_gate_fn(x, attn_norm.weight, gate_attn.weight, gate_attn.bias, attn_norm.eps)
        g_attn = _apply_gate_override(g_attn, attn_key, pass_idx, gate_override)

        q, k, v = blk.project_qkv(z_attn, cos, sin, rope_b)
        global_layer_idx = self.cfg.n_input_blocks + core_idx

        if pass_idx == 1:
            if cache is not None:
                k_att, v_att = cache.update_global(global_layer_idx, k, v, start_pos)
                is_causal = q.shape[2] > 1 and start_pos == 0
                attn_out = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=is_causal, enable_gqa=True)
                saved_kv = (k_att, v_att)
            else:
                attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                saved_kv = (k, v)
        else:
            assert p1_kv is not None
            k1, v1 = p1_kv
            bias_vec = self.local_kv_head_bias[core_idx] if self.local_kv_head_bias is not None else None
            if cache is not None:
                k2_win, v2_win = cache.update_local(core_idx, k, v, start_pos)
                if q.shape[2] == 1:
                    attn_out = pass2_fn(q, k1, v1, k2_win, v2_win, window=self.cfg.local_window, local_head_bias=bias_vec)
                else:
                    # Prefill path: exact aligned causal + local-256 mask over full prefill sequence
                    attn_out = pass2_fn(q, k1, v1, k, v, window=self.cfg.local_window, local_head_bias=bias_vec)
            else:
                attn_out = pass2_fn(q, k1, v1, k, v, window=self.cfg.local_window, local_head_bias=bias_vec)
            saved_kv = None

        f_attn = blk.attn_out_proj(attn_out)
        upd_attn = g_attn * f_attn

        if diag is not None:
            self._record_branch_diag(diag, attn_key, core_idx, pass_idx, "attn", x, g_attn, gate_attn, upd_attn, p1_updates)

        x = x + upd_attn

        # --- MLP branch ---
        mlp_key = f"c{core_idx}_p{pass_idx}_mlp"
        gate_mlp: ScalarGate = self.core_gates[mlp_key]  # type: ignore[assignment]
        mlp_norm = (
            self.core_p2_norms[f"c{core_idx}_mlp"]
            if (pass_idx == 2 and self.cfg.unshare_pass2_norms)
            else blk.mlp_norm
        )
        z_mlp, g_mlp = rmsnorm_gate_fn(x, mlp_norm.weight, gate_mlp.weight, gate_mlp.bias, mlp_norm.eps)
        g_mlp = _apply_gate_override(g_mlp, mlp_key, pass_idx, gate_override)
        f_mlp = blk.mlp(z_mlp, swiglu_b)
        upd_mlp = g_mlp * f_mlp

        if diag is not None:
            self._record_branch_diag(diag, mlp_key, core_idx, pass_idx, "mlp", x, g_mlp, gate_mlp, upd_mlp, p1_updates)

        x = x + upd_mlp
        return x, saved_kv

    @staticmethod
    def _record_branch_diag(
        diag: dict[str, Any],
        key: str,
        core_idx: int,
        pass_idx: int,
        branch: str,
        x_in: torch.Tensor,
        g: torch.Tensor,
        gate_mod: ScalarGate,
        upd: torch.Tensor,
        p1_updates: dict[str, torch.Tensor] | None,
    ) -> None:
        gf = g.detach().float().reshape(-1)
        x_rms = max(1e-8, _rms(x_in))
        u_rms = _rms(upd)
        q10, q90 = torch.quantile(gf, torch.tensor([0.10, 0.90], device=gf.device)).tolist()
        entry: dict[str, float] = {
            "mean": float(gf.mean().item()),
            "std": float(gf.std(unbiased=False).item()),
            "p10": float(q10),
            "p90": float(q90),
            "w_norm": float(gate_mod.weight.detach().float().norm().item()),
            "bias": float(gate_mod.bias.detach().float().item()),
            "rel_update": u_rms / x_rms,
        }
        if p1_updates is not None:
            pair_key = f"c{core_idx}_{branch}"
            if pass_idx == 1:
                p1_updates[pair_key] = upd.detach().float()
            elif pair_key in p1_updates:
                u1 = p1_updates[pair_key].reshape(-1, upd.shape[-1])
                u2 = upd.detach().float().reshape(-1, upd.shape[-1])
                cos_sim = F.cosine_similarity(u1, u2, dim=-1, eps=1e-8).mean().item()
                entry["p1_p2_cos"] = float(cos_sim)
        diag["gates"][key] = entry

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        cache: Loop30KVCache | None = None,
        gate_override: dict[str, Any] | None = None,
        collect_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any] | None]:
        b, t = input_ids.shape
        start_pos = 0 if cache is None else cache.seq_len
        end_pos = start_pos + t
        if end_pos > self.cfg.max_seq_len:
            raise ValueError(f"Sequence end_pos {end_pos} exceeds max_seq_len {self.cfg.max_seq_len}")

        cos = self.rope_cos[:, :, start_pos:end_pos, :]
        sin = self.rope_sin[:, :, start_pos:end_pos, :]

        diag: dict[str, Any] | None = {"gates": {}, "resid_rms": {}} if collect_diagnostics else None
        p1_updates: dict[str, torch.Tensor] | None = {} if collect_diagnostics else None

        x = self.tok_emb(input_ids)
        if diag is not None:
            diag["resid_rms"]["embed"] = _rms(x)

        # 2 input blocks
        for i, blk in enumerate(self.input_blocks):
            x, _ = self._causal_block_forward(blk, x, cos, sin, cache=cache, global_layer_idx=i, start_pos=start_pos)
            if diag is not None:
                diag["resid_rms"][f"in{i}"] = _rms(x)

        # 4 shared core blocks (1 pass or 2 gated passes)
        if self.cfg.mode == "one_pass":
            for c_idx, blk in enumerate(self.core_blocks):
                x, _ = self._causal_block_forward(
                    blk,
                    x,
                    cos,
                    sin,
                    cache=cache,
                    global_layer_idx=self.cfg.n_input_blocks + c_idx,
                    start_pos=start_pos,
                )
                if diag is not None:
                    diag["resid_rms"][f"c{c_idx}_p1"] = _rms(x)
        else:
            p1_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
            for c_idx in range(self.cfg.n_core_blocks):
                x, kv = self._core_gated_forward(
                    c_idx,
                    pass_idx=1,
                    x=x,
                    cos=cos,
                    sin=sin,
                    cache=cache,
                    start_pos=start_pos,
                    gate_override=gate_override,
                    diag=diag,
                    p1_updates=p1_updates,
                )
                assert kv is not None
                p1_kvs.append(kv)
                if diag is not None:
                    diag["resid_rms"][f"c{c_idx}_p1"] = _rms(x)

            for c_idx in range(self.cfg.n_core_blocks):
                x, _ = self._core_gated_forward(
                    c_idx,
                    pass_idx=2,
                    x=x,
                    cos=cos,
                    sin=sin,
                    p1_kv=p1_kvs[c_idx],
                    cache=cache,
                    start_pos=start_pos,
                    gate_override=gate_override,
                    diag=diag,
                    p1_updates=p1_updates,
                )
                if diag is not None:
                    diag["resid_rms"][f"c{c_idx}_p2"] = _rms(x)

        # 2 output blocks
        out_base = self.cfg.n_input_blocks + self.cfg.n_core_blocks
        for o_idx, blk in enumerate(self.output_blocks):
            x, _ = self._causal_block_forward(
                blk, x, cos, sin, cache=cache, global_layer_idx=out_base + o_idx, start_pos=start_pos
            )
            if diag is not None:
                diag["resid_rms"][f"out{o_idx}"] = _rms(x)

        x = self.final_norm(x, backend=self.kernels.backend_for("rmsnorm"))
        if diag is not None:
            diag["resid_rms"]["final"] = _rms(x)

        if cache is not None:
            cache.seq_len = end_pos

        return x, diag

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        cache: Loop30KVCache | None = None,
        gate_override: dict[str, Any] | None = None,
        collect_diagnostics: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any] | None]:
        """Forward pass returning (logits_or_None, loss_or_None, diagnostics_or_None).

        When targets is provided and cross_entropy backend is 'torch', uses chunked
        LM-head + cross-entropy to avoid materializing full FP32 [B*T, V] logits.
        """
        hidden, diag = self.forward_hidden(
            input_ids,
            cache=cache,
            gate_override=gate_override,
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

    @torch.no_grad()
    def measure_pass2_local_attention_mass(self, input_ids: torch.Tensor) -> dict[str, Any]:
        """Astra's Experiment B: measure Pass-2 local KV attention probability mass vs context position.

        Returns per-core-layer mass binned over standard position intervals along with
        the theoretical uniform-score reference curve (50% @ 256 -> 5.9% @ 4096).
        """
        if self.cfg.mode != "two_pass_gated":
            return {}
        b, t = input_ids.shape
        cos = self.rope_cos[:, :, :t, :]
        sin = self.rope_sin[:, :, :t, :]
        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        rope_b = self.kernels.backend_for("rope")
        swiglu_b = self.kernels.backend_for("swiglu")
        rmsnorm_gate_fn = get_op("rmsnorm_gate", self.kernels.backend_for("rmsnorm_gate"))
        pass2_fn = get_op("pass2_attn", self.kernels.backend_for("pass2_attn"))

        x = self.tok_emb(input_ids)
        for blk in self.input_blocks:
            x, _ = self._causal_block_forward(blk, x, cos, sin)

        p1_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for c_idx in range(self.cfg.n_core_blocks):
            x, kv = self._core_gated_forward(c_idx, pass_idx=1, x=x, cos=cos, sin=sin)
            assert kv is not None
            p1_kvs.append(kv)

        # Position bins matching Astra's table (up to T)
        bin_edges = [0, 64, 128, 256, 512, 1024, 2048, 4096]
        bins = [(lo, min(hi, t)) for lo, hi in zip(bin_edges[:-1], bin_edges[1:]) if lo < t]

        layer_results: dict[str, Any] = {}
        for c_idx in range(self.cfg.n_core_blocks):
            blk = self.core_blocks[c_idx]
            gate_attn: ScalarGate = self.core_gates[f"c{c_idx}_p2_attn"]  # type: ignore[assignment]
            attn_norm = self.core_p2_norms[f"c{c_idx}_attn"] if self.cfg.unshare_pass2_norms else blk.attn_norm
            z_attn, g_attn = rmsnorm_gate_fn(x, attn_norm.weight, gate_attn.weight, gate_attn.bias, attn_norm.eps)
            q2, k2, v2 = blk.project_qkv(z_attn, cos, sin, rope_b)
            k1, v1 = p1_kvs[c_idx]
            bias_vec = self.local_kv_head_bias[c_idx] if self.local_kv_head_bias is not None else None

            mass_ht = measure_pass2_local_mass_chunked(q2, k1, k2, window=self.cfg.local_window, local_head_bias=bias_vec)
            mean_by_bin = [float(mass_ht[:, lo:hi].mean().item()) for lo, hi in bins]
            per_head_end = [float(mass_ht[h, max(0, t - 256) : t].mean().item()) for h in range(self.cfg.n_q_heads)]
            layer_results[f"c{c_idx}"] = {
                "mean_by_bin": mean_by_bin,
                "per_head_tail": per_head_end,
                "overall_mean": float(mass_ht.mean().item()),
            }

            # Advance hidden state for next core layer
            attn_out = pass2_fn(q2, k1, v1, k2, v2, window=self.cfg.local_window, local_head_bias=bias_vec)
            x = x + g_attn * blk.attn_out_proj(attn_out)
            gate_mlp: ScalarGate = self.core_gates[f"c{c_idx}_p2_mlp"]  # type: ignore[assignment]
            mlp_norm = self.core_p2_norms[f"c{c_idx}_mlp"] if self.cfg.unshare_pass2_norms else blk.mlp_norm
            z_mlp, g_mlp = rmsnorm_gate_fn(x, mlp_norm.weight, gate_mlp.weight, gate_mlp.bias, mlp_norm.eps)
            x = x + g_mlp * blk.mlp(z_mlp, swiglu_b)

        # Theoretical uniform-score baseline per bin: min(p+1, W) / (p+1 + min(p+1, W))
        pos = torch.arange(t, dtype=torch.float32) + 1.0
        w = float(self.cfg.local_window)
        uniform_curve = torch.clamp(pos, max=w) / (pos + torch.clamp(pos, max=w))
        uniform_by_bin = [float(uniform_curve[lo:hi].mean().item()) for lo, hi in bins]

        return {
            "bin_labels": [f"{lo}-{hi}" for lo, hi in bins],
            "uniform_baseline": uniform_by_bin,
            "layers": layer_results,
        }
