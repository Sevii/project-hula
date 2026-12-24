"""Shrew-16M (RouteLoop-16M) tiny heavily-looped micro-MoE transformer implementation.

Architecture (docs/model_concepts/routeloop16_concept.md):
  1 dense Prelude -> 2 shared micro-MoE Core blocks x R loops (anchored via bounded convex gate)
  -> 1 dense Coda -> final RMSNorm -> tied LM head.
  Width 384, GQA 6Q/2KV (h_d=64), 1 shared + 16 routed SwiGLU micro-experts (f_e=256, top-2),
  delta-conditioned router on [RMSNorm(h); RMS(h - e)], 8,192 vocab, 2,048 context, RoPE 10,000.
  Exact trainable parameters: 16,617,216.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

import models.shrew16.kernels  # noqa: F401
from models.shrew16.config import Shrew16KVPolicy, Shrew16ModelConfig
from shared.blocks import RMSNorm, TransformerBlock, build_rope_cache, tensor_rms
from shared.kernels.registry import KernelConfig, get_op


def parameter_free_rms(v: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Affine-free FP32 RMS normalization along the last dimension (finite at v == 0)."""
    v_f = v.float()
    inv = torch.rsqrt(v_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (v_f * inv).to(v.dtype)


class ConvexAnchorGate(nn.Module):
    """Stationary per-channel convex anchor: h_in = (1 - gamma) * h + gamma * e, gamma in (0, 1)^d."""

    def __init__(
        self,
        d_model: int,
        bottleneck: int = 64,
        eps: float = 1e-6,
        init_std: float = 0.02,
        init_bias: float = -2.1972245773362196,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.w_down = nn.Linear(2 * d_model, bottleneck, bias=False)
        self.w_up = nn.Linear(bottleneck, d_model, bias=True)
        nn.init.normal_(self.w_down.weight, mean=0.0, std=init_std)
        nn.init.zeros_(self.w_up.weight)
        nn.init.constant_(self.w_up.bias, init_bias)

    def forward(self, h: torch.Tensor, e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u_h = parameter_free_rms(h, self.eps)
        u_e = parameter_free_rms(e, self.eps)
        gamma = torch.sigmoid(self.w_up(F.silu(self.w_down(torch.cat((u_h, u_e), dim=-1)))))
        h_in = (1.0 - gamma) * h + gamma * e
        return h_in, gamma


class MicroMoEFFN(nn.Module):
    """Fine-grained 1-shared + E-routed SwiGLU micro-expert FFN with delta-conditioned routing.

    Routed expert weights are stored as stacked contiguous 3D tensors [E, f_e, d] / [E, d, f_e]
    for sparse token-grouped execution and direct compatibility with custom sm_120 grouped-GEMM ops.
    """

    def __init__(
        self,
        d_model: int,
        d_expert: int,
        n_routed_experts: int = 16,
        top_k: int = 2,
        n_shared_experts: int = 1,
        rmsnorm_eps: float = 1e-6,
        init_std: float = 0.02,
        resid_std: float = 0.02 / 6.0,
        load_balance_clamp: float = 2.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_expert = d_expert
        self.n_routed_experts = n_routed_experts
        self.top_k = top_k
        self.n_shared_experts = n_shared_experts
        self.rmsnorm_eps = rmsnorm_eps
        self.load_balance_clamp = load_balance_clamp

        shared_ff = n_shared_experts * d_expert
        self.shared_w_gate = nn.Linear(d_model, shared_ff, bias=False)
        self.shared_w_up = nn.Linear(d_model, shared_ff, bias=False)
        self.shared_w_down = nn.Linear(shared_ff, d_model, bias=False)

        self.w_gate = nn.Parameter(torch.empty(n_routed_experts, d_expert, d_model))
        self.w_up = nn.Parameter(torch.empty(n_routed_experts, d_expert, d_model))
        self.w_down = nn.Parameter(torch.empty(n_routed_experts, d_model, d_expert))

        self.router = nn.Linear(2 * d_model, n_routed_experts, bias=False)
        self.register_buffer("load_balance_bias", torch.zeros(n_routed_experts, dtype=torch.float32), persistent=True)
        self.register_buffer("_load_counts", torch.zeros(n_routed_experts, dtype=torch.float32), persistent=False)
        self.register_buffer("_load_total", torch.zeros(1, dtype=torch.float32), persistent=False)

        self._init_weights(init_std, resid_std)

    def _init_weights(self, std: float, resid_std: float) -> None:
        nn.init.normal_(self.shared_w_gate.weight, mean=0.0, std=std)
        nn.init.normal_(self.shared_w_up.weight, mean=0.0, std=std)
        nn.init.normal_(self.shared_w_down.weight, mean=0.0, std=resid_std)
        nn.init.normal_(self.w_gate, mean=0.0, std=std)
        nn.init.normal_(self.w_up, mean=0.0, std=std)
        nn.init.normal_(self.w_down, mean=0.0, std=resid_std)
        nn.init.normal_(self.router.weight, mean=0.0, std=std)

    def reset_load_stats(self) -> None:
        self._load_counts.zero_()
        self._load_total.zero_()

    @torch.no_grad()
    def apply_load_balance_update(self, eta: float) -> dict[str, float]:
        """DeepSeek-V3 style aux-loss-free pooled load balance bias update across all tokens x loops."""
        total = float(self._load_total.item())
        if total <= 0.0:
            return {"load_min": 0.0, "load_max": 0.0, "load_entropy_norm": 0.0}
        fracs = self._load_counts / total  # sums to 1.0 over E experts
        target = 1.0 / float(self.n_routed_experts)
        if eta > 0.0:
            delta = eta * torch.sign(target - fracs)
            self.load_balance_bias.add_(delta).clamp_(-self.load_balance_clamp, self.load_balance_clamp)
        probs = fracs.clamp(min=1e-12)
        entropy = float(-(probs * probs.log()).sum().item())
        entropy_norm = entropy / math.log(float(self.n_routed_experts))
        stats = {
            "load_min": float(fracs.min().item()),
            "load_max": float(fracs.max().item()),
            "load_entropy_norm": entropy_norm,
        }
        self.reset_load_stats()
        return stats

    def _dispatch_routed(
        self,
        z_flat: torch.Tensor,
        idx: torch.Tensor,
        weights: torch.Tensor,
        swiglu_backend: str,
    ) -> torch.Tensor:
        """Exact sparse top-k dispatch (zero-loop bmm fast path for B*T==1, token-grouped path otherwise)."""
        n_tok, _ = z_flat.shape
        k = idx.shape[1]
        swiglu_fn = get_op("swiglu", swiglu_backend)  # type: ignore[arg-type]

        if n_tok == 1:
            sel = idx[0]  # [K]
            z_k = z_flat.expand(k, -1).unsqueeze(-1)  # [K, D, 1]
            g_k = torch.bmm(self.w_gate[sel].to(z_flat.dtype), z_k).squeeze(-1)  # [K, f_e]
            u_k = torch.bmm(self.w_up[sel].to(z_flat.dtype), z_k).squeeze(-1)  # [K, f_e]
            act_k = swiglu_fn(g_k, u_k)
            out_k = torch.bmm(self.w_down[sel].to(z_flat.dtype), act_k.unsqueeze(-1)).squeeze(-1)  # [K, D]
            return (out_k * weights[0].unsqueeze(-1).to(out_k.dtype)).sum(dim=0, keepdim=True)

        flat_idx = idx.reshape(-1)
        flat_w = weights.reshape(-1, 1).to(z_flat.dtype)
        flat_tok = torch.arange(n_tok, device=z_flat.device).repeat_interleave(k)

        order = torch.argsort(flat_idx)
        sorted_exp = flat_idx[order]
        sorted_tok = flat_tok[order]
        sorted_w = flat_w[order]
        sorted_z = z_flat.index_select(0, sorted_tok).contiguous()
        counts = torch.bincount(sorted_exp, minlength=self.n_routed_experts)

        use_grouped = sorted_z.is_cuda and hasattr(F, "grouped_mm")
        mm_dtype = (
            torch.get_autocast_dtype("cuda")
            if (use_grouped and torch.is_autocast_enabled("cuda"))
            else sorted_z.dtype
        )
        if use_grouped and mm_dtype in (torch.bfloat16, torch.float16):
            offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
            z_mm = sorted_z.to(mm_dtype).contiguous()
            w_g_t = self.w_gate.to(mm_dtype).transpose(-2, -1)
            w_u_t = self.w_up.to(mm_dtype).transpose(-2, -1)
            w_d_t = self.w_down.to(mm_dtype).transpose(-2, -1)
            g_all = F.grouped_mm(z_mm, w_g_t, offs=offs)
            u_all = F.grouped_mm(z_mm, w_u_t, offs=offs)
            act_all = swiglu_fn(g_all, u_all).to(mm_dtype).contiguous()
            sorted_out = F.grouped_mm(act_all, w_d_t, offs=offs).to(z_flat.dtype)
        else:
            out_chunks: list[torch.Tensor] = []
            offset = 0
            for e_id, cnt in enumerate(counts.tolist()):
                if cnt == 0:
                    continue
                z_c = sorted_z[offset : offset + cnt]
                g_c = F.linear(z_c, self.w_gate[e_id].to(z_c.dtype))
                u_c = F.linear(z_c, self.w_up[e_id].to(z_c.dtype))
                act_c = swiglu_fn(g_c, u_c)
                out_chunks.append(F.linear(act_c, self.w_down[e_id].to(act_c.dtype)))
                offset += cnt
            sorted_out = torch.cat(out_chunks, dim=0)

        y_rt = torch.zeros_like(z_flat)
        return y_rt.index_add(0, sorted_tok, sorted_out * sorted_w)

    def forward(
        self,
        z_m: torch.Tensor,
        h_minus_e: torch.Tensor,
        swiglu_backend: str = "torch",
        decode_backend: str = "torch",
        frozen_idx: torch.Tensor | None = None,
        track_load: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, d = z_m.shape
        delta = parameter_free_rms(h_minus_e, self.rmsnorm_eps)
        router_in = torch.cat((z_m, delta), dim=-1)
        logits = self.router(router_in).float()  # [B, T, E]

        if frozen_idx is not None:
            idx = frozen_idx
            sel_logits = torch.gather(logits, dim=-1, index=idx)
        else:
            biased = logits + self.load_balance_bias
            _, idx = torch.topk(biased, k=self.top_k, dim=-1)
            sel_logits = torch.gather(logits, dim=-1, index=idx)

        weights = F.softmax(sel_logits, dim=-1)  # clean un-biased gates in FP32

        if track_load:
            with torch.no_grad():
                flat_e = idx.reshape(-1)
                c = torch.bincount(flat_e, minlength=self.n_routed_experts).to(self._load_counts.dtype)
                self._load_counts.add_(c)
                self._load_total.add_(float(flat_e.numel()))

        n_tok = b * t
        if n_tok <= 8 and decode_backend != "torch" and self.n_shared_experts == 1:
            decode_fn = get_op("micro_moe_decode", decode_backend)  # type: ignore[arg-type]
            y = decode_fn(
                z_m.reshape(n_tok, d),
                idx.reshape(n_tok, self.top_k),
                weights.reshape(n_tok, self.top_k),
                self.shared_w_gate.weight,
                self.shared_w_up.weight,
                self.shared_w_down.weight,
                self.w_gate,
                self.w_up,
                self.w_down,
            ).view(b, t, d)
            return y, idx, weights

        swiglu_fn = get_op("swiglu", swiglu_backend)  # type: ignore[arg-type]
        y_shared = self.shared_w_down(swiglu_fn(self.shared_w_gate(z_m), self.shared_w_up(z_m)))

        y_routed = self._dispatch_routed(
            z_m.reshape(n_tok, d),
            idx.reshape(n_tok, self.top_k),
            weights.reshape(n_tok, self.top_k),
            swiglu_backend=swiglu_backend,
        ).view(b, t, d)

        return y_shared + y_routed, idx, weights


class Shrew16CoreBlock(nn.Module):
    """Shrew-16M shared core block: GQA causal self-attention + delta-routed MicroMoEFFN (or wide dense control)."""

    def __init__(self, cfg: Shrew16ModelConfig) -> None:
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
        self.uses_moe = cfg.uses_moe
        if self.uses_moe:
            self.moe = MicroMoEFFN(
                d_model=cfg.d_model,
                d_expert=cfg.d_expert,
                n_routed_experts=cfg.n_routed_experts,
                top_k=cfg.top_k,
                n_shared_experts=cfg.n_shared_experts,
                rmsnorm_eps=cfg.rmsnorm_eps,
                init_std=cfg.init_std,
                resid_std=cfg.residual_init_std,
                load_balance_clamp=cfg.load_balance_clamp,
            )
        else:
            d_ff = cfg.resolved_core_dense_ff if cfg.mode == "ctrl_dense_loop" else cfg.d_ff
            self.w_gate = nn.Linear(cfg.d_model, d_ff, bias=False)
            self.w_up = nn.Linear(cfg.d_model, d_ff, bias=False)
            self.w_down = nn.Linear(d_ff, cfg.d_model, bias=False)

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
        b, t, _ = z.shape
        q = self.wq(z).view(b, t, self.n_q_heads, self.head_dim).transpose(1, 2)
        rope_single = get_op("rope_single", rope_backend)  # type: ignore[arg-type]
        return rope_single(q, cos, sin)

    def attn_out_proj(self, attn_out: torch.Tensor) -> torch.Tensor:
        b, h, t, d = attn_out.shape
        return self.wo(attn_out.transpose(1, 2).contiguous().view(b, t, h * d))


class Shrew16KVCache:
    """Decoding KV cache supporting both per-loop banks and O(1)-in-R loop1_shared banks."""

    def __init__(
        self,
        cfg: Shrew16ModelConfig,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
        n_passes: int | None = None,
        kv_policy: Shrew16KVPolicy | None = None,
    ) -> None:
        self.cfg = cfg
        self.batch_size = batch_size
        self.max_seq_len = cfg.max_seq_len if max_seq_len is None else max_seq_len
        self.n_passes = cfg.default_eval_passes if n_passes is None else n_passes
        if cfg.mode == "ctrl_dense_1pass":
            self.n_passes = 1
        self.kv_policy: Shrew16KVPolicy = cfg.kv_policy if kv_policy is None else kv_policy
        if self.kv_policy == "loop1_shared" or cfg.mode == "ctrl_dense_1pass":
            self.n_banks = cfg.n_distinct_blocks
        else:
            self.n_banks = cfg.n_executed_blocks(self.n_passes)
        self.seq_len = 0
        self.dtype = dtype

        shape = (batch_size, cfg.n_kv_heads, self.max_seq_len, cfg.head_dim)
        self.k_banks = [torch.empty(shape, dtype=dtype, device=device) for _ in range(self.n_banks)]
        self.v_banks = [torch.empty(shape, dtype=dtype, device=device) for _ in range(self.n_banks)]

    def persistent_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (*self.k_banks, *self.v_banks))

    def update(
        self,
        bank_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        end_pos = start_pos + k.shape[2]
        self.k_banks[bank_idx][:, :, start_pos:end_pos, :] = k.to(self.dtype)
        self.v_banks[bank_idx][:, :, start_pos:end_pos, :] = v.to(self.dtype)
        return (
            self.k_banks[bank_idx][:, :, :end_pos, :],
            self.v_banks[bank_idx][:, :, :end_pos, :],
        )

    def read(self, bank_idx: int, end_pos: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.k_banks[bank_idx][:, :, :end_pos, :],
            self.v_banks[bank_idx][:, :, :end_pos, :],
        )


def _causal_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    start_pos: int,
    is_cached: bool,
) -> torch.Tensor:
    if not is_cached:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    t_q = q.shape[2]
    t_k = k.shape[2]
    if t_q == 1:
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=True)
    if start_pos == 0 and t_q == t_k:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    q_pos = torch.arange(start_pos, start_pos + t_q, device=q.device).view(t_q, 1)
    k_pos = torch.arange(t_k, device=q.device).view(1, t_k)
    attn_mask = k_pos <= q_pos
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False, enable_gqa=True)


class Shrew16Transformer(nn.Module):
    """Shrew-16M (RouteLoop-16M) heavily-looped micro-MoE causal transformer."""

    ARCH = "shrew16"

    def __init__(
        self,
        cfg: Shrew16ModelConfig,
        kernels: KernelConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.kernels = KernelConfig() if kernels is None else kernels

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.prelude_blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_prelude_blocks)])
        self.core_blocks = nn.ModuleList([Shrew16CoreBlock(cfg) for _ in range(cfg.n_core_blocks)])
        self.coda_blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_coda_blocks)])
        self.anchor_gate: ConvexAnchorGate | None = (
            ConvexAnchorGate(
                d_model=cfg.d_model,
                bottleneck=cfg.anchor_bottleneck,
                eps=cfg.rmsnorm_eps,
                init_std=cfg.init_std,
                init_bias=cfg.init_anchor_bias,
            )
            if cfg.uses_anchor
            else None
        )
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)

        cos, sin = build_rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_base, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        std = self.cfg.init_std
        resid_std = self.cfg.residual_init_std
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=std)

        for blk in (*self.prelude_blocks, *self.coda_blocks):
            nn.init.normal_(blk.wq.weight, mean=0.0, std=std)
            nn.init.normal_(blk.wk.weight, mean=0.0, std=std)
            nn.init.normal_(blk.wv.weight, mean=0.0, std=std)
            nn.init.normal_(blk.wo.weight, mean=0.0, std=resid_std)
            nn.init.normal_(blk.w_gate.weight, mean=0.0, std=std)
            nn.init.normal_(blk.w_up.weight, mean=0.0, std=std)
            nn.init.normal_(blk.w_down.weight, mean=0.0, std=resid_std)
            nn.init.ones_(blk.attn_norm.weight)
            nn.init.ones_(blk.mlp_norm.weight)

        for blk in self.core_blocks:
            nn.init.normal_(blk.wq.weight, mean=0.0, std=std)
            nn.init.normal_(blk.wk.weight, mean=0.0, std=std)
            nn.init.normal_(blk.wv.weight, mean=0.0, std=std)
            nn.init.normal_(blk.wo.weight, mean=0.0, std=resid_std)
            nn.init.ones_(blk.attn_norm.weight)
            nn.init.ones_(blk.mlp_norm.weight)
            if blk.uses_moe:
                blk.moe._init_weights(std, resid_std)
            else:
                nn.init.normal_(blk.w_gate.weight, mean=0.0, std=std)
                nn.init.normal_(blk.w_up.weight, mean=0.0, std=std)
                nn.init.normal_(blk.w_down.weight, mean=0.0, std=resid_std)

        nn.init.ones_(self.final_norm.weight)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def update_load_balance_biases(self, eta: float) -> dict[str, float]:
        """Apply pooled aux-loss-free load balance bias update across all MoE core blocks."""
        if not self.cfg.uses_moe:
            return {}
        mins, maxs, ents = [], [], []
        for blk in self.core_blocks:
            s = blk.moe.apply_load_balance_update(eta)
            if s["load_max"] > 0.0:
                mins.append(s["load_min"])
                maxs.append(s["load_max"])
                ents.append(s["load_entropy_norm"])
        if not mins:
            return {}
        return {
            "expert_load_min": min(mins),
            "expert_load_max": max(maxs),
            "expert_load_entropy_norm": sum(ents) / len(ents),
        }

    def make_cache(
        self,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
        n_passes: int | None = None,
        kv_policy: Shrew16KVPolicy | None = None,
    ) -> Shrew16KVCache:
        return Shrew16KVCache(
            self.cfg,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            dtype=dtype,
            device=device,
            n_passes=n_passes,
            kv_policy=kv_policy,
        )

    def _run_dense_block(
        self,
        blk: TransformerBlock,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: Shrew16KVCache | None,
        bank_idx: int,
        start_pos: int,
    ) -> torch.Tensor:
        norm_b = self.kernels.backend_for("rmsnorm")
        rope_b = self.kernels.backend_for("rope")
        swiglu_b = self.kernels.backend_for("swiglu")

        z = blk.attn_norm(x, backend=norm_b)
        q, k, v = blk.project_qkv(z, cos, sin, rope_backend=rope_b)
        if cache is not None:
            k_all, v_all = cache.update(bank_idx, k, v, start_pos)
            attn_out = _causal_sdpa(q, k_all, v_all, start_pos=start_pos, is_cached=True)
        else:
            attn_out = _causal_sdpa(q, k, v, start_pos=0, is_cached=False)
        x = x + blk.attn_out_proj(attn_out)
        z_mlp = blk.mlp_norm(x, backend=norm_b)
        x = x + blk.mlp(z_mlp, swiglu_backend=swiglu_b)
        return x

    def _run_core_block(
        self,
        blk: Shrew16CoreBlock,
        x: torch.Tensor,
        e: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: Shrew16KVCache | None,
        bank_idx: int,
        start_pos: int,
        end_pos: int,
        reuse_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        read_cached_only: bool = False,
        frozen_idx: torch.Tensor | None = None,
        track_load: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, torch.Tensor | None]:
        norm_b = self.kernels.backend_for("rmsnorm")
        rope_b = self.kernels.backend_for("rope")
        swiglu_b = self.kernels.backend_for("swiglu")

        z_a = blk.attn_norm(x, backend=norm_b)
        saved_kv: tuple[torch.Tensor, torch.Tensor] | None = None
        if read_cached_only and cache is not None:
            q = blk.project_q(z_a, cos, sin, rope_backend=rope_b)
            k_all, v_all = cache.read(bank_idx, end_pos)
            attn_out = _causal_sdpa(q, k_all, v_all, start_pos=start_pos, is_cached=True)
        elif reuse_kv is not None:
            q = blk.project_q(z_a, cos, sin, rope_backend=rope_b)
            attn_out = _causal_sdpa(q, reuse_kv[0], reuse_kv[1], start_pos=0, is_cached=False)
        else:
            q, k, v = blk.project_qkv(z_a, cos, sin, rope_backend=rope_b)
            saved_kv = (k, v)
            if cache is not None:
                k_all, v_all = cache.update(bank_idx, k, v, start_pos)
                attn_out = _causal_sdpa(q, k_all, v_all, start_pos=start_pos, is_cached=True)
            else:
                attn_out = _causal_sdpa(q, k, v, start_pos=0, is_cached=False)

        x = x + blk.attn_out_proj(attn_out)
        z_m = blk.mlp_norm(x, backend=norm_b)
        idx_out: torch.Tensor | None = None
        if blk.uses_moe:
            decode_b = self.kernels.backend_for("micro_moe_decode")
            ffn_out, idx_out, _ = blk.moe(
                z_m,
                h_minus_e=(x - e),
                swiglu_backend=swiglu_b,
                decode_backend=decode_b,
                frozen_idx=frozen_idx,
                track_load=track_load,
            )
            x = x + ffn_out
        else:
            swiglu_fn = get_op("swiglu", swiglu_b)  # type: ignore[arg-type]
            x = x + blk.w_down(swiglu_fn(blk.w_gate(z_m), blk.w_up(z_m)))
        return x, saved_kv, idx_out

    def _run_one_loop_ckpt(
        self,
        x: torch.Tensor,
        e: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        track_load: bool,
    ) -> torch.Tensor:
        if self.anchor_gate is not None:
            x, _ = self.anchor_gate(x, e)
        for blk in self.core_blocks:
            x, _, _ = self._run_core_block(
                blk,
                x,
                e,
                cos,
                sin,
                cache=None,
                bank_idx=0,
                start_pos=0,
                end_pos=x.shape[1],
                track_load=track_load,
            )
        return x

    def _run_coda(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: Shrew16KVCache | None,
        bank_start: int,
        start_pos: int,
    ) -> torch.Tensor:
        bank_idx = bank_start
        for blk in self.coda_blocks:
            x = self._run_dense_block(blk, x, cos, sin, cache=cache, bank_idx=bank_idx, start_pos=start_pos)
            bank_idx += 1
        return self.final_norm(x, backend=self.kernels.backend_for("rmsnorm"))

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        n_passes: int | None = None,
        cache: Shrew16KVCache | None = None,
        kv_policy: Shrew16KVPolicy | None = None,
        aux_mid_pass: int | None = None,
        freeze_loop1_routing: bool = False,
        track_load_balance: bool = False,
        collect_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any] | None]:
        """Return (final_hidden, optional_mid_hidden, optional_diagnostics)."""
        _, t = input_ids.shape
        start_pos = 0 if cache is None else cache.seq_len
        end_pos = start_pos + t
        if end_pos > self.cfg.max_seq_len:
            raise ValueError(f"Sequence end_pos {end_pos} exceeds max_seq_len {self.cfg.max_seq_len}")

        if cache is not None:
            passes = cache.n_passes if n_passes is None else n_passes
            if passes != cache.n_passes:
                raise ValueError(f"Cache was allocated for n_passes={cache.n_passes}, got n_passes={passes}")
            policy = cache.kv_policy if kv_policy is None else kv_policy
            if policy != cache.kv_policy:
                raise ValueError(f"Cache kv_policy={cache.kv_policy} != requested kv_policy={policy}")
        else:
            passes = self.cfg.default_eval_passes if n_passes is None else n_passes
            policy = self.cfg.kv_policy if kv_policy is None else kv_policy

        if self.cfg.mode == "ctrl_dense_1pass":
            passes = 1
        if passes < 1:
            raise ValueError(f"n_passes must be >= 1, got {passes}")

        cos = self.rope_cos[:, :, start_pos:end_pos, :]
        sin = self.rope_sin[:, :, start_pos:end_pos, :]

        x = self.tok_emb(input_ids)
        bank_idx = 0
        for blk in self.prelude_blocks:
            x = self._run_dense_block(blk, x, cos, sin, cache=cache, bank_idx=bank_idx, start_pos=start_pos)
            bank_idx += 1

        e = x  # Frozen prelude anchor representation
        core_bank_base = bank_idx
        use_ckpt = (
            self.cfg.grad_checkpoint_loops
            and self.training
            and cache is None
            and policy == "per_loop"
            and not freeze_loop1_routing
            and not collect_diagnostics
        )

        diag: dict[str, Any] | None = None
        if collect_diagnostics:
            diag = {
                "n_passes": passes,
                "kv_policy": policy,
                "pass_rms": [],
                "anchor_gamma_mean": [],
                "anchor_gamma_std": [],
            }

        loop0_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.core_blocks)
        loop1_route_indices: list[torch.Tensor | None] = [None] * len(self.core_blocks)
        prev_route_indices: list[torch.Tensor | None] = [None] * len(self.core_blocks)
        switch_set_hits = 0
        switch_top1_hits = 0
        switch_total = 0
        depth_hist: list[list[float]] = []

        mid_hidden: torch.Tensor | None = None
        h_prev: torch.Tensor | None = None

        for p_idx in range(passes):
            if use_ckpt:
                x = grad_checkpoint(self._run_one_loop_ckpt, x, e, cos, sin, track_load_balance, use_reentrant=False)
            else:
                if self.anchor_gate is not None:
                    x, gamma = self.anchor_gate(x, e)
                    if diag is not None:
                        gf = gamma.detach().float()
                        diag["anchor_gamma_mean"].append(float(gf.mean().item()))
                        diag["anchor_gamma_std"].append(float(gf.std().item()))

                pass_counts = (
                    torch.zeros(self.cfg.n_routed_experts, dtype=torch.float32, device=x.device)
                    if (diag is not None and self.cfg.uses_moe)
                    else None
                )
                for c_idx, blk in enumerate(self.core_blocks):
                    if policy == "loop1_shared":
                        c_bank = core_bank_base + c_idx
                        read_only = (cache is not None) and (p_idx >= 1)
                        reuse_kv = loop0_kvs[c_idx] if (cache is None and p_idx >= 1) else None
                    else:
                        c_bank = core_bank_base + p_idx * len(self.core_blocks) + c_idx
                        read_only = False
                        reuse_kv = None

                    frozen = loop1_route_indices[c_idx] if (freeze_loop1_routing and p_idx >= 1) else None
                    x, saved_kv, idx_out = self._run_core_block(
                        blk,
                        x,
                        e,
                        cos,
                        sin,
                        cache=cache,
                        bank_idx=c_bank,
                        start_pos=start_pos,
                        end_pos=end_pos,
                        reuse_kv=reuse_kv,
                        read_cached_only=read_only,
                        frozen_idx=frozen,
                        track_load=track_load_balance,
                    )
                    if p_idx == 0 and saved_kv is not None:
                        loop0_kvs[c_idx] = saved_kv
                    if idx_out is not None:
                        if p_idx == 0:
                            loop1_route_indices[c_idx] = idx_out.detach()
                        if diag is not None:
                            if pass_counts is not None:
                                pass_counts.add_(
                                    torch.bincount(
                                        idx_out.detach().reshape(-1), minlength=self.cfg.n_routed_experts
                                    ).float()
                                )
                            if prev_route_indices[c_idx] is not None:
                                prev_s = prev_route_indices[c_idx].sort(dim=-1).values
                                curr_s = idx_out.detach().sort(dim=-1).values
                                switch_set_hits += int((prev_s != curr_s).any(dim=-1).sum().item())
                                switch_top1_hits += int((prev_route_indices[c_idx][..., 0] != idx_out.detach()[..., 0]).sum().item())
                                switch_total += int(idx_out.shape[0] * idx_out.shape[1])
                            prev_route_indices[c_idx] = idx_out.detach()

                if pass_counts is not None:
                    tot = max(1.0, float(pass_counts.sum().item()))
                    depth_hist.append((pass_counts / tot).cpu().tolist())

            if aux_mid_pass is not None and (p_idx + 1) == aux_mid_pass and cache is None:
                mid_hidden = self._run_coda(x, cos, sin, cache=None, bank_start=0, start_pos=0)

            if diag is not None:
                diag["pass_rms"].append(tensor_rms(x))
                if p_idx == passes - 2:
                    h_prev = x.detach().float()
                elif p_idx == passes - 1 and h_prev is not None:
                    h_last = x.detach().float()
                    diff = h_last - h_prev
                    denom = max(1e-8, float(h_prev.pow(2).mean().sqrt().item()))
                    diag["p_last_rel_delta"] = float(diff.pow(2).mean().sqrt().item()) / denom
                    cos_sim = F.cosine_similarity(
                        h_prev.reshape(-1, h_last.shape[-1]),
                        h_last.reshape(-1, h_last.shape[-1]),
                        dim=-1,
                    )
                    diag["p_last_cosine"] = float(cos_sim.mean().item())

        coda_bank_base = (
            core_bank_base + len(self.core_blocks)
            if (policy == "loop1_shared" or self.cfg.mode == "ctrl_dense_1pass")
            else core_bank_base + passes * len(self.core_blocks)
        )
        final_hidden = self._run_coda(x, cos, sin, cache=cache, bank_start=coda_bank_base, start_pos=start_pos)

        if diag is not None and self.cfg.uses_moe:
            if switch_total > 0:
                diag["expert_switch_rate"] = switch_set_hits / float(switch_total)
                diag["expert_switch_top1_rate"] = switch_top1_hits / float(switch_total)
            if depth_hist:
                diag["depth_expert_hist"] = depth_hist
                pooled = torch.tensor(depth_hist, dtype=torch.float32).mean(dim=0)
                probs = pooled.clamp(min=1e-12)
                diag["expert_load_min"] = float(pooled.min().item())
                diag["expert_load_max"] = float(pooled.max().item())
                diag["expert_load_entropy_norm"] = float(-(probs * probs.log()).sum().item()) / math.log(
                    float(self.cfg.n_routed_experts)
                )

        if cache is not None:
            cache.seq_len = end_pos
        return final_hidden, mid_hidden, diag

    def _compute_ce(self, hidden: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor]:
        ce_backend = self.kernels.backend_for("cross_entropy")
        if ce_backend == "torch":
            ce_fn = get_op("cross_entropy", "torch")
            return None, ce_fn(hidden, self.tok_emb.weight, targets)
        logits = F.linear(hidden, self.tok_emb.weight)
        ce_fn = get_op("cross_entropy", ce_backend)
        return logits, ce_fn(logits, targets)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        n_passes: int | None = None,
        cache: Shrew16KVCache | None = None,
        kv_policy: Shrew16KVPolicy | None = None,
        aux_mid_pass: int | None = None,
        aux_mid_weight: float = 0.15,
        freeze_loop1_routing: bool = False,
        track_load_balance: bool = False,
        collect_diagnostics: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any] | None]:
        hidden, mid_hidden, diag = self.forward_hidden(
            input_ids,
            n_passes=n_passes,
            cache=cache,
            kv_policy=kv_policy,
            aux_mid_pass=aux_mid_pass,
            freeze_loop1_routing=freeze_loop1_routing,
            track_load_balance=track_load_balance,
            collect_diagnostics=collect_diagnostics,
        )
        if targets is not None:
            logits, loss_final = self._compute_ce(hidden, targets)
            if mid_hidden is not None and aux_mid_weight > 0.0:
                _, loss_mid = self._compute_ce(mid_hidden, targets)
                loss = (1.0 - aux_mid_weight) * loss_final + aux_mid_weight * loss_mid
                if diag is not None:
                    diag["loss_final"] = float(loss_final.detach().item())
                    diag["loss_mid"] = float(loss_mid.detach().item())
                return logits, loss, diag
            return logits, loss_final, diag

        logits = F.linear(hidden, self.tok_emb.weight)
        return logits, None, diag

    def param_groups(self, weight_decay: float) -> list[dict[str, Any]]:
        """Apply weight decay to 2D+ matrices (including 3D routed expert weights); exclude embeddings, norms, biases."""
        decay: list[nn.Parameter] = []
        no_decay: list[nn.Parameter] = []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or "norm" in name or "tok_emb" in name or name.endswith(".bias"):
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
        if self.cfg.mode == "ctrl_dense_1pass":
            return {"pass1": {"n_passes": 1}}
        ablations: dict[str, dict[str, Any]] = {
            "pass1": {"n_passes": 1},
            "pass2": {"n_passes": 2},
            "pass4": {"n_passes": 4},
            "pass6": {"n_passes": 6},
            "pass8": {"n_passes": 8},
            "pass12": {"n_passes": 12},
        }
        if self.cfg.uses_moe:
            ablations["pass6_frozen_loop1_route"] = {"n_passes": 6, "freeze_loop1_routing": True}
        return ablations
