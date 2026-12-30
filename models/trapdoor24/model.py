"""Trapdoor Spider (`trapdoor24` / TrapdoorSpider-24M) PyTorch model implementation.

2-Stage Deep-Burrow Looped Micro-MoE:
  1. Above Ground (`Prelude` + `DenseSyncCore` x `R_sync=4`): fast dense causal self-attention
     with 50% Partial RoPE, per-head QK-RMSNorm, and bounded convex prelude anchor.
  2. Trapdoor Memory Latch (once after `R_sync`): dedicated `W_k_latch, W_v_latch` projecting
     `RMSNorm_mem(h_sync)` into Burrow's own associative KV subspace -> O(1) burrow KV cache!
  3. Underground Burrow (`BurrowMoECore` x `R_burrow`): sub-layer lane-aware 4-lane mHC
     (12-step FP32 Sinkhorn doubly-stochastic mixing + asymmetric symmetry-breaking init),
     read-only associative cross-attention into `(K_mem, V_mem)`, and 1 shared + 32 routed
     delta-conditioned SwiGLU micro-experts (Blackwell `F.grouped_mm`).
  4. Trapdoor Readout & Token-Wise Coda: per-lane self-scoring readout + dense SwiGLU (no Coda
     attention) -> bit-for-bit exact asymmetric inference (`R_burrow=0` on prompt, `R_burrow=B`
     on answer-strike tokens!).
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from models.trapdoor24.config import Trapdoor24ModelConfig
import models.trapdoor24.kernels  # noqa: F401  (registers trapdoor24 ops & lazy custom CUDA kernels)
from shared.blocks import (
    RMSNorm,
    apply_partial_rope_single,
    build_intra_doc_block_mask,
    build_intra_doc_dense_mask,
    build_rope_cache,
    compute_doc_ids,
    intra_doc_sdpa,
)
from shared.kernels.registry import KernelConfig, get_op


def parameter_free_rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    denom = torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf / denom).to(x.dtype)


def sinkhorn_knopp(logits: torch.Tensor, iters: int = 12) -> torch.Tensor:
    """Stabilized FP32 Sinkhorn-Knopp projecting `[..., K, K]` onto the Birkhoff polytope."""
    x = logits.float()
    x = x - x.amax(dim=(-2, -1), keepdim=True)
    p = torch.exp(x)
    for _ in range(iters):
        p = p / (p.sum(dim=-1, keepdim=True) + 1e-8)
        p = p / (p.sum(dim=-2, keepdim=True) + 1e-8)
    return p


class PerHeadRMSNorm(nn.Module):
    """Per-head RMSNorm `[head_dim]` applied to Q or K tensors `[B, H, T, D]`."""

    def __init__(self, head_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(head_dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv * self.weight.float()).to(x.dtype)


class ConvexAnchorGate(nn.Module):
    """Bounded per-channel convex anchor `gamma in (0, 1)^d` for Sync Core (and single-lane control)."""

    def __init__(self, d_model: int, bottleneck: int, init_bias: float, rmsnorm_eps: float = 1e-6) -> None:
        super().__init__()
        self.rmsnorm_eps = rmsnorm_eps
        self.w_down = nn.Linear(2 * d_model, bottleneck, bias=False)
        self.w_up = nn.Linear(bottleneck, d_model, bias=True)
        nn.init.normal_(self.w_down.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.w_up.weight)
        nn.init.constant_(self.w_up.bias, init_bias)

    def forward(self, h: torch.Tensor, anchor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        uh = parameter_free_rms(h, self.rmsnorm_eps)
        ua = parameter_free_rms(anchor, self.rmsnorm_eps)
        gate_in = torch.cat((uh, ua), dim=-1)
        gamma = torch.sigmoid(self.w_up(F.silu(self.w_down(gate_in))).float())
        out = ((1.0 - gamma) * h.float() + gamma * anchor.float()).to(h.dtype)
        return out, gamma


class DensePartialRoPEBlock(nn.Module):
    """Bias-free GQA + 50% Partial RoPE + QK-RMSNorm + SwiGLU dense block (Prelude, Sync Core, 1-Pass Ctrl)."""

    def __init__(self, cfg: Trapdoor24ModelConfig, d_ff: int) -> None:
        super().__init__()
        self.n_q_heads = cfg.n_q_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.rotary_dim = cfg.rotary_dim
        kv_dim = cfg.kv_dim

        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wk = nn.Linear(cfg.d_model, kv_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, kv_dim, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.q_norm = PerHeadRMSNorm(cfg.head_dim, eps=cfg.rmsnorm_eps)
        self.k_norm = PerHeadRMSNorm(cfg.head_dim, eps=cfg.rmsnorm_eps)

        self.mlp_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.w_gate = nn.Linear(cfg.d_model, d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, cfg.d_model, bias=False)

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        rmsnorm_backend: str,
        swiglu_backend: str,
        block_mask: Any = None,
        dense_mask: torch.Tensor | None = None,
        cache: Trapdoor24KVCache | None = None,
        bank_idx: int = 0,
        start_pos: int = 0,
    ) -> torch.Tensor:
        b, t, _ = h.shape
        z = self.attn_norm(h, rmsnorm_backend)
        q = self.wq(z).view(b, t, self.n_q_heads, self.head_dim).transpose(1, 2)
        k = self.wk(z).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(z).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_partial_rope_single(self.q_norm(q), cos, sin, self.rotary_dim)
        k = apply_partial_rope_single(self.k_norm(k), cos, sin, self.rotary_dim)

        if cache is not None:
            k_full, v_full = cache.update(bank_idx, k, v, start_pos)
            attn_out = _cached_causal_sdpa(q, k_full, v_full, start_pos, dense_mask=dense_mask)
        else:
            attn_out = intra_doc_sdpa(q, k, v, block_mask=block_mask, dense_mask=dense_mask, is_causal=True)

        h = h + self.wo(attn_out.transpose(1, 2).contiguous().view(b, t, self.n_q_heads * self.head_dim))
        zm = self.mlp_norm(h, rmsnorm_backend)
        swiglu_fn = get_op("swiglu", swiglu_backend)  # type: ignore[arg-type]
        h = h + self.w_down(swiglu_fn(self.w_gate(zm), self.w_up(zm)))
        return h


class TrapdoorMemoryLatch(nn.Module):
    """Dedicated associative-memory projection (K_mem, V_mem) latched once after Sync."""

    def __init__(self, cfg: Trapdoor24ModelConfig) -> None:
        super().__init__()
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.rotary_dim = cfg.rotary_dim
        self.norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.wk = nn.Linear(cfg.d_model, cfg.kv_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.kv_dim, bias=False)
        self.k_norm = PerHeadRMSNorm(cfg.head_dim, eps=cfg.rmsnorm_eps)

    def forward(
        self,
        h_sync: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        rmsnorm_backend: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, _ = h_sync.shape
        z = self.norm(h_sync, rmsnorm_backend)
        k = self.wk(z).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(z).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        k = apply_partial_rope_single(self.k_norm(k), cos, sin, self.rotary_dim)
        return k, v


class SubLayerLaneMHC(nn.Module):
    """Sub-layer lane-aware 4-lane Manifold-Constrained Hyper-Connection controller (FP32 Sinkhorn)."""

    def __init__(self, cfg: Trapdoor24ModelConfig) -> None:
        super().__init__()
        self.k_lanes = cfg.k_lanes
        self.sinkhorn_iters = cfg.sinkhorn_iters
        self.rmsnorm_eps = cfg.rmsnorm_eps
        k = cfg.k_lanes
        mhc_out = k * k + 5 * k  # M(K*K), alpha_a(K), beta_a(K), alpha_m(K), beta_m(K), gamma(K)

        self.w_sig = nn.Linear(cfg.d_model, cfg.mhc_sig_dim, bias=False)
        self.w_delta = nn.Linear(cfg.d_model, cfg.mhc_delta_dim, bias=False)
        self.w_h = nn.Linear(k * cfg.mhc_sig_dim + cfg.mhc_delta_dim, cfg.mhc_hidden_dim, bias=False)
        self.w_out = nn.Linear(cfg.mhc_hidden_dim, mhc_out, bias=True)

        nn.init.normal_(self.w_sig.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_delta.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_h.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.w_out.weight)
        self._init_asymmetric_biases()

    def _init_asymmetric_biases(self) -> None:
        k = self.k_lanes
        eye = torch.eye(k)
        shift = torch.roll(eye, shifts=1, dims=0)
        b_m = (3.0 * eye + 0.4 * shift).reshape(-1)
        if k == 4:
            b_aa = torch.tensor([0.6, 0.2, -0.2, -0.6])
            b_ba = torch.tensor([-0.2, 0.8, 0.4, -0.4])
            b_am = torch.tensor([-0.2, 0.6, 0.4, -0.2])
            b_bm = torch.tensor([0.2, 0.4, 0.8, 1.0])
            b_g = torch.tensor([-2.2, -3.5, -3.5, -4.0])
        else:
            lin = torch.linspace(0.5, -0.5, k)
            b_aa = lin
            b_ba = -lin + 0.3
            b_am = -lin
            b_bm = torch.linspace(0.3, 1.0, k)
            b_g = torch.linspace(-2.2, -4.0, k)
        bias = torch.cat((b_m, b_aa, b_ba, b_am, b_bm, b_g), dim=0)
        with torch.no_grad():
            self.w_out.bias.copy_(bias)

    def forward(
        self,
        lanes: torch.Tensor,
        h_sync: torch.Tensor,
        *,
        collapse_lanes: bool = False,
        sinkhorn_backend: str = "torch",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(M[B,T,K,K], alpha_a, beta_a, alpha_m, beta_m, gamma)` in FP32."""
        b, t, k, _ = lanes.shape
        if collapse_lanes:
            uniform_m = torch.full((b, t, k, k), 1.0 / k, dtype=torch.float32, device=lanes.device)
            uniform_a = torch.full((b, t, k), 1.0 / k, dtype=torch.float32, device=lanes.device)
            ones_b = torch.full((b, t, k), 0.65, dtype=torch.float32, device=lanes.device)
            low_g = torch.full((b, t, k), 0.05, dtype=torch.float32, device=lanes.device)
            return uniform_m, uniform_a, ones_b, uniform_a, ones_b, low_g

        sig = self.w_sig(parameter_free_rms(lanes, self.rmsnorm_eps)).reshape(b, t, k * self.w_sig.out_features)
        h_bar = lanes.mean(dim=-2)
        d_feat = self.w_delta(parameter_free_rms(h_bar - h_sync, self.rmsnorm_eps))
        raw = self.w_out(F.silu(self.w_h(torch.cat((sig, d_feat), dim=-1)))).float()

        m_log, aa_log, ba_log, am_log, bm_log, g_log = torch.split(raw, [k * k, k, k, k, k, k], dim=-1)
        sinkhorn_fn = get_op("trapdoor_sinkhorn", sinkhorn_backend)  # type: ignore[arg-type]
        m_mat = sinkhorn_fn(m_log.view(b, t, k, k), self.sinkhorn_iters)
        alpha_a = F.softmax(aa_log, dim=-1)
        beta_a = torch.sigmoid(ba_log)
        alpha_m = F.softmax(am_log, dim=-1)
        beta_m = torch.sigmoid(bm_log)
        gamma = torch.sigmoid(g_log)
        return m_mat, alpha_a, beta_a, alpha_m, beta_m, gamma


class RoutedExpertBank(nn.Module):
    """SwiGLU experts with an optional shared branch and one sort for both projections."""

    def __init__(self, cfg: Trapdoor24ModelConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.d_expert = cfg.d_expert
        self.n_routed_experts = cfg.n_routed_experts
        self.n_shared_experts = cfg.n_shared_experts
        self.top_k = cfg.top_k
        self.rmsnorm_eps = cfg.rmsnorm_eps
        self.load_balance_clamp = cfg.load_balance_clamp

        self.router = nn.Linear(2 * cfg.d_model, cfg.n_routed_experts, bias=False)
        if self.n_shared_experts:
            self.shared_w_gate = nn.Linear(cfg.d_model, cfg.d_expert * cfg.n_shared_experts, bias=False)
            self.shared_w_up = nn.Linear(cfg.d_model, cfg.d_expert * cfg.n_shared_experts, bias=False)
            self.shared_w_down = nn.Linear(cfg.d_expert * cfg.n_shared_experts, cfg.d_model, bias=False)

        self.w_gate = nn.Parameter(torch.empty(cfg.n_routed_experts, cfg.d_expert, cfg.d_model))
        self.w_up = nn.Parameter(torch.empty(cfg.n_routed_experts, cfg.d_expert, cfg.d_model))
        self.w_down = nn.Parameter(torch.empty(cfg.n_routed_experts, cfg.d_model, cfg.d_expert))

        self.register_buffer("load_balance_bias", torch.zeros(cfg.n_routed_experts, dtype=torch.float32))
        self.register_buffer("_load_counts", torch.zeros(cfg.n_routed_experts, dtype=torch.float32), persistent=False)
        self.register_buffer("_load_total", torch.zeros((), dtype=torch.float32), persistent=False)
        self._cached_grouped_w: tuple[torch.dtype, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] | None = None

        self.reset_parameters(cfg.init_std, cfg.residual_init_std)

    def reset_parameters(self, init_std: float, resid_std: float) -> None:
        nn.init.normal_(self.router.weight, mean=0.0, std=init_std)
        if self.n_shared_experts:
            nn.init.normal_(self.shared_w_gate.weight, mean=0.0, std=init_std)
            nn.init.normal_(self.shared_w_up.weight, mean=0.0, std=init_std)
            nn.init.normal_(self.shared_w_down.weight, mean=0.0, std=resid_std)
        nn.init.normal_(self.w_gate, mean=0.0, std=init_std)
        nn.init.normal_(self.w_up, mean=0.0, std=init_std)
        nn.init.normal_(self.w_down, mean=0.0, std=resid_std)

    @torch.no_grad()
    def reset_load_stats(self) -> None:
        self._load_counts.zero_()
        self._load_total.zero_()

    @torch.no_grad()
    def update_load_balance_bias(
        self, eta: float, *, zero_center: bool = False
    ) -> dict[str, float]:
        total = float(self._load_total.item())
        bias = self.load_balance_bias.detach().float()
        clamp = float(self.load_balance_clamp)
        if total <= 0.0:
            return {
                "load_entropy": 1.0,
                "load_min": 0.0,
                "load_max": 0.0,
                "rel_load_max": 0.0,
                "bias_mean": float(bias.mean().item()),
                "bias_std": float(bias.std(unbiased=False).item()),
                "bias_clamp_frac": float((bias.abs() >= clamp - 1e-6).float().mean().item()),
            }
        fracs = (self._load_counts / total).to(torch.float32)
        target = 1.0 / float(self.n_routed_experts)
        if eta > 0.0:
            delta = float(eta) * torch.sign(target - fracs)
            self.load_balance_bias.add_(delta).clamp_(-self.load_balance_clamp, self.load_balance_clamp)
            if zero_center:
                self.load_balance_bias.sub_(self.load_balance_bias.mean())
        probs = fracs.clamp_min(1e-12)
        entropy = float(-(probs * probs.log()).sum().item() / torch.log(torch.tensor(float(self.n_routed_experts))).item())
        bias = self.load_balance_bias.detach().float()
        load_max = float(fracs.max().item())
        stats = {
            "load_entropy": entropy,
            "load_min": float(fracs.min().item()),
            "load_max": load_max,
            "rel_load_max": float(self.n_routed_experts) * load_max,
            "bias_mean": float(bias.mean().item()),
            "bias_std": float(bias.std(unbiased=False).item()),
            "bias_clamp_frac": float((bias.abs() >= clamp - 1e-6).float().mean().item()),
        }
        self.reset_load_stats()
        return stats

    def route(self, features: torch.Tensor, frozen_idx: torch.Tensor | None = None):
        logits = self.router(features).float()
        idx = frozen_idx
        if idx is None:
            idx = torch.topk(logits + self.load_balance_bias, k=self.top_k, dim=-1).indices
        # Balancing affects selection only. Frozen IDs still get fresh, differentiable weights.
        return idx, F.softmax(logits.gather(-1, idx), dim=-1)

    @torch.no_grad()
    def record_load(self, idx: torch.Tensor, active_mask: torch.Tensor | None = None) -> None:
        if active_mask is None:
            votes = torch.ones_like(idx, dtype=self._load_counts.dtype)
        else:
            votes = active_mask.to(self._load_counts.dtype).unsqueeze(-1).expand_as(idx)
        self._load_counts.scatter_add_(0, idx.reshape(-1), votes.reshape(-1))
        self._load_total.add_(votes.sum())

    @contextmanager
    def grouped_weight_cache(self, dtype: torch.dtype | None, *, fuse_gate_up: bool = True):
        """Hoist FP32->BF16/FP16 expert weight casts and transposes once per forward pass."""
        if dtype not in (torch.bfloat16, torch.float16) or not self.w_down.is_cuda:
            yield
            return
        prev = self._cached_grouped_w
        w_d_t = self.w_down.to(dtype).transpose(-2, -1)
        if fuse_gate_up:
            w_gu_t = torch.cat((self.w_gate, self.w_up), dim=1).to(dtype).transpose(-2, -1)
            self._cached_grouped_w = (dtype, w_d_t, w_gu_t, None, None)
        else:
            w_g_t = self.w_gate.to(dtype).transpose(-2, -1)
            w_u_t = self.w_up.to(dtype).transpose(-2, -1)
            self._cached_grouped_w = (dtype, w_d_t, None, w_g_t, w_u_t)
        try:
            yield
        finally:
            self._cached_grouped_w = prev

    def _resolve_grouped_weights(
        self, mm_dtype: torch.dtype, *, has_up_flat: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        cached = self._cached_grouped_w
        if cached is not None and cached[0] == mm_dtype:
            _, w_d_t, w_gu_t, w_g_t, w_u_t = cached
            if not has_up_flat and w_gu_t is not None:
                return w_d_t, w_gu_t, None, None
            if has_up_flat and w_g_t is not None and w_u_t is not None:
                return w_d_t, None, w_g_t, w_u_t
        w_d_t = self.w_down.to(mm_dtype).transpose(-2, -1)
        if not has_up_flat:
            w_gu_t = torch.cat((self.w_gate, self.w_up), dim=1).to(mm_dtype).transpose(-2, -1)
            return w_d_t, w_gu_t, None, None
        return (
            w_d_t,
            None,
            self.w_gate.to(mm_dtype).transpose(-2, -1),
            self.w_up.to(mm_dtype).transpose(-2, -1),
        )

    def _dispatch_routed(
        self,
        z_flat: torch.Tensor,
        idx: torch.Tensor,
        weights: torch.Tensor,
        swiglu_backend: str,
        *,
        up_flat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n_tok, _ = z_flat.shape
        k = idx.shape[1]
        swiglu_fn = get_op("swiglu", swiglu_backend)  # type: ignore[arg-type]

        if n_tok <= 8:
            sel = idx.reshape(-1)
            z_k = z_flat.repeat_interleave(k, dim=0).unsqueeze(-1)
            g_k = torch.bmm(self.w_gate[sel].to(z_flat.dtype), z_k).squeeze(-1)
            up_k = z_k if up_flat is None else up_flat.repeat_interleave(k, dim=0).unsqueeze(-1)
            u_k = torch.bmm(self.w_up[sel].to(z_flat.dtype), up_k).squeeze(-1)
            act_k = swiglu_fn(g_k, u_k)
            out_k = torch.bmm(self.w_down[sel].to(z_flat.dtype), act_k.unsqueeze(-1)).squeeze(-1)
            out_k = out_k.view(n_tok, k, -1)
            return (out_k * weights.unsqueeze(-1).to(out_k.dtype)).sum(dim=1)

        flat_idx = idx.reshape(-1)
        flat_w = weights.reshape(-1, 1).to(z_flat.dtype)

        order = torch.argsort(flat_idx)
        sorted_exp = flat_idx[order]
        sorted_tok = torch.div(order, k, rounding_mode="floor")
        sorted_w = flat_w[order]
        sorted_z = z_flat.index_select(0, sorted_tok).contiguous()
        sorted_up = sorted_z if up_flat is None else up_flat.index_select(0, sorted_tok)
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
            w_d_t, w_gu_t, w_g_t, w_u_t = self._resolve_grouped_weights(
                mm_dtype, has_up_flat=(up_flat is not None)
            )
            if w_gu_t is not None:
                g_all, u_all = F.grouped_mm(z_mm, w_gu_t, offs=offs).chunk(2, dim=-1)
            else:
                assert w_g_t is not None and w_u_t is not None
                g_all = F.grouped_mm(z_mm, w_g_t, offs=offs)
                u_all = F.grouped_mm(sorted_up.to(mm_dtype), w_u_t, offs=offs)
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
                u_c = F.linear(sorted_up[offset : offset + cnt], self.w_up[e_id].to(z_c.dtype))
                act_c = swiglu_fn(g_c, u_c)
                out_chunks.append(F.linear(act_c, self.w_down[e_id].to(act_c.dtype)))
                offset += cnt
            sorted_out = torch.cat(out_chunks, dim=0)

        y_rt = torch.zeros_like(z_flat)
        return y_rt.index_add(0, sorted_tok, sorted_out * sorted_w)


class BurrowMicroMoEFFN(RoutedExpertBank):
    """Delta-conditioned Gear A with a shared expert and single-input routed experts."""

    def forward(
        self,
        z_m: torch.Tensor,
        delta_vec: torch.Tensor,
        *,
        swiglu_backend: str = "torch",
        moe_decode_backend: str = "torch",
        frozen_idx: torch.Tensor | None = None,
        track_load: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, d = z_m.shape
        delta = parameter_free_rms(delta_vec, self.rmsnorm_eps)
        idx, weights = self.route(torch.cat((z_m, delta), dim=-1), frozen_idx)
        if track_load:
            self.record_load(idx)

        # The fused decoder reads exactly two routed IDs per token.
        if b * t <= 8 and moe_decode_backend != "torch" and self.n_shared_experts == 1 and self.top_k == 2:
            moe_fn = get_op("trapdoor_moe_decode", moe_decode_backend)  # type: ignore[arg-type]
            y_all = moe_fn(
                z_m.reshape(b * t, d),
                idx.reshape(b * t, self.top_k),
                weights.reshape(b * t, self.top_k),
                self.shared_w_gate.weight,
                self.shared_w_up.weight,
                self.shared_w_down.weight,
                self.w_gate,
                self.w_up,
                self.w_down,
            )
            return y_all.view(b, t, d), idx

        swiglu_fn = get_op("swiglu", swiglu_backend)  # type: ignore[arg-type]
        y_shared = self.shared_w_down(swiglu_fn(self.shared_w_gate(z_m), self.shared_w_up(z_m)))
        y_routed = self._dispatch_routed(
            z_m.reshape(b * t, d), idx.reshape(b * t, self.top_k), weights.reshape(b * t, self.top_k), swiglu_backend
        ).view(b, t, d)
        return y_shared + y_routed, idx


class PrivateBurrowSlots(nn.Module):
    """Per-token private addressable KV scratchpad slots (read-only or delta-rule writable).

    Strictly token-private (`[B, T, H_s, S, D_sh]`): slots at position `t` never interact with
    any other position `j != t`, preserving packed-doc isolation and exact asymmetric prefill.
    """

    def __init__(self, cfg: Trapdoor24ModelConfig) -> None:
        super().__init__()
        assert cfg.slot_mode in ("readonly", "writable")
        self.writable = cfg.slot_mode == "writable"
        self.n_slots = cfg.n_slots
        self.n_heads = cfg.n_slot_heads
        self.head_dim = cfg.slot_head_dim
        self.slot_dim = cfg.slot_dim
        self.scale = self.head_dim ** -0.5

        # Factored per-token slot initializer from h_sync
        self.init_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.w_init_down = nn.Linear(cfg.d_model, cfg.slot_init_rank, bias=False)
        self.w_k_init_up = nn.Linear(cfg.slot_init_rank, cfg.n_slots * self.slot_dim, bias=False)
        self.w_v_init_up = nn.Linear(cfg.slot_init_rank, cfg.n_slots * self.slot_dim, bias=False)
        self.p_slot_k = nn.Parameter(torch.empty(cfg.n_slots, self.slot_dim))
        self.p_slot_v = nn.Parameter(torch.empty(cfg.n_slots, self.slot_dim))
        self.k_slot_norm = PerHeadRMSNorm(self.head_dim, eps=cfg.rmsnorm_eps)

        # Per-step read path (zero-init output -> exact warm start from pretrained Trapdoor24!)
        self.w_q = nn.Linear(cfg.d_model, self.slot_dim, bias=False)
        self.q_norm = PerHeadRMSNorm(self.head_dim, eps=cfg.rmsnorm_eps)
        self.w_o = nn.Linear(self.slot_dim, cfg.d_model, bias=False)

        # Per-step delta-rule writeback (only when writable)
        if self.writable:
            self.write_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
            self.w_k_write = nn.Linear(cfg.d_model, self.slot_dim, bias=False)
            self.k_write_norm = PerHeadRMSNorm(self.head_dim, eps=cfg.rmsnorm_eps)
            self.w_v_write = nn.Linear(cfg.d_model, self.slot_dim, bias=False)
            self.w_beta_write = nn.Linear(cfg.d_model, self.n_heads, bias=True)
        else:
            self.write_norm = None
            self.w_k_write = None
            self.k_write_norm = None
            self.w_v_write = None
            self.w_beta_write = None

        self.reset_parameters(cfg.init_std)

    def reset_parameters(self, init_std: float) -> None:
        nn.init.normal_(self.w_init_down.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_k_init_up.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_v_init_up.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.p_slot_k, mean=0.0, std=0.1)
        nn.init.normal_(self.p_slot_v, mean=0.0, std=0.02)
        nn.init.normal_(self.w_q.weight, mean=0.0, std=init_std)
        nn.init.zeros_(self.w_o.weight)
        if self.writable:
            assert self.w_k_write is not None and self.w_v_write is not None and self.w_beta_write is not None
            nn.init.normal_(self.w_k_write.weight, mean=0.0, std=init_std)
            nn.init.normal_(self.w_v_write.weight, mean=0.0, std=init_std)
            nn.init.normal_(self.w_beta_write.weight, mean=0.0, std=init_std)
            nn.init.constant_(self.w_beta_write.bias, -1.0)

    def init_slots(self, h_sync: torch.Tensor, *, rmsnorm_backend: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Initialize per-token `(k_slot, v_slot)` of shape `[B, T, H_s, S, D_sh]` in FP32."""
        b, t, _ = h_sync.shape
        z = self.init_norm(h_sync, rmsnorm_backend)
        h_r = self.w_init_down(z)
        k_raw = self.w_k_init_up(h_r).view(b, t, self.n_slots, self.slot_dim) + self.p_slot_k.to(h_r.dtype).view(
            1, 1, self.n_slots, self.slot_dim
        )
        v_raw = self.w_v_init_up(h_r).view(b, t, self.n_slots, self.slot_dim) + self.p_slot_v.to(h_r.dtype).view(
            1, 1, self.n_slots, self.slot_dim
        )
        k_slot = k_raw.view(b, t, self.n_slots, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4).contiguous()
        k_slot = self.k_slot_norm(k_slot).float()
        v_slot = v_raw.view(b, t, self.n_slots, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4).contiguous().float()
        return k_slot, v_slot

    def read(self, z_a: torch.Tensor, k_slot: torch.Tensor, v_slot: torch.Tensor) -> torch.Tensor:
        """Read from token's own `S` slots and return `[B, T, D]` residual."""
        b, t, _ = z_a.shape
        q = self.w_q(z_a).view(b, t, self.n_heads, 1, self.head_dim)
        q = self.q_norm(q).float()
        scores = torch.matmul(q, k_slot.transpose(-2, -1)) * self.scale  # [B, T, H_s, 1, S]
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v_slot).squeeze(-2).reshape(b, t, self.slot_dim).to(z_a.dtype)
        return self.w_o(out)

    def write(
        self,
        u_w: torch.Tensor,
        k_slot: torch.Tensor,
        v_slot: torch.Tensor,
        *,
        rmsnorm_backend: str,
    ) -> torch.Tensor:
        """Rank-1 non-expansive DeltaNet writeback to token's own `v_slot` in FP32."""
        if not self.writable:
            return v_slot
        assert (
            self.write_norm is not None
            and self.w_k_write is not None
            and self.k_write_norm is not None
            and self.w_v_write is not None
            and self.w_beta_write is not None
        )
        b, t, _ = u_w.shape
        z_w = self.write_norm(u_w, rmsnorm_backend)
        k_w = self.k_write_norm(self.w_k_write(z_w).view(b, t, self.n_heads, 1, self.head_dim)).float()
        v_w = self.w_v_write(z_w).view(b, t, self.n_heads, 1, self.head_dim).float()
        beta = torch.sigmoid(self.w_beta_write(z_w).float()).view(b, t, self.n_heads, 1, 1)
        addr = F.softmax(torch.matmul(k_w, k_slot.transpose(-2, -1)) * self.scale, dim=-1)  # [B, T, H_s, 1, S]
        v_old = torch.matmul(addr, v_slot)  # [B, T, H_s, 1, D_sh]
        return v_slot + beta * addr.transpose(-2, -1) * (v_w - v_old)


class BurrowResidualMLPCtrl(nn.Module):
    """Parameter-matched SwiGLU residual MLP control inside Burrow (zero-init output for exact warm start)."""

    def __init__(self, cfg: Trapdoor24ModelConfig) -> None:
        super().__init__()
        self.norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.w_gate = nn.Linear(cfg.d_model, cfg.slot_ctrl_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.slot_ctrl_ff, bias=False)
        self.w_down = nn.Linear(cfg.slot_ctrl_ff, cfg.d_model, bias=False)
        nn.init.normal_(self.w_gate.weight, mean=0.0, std=cfg.init_std)
        nn.init.normal_(self.w_up.weight, mean=0.0, std=cfg.init_std)
        nn.init.zeros_(self.w_down.weight)

    def forward(self, u: torch.Tensor, *, rmsnorm_backend: str, swiglu_backend: str) -> torch.Tensor:
        z = self.norm(u, rmsnorm_backend)
        swiglu_fn = get_op("swiglu", swiglu_backend)  # type: ignore[arg-type]
        return self.w_down(swiglu_fn(self.w_gate(z), self.w_up(z)))


class BurrowMoECore(nn.Module):
    """Dedicated Burrow Core: associative cross-attention to `(K_mem, V_mem)` + 32-expert MoE + 4-lane mHC."""

    def __init__(self, cfg: Trapdoor24ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_q_heads = cfg.n_q_heads
        self.head_dim = cfg.head_dim
        self.rotary_dim = cfg.rotary_dim
        self.uses_mhc = cfg.uses_mhc

        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.q_norm = PerHeadRMSNorm(cfg.head_dim, eps=cfg.rmsnorm_eps)

        self.mlp_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.moe = BurrowMicroMoEFFN(cfg)

        self.slots: PrivateBurrowSlots | None = (
            PrivateBurrowSlots(cfg) if cfg.slot_mode in ("readonly", "writable") else None
        )
        self.ctrl_mlp: BurrowResidualMLPCtrl | None = (
            BurrowResidualMLPCtrl(cfg) if cfg.slot_mode == "mlp_ctrl" else None
        )

        if self.uses_mhc:
            self.p_lane = nn.Parameter(torch.empty(cfg.k_lanes, cfg.d_model))
            nn.init.normal_(self.p_lane, mean=0.0, std=0.01)
            self.mhc = SubLayerLaneMHC(cfg)
            self.anchor: ConvexAnchorGate | None = None
        else:
            self.register_parameter("p_lane", None)
            self.mhc = None
            self.anchor = ConvexAnchorGate(
                cfg.d_model, cfg.anchor_bottleneck, cfg.init_sync_anchor_bias, cfg.rmsnorm_eps
            )

    def _cross_attn(
        self,
        u_a: torch.Tensor,
        k_mem: torch.Tensor,
        v_mem: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        rmsnorm_backend: str,
        block_mask: Any,
        dense_mask: torch.Tensor | None,
        is_cached: bool,
        start_pos: int,
        k_slot: torch.Tensor | None = None,
        v_slot: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, _ = u_a.shape
        z_a = self.attn_norm(u_a, rmsnorm_backend)
        q = self.wq(z_a).view(b, t, self.n_q_heads, self.head_dim).transpose(1, 2)
        q = apply_partial_rope_single(self.q_norm(q), cos, sin, self.rotary_dim)
        if is_cached:
            attn_out = _cached_causal_sdpa(q, k_mem, v_mem, start_pos, dense_mask=dense_mask)
        else:
            attn_out = intra_doc_sdpa(q, k_mem, v_mem, block_mask=block_mask, dense_mask=dense_mask, is_causal=True)
        out = self.wo(attn_out.transpose(1, 2).contiguous().view(b, t, self.n_q_heads * self.head_dim))
        if self.slots is not None and k_slot is not None and v_slot is not None:
            out = out + self.slots.read(z_a, k_slot, v_slot)
        return out

    def step_mhc(
        self,
        lanes: torch.Tensor,
        h_sync: torch.Tensor,
        k_mem: torch.Tensor,
        v_mem: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        rmsnorm_backend: str,
        swiglu_backend: str,
        sinkhorn_backend: str = "torch",
        mhc_scatter_backend: str = "torch",
        mhc_mix_backend: str = "torch",
        moe_decode_backend: str = "torch",
        block_mask: Any = None,
        dense_mask: torch.Tensor | None = None,
        is_cached: bool = False,
        start_pos: int = 0,
        collapse_lanes: bool = False,
        frozen_idx: torch.Tensor | None = None,
        track_load: bool = False,
        k_slot: torch.Tensor | None = None,
        v_slot: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        assert self.mhc is not None
        m_mat, alpha_a, beta_a, alpha_m, beta_m, gamma = self.mhc(
            lanes, h_sync, collapse_lanes=collapse_lanes, sinkhorn_backend=sinkhorn_backend
        )
        # Step B: Fetch (read from 4 lanes -> associative cross-attn (+ private slot read) -> fused scatter + combine)
        u_a = (lanes.float() * alpha_a.unsqueeze(-1)).sum(dim=-2).to(lanes.dtype)
        d_attn = self._cross_attn(
            u_a,
            k_mem,
            v_mem,
            cos,
            sin,
            rmsnorm_backend=rmsnorm_backend,
            block_mask=block_mask,
            dense_mask=dense_mask,
            is_cached=is_cached,
            start_pos=start_pos,
            k_slot=k_slot,
            v_slot=v_slot,
        )
        sc_fn = get_op("trapdoor_mhc_scatter_combine", mhc_scatter_backend)  # type: ignore[arg-type]
        lanes_mid, u_m = sc_fn(lanes, d_attn, beta_a, alpha_m)

        # Step C: Execute & Writeback (32-expert MoE (+ optional matched MLP ctrl) -> fused 4x4 Sinkhorn shuffle + anchor + write)
        z_m = self.mlp_norm(u_m, rmsnorm_backend)
        d_moe, idx = self.moe(
            z_m,
            u_m - h_sync,
            swiglu_backend=swiglu_backend,
            moe_decode_backend=moe_decode_backend,
            frozen_idx=frozen_idx,
            track_load=track_load,
        )
        if self.ctrl_mlp is not None:
            d_moe = d_moe + self.ctrl_mlp(u_m, rmsnorm_backend=rmsnorm_backend, swiglu_backend=swiglu_backend)
        mw_fn = get_op("trapdoor_mhc_mix_writeback", mhc_mix_backend)  # type: ignore[arg-type]
        l_next = mw_fn(lanes_mid, m_mat, h_sync, d_moe, gamma, beta_m)
        v_slot_next = v_slot
        if self.slots is not None and self.slots.writable and k_slot is not None and v_slot is not None:
            v_slot_next = self.slots.write(l_next.mean(dim=-2), k_slot, v_slot, rmsnorm_backend=rmsnorm_backend)
        return l_next, idx, v_slot_next

    def step_single_lane(
        self,
        h: torch.Tensor,
        h_sync: torch.Tensor,
        k_mem: torch.Tensor,
        v_mem: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        rmsnorm_backend: str,
        swiglu_backend: str,
        block_mask: Any = None,
        dense_mask: torch.Tensor | None = None,
        is_cached: bool = False,
        start_pos: int = 0,
        frozen_idx: torch.Tensor | None = None,
        track_load: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.anchor is not None
        h, _ = self.anchor(h, h_sync)
        d_attn = self._cross_attn(
            h,
            k_mem,
            v_mem,
            cos,
            sin,
            rmsnorm_backend=rmsnorm_backend,
            block_mask=block_mask,
            dense_mask=dense_mask,
            is_cached=is_cached,
            start_pos=start_pos,
        )
        h = h + d_attn
        z_m = self.mlp_norm(h, rmsnorm_backend)
        d_moe, idx = self.moe(
            z_m,
            h - h_sync,
            swiglu_backend=swiglu_backend,
            frozen_idx=frozen_idx,
            track_load=track_load,
        )
        return h + d_moe, idx


class TrapdoorReadoutCoda(nn.Module):
    """Token-wise Trapdoor Readout (per-lane self-scoring collapse) + Dense SwiGLU Coda (ZERO self-attention)."""

    def __init__(self, cfg: Trapdoor24ModelConfig) -> None:
        super().__init__()
        self.uses_mhc = cfg.uses_mhc
        self.rmsnorm_eps = cfg.rmsnorm_eps
        if self.uses_mhc:
            self.w_ro = nn.Parameter(torch.empty(cfg.k_lanes, cfg.d_model))
            self.b_ro = nn.Parameter(torch.zeros(cfg.k_lanes))
            nn.init.normal_(self.w_ro, mean=0.0, std=cfg.init_std)
        else:
            self.register_parameter("w_ro", None)
            self.register_parameter("b_ro", None)

        self.coda_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff_coda, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff_coda, bias=False)
        self.w_down = nn.Linear(cfg.d_ff_coda, cfg.d_model, bias=False)

    def forward(
        self,
        state: torch.Tensor,
        *,
        rmsnorm_backend: str,
        swiglu_backend: str,
        h_sync: torch.Tensor | None = None,
        exit_normalize: bool = False,
        exit_sync_alpha: float = 0.0,
    ) -> torch.Tensor:
        if self.uses_mhc:
            assert self.w_ro is not None and self.b_ro is not None
            normed = parameter_free_rms(state, self.rmsnorm_eps).float()  # [B, T, K, D]
            scores = torch.einsum("btkd,kd->btk", normed, self.w_ro.float()) + self.b_ro.float()
            w_out = F.softmax(scores, dim=-1)
            h = (state.float() * w_out.unsqueeze(-1)).sum(dim=-2).to(state.dtype)
        else:
            h = state
        if exit_normalize or exit_sync_alpha != 0.0:
            hf = h.float()
            res = parameter_free_rms(hf, self.rmsnorm_eps) if exit_normalize else hf
            if exit_sync_alpha != 0.0:
                assert h_sync is not None, "h_sync is required when exit_sync_alpha != 0.0"
                res = res + float(exit_sync_alpha) * parameter_free_rms(h_sync.float(), self.rmsnorm_eps)
            h = res.to(h.dtype)
        z = self.coda_norm(h, rmsnorm_backend)
        swiglu_fn = get_op("swiglu", swiglu_backend)  # type: ignore[arg-type]
        return h + self.w_down(swiglu_fn(self.w_gate(z), self.w_up(z)))


class Trapdoor24KVCache:
    """O(1)-in-R_burrow KV cache: fixed at `1 (Prelude) + R_sync (4) + 1 (Latched Mem) = 6` banks!

    At T=2,048, B=1, BF16: 6 * 2 * 4 * 64 * 2 * 2048 = 12.0 MiB flat for ANY R_burrow in 0..32+!
    """

    def __init__(
        self,
        cfg: Trapdoor24ModelConfig,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
    ) -> None:
        self.cfg = cfg
        self.batch_size = batch_size
        self.max_seq_len = cfg.max_seq_len if max_seq_len is None else max_seq_len
        self.dtype = dtype
        self.seq_len = 0

        if cfg.mode == "ctrl_dense_1pass":
            self.n_banks = cfg.ctrl_1pass_layers
            self.latch_bank_idx = -1
        else:
            # Bank 0: Prelude; Banks 1..R_sync: Sync loops; Bank R_sync+1: Latched Memory!
            self.n_banks = 1 + cfg.r_sync + 1
            self.latch_bank_idx = 1 + cfg.r_sync

        shape = (batch_size, cfg.n_kv_heads, self.max_seq_len, cfg.head_dim)
        self.k_banks = [torch.empty(shape, dtype=dtype, device=device) for _ in range(self.n_banks)]
        self.v_banks = [torch.empty(shape, dtype=dtype, device=device) for _ in range(self.n_banks)]
        self._doc_ids: torch.Tensor | None = None
        self._eos_cumsum: torch.Tensor | None = None

    def persistent_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (*self.k_banks, *self.v_banks))

    def update_doc_ids(self, input_ids: torch.Tensor, eos_id: int, start_pos: int) -> torch.Tensor:
        """Track per-position document IDs across cached chunks and return `[B, start_pos + T]`."""
        b, t = input_ids.shape
        end_pos = start_pos + t
        if self._doc_ids is None or self._eos_cumsum is None or self._doc_ids.device != input_ids.device:
            self._doc_ids = torch.zeros((self.batch_size, self.max_seq_len), dtype=torch.int32, device=input_ids.device)
            self._eos_cumsum = torch.zeros(
                (self.batch_size, self.max_seq_len), dtype=torch.int32, device=input_ids.device
            )
        is_eos = (input_ids == int(eos_id)).to(torch.int32)
        prev_eos = (
            torch.zeros((b, 1), dtype=torch.int32, device=input_ids.device)
            if start_pos == 0
            else self._eos_cumsum[:, start_pos - 1 : start_pos]
        )
        cs = prev_eos + is_eos.cumsum(dim=-1, dtype=torch.int32)
        self._eos_cumsum[:, start_pos:end_pos] = cs
        self._doc_ids[:, start_pos:end_pos] = cs - is_eos
        return self._doc_ids[:, :end_pos]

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


def _cached_causal_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    start_pos: int,
    dense_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    t_q = q.shape[2]
    t_k = k.shape[2]
    enable_gqa = q.shape[1] != k.shape[1]
    if dense_mask is not None:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=dense_mask, is_causal=False, enable_gqa=enable_gqa)
    if t_q == 1:
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=enable_gqa)
    if start_pos == 0 and t_q == t_k:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=enable_gqa)
    q_pos = torch.arange(start_pos, start_pos + t_q, device=q.device).view(t_q, 1)
    k_pos = torch.arange(t_k, device=q.device).view(1, t_k)
    mask = (k_pos <= q_pos)[None, None, :, :]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False, enable_gqa=enable_gqa)


class Trapdoor24Transformer(nn.Module):
    """Trapdoor Spider (`trapdoor24`) 2-stage deep-burrow looped micro-MoE causal transformer."""

    ARCH = "trapdoor24"

    def __init__(
        self,
        cfg: Trapdoor24ModelConfig,
        kernels: KernelConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.kernels = kernels or KernelConfig()
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)

        if cfg.mode == "ctrl_dense_1pass":
            self.blocks = nn.ModuleList(
                [DensePartialRoPEBlock(cfg, cfg.ctrl_1pass_ff) for _ in range(cfg.ctrl_1pass_layers)]
            )
            self.prelude = None
            self.sync_core = None
            self.sync_anchor = None
            self.latch = None
            self.burrow_core = None
            self.coda = None
        else:
            self.blocks = None
            self.prelude = DensePartialRoPEBlock(cfg, cfg.d_ff_prelude)
            self.sync_core = DensePartialRoPEBlock(cfg, cfg.d_ff_sync)
            self.sync_anchor = ConvexAnchorGate(
                cfg.d_model, cfg.anchor_bottleneck, cfg.init_sync_anchor_bias, cfg.rmsnorm_eps
            )
            self.latch = TrapdoorMemoryLatch(cfg)
            self.burrow_core = BurrowMoECore(cfg)
            self.coda = TrapdoorReadoutCoda(cfg)

        cos, sin = build_rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_base, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_dense_blk(self, blk: DensePartialRoPEBlock) -> None:
        s, rs = self.cfg.init_std, self.cfg.residual_init_std
        nn.init.normal_(blk.wq.weight, mean=0.0, std=s)
        nn.init.normal_(blk.wk.weight, mean=0.0, std=s)
        nn.init.normal_(blk.wv.weight, mean=0.0, std=s)
        nn.init.normal_(blk.wo.weight, mean=0.0, std=rs)
        nn.init.normal_(blk.w_gate.weight, mean=0.0, std=s)
        nn.init.normal_(blk.w_up.weight, mean=0.0, std=s)
        nn.init.normal_(blk.w_down.weight, mean=0.0, std=rs)

    def _init_weights(self) -> None:
        s = self.cfg.init_std
        rs = self.cfg.residual_init_std
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=s)

        if self.blocks is not None:
            for blk in self.blocks:
                self._init_dense_blk(blk)
            return

        assert self.prelude is not None and self.sync_core is not None
        assert self.latch is not None and self.burrow_core is not None and self.coda is not None
        self._init_dense_blk(self.prelude)
        self._init_dense_blk(self.sync_core)
        nn.init.normal_(self.latch.wk.weight, mean=0.0, std=s)
        nn.init.normal_(self.latch.wv.weight, mean=0.0, std=s)
        nn.init.normal_(self.burrow_core.wq.weight, mean=0.0, std=s)
        nn.init.normal_(self.burrow_core.wo.weight, mean=0.0, std=rs)
        nn.init.normal_(self.coda.w_gate.weight, mean=0.0, std=s)
        nn.init.normal_(self.coda.w_up.weight, mean=0.0, std=s)
        nn.init.normal_(self.coda.w_down.weight, mean=0.0, std=rs)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def make_cache(
        self,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
        **_kwargs: Any,
    ) -> Trapdoor24KVCache:
        return Trapdoor24KVCache(
            self.cfg, batch_size=batch_size, max_seq_len=max_seq_len, dtype=dtype, device=device
        )

    def reset_load_stats(self) -> None:
        if self.burrow_core is not None:
            self.burrow_core.moe.reset_load_stats()

    def update_load_balance_biases(
        self, eta: float, *, zero_center: bool = False
    ) -> dict[str, float]:
        if self.burrow_core is None:
            return {}
        return self.burrow_core.moe.update_load_balance_bias(eta, zero_center=zero_center)

    def param_groups(
        self,
        weight_decay: float,
        *,
        use_muon: bool = False,
        muon_weight_decay: float = 0.05,
        core_lr_mult: float = 1.0,
    ) -> list[dict[str, Any]]:
        """Build AdamW or MuonAdamW parameter groups (respecting embeddings, norms, controllers, & core_lr_mult)."""
        if not use_muon:
            decay, no_decay = [], []
            for name, p in self.named_parameters():
                if not p.requires_grad:
                    continue
                if p.ndim < 2 or "tok_emb" in name or "norm" in name or "p_lane" in name or "p_slot" in name or "bias" in name:
                    no_decay.append(p)
                else:
                    decay.append(p)
            return [
                {"params": decay, "weight_decay": weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ]

        muon_noncore, muon_core, adam_decay, adam_nodecay = [], [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            is_ctrl_or_emb = (
                "tok_emb" in name
                or "norm" in name
                or "p_lane" in name
                or "mhc" in name
                or "anchor" in name
                or "router" in name
                or "w_ro" in name
                or "b_ro" in name
                or p.ndim < 2
            )
            if is_ctrl_or_emb:
                if p.ndim >= 2 and "tok_emb" not in name and "p_lane" not in name:
                    adam_decay.append(p)
                else:
                    adam_nodecay.append(p)
            else:
                # Hidden 2D matrices & 3D stacked MoE expert tensors `[E, out, in]` go to Muon!
                is_core = name.startswith("sync_core.") or name.startswith("burrow_core.")
                if is_core:
                    muon_core.append(p)
                else:
                    muon_noncore.append(p)

        groups: list[dict[str, Any]] = []
        if muon_noncore:
            groups.append({"params": muon_noncore, "use_muon": True, "weight_decay": muon_weight_decay, "lr_mult": 1.0})
        if muon_core:
            groups.append({"params": muon_core, "use_muon": True, "weight_decay": muon_weight_decay, "lr_mult": core_lr_mult})
        if adam_decay:
            groups.append({"params": adam_decay, "use_muon": False, "weight_decay": weight_decay, "lr_mult": 1.0})
        if adam_nodecay:
            groups.append({"params": adam_nodecay, "use_muon": False, "weight_decay": 0.0, "lr_mult": 1.0})
        return groups

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        r_burrow: int | None = None,
        cache: Trapdoor24KVCache | None = None,
        return_diagnostics: bool = False,
        return_early_burrow_at: int | None = None,
        collapse_lanes: bool = False,
        freeze_burrow1_routing: bool = False,
        track_load: bool = False,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
        adaptive_halt_tol: float | None = None,
        reset_slot_v_before_read: bool = False,
        slot_init_perturb: tuple[int, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any] | None]:
        """Forward pass returning `(final_hidden, optional_early_hidden, diagnostics)`."""
        b, t = input_ids.shape
        start_pos = 0 if cache is None else cache.seq_len
        end_pos = start_pos + t
        if end_pos > self.cfg.max_seq_len:
            raise ValueError(f"Sequence end_pos={end_pos} exceeds max_seq_len={self.cfg.max_seq_len}")

        cos = self.rope_cos[:, :, start_pos:end_pos, :]
        sin = self.rope_sin[:, :, start_pos:end_pos, :]
        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        swiglu_b = self.kernels.backend_for("swiglu")
        sinkhorn_b = self.kernels.backend_for("trapdoor_sinkhorn")
        mhc_sc_b = self.kernels.backend_for("trapdoor_mhc_scatter_combine")
        mhc_mw_b = self.kernels.backend_for("trapdoor_mhc_mix_writeback")
        moe_dec_b = self.kernels.backend_for("trapdoor_moe_decode")

        # Build reusable intra-document attention mask ONCE per microbatch (if enabled & uncached)
        use_intra = self.cfg.intra_doc_mask if intra_doc_mask is None else bool(intra_doc_mask)
        block_mask = None
        dense_mask = None
        if cache is None and use_intra:
            doc_ids = compute_doc_ids(input_ids, eos_id=self.cfg.eos_id)
            if input_ids.is_cuda and t >= 128 and use_flex_mask:
                block_mask = build_intra_doc_block_mask(doc_ids)
            else:
                dense_mask = build_intra_doc_dense_mask(doc_ids)

        h = self.tok_emb(input_ids)

        # Non-looped 1-pass control path
        if self.blocks is not None:
            for i, blk in enumerate(self.blocks):
                h = blk(
                    h,
                    cos,
                    sin,
                    rmsnorm_backend=rmsnorm_b,
                    swiglu_backend=swiglu_b,
                    block_mask=block_mask,
                    dense_mask=dense_mask,
                    cache=cache,
                    bank_idx=i,
                    start_pos=start_pos,
                )
            if cache is not None:
                cache.seq_len = end_pos
            h_out = self.final_norm(h, rmsnorm_b)
            return h_out, None, ({} if return_diagnostics else None)

        assert self.prelude is not None and self.sync_core is not None and self.sync_anchor is not None
        assert self.latch is not None and self.burrow_core is not None and self.coda is not None

        # 1. Prelude (bank 0)
        e = self.prelude(
            h,
            cos,
            sin,
            rmsnorm_backend=rmsnorm_b,
            swiglu_backend=swiglu_b,
            block_mask=block_mask,
            dense_mask=dense_mask,
            cache=cache,
            bank_idx=0,
            start_pos=start_pos,
        )

        # 2. Above-Ground Dense Sync (banks 1..R_sync)
        h_sync = e
        for r in range(self.cfg.r_sync):
            if r > 0:
                h_sync, _ = self.sync_anchor(h_sync, e)
            h_sync = self.sync_core(
                h_sync,
                cos,
                sin,
                rmsnorm_backend=rmsnorm_b,
                swiglu_backend=swiglu_b,
                block_mask=block_mask,
                dense_mask=dense_mask,
                cache=cache,
                bank_idx=1 + r,
                start_pos=start_pos,
            )

        # 3. Trapdoor Memory Latch (bank 1 + R_sync) — ALWAYS populated so future cached tokens can burrow!
        k_mem, v_mem = self.latch(h_sync, cos, sin, rmsnorm_backend=rmsnorm_b)
        if cache is not None:
            k_mem_full, v_mem_full = cache.update(cache.latch_bank_idx, k_mem, v_mem, start_pos)
            cache.seq_len = end_pos
        else:
            k_mem_full, v_mem_full = k_mem, v_mem

        # 4. Underground Burrow (`b = 1 .. R_burrow`)
        rb = self.cfg.default_eval_burrow if r_burrow is None else int(r_burrow)
        if self.cfg.uses_mhc:
            assert self.burrow_core.p_lane is not None
            state = h_sync.unsqueeze(-2) + self.burrow_core.p_lane.to(h_sync.dtype).view(1, 1, self.cfg.k_lanes, -1)
        else:
            state = h_sync

        k_slot: torch.Tensor | None = None
        v_slot_0: torch.Tensor | None = None
        v_slot: torch.Tensor | None = None
        if rb > 0 and self.burrow_core.slots is not None:
            k_slot, v_slot_0 = self.burrow_core.slots.init_slots(h_sync, rmsnorm_backend=rmsnorm_b)
            if slot_init_perturb is not None:
                p_idx, p_delta = slot_init_perturb
                v_slot_0 = v_slot_0.clone()
                v_slot_0[:, p_idx, ...] = v_slot_0[:, p_idx, ...] + p_delta.to(v_slot_0.dtype)
            v_slot = v_slot_0

        early_hidden: torch.Tensor | None = None
        first_idx: torch.Tensor | None = None
        prev_idx: torch.Tensor | None = None
        switch_rates: list[float] = []
        rel_deltas: list[float] = []
        consec_converged = 0
        executed_burrow = 0

        for step_b in range(1, rb + 1):
            prev_bar = state.mean(dim=-2) if self.cfg.uses_mhc else state
            frozen_for_step = first_idx if (freeze_burrow1_routing and step_b > 1) else None
            v_slot_in = v_slot_0 if (reset_slot_v_before_read and v_slot_0 is not None) else v_slot

            if self.cfg.uses_mhc:
                if self.cfg.grad_checkpoint_burrow and self.training and torch.is_grad_enabled():
                    if k_slot is not None and v_slot_in is not None:
                        def _run_mhc_s(
                            st: torch.Tensor, hs: torch.Tensor, km: torch.Tensor, vm: torch.Tensor,
                            ks: torch.Tensor, vs: torch.Tensor,
                        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                            ln, ix, vn = self.burrow_core.step_mhc(
                                st, hs, km, vm, cos, sin,
                                rmsnorm_backend=rmsnorm_b, swiglu_backend=swiglu_b,
                                sinkhorn_backend=sinkhorn_b, mhc_scatter_backend=mhc_sc_b,
                                mhc_mix_backend=mhc_mw_b, moe_decode_backend=moe_dec_b,
                                block_mask=block_mask, dense_mask=dense_mask,
                                is_cached=(cache is not None), start_pos=start_pos,
                                collapse_lanes=collapse_lanes, frozen_idx=frozen_for_step,
                                track_load=track_load, k_slot=ks, v_slot=vs,
                            )
                            assert vn is not None
                            return ln, ix, vn
                        state, idx, v_slot = checkpoint(
                            _run_mhc_s, state, h_sync, k_mem_full, v_mem_full, k_slot, v_slot_in, use_reentrant=False
                        )
                    else:
                        def _run_mhc(st: torch.Tensor, hs: torch.Tensor, km: torch.Tensor, vm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                            ln, ix, _ = self.burrow_core.step_mhc(
                                st, hs, km, vm, cos, sin,
                                rmsnorm_backend=rmsnorm_b, swiglu_backend=swiglu_b,
                                sinkhorn_backend=sinkhorn_b, mhc_scatter_backend=mhc_sc_b,
                                mhc_mix_backend=mhc_mw_b, moe_decode_backend=moe_dec_b,
                                block_mask=block_mask, dense_mask=dense_mask,
                                is_cached=(cache is not None), start_pos=start_pos,
                                collapse_lanes=collapse_lanes, frozen_idx=frozen_for_step,
                                track_load=track_load,
                            )
                            return ln, ix
                        state, idx = checkpoint(_run_mhc, state, h_sync, k_mem_full, v_mem_full, use_reentrant=False)
                else:
                    state, idx, v_slot = self.burrow_core.step_mhc(
                        state, h_sync, k_mem_full, v_mem_full, cos, sin,
                        rmsnorm_backend=rmsnorm_b, swiglu_backend=swiglu_b,
                        sinkhorn_backend=sinkhorn_b, mhc_scatter_backend=mhc_sc_b,
                        mhc_mix_backend=mhc_mw_b, moe_decode_backend=moe_dec_b,
                        block_mask=block_mask, dense_mask=dense_mask,
                        is_cached=(cache is not None), start_pos=start_pos,
                        collapse_lanes=collapse_lanes, frozen_idx=frozen_for_step,
                        track_load=track_load, k_slot=k_slot, v_slot=v_slot_in,
                    )
            else:
                state, idx = self.burrow_core.step_single_lane(
                    state, h_sync, k_mem_full, v_mem_full, cos, sin,
                    rmsnorm_backend=rmsnorm_b, swiglu_backend=swiglu_b,
                    block_mask=block_mask, dense_mask=dense_mask,
                    is_cached=(cache is not None), start_pos=start_pos,
                    frozen_idx=frozen_for_step, track_load=track_load,
                )

            executed_burrow = step_b
            if step_b == 1:
                first_idx = idx.detach()
            if return_diagnostics or adaptive_halt_tol is not None:
                with torch.no_grad():
                    cur_bar = state.mean(dim=-2) if self.cfg.uses_mhc else state
                    delta_rms = (cur_bar.float() - prev_bar.float()).pow(2).mean().sqrt()
                    cur_rms = cur_bar.float().pow(2).mean().sqrt().clamp_min(1e-6)
                    rd = float((delta_rms / cur_rms).item())
                    rel_deltas.append(rd)
                    if prev_idx is not None:
                        changed = (idx.sort(dim=-1).values != prev_idx.sort(dim=-1).values).any(dim=-1)
                        switch_rates.append(float(changed.float().mean().item()))
                    prev_idx = idx.detach()
                    if adaptive_halt_tol is not None and not self.training:
                        if rd < adaptive_halt_tol:
                            consec_converged += 1
                            if consec_converged >= 2:
                                break
                        else:
                            consec_converged = 0

            if return_early_burrow_at is not None and step_b == return_early_burrow_at:
                with torch.no_grad():
                    early_coda = self.coda(
                        state.detach(),
                        rmsnorm_backend=rmsnorm_b,
                        swiglu_backend=swiglu_b,
                        h_sync=h_sync.detach(),
                        exit_normalize=self.cfg.exit_normalize,
                        exit_sync_alpha=self.cfg.exit_sync_alpha,
                    )
                    early_hidden = self.final_norm(early_coda, rmsnorm_b)

        # 5. Token-Wise Trapdoor Readout & Coda
        h_coda = self.coda(
            state,
            rmsnorm_backend=rmsnorm_b,
            swiglu_backend=swiglu_b,
            h_sync=h_sync,
            exit_normalize=self.cfg.exit_normalize,
            exit_sync_alpha=self.cfg.exit_sync_alpha,
        )
        h_out = self.final_norm(h_coda, rmsnorm_b)

        diag: dict[str, Any] | None = None
        if return_diagnostics:
            with torch.no_grad():
                diag = {
                    "r_sync": self.cfg.r_sync,
                    "r_burrow_requested": rb,
                    "r_burrow_executed": executed_burrow,
                    "burrow_last_rel_delta": rel_deltas[-1] if rel_deltas else 0.0,
                    "burrow_mean_switch_rate": sum(switch_rates) / max(1, len(switch_rates)) if switch_rates else 0.0,
                }
                if self.cfg.uses_mhc:
                    # Pairwise cosine across the K lanes to verify register specialization (no lane collapse!)
                    lf = state.detach().float()  # [B, T, K, D]
                    lnorm = F.normalize(lf, dim=-1)
                    gram = torch.einsum("btid,btjd->btij", lnorm, lnorm).mean(dim=(0, 1))
                    k = self.cfg.k_lanes
                    off_mask = ~torch.eye(k, dtype=torch.bool, device=gram.device)
                    diag["lane_mean_offdiag_cos"] = float(gram[off_mask].mean().item())
                    diag["lane_rms_min"] = float(lf.pow(2).mean(dim=-1).sqrt().mean(dim=(0, 1)).min().item())
                    diag["lane_rms_max"] = float(lf.pow(2).mean(dim=-1).sqrt().mean(dim=(0, 1)).max().item())

        return h_out, early_hidden, diag

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        r_burrow: int | None = None,
        cache: Trapdoor24KVCache | None = None,
        return_diagnostics: bool = False,
        return_early_burrow_at: int | None = None,
        collapse_lanes: bool = False,
        freeze_burrow1_routing: bool = False,
        track_load: bool = False,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
        adaptive_halt_tol: float | None = None,
        reset_slot_v_before_read: bool = False,
        slot_init_perturb: tuple[int, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any] | None]:
        h_out, early_h, diag = self.forward_hidden(
            input_ids,
            r_burrow=r_burrow,
            cache=cache,
            return_diagnostics=return_diagnostics,
            return_early_burrow_at=return_early_burrow_at,
            collapse_lanes=collapse_lanes,
            freeze_burrow1_routing=freeze_burrow1_routing,
            track_load=track_load,
            intra_doc_mask=intra_doc_mask,
            use_flex_mask=use_flex_mask,
            adaptive_halt_tol=adaptive_halt_tol,
            reset_slot_v_before_read=reset_slot_v_before_read,
            slot_init_perturb=slot_init_perturb,
        )
        logits = F.linear(h_out, self.tok_emb.weight)
        if early_h is not None:
            if diag is None:
                diag = {}
            diag["early_logits"] = F.linear(early_h, self.tok_emb.weight)
        loss: torch.Tensor | None = None
        if targets is not None:
            ce_fn = get_op("cross_entropy", self.kernels.backend_for("cross_entropy"))  # type: ignore[arg-type]
            loss = ce_fn(h_out, self.tok_emb.weight, targets)
        return logits, loss, diag

    @torch.no_grad()
    def generate_asymmetric(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        r_burrow_answer: int | None = None,
        eos_id: int | None = None,
        adaptive_halt_tol: float | None = None,
        reset_slot_v_before_read: bool = False,
    ) -> torch.Tensor:
        """Asymmetric Trapdoor Strike decoding: prompt runs `R_burrow=0` (fast 5-block prefill!),
        answer-trigger and generated tokens run full `r_burrow_answer` (exact parity!)."""
        b, p_len = prompt_ids.shape
        device = prompt_ids.device
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        rb = self.cfg.default_eval_burrow if r_burrow_answer is None else int(r_burrow_answer)
        cache = Trapdoor24KVCache(self.cfg, batch_size=b, max_seq_len=p_len + max_new_tokens + 1, dtype=dtype, device=device)

        # Prefill prefix [0..p_len-2] at R_burrow=0 (zero wasted burrow loops on prompt!)
        use_bf16 = device.type == "cuda"
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            if p_len > 1:
                self.forward(prompt_ids[:, :-1], r_burrow=0, cache=cache)

            # Answer-trigger token (last prompt token) executes full R_burrow!
            logits, _, _ = self.forward(
                prompt_ids[:, -1:],
                r_burrow=rb,
                cache=cache,
                adaptive_halt_tol=adaptive_halt_tol,
                reset_slot_v_before_read=reset_slot_v_before_read,
            )
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = [next_tok]
            stop_eos = self.cfg.eos_id if eos_id is None else eos_id

            for _ in range(max_new_tokens - 1):
                if b == 1 and int(next_tok.item()) == stop_eos:
                    break
                logits, _, _ = self.forward(
                    next_tok,
                    r_burrow=rb,
                    cache=cache,
                    adaptive_halt_tol=adaptive_halt_tol,
                    reset_slot_v_before_read=reset_slot_v_before_read,
                )
                next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                generated.append(next_tok)
        return torch.cat(generated, dim=1)
