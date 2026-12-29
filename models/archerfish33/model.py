"""Archerfish-33M (`32,308,929` params) — Latent SMC Particle Fork-and-Prune Tournament.

Architecture:
  - Front End & Coda (`11,769,216` params): Exact Trapdoor-24M donor (`Emb` + `Prelude` + shared `Sync x 4`
    + `SyncAnchor` + `MemoryLatch` -> `12.00 MiB` BF16 KV cache @ `B=1, T=2,048`, exact `R=0` prefill!),
    `BurrowAttn (525,376)`, and token-wise `Coda(1,280) (1,967,104)`.
  - Orthogonal Particle Seeder (`8,192` params): QR-orthogonalized `P_offsets [8, 512]` (`RMS = 0.25`) +
    input gate `W_seed_gain [8, 512]` spawning `P = 8` competing world particles per token.
  - Shared `48`-Expert Particle Core (`19,415,552` params): `Exp_256(E=48, S=1, top_k=2)` + `SyncAnchor`.
  - Cross-Particle Repulsion (`328,192` params): rank-64 `W_qk_repel` + `W_v_repel` subtracting peer overlap.
  - Latch Evidence Fitness Scorer (`524,609` params): cross-attends each particle to `(K_mem, V_mem)` and
    emits bounded log-fitness `f_p in (-4, +4)` per particle.
  - Orthogonal Fork Generator (`263,168` params): generates `±delta_fork` sibling splits + `exit_norm`.

SMC Tournament & Wave-4 Bindings:
  - Every `2` steps (`r = 2, 4, ... < R`): scores all `P = 8` particles against `(K_mem, V_mem)`, selects the
    top-4 distinct winners via sequential soft-masking STE top-4 (training) / exact hard top-4 (eval), kills
    the bottom 4, clones the top 4 into `(+delta_fork, -delta_fork)` siblings, and applies peer repulsion.
  - Winner-Take-All Diversity Loss (`0.05 * min_p CE`) gated to `N_act <= 2,048` active tokens (prioritizing
    `role == 2` answer tokens), selecting winning particles under `no_grad()` and backpropagating only
    through the single winning particle per token.
  - Zero-training kill-switches: `smc_mode in {"normal", "no_prune_uniform", "single_particle"}`.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Any, Literal, get_args

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import models.archerfish33.kernels  # noqa: F401
from models.archerfish33.config import ARCHERFISH33_ARCH, Archerfish33ModelConfig
from models.mantis_turbo.model import exit_boundary
from models.trapdoor24.model import (
    BurrowMicroMoEFFN,
    ConvexAnchorGate,
    DensePartialRoPEBlock,
    PerHeadRMSNorm,
    Trapdoor24KVCache,
    TrapdoorMemoryLatch,
    parameter_free_rms,
)
from shared.blocks import (
    CompiledFlexAttention,
    RMSNorm,
    apply_partial_rope_single,
    build_intra_doc_block_mask,
    build_intra_doc_dense_mask,
    build_rope_cache,
    compute_doc_ids,
)
from shared.data import ROLE_ANSWER
from shared.kernels.registry import KernelConfig, get_op

SMCMode = Literal["normal", "no_prune_uniform", "single_particle"]


def _switch_rate(prev_idx: torch.Tensor, cur_idx: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    same = (prev_idx.unsqueeze(-1) == cur_idx.unsqueeze(-2)).any(dim=-1)
    if mask is not None:
        same = same[mask]
    return float((~same).float().mean().item()) if same.numel() else 0.0


def _qr_orthogonal_offsets(n_particles: int, d_model: int, target_rms: float) -> torch.Tensor:
    """Create `[P, D]` strictly row-orthogonal particle seed offsets with exact per-row `RMS = target_rms`."""
    g = torch.randn(d_model, n_particles, dtype=torch.float32)
    q, _ = torch.linalg.qr(g, mode="reduced")  # [D, P], orthonormal columns (norm=1)
    rows = q.T.contiguous()  # [P, D], each row has L2 norm 1 -> RMS = 1/sqrt(D)
    return rows * (float(target_rms) * math.sqrt(float(d_model)))


def _particle_latch_sdpa_bp(
    q_bp: torch.Tensor,
    k_mem_full: torch.Tensor,
    v_mem_full: torch.Tensor,
    *,
    b: int,
    t: int,
    p: int,
    start_pos: int,
    doc_ids: torch.Tensor | None,
    particle_block_mask: Any = None,
    dense_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fast `B*P`-batched causal (+ intra-doc) SDPA over Latch `(K_mem, V_mem)` using CompiledFlexAttention / GQA.

    Args:
        q_bp: `[B * P, H_q, T, hd]` (already QK-normed & Partial-RoPE rotated)
        k_mem_full, v_mem_full: `[B, H_kv, k_len, hd]`
    Returns:
        `[B, T, P, H_q * hd]`
    """
    h_q = q_bp.shape[1]
    hd = q_bp.shape[3]
    h_kv = k_mem_full.shape[1]
    k_len = k_mem_full.shape[2]
    enable_gqa = h_q != h_kv

    # Fast single-token decode path (`t == 1`): all `k_len` cached keys are strictly `<= start_pos`.
    if t == 1:
        q_flat = q_bp.view(b, p, h_q, hd).transpose(1, 2).contiguous()  # [B, H_q, P, hd]
        if doc_ids is None:
            out = F.scaled_dot_product_attention(q_flat, k_mem_full, v_mem_full, is_causal=False, enable_gqa=enable_gqa)
        else:
            same_doc = doc_ids == doc_ids[:, start_pos : start_pos + 1]  # [B, k_len]
            mask_1 = same_doc[:, None, None, :].expand(b, 1, p, k_len)
            out = F.scaled_dot_product_attention(
                q_flat, k_mem_full, v_mem_full, attn_mask=mask_1, is_causal=False, enable_gqa=enable_gqa
            )
        return out.transpose(1, 2).contiguous().view(b, 1, p, h_q * hd)

    k_bp = k_mem_full.unsqueeze(1).expand(b, p, h_kv, k_len, hd).reshape(b * p, h_kv, k_len, hd)
    v_bp = v_mem_full.unsqueeze(1).expand(b, p, h_kv, k_len, hd).reshape(b * p, h_kv, k_len, hd)

    if particle_block_mask is not None:
        out_bp = CompiledFlexAttention.kernel()(
            q_bp, k_bp, v_bp, block_mask=particle_block_mask, enable_gqa=enable_gqa
        )
    elif doc_ids is None and start_pos == 0 and t == k_len:
        out_bp = F.scaled_dot_product_attention(q_bp, k_bp, v_bp, is_causal=True, enable_gqa=enable_gqa)
    else:
        if dense_mask is not None:
            mask_bp = dense_mask.unsqueeze(1).expand(b, p, 1, t, k_len).reshape(b * p, 1, t, k_len)
        else:
            q_pos = torch.arange(start_pos, start_pos + t, device=q_bp.device).view(1, t, 1)
            k_pos = torch.arange(k_len, device=q_bp.device).view(1, 1, k_len)
            allow = k_pos <= q_pos  # [1, t, k_len]
            if doc_ids is not None:
                q_doc = doc_ids[:, start_pos : start_pos + t]
                allow = allow & (doc_ids.unsqueeze(1) == q_doc.unsqueeze(-1))
            mask_bp = allow.unsqueeze(1).expand(b, p, t, k_len).reshape(b * p, 1, t, k_len)
        out_bp = F.scaled_dot_product_attention(
            q_bp, k_bp, v_bp, attn_mask=mask_bp, is_causal=False, enable_gqa=enable_gqa
        )
    return out_bp.view(b, p, h_q, t, hd).permute(0, 3, 1, 2, 4).contiguous().view(b, t, p, h_q * hd)


def _particle_latch_sdpa(
    q: torch.Tensor,
    k_mem_full: torch.Tensor,
    v_mem_full: torch.Tensor,
    *,
    n_particles: int,
    start_pos: int,
    doc_ids: torch.Tensor | None,
    q_chunk_tokens: int,
) -> torch.Tensor:
    """Chunked `P*T x k_len` strictly causal (+ intra-doc) SDPA over Latch `(K_mem, V_mem)`.

    Args:
        q: `[B, H_q, T, P, hd]` (already QK-normed & Partial-RoPE rotated at token positions `start_pos..start_pos+T-1`)
        k_mem_full, v_mem_full: `[B, H_kv, k_len, hd]`
    Returns:
        `[B, T, P, H_q * hd]`
    """
    b, h_q, t, p, hd = q.shape
    h_kv = k_mem_full.shape[1]
    k_len = k_mem_full.shape[2]
    n_rep = h_q // h_kv
    k_exp = k_mem_full.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_mem_full
    v_exp = v_mem_full.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_mem_full

    # Fast single-token decode path (`t == 1`): all `k_len` cached keys are strictly `<= start_pos`.
    if t == 1:
        q_flat = q.reshape(b, h_q, p, hd)
        if doc_ids is None:
            out = F.scaled_dot_product_attention(q_flat, k_exp, v_exp, is_causal=False)
        else:
            same_doc = doc_ids == doc_ids[:, start_pos : start_pos + 1]  # [B, k_len]
            mask_1 = same_doc[:, None, None, :].expand(b, 1, p, k_len)
            out = F.scaled_dot_product_attention(q_flat, k_exp, v_exp, attn_mask=mask_1, is_causal=False)
        return out.transpose(1, 2).contiguous().view(b, 1, p, h_q * hd)

    chunk = max(1, int(q_chunk_tokens))
    kv_pos = torch.arange(k_len, device=q.device, dtype=torch.long)
    out_chunks: list[torch.Tensor] = []

    for c0 in range(0, t, chunk):
        c1 = min(t, c0 + chunk)
        nc = c1 - c0
        q_c = q[:, :, c0:c1, :, :].reshape(b, h_q, nc * p, hd)

        q_abs = start_pos + torch.arange(c0, c1, device=q.device, dtype=torch.long)  # [nc]
        allow = kv_pos.view(1, 1, k_len) <= q_abs.view(1, nc, 1)  # [1, nc, k_len]
        if doc_ids is not None:
            q_doc = doc_ids[:, start_pos + c0 : start_pos + c1]  # [B, nc]
            allow = allow.expand(b, nc, k_len) & (doc_ids.unsqueeze(1) == q_doc.unsqueeze(-1))
        # Repeat mask across P particles for each token position: [B_or_1, 1, nc * P, k_len]
        mask_c = allow.unsqueeze(2).expand(-1, nc, p, k_len).reshape(-1, 1, nc * p, k_len)

        out_c = F.scaled_dot_product_attention(q_c, k_exp, v_exp, attn_mask=mask_c, is_causal=False)
        out_chunks.append(out_c.transpose(1, 2).contiguous().view(b, nc, p, h_q * hd))

    return torch.cat(out_chunks, dim=1) if len(out_chunks) > 1 else out_chunks[0]


class ParticleFitnessScorer(nn.Module):
    """Latch Evidence Fitness Scorer (`524,609` params): scores each particle's factual consistency vs `(K_mem, V_mem)`."""

    def __init__(self, cfg: Archerfish33ModelConfig) -> None:
        super().__init__()
        self.d_model = int(cfg.d_model)
        self.n_q_heads = int(cfg.n_q_heads)
        self.head_dim = int(cfg.head_dim)
        self.rotary_dim = int(cfg.rotary_dim)
        self.eps = float(cfg.rmsnorm_eps)
        self.fitness_bound = float(cfg.fitness_bound)
        self.q_chunk_tokens = int(cfg.q_chunk_tokens)

        self.w_q_fit = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.q_fit_norm = PerHeadRMSNorm(cfg.head_dim, eps=cfg.rmsnorm_eps)
        self.w_fit1 = nn.Linear(2 * cfg.d_model, cfg.fit_hidden, bias=False)
        self.w_fit2 = nn.Linear(cfg.fit_hidden, 1, bias=True)

        self.reset_parameters(cfg.init_std)

    def reset_parameters(self, init_std: float) -> None:
        nn.init.normal_(self.w_q_fit.weight, mean=0.0, std=init_std)
        nn.init.ones_(self.q_fit_norm.weight)
        nn.init.normal_(self.w_fit1.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_fit2.weight, mean=0.0, std=init_std)
        nn.init.zeros_(self.w_fit2.bias)

    def forward(
        self,
        h_particles: torch.Tensor,
        k_mem_full: torch.Tensor,
        v_mem_full: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        start_pos: int,
        doc_ids: torch.Tensor | None,
        particle_block_mask: Any = None,
        dense_mask: torch.Tensor | None = None,
        rms_backend: str = "torch",
        qnorm_rope_backend: str = "torch",
    ) -> torch.Tensor:
        """Return bounded FP32 log-fitness `f_logits [B, T, P]`."""
        b, t, p, d = h_particles.shape
        use_fast = h_particles.is_cuda and (rms_backend == "custom" or qnorm_rope_backend == "custom")
        if use_fast:
            rms_fn = get_op("archerfish_rms_free", rms_backend)  # type: ignore[arg-type]
            h_rms = rms_fn(h_particles, self.eps)
            q_raw = self.w_q_fit(h_rms).view(b, t, p, self.n_q_heads, self.head_dim)
            q_bp = get_op("archerfish_qnorm_partial_rope_pack", qnorm_rope_backend)(  # type: ignore[arg-type]
                q_raw, self.q_fit_norm.weight, cos, sin, self.rotary_dim, self.eps
            )
            e_fit = _particle_latch_sdpa_bp(
                q_bp,
                k_mem_full,
                v_mem_full,
                b=b,
                t=t,
                p=p,
                start_pos=start_pos,
                doc_ids=doc_ids,
                particle_block_mask=particle_block_mask,
                dense_mask=dense_mask,
            )
            ue = rms_fn(e_fit, self.eps)
            w1_a, w1_b = self.w_fit1.weight.chunk(2, dim=-1)
            hid = F.silu(F.linear(h_rms, w1_a) + F.linear(ue, w1_b))
            with torch.autocast(device_type=h_particles.device.type, enabled=False):
                raw = F.linear(hid.float(), self.w_fit2.weight.float(), self.w_fit2.bias.float()).squeeze(-1)
                bound = self.fitness_bound
                return bound * torch.tanh(raw / bound)

        h_rms = parameter_free_rms(h_particles, self.eps)
        q = self.w_q_fit(h_rms).view(b, t, p, self.n_q_heads, self.head_dim)
        # Apply PerHeadRMSNorm + exact 50% Partial RoPE at each token position (shared across P particles)
        q = q.permute(0, 3, 1, 2, 4).contiguous()  # [B, H_q, T, P, hd]
        q = self.q_fit_norm(q)
        q_rot = apply_partial_rope_single(
            q.permute(0, 1, 3, 2, 4).reshape(b * p, self.n_q_heads, t, self.head_dim),
            cos,
            sin,
            self.rotary_dim,
        ).view(b, self.n_q_heads, p, t, self.head_dim).permute(0, 1, 3, 2, 4).contiguous()

        e_fit = _particle_latch_sdpa(
            q_rot,
            k_mem_full,
            v_mem_full,
            n_particles=p,
            start_pos=start_pos,
            doc_ids=doc_ids,
            q_chunk_tokens=self.q_chunk_tokens,
        )  # [B, T, P, D]

        with torch.autocast(device_type=h_particles.device.type, enabled=False):
            fit_in = torch.cat(
                (
                    parameter_free_rms(h_particles.float(), self.eps),
                    parameter_free_rms(e_fit.float(), self.eps),
                ),
                dim=-1,
            )  # [B, T, P, 2*D]
            hid = F.silu(F.linear(fit_in, self.w_fit1.weight.float()))
            raw = F.linear(hid, self.w_fit2.weight.float(), self.w_fit2.bias.float()).squeeze(-1)
            # Smooth bounded log-fitness keeps `b_fit` gradient non-zero & prevents OOD softmax saturation!
            bound = self.fitness_bound
            return bound * torch.tanh(raw / bound)


class ParticleForkAndRepel(nn.Module):
    """Cross-Particle Repulsion (`328,192`) + Orthogonal Fork Generator & Exit Norm (`263,168`)."""

    def __init__(self, cfg: Archerfish33ModelConfig) -> None:
        super().__init__()
        self.d_model = int(cfg.d_model)
        self.n_particles = int(cfg.n_particles)
        self.repel_rank = int(cfg.repel_rank)
        self.fork_scale = float(cfg.fork_scale)
        self.tau_resample = float(cfg.tau_resample)

        # Cross-Particle Repulsion (`328,192` params)
        self.repel_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.w_qk_repel = nn.Linear(cfg.d_model, 2 * cfg.repel_rank, bias=False)
        self.w_v_repel = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        # Orthogonal Fork Generator + Exit Norm (`263,168` params)
        self.fork_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.w_fork1 = nn.Linear(cfg.d_model, cfg.fork_hidden, bias=False)
        self.w_fork2 = nn.Linear(cfg.fork_hidden, cfg.d_model, bias=False)
        self.exit_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)

        self.reset_parameters(cfg.init_std, cfg.residual_init_std, cfg.fork_out_init_std)

    def reset_parameters(self, init_std: float, resid_std: float, fork_out_std: float) -> None:
        nn.init.ones_(self.repel_norm.weight)
        nn.init.normal_(self.w_qk_repel.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_v_repel.weight, mean=0.0, std=resid_std)
        nn.init.ones_(self.fork_norm.weight)
        nn.init.normal_(self.w_fork1.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_fork2.weight, mean=0.0, std=fork_out_std)
        nn.init.ones_(self.exit_norm.weight)

    def repel(
        self,
        h_particles: torch.Tensor,
        *,
        rmsnorm_backend: str,
        repel_backend: str = "torch",
    ) -> torch.Tensor:
        """Subtract peer overlap across `P` siblings (`p' != p`) so forked children diverge."""
        b, t, p, d = h_particles.shape
        z = self.repel_norm(h_particles, rmsnorm_backend)  # [B, T, P, D]
        q_r, k_r = self.w_qk_repel(z).chunk(2, dim=-1)  # each [B, T, P, R]
        v_r = self.w_v_repel(z)  # [B, T, P, D]

        if repel_backend == "custom" and h_particles.is_cuda:
            return get_op("archerfish_particle_repel_attn", repel_backend)(  # type: ignore[arg-type]
                h_particles, q_r, k_r, v_r, float(self.repel_rank**-0.5)
            )

        with torch.autocast(device_type=h_particles.device.type, enabled=False):
            scores = torch.matmul(q_r.float(), k_r.float().transpose(-2, -1)) * (self.repel_rank**-0.5)
            eye = torch.eye(p, dtype=torch.bool, device=h_particles.device).view(1, 1, p, p)
            scores = scores.masked_fill(eye, float("-inf"))
            attn = F.softmax(scores, dim=-1)
            peer_overlap = torch.matmul(attn, v_r.float()).to(h_particles.dtype)
        return h_particles - peer_overlap

    def tournament_fork_and_prune(
        self,
        h_particles: torch.Tensor,
        f_logits: torch.Tensor,
        *,
        smc_mode: SMCMode,
        rmsnorm_backend: str,
        fork_backend: str = "torch",
        repel_backend: str = "torch",
        return_parent_indices: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Sequential soft-masking STE top-(P/2) fork-and-prune tournament + repulsive diversity."""
        b, t, p, d = h_particles.shape
        if smc_mode == "single_particle":
            # FLOP-matched P=1 control: zero fork split, zero cross-particle repulsion
            if return_parent_indices:
                ident = torch.arange(p, device=h_particles.device).view(1, 1, p).expand(b, t, p)
                return h_particles, ident
            return h_particles
        if smc_mode == "no_prune_uniform":
            # Disables top-4 pruning & forking; particles evolve as flat unpruned ensemble
            out = self.repel(h_particles, rmsnorm_backend=rmsnorm_backend, repel_backend=repel_backend)
            if return_parent_indices:
                ident = torch.arange(p, device=h_particles.device).view(1, 1, p).expand(b, t, p)
                return out, ident
            return out

        k_keep = p // 2
        delta_fork = self.fork_scale * self.w_fork2(F.silu(self.w_fork1(self.fork_norm(h_particles, rmsnorm_backend))))

        if fork_backend == "custom" and h_particles.is_cuda:
            h_next, topk_idx = get_op("archerfish_smc_tournament_fork", fork_backend)(  # type: ignore[arg-type]
                h_particles, delta_fork, f_logits, self.tau_resample, self.training
            )
        else:
            with torch.autocast(device_type=h_particles.device.type, enabled=False):
                h_f = h_particles.float()
                df_f = delta_fork.float()
                if self.training:
                    # Sequential soft-masking STE top-(P/2) without replacement (fixes static rank_bias_4x8!)
                    rem = f_logits.float()
                    t_rows: list[torch.Tensor] = []
                    idx_rows: list[torch.Tensor] = []
                    tau = self.tau_resample
                    for _ in range(k_keep):
                        p_soft = F.softmax(rem / tau, dim=-1)
                        idx_k = rem.argmax(dim=-1)
                        idx_rows.append(idx_k)
                        p_hard = F.one_hot(idx_k, num_classes=p).to(p_soft.dtype)
                        t_rows.append(p_hard + (p_soft - p_soft.detach()))
                        rem = rem.masked_fill(p_hard.bool(), float("-inf"))
                    topk_idx = torch.stack(idx_rows, dim=-1)  # [B, T, P/2]
                    t_parent = torch.stack(t_rows, dim=-2)  # [B, T, P/2, P]
                    parents = torch.einsum("btkp,btpd->btkd", t_parent, h_f)
                    splits = torch.einsum("btkp,btpd->btkd", t_parent, df_f)
                else:
                    # Exact hard SMC tournament at inference: kill bottom P/2, clone top P/2 into (+delta, -delta)!
                    topk_idx = f_logits.float().topk(k_keep, dim=-1).indices  # [B, T, P/2]
                    idx_exp = topk_idx.unsqueeze(-1).expand(b, t, k_keep, d)
                    parents = h_f.gather(2, idx_exp)
                    splits = df_f.gather(2, idx_exp)

                h_next = torch.cat((parents + splits, parents - splits), dim=2).to(h_particles.dtype)

        out = self.repel(h_next, rmsnorm_backend=rmsnorm_backend, repel_backend=repel_backend)
        if return_parent_indices:
            parent_slots = torch.cat((topk_idx, topk_idx), dim=-1)  # [B, T, P]
            return out, parent_slots
        return out


class Archerfish33Transformer(nn.Module):
    """Archerfish-33M (`32,308,929` params) — Latent SMC Particle Fork-and-Prune Tournament."""

    ARCH = ARCHERFISH33_ARCH
    prefix_cycles = 0
    uses_microbatch_aux = True
    max_forward_batch_size = 1  # Splits B=2 paired microbatches into B=1 forwards for <=12 GiB VRAM!

    def __init__(self, cfg: Archerfish33ModelConfig, kernels: KernelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.kernels = kernels or KernelConfig()
        self._last_microbatch_aux: torch.Tensor | None = None

        td_cfg = cfg.to_trapdoor_moe_config()

        # 1. Trapdoor-24M Donor Front End (`9,276,736` params, exact 12.00 MiB KV cache, exact R=0 prefill!)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=cfg.init_std)

        self.prelude = DensePartialRoPEBlock(td_cfg, cfg.d_ff_prelude)
        self.sync_core = DensePartialRoPEBlock(td_cfg, cfg.d_ff_sync)
        self._init_dense_block(self.prelude, cfg.init_std, cfg.residual_init_std)
        self._init_dense_block(self.sync_core, cfg.init_std, cfg.residual_init_std)

        self.sync_anchor = ConvexAnchorGate(
            cfg.d_model, cfg.anchor_bottleneck, cfg.init_sync_anchor_bias, cfg.rmsnorm_eps
        )
        self.latch = TrapdoorMemoryLatch(td_cfg)
        nn.init.ones_(self.latch.norm.weight)
        nn.init.normal_(self.latch.wk.weight, mean=0.0, std=cfg.init_std)
        nn.init.normal_(self.latch.wv.weight, mean=0.0, std=cfg.init_std)
        nn.init.ones_(self.latch.k_norm.weight)

        # 2. Orthogonal Particle Seeder (`8,192` params)
        self.p_offsets = nn.Parameter(_qr_orthogonal_offsets(cfg.n_particles, cfg.d_model, cfg.p_offset_rms))
        self.w_seed_gain = nn.Linear(cfg.d_model, cfg.n_particles, bias=False)
        nn.init.normal_(self.w_seed_gain.weight, mean=0.0, std=cfg.init_std)

        # 3. Burrow Latch Cross-Attention (`525,376` params) + 48-Expert Particle Core (`19,415,552` params)
        self.burrow_attn_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.burrow_wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.burrow_wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.burrow_q_norm = PerHeadRMSNorm(cfg.head_dim, eps=cfg.rmsnorm_eps)
        self.burrow_mlp_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        nn.init.ones_(self.burrow_attn_norm.weight)
        nn.init.normal_(self.burrow_wq.weight, mean=0.0, std=cfg.init_std)
        nn.init.normal_(self.burrow_wo.weight, mean=0.0, std=cfg.residual_init_std)
        nn.init.ones_(self.burrow_q_norm.weight)
        nn.init.ones_(self.burrow_mlp_norm.weight)

        self.particle_moe = BurrowMicroMoEFFN(td_cfg)
        self.particle_moe.reset_parameters(cfg.init_std, cfg.residual_init_std)
        self.particle_anchor = ConvexAnchorGate(
            cfg.d_model, cfg.anchor_bottleneck, cfg.init_sync_anchor_bias, cfg.rmsnorm_eps
        )

        # 4. Fitness Scorer (`524,609` params) & Repulsion + Fork Generator + Exit Norm (`591,360` params)
        self.fitness = ParticleFitnessScorer(cfg)
        self.tournament = ParticleForkAndRepel(cfg)

        # 5. Token-Wise Coda (`1,967,104` params)
        self.coda_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.coda_w_gate = nn.Linear(cfg.d_model, cfg.d_ff_coda, bias=False)
        self.coda_w_up = nn.Linear(cfg.d_model, cfg.d_ff_coda, bias=False)
        self.coda_w_down = nn.Linear(cfg.d_ff_coda, cfg.d_model, bias=False)
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        nn.init.ones_(self.coda_norm.weight)
        nn.init.normal_(self.coda_w_gate.weight, mean=0.0, std=cfg.init_std)
        nn.init.normal_(self.coda_w_up.weight, mean=0.0, std=cfg.init_std)
        nn.init.normal_(self.coda_w_down.weight, mean=0.0, std=cfg.residual_init_std)
        nn.init.ones_(self.final_norm.weight)

        # RoPE buffers
        rcos, rsin = build_rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_base, torch.device("cpu"))
        self.register_buffer("rope_cos", rcos, persistent=False)
        self.register_buffer("rope_sin", rsin, persistent=False)
        self._block_mask_fn = None

    @staticmethod
    def _init_dense_block(blk: DensePartialRoPEBlock, init_std: float, resid_std: float) -> None:
        for proj in (blk.wq, blk.wk, blk.wv, blk.w_gate, blk.w_up):
            nn.init.normal_(proj.weight, mean=0.0, std=init_std)
        nn.init.normal_(blk.wo.weight, mean=0.0, std=resid_std)
        nn.init.normal_(blk.w_down.weight, mean=0.0, std=resid_std)
        nn.init.ones_(blk.attn_norm.weight)
        nn.init.ones_(blk.mlp_norm.weight)
        nn.init.ones_(blk.q_norm.weight)
        nn.init.ones_(blk.k_norm.weight)

    def consume_microbatch_aux_loss(self) -> torch.Tensor | None:
        loss = self._last_microbatch_aux
        self._last_microbatch_aux = None
        return loss

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def make_cache(
        self,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> Trapdoor24KVCache:
        dev = self.tok_emb.weight.device if device is None else device
        dt = self.tok_emb.weight.dtype if dtype is None else dtype
        if dt == torch.float32 and dev.type == "cuda" and torch.is_autocast_enabled("cuda"):
            dt = torch.get_autocast_dtype("cuda")
        t_max = self.cfg.max_seq_len if max_seq_len is None else int(max_seq_len)
        return Trapdoor24KVCache(
            self.cfg.to_trapdoor_moe_config(),
            batch_size=batch_size,
            max_seq_len=t_max,
            dtype=dt,
            device=dev,
        )

    def _document_mask(self, doc_ids: torch.Tensor):
        if self._block_mask_fn is None:
            self._block_mask_fn = torch.compile(build_intra_doc_block_mask)
        return CompiledFlexAttention(self._block_mask_fn(doc_ids))

    def _particle_block_mask(self, doc_ids: torch.Tensor, p: int):
        if self._block_mask_fn is None:
            self._block_mask_fn = torch.compile(build_intra_doc_block_mask)
        b, t = doc_ids.shape
        doc_bp = doc_ids.unsqueeze(1).expand(b, p, t).reshape(b * p, t).contiguous()
        return self._block_mask_fn(doc_bp)

    def _moe_weight_cache(self, device: torch.device, *, n_tokens: int, cycles: int):
        moe_dec_b = self.kernels.backend_for("trapdoor_moe_decode")
        custom_decode_eligible = (
            n_tokens <= 8
            and moe_dec_b != "torch"
            and self.particle_moe.n_shared_experts == 1
            and self.particle_moe.top_k == 2
        )
        if (
            cycles <= 0
            or n_tokens <= 1
            or custom_decode_eligible
            or not (device.type == "cuda" and hasattr(F, "grouped_mm"))
        ):
            return nullcontext()
        mm_dtype = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else next(self.parameters()).dtype
        )
        return self.particle_moe.grouped_weight_cache(mm_dtype, fuse_gate_up=True)

    @torch.no_grad()
    def reset_load_stats(self) -> None:
        self.particle_moe.reset_load_stats()

    @torch.no_grad()
    def update_load_balance_biases(self, eta: float, *, zero_center: bool = False) -> dict[str, float]:
        return self.particle_moe.update_load_balance_bias(eta, zero_center=zero_center)

    def param_groups(
        self,
        weight_decay: float,
        *,
        use_muon: bool = False,
        muon_weight_decay: float = 0.05,
        core_lr_mult: float = 1.0,
    ) -> list[dict[str, Any]]:
        """Disjoint Muon/AdamW groups adhering strictly to Section 1.2 & Section 11.2 rules."""
        muon_outer: list[nn.Parameter] = [
            self.prelude.wq.weight,
            self.prelude.wk.weight,
            self.prelude.wv.weight,
            self.prelude.wo.weight,
            self.prelude.w_gate.weight,
            self.prelude.w_up.weight,
            self.prelude.w_down.weight,
            self.sync_core.wq.weight,
            self.sync_core.wk.weight,
            self.sync_core.wv.weight,
            self.sync_core.wo.weight,
            self.sync_core.w_gate.weight,
            self.sync_core.w_up.weight,
            self.sync_core.w_down.weight,
            self.latch.wk.weight,
            self.latch.wv.weight,
            self.coda_w_gate.weight,
            self.coda_w_up.weight,
            self.coda_w_down.weight,
        ]
        muon_core: list[nn.Parameter] = [
            self.burrow_wq.weight,
            self.burrow_wo.weight,
            self.particle_moe.shared_w_gate.weight,
            self.particle_moe.shared_w_up.weight,
            self.particle_moe.shared_w_down.weight,
            self.particle_moe.w_gate,
            self.particle_moe.w_up,
            self.particle_moe.w_down,
            self.tournament.w_v_repel.weight,
        ]
        adam_decay: list[nn.Parameter] = [
            self.sync_anchor.w_down.weight,
            self.sync_anchor.w_up.weight,
            self.particle_anchor.w_down.weight,
            self.particle_anchor.w_up.weight,
            self.particle_moe.router.weight,
            self.w_seed_gain.weight,
            self.tournament.w_qk_repel.weight,
            self.fitness.w_q_fit.weight,
            self.fitness.w_fit1.weight,
            self.fitness.w_fit2.weight,
            self.tournament.w_fork1.weight,
            self.tournament.w_fork2.weight,
        ]
        adam_nodecay: list[nn.Parameter] = [
            self.tok_emb.weight,
            self.p_offsets,
            self.prelude.attn_norm.weight,
            self.prelude.mlp_norm.weight,
            self.prelude.q_norm.weight,
            self.prelude.k_norm.weight,
            self.sync_core.attn_norm.weight,
            self.sync_core.mlp_norm.weight,
            self.sync_core.q_norm.weight,
            self.sync_core.k_norm.weight,
            self.sync_anchor.w_up.bias,
            self.latch.norm.weight,
            self.latch.k_norm.weight,
            self.burrow_attn_norm.weight,
            self.burrow_q_norm.weight,
            self.burrow_mlp_norm.weight,
            self.particle_anchor.w_up.bias,
            self.fitness.q_fit_norm.weight,
            self.fitness.w_fit2.bias,
            self.tournament.repel_norm.weight,
            self.tournament.fork_norm.weight,
            self.tournament.exit_norm.weight,
            self.coda_norm.weight,
            self.final_norm.weight,
        ]

        groups: list[dict[str, Any]] = []
        if use_muon:
            groups.append({"params": muon_outer, "use_muon": True, "weight_decay": muon_weight_decay, "lr_mult": 1.0})
            groups.append(
                {"params": muon_core, "use_muon": True, "weight_decay": muon_weight_decay, "lr_mult": core_lr_mult}
            )
        else:
            adam_decay = muon_outer + muon_core + adam_decay
        if adam_decay:
            groups.append({"params": adam_decay, "use_muon": False, "weight_decay": weight_decay, "lr_mult": 1.0})
        groups.append({"params": adam_nodecay, "use_muon": False, "weight_decay": 0.0, "lr_mult": 1.0})
        return groups

    def _run_front_end(
        self,
        input_ids: torch.Tensor,
        *,
        cache: Trapdoor24KVCache | None,
        intra_doc_mask: bool | None,
        use_flex_mask: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, int]:
        b, t = input_ids.shape
        start_pos = 0 if cache is None else cache.seq_len
        end_pos = start_pos + t
        cos = self.rope_cos[:, :, start_pos:end_pos, :]
        sin = self.rope_sin[:, :, start_pos:end_pos, :]
        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        swiglu_b = self.kernels.backend_for("swiglu")

        use_intra = self.cfg.intra_doc_mask if intra_doc_mask is None else bool(intra_doc_mask)
        doc_ids: torch.Tensor | None = None
        block_mask = None
        dense_mask = None
        if cache is not None:
            all_doc_ids = cache.update_doc_ids(input_ids, self.cfg.eos_id, start_pos)
            if use_intra:
                doc_ids = all_doc_ids
                q_doc = all_doc_ids[:, start_pos:end_pos]
                same_doc = q_doc[:, :, None] == all_doc_ids[:, None, :]
                if t == 1:
                    dense_mask = same_doc[:, None, :, :]
                else:
                    q_pos = torch.arange(start_pos, end_pos, device=input_ids.device).view(t, 1)
                    k_pos = torch.arange(end_pos, device=input_ids.device).view(1, end_pos)
                    dense_mask = (same_doc & (k_pos <= q_pos))[:, None, :, :]
        elif use_intra:
            doc_ids = compute_doc_ids(input_ids, eos_id=self.cfg.eos_id)
            if input_ids.is_cuda and t >= 128 and use_flex_mask:
                block_mask = self._document_mask(doc_ids)
            else:
                dense_mask = build_intra_doc_dense_mask(doc_ids)

        e = self.prelude(
            self.tok_emb(input_ids),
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

        k_mem, v_mem = self.latch(h_sync, cos, sin, rmsnorm_backend=rmsnorm_b)
        if cache is not None:
            k_mem_full, v_mem_full = cache.update(cache.latch_bank_idx, k_mem, v_mem, start_pos)
            cache.seq_len = end_pos
        else:
            k_mem_full, v_mem_full = k_mem, v_mem

        return h_sync, k_mem_full, v_mem_full, doc_ids, dense_mask, start_pos

    def _coda_exit(
        self,
        pooled: torch.Tensor,
        h_sync: torch.Tensor,
        *,
        normalize: bool | None,
        alpha: float | None,
        rmsnorm_b: str,
        swiglu_b: str,
    ) -> torch.Tensor:
        eff_norm = self.cfg.exit_normalize if normalize is None else bool(normalize)
        eff_alpha = self.cfg.exit_sync_alpha if alpha is None else float(alpha)
        x = exit_boundary(pooled, h_sync, normalize=eff_norm, alpha=eff_alpha, eps=self.cfg.rmsnorm_eps)
        z = self.coda_norm(x, rmsnorm_b)
        swiglu_fn = get_op("swiglu", swiglu_b)  # type: ignore[arg-type]
        h_coda = x + self.coda_w_down(swiglu_fn(self.coda_w_gate(z), self.coda_w_up(z)))
        return self.final_norm(h_coda, rmsnorm_b)

    def _particle_burrow_step(
        self,
        h_particles: torch.Tensor,
        h_sync: torch.Tensor,
        k_mem_full: torch.Tensor,
        v_mem_full: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        start_pos: int,
        doc_ids: torch.Tensor | None,
        particle_block_mask: Any,
        dense_mask: torch.Tensor | None,
        rmsnorm_b: str,
        swiglu_b: str,
        moe_dec_b: str,
        rms_free_b: str,
        anchor_blend_b: str,
        qnorm_rope_b: str,
        frozen_idx: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute one SMC particle evolution step: SyncAnchor -> Latch Cross-Attn -> 48+1 Micro-MoE."""
        b, t, p, d = h_particles.shape
        hs_exp = h_sync.unsqueeze(2).expand(b, t, p, d)

        if anchor_blend_b == "custom" and h_particles.is_cuda:
            rms_fn = get_op("archerfish_rms_free", rms_free_b)  # type: ignore[arg-type]
            uh = rms_fn(h_particles, self.particle_anchor.rmsnorm_eps)
            ua_sync = rms_fn(h_sync, self.particle_anchor.rmsnorm_eps)
            w_d1, w_d2 = self.particle_anchor.w_down.weight.chunk(2, dim=-1)
            gate_hid = F.silu(F.linear(uh, w_d1) + F.linear(ua_sync, w_d2).unsqueeze(2))
            gate_logits = self.particle_anchor.w_up(gate_hid)
            h_p = get_op("archerfish_convex_anchor_blend", anchor_blend_b)(h_particles, h_sync, gate_logits)  # type: ignore[arg-type]
        else:
            h_p, _ = self.particle_anchor(h_particles, hs_exp)

        # 1. Particle Latch Cross-Attention (`P*T x k_len`)
        za = self.burrow_attn_norm(h_p, rmsnorm_b)
        q_raw = self.burrow_wq(za).view(b, t, p, self.cfg.n_q_heads, self.cfg.head_dim)
        if qnorm_rope_b == "custom" and q_raw.is_cuda:
            q_bp = get_op("archerfish_qnorm_partial_rope_pack", qnorm_rope_b)(  # type: ignore[arg-type]
                q_raw, self.burrow_q_norm.weight, cos, sin, self.cfg.rotary_dim, self.burrow_q_norm.eps
            )
            attn_out = _particle_latch_sdpa_bp(
                q_bp,
                k_mem_full,
                v_mem_full,
                b=b,
                t=t,
                p=p,
                start_pos=start_pos,
                doc_ids=doc_ids,
                particle_block_mask=particle_block_mask,
                dense_mask=dense_mask,
            )
        else:
            q = q_raw.permute(0, 3, 1, 2, 4).contiguous()  # [B, H_q, T, P, hd]
            q = self.burrow_q_norm(q)
            q_rot = apply_partial_rope_single(
                q.permute(0, 1, 3, 2, 4).reshape(b * p, self.cfg.n_q_heads, t, self.cfg.head_dim),
                cos,
                sin,
                self.cfg.rotary_dim,
            ).view(b, self.cfg.n_q_heads, p, t, self.cfg.head_dim).permute(0, 1, 3, 2, 4).contiguous()

            attn_out = _particle_latch_sdpa(
                q_rot,
                k_mem_full,
                v_mem_full,
                n_particles=p,
                start_pos=start_pos,
                doc_ids=doc_ids,
                q_chunk_tokens=self.cfg.q_chunk_tokens,
            )
        h_p = h_p + self.burrow_wo(attn_out)

        # 2. Shared 48+1 top-2 Micro-MoE across all `B * T * P` particle rows
        zm = self.burrow_mlp_norm(h_p, rmsnorm_b).reshape(b, t * p, d)
        delta = (h_p - hs_exp).reshape(b, t * p, d)
        d_moe, idx = self.particle_moe(
            zm,
            delta,
            swiglu_backend=swiglu_b,
            moe_decode_backend=moe_dec_b,
            frozen_idx=frozen_idx,
            track_load=False,
        )
        return h_p + d_moe.view(b, t, p, d), idx.view(b, t, p, self.cfg.top_k)

    def _compute_wta_diversity_loss(
        self,
        h_particles: torch.Tensor,
        h_sync: torch.Tensor,
        targets: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None,
        aux_roles: torch.Tensor | None,
        normalize: bool | None,
        alpha: float | None,
        rmsnorm_b: str,
        swiglu_b: str,
    ) -> torch.Tensor | None:
        """Gated Winner-Take-All Diversity Loss `wta_coeff * min_p CE(LMHead(Coda(H_p)), y)` on `N_act <= 2,048`."""
        b, t, p, d = h_particles.shape
        device = h_particles.device
        mask = valid_mask.to(device=device, dtype=torch.bool) if valid_mask is not None else targets.ne(-100)
        flat_mask = mask.reshape(-1)
        act_idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
        if act_idx.numel() == 0:
            return None

        # Gate strictly to `<= wta_max_tokens` (prioritizing `role == 2` answer tokens first!)
        cap = int(self.cfg.wta_max_tokens)
        if act_idx.numel() > cap:
            if aux_roles is not None:
                flat_roles = aux_roles.reshape(-1)[act_idx]
                ans_sel = act_idx[flat_roles == ROLE_ANSWER]
                other_sel = act_idx[flat_roles != ROLE_ANSWER]
                if ans_sel.numel() >= cap:
                    act_idx = ans_sel[:cap]
                else:
                    rem = cap - ans_sel.numel()
                    stride = max(1, other_sel.numel() // max(1, rem))
                    act_idx = torch.cat((ans_sel, other_sel[::stride][:rem]), dim=0)
            else:
                stride = max(1, act_idx.numel() // cap)
                act_idx = act_idx[::stride][:cap]

        h_sub = h_particles.reshape(b * t, p, d).index_select(0, act_idx)  # [N_sub, P, D]
        hs_sub = h_sync.reshape(b * t, d).index_select(0, act_idx)  # [N_sub, D]
        y_sub = targets.reshape(-1).index_select(0, act_idx).long()  # [N_sub]

        # Select winning particle per token under no_grad(), then recompute ONLY the winners with grad enabled!
        # This preserves the exact hard-min WTA objective while retaining 1 (not P=8) vocab-sized buffer for backward.
        emb_w = self.tok_emb.weight
        with torch.no_grad():
            best_ce: torch.Tensor | None = None
            win_idx = torch.zeros(h_sub.shape[0], dtype=torch.long, device=device)
            for pi in range(p):
                hp_norm = self.tournament.exit_norm(h_sub[:, pi, :], rmsnorm_b)
                h_out_p = self._coda_exit(
                    hp_norm, hs_sub, normalize=normalize, alpha=alpha, rmsnorm_b=rmsnorm_b, swiglu_b=swiglu_b
                )
                logits_p = F.linear(h_out_p, emb_w)
                with torch.autocast(device_type=device.type, enabled=False):
                    ce_p = F.cross_entropy(logits_p.float(), y_sub, reduction="none")
                if best_ce is None:
                    best_ce = ce_p
                else:
                    better = ce_p < best_ce
                    best_ce = torch.where(better, ce_p, best_ce)
                    win_idx = torch.where(better, pi, win_idx)

        gather_idx = win_idx.view(-1, 1, 1).expand(-1, 1, d)
        h_win = h_sub.gather(1, gather_idx).squeeze(1)  # [N_sub, D]
        hp_win_norm = self.tournament.exit_norm(h_win, rmsnorm_b)
        h_out_win = self._coda_exit(
            hp_win_norm, hs_sub, normalize=normalize, alpha=alpha, rmsnorm_b=rmsnorm_b, swiglu_b=swiglu_b
        )
        logits_win = F.linear(h_out_win, emb_w)
        with torch.autocast(device_type=device.type, enabled=False):
            wta_loss = F.cross_entropy(logits_win.float(), y_sub, reduction="mean")
        return float(self.cfg.wta_loss_coeff) * wta_loss

    @torch.no_grad()
    def _particle_exit_diagnostics(
        self,
        hp_act: torch.Tensor,
        hs_act: torch.Tensor,
        ho_act: torch.Tensor,
        *,
        diag_targets_act: torch.Tensor | None,
        normalize: bool | None,
        alpha: float | None,
        rmsnorm_b: str,
        swiglu_b: str,
    ) -> dict[str, Any]:
        """Compute particle prediction disagreement, oracle vs pooled accuracy, and WTA win distribution."""
        n_act, p, _ = hp_act.shape
        device = hp_act.device
        emb_w = self.tok_emb.weight
        chunk = 512

        disagree_sum = 0.0
        unique_sum = 0.0
        oracle_hits = 0.0
        pooled_hits = 0.0
        valid_target_count = 0
        win_counts = torch.zeros(p, dtype=torch.float64, device=device)

        for c0 in range(0, n_act, chunk):
            c1 = min(n_act, c0 + chunk)
            hp_c = hp_act[c0:c1]
            hs_c = hs_act[c0:c1]
            y_c = diag_targets_act[c0:c1].long() if diag_targets_act is not None else None
            valid_y = y_c.ne(-100) if y_c is not None else None
            y_safe = torch.where(valid_y, y_c, 0) if (y_c is not None and valid_y is not None) else None

            preds_list: list[torch.Tensor] = []
            best_ce: torch.Tensor | None = None
            win_idx = torch.zeros(c1 - c0, dtype=torch.long, device=device)
            for pi in range(p):
                hp_norm = self.tournament.exit_norm(hp_c[:, pi, :], rmsnorm_b)
                h_out_p = self._coda_exit(
                    hp_norm, hs_c, normalize=normalize, alpha=alpha, rmsnorm_b=rmsnorm_b, swiglu_b=swiglu_b
                )
                logits_p = F.linear(h_out_p, emb_w)
                preds_list.append(logits_p.argmax(dim=-1))
                if y_safe is not None:
                    with torch.autocast(device_type=device.type, enabled=False):
                        ce_p = F.cross_entropy(logits_p.float(), y_safe, reduction="none")
                    if best_ce is None:
                        best_ce = ce_p
                    else:
                        better = ce_p < best_ce
                        best_ce = torch.where(better, ce_p, best_ce)
                        win_idx = torch.where(better, pi, win_idx)

            preds = torch.stack(preds_list, dim=-1)  # [nc, P]
            disagree_sum += float((preds != preds[:, :1]).any(dim=-1).float().sum().item())
            sorted_p = preds.sort(dim=-1).values
            unique_sum += float((1 + (sorted_p[:, 1:] != sorted_p[:, :-1]).sum(dim=-1)).float().sum().item())

            if y_c is not None and valid_y is not None and bool(valid_y.any().item()):
                y_v = y_c[valid_y]
                preds_v = preds[valid_y]
                pooled_preds_v = F.linear(ho_act[c0:c1][valid_y], emb_w).argmax(dim=-1)
                oracle_hits += float((preds_v == y_v.unsqueeze(-1)).any(dim=-1).float().sum().item())
                pooled_hits += float((pooled_preds_v == y_v).float().sum().item())
                valid_target_count += int(y_v.numel())
                win_counts += torch.bincount(win_idx[valid_y], minlength=p).to(torch.float64)

        out: dict[str, Any] = {
            "particle_pred_disagreement": disagree_sum / max(1, n_act),
            "particle_unique_preds": unique_sum / max(1, n_act),
        }
        if diag_targets_act is not None:
            if valid_target_count > 0:
                oracle_acc = oracle_hits / valid_target_count
                pooled_acc = pooled_hits / valid_target_count
                win_probs = (win_counts / win_counts.sum().clamp_min(1.0)).float()
                win_ent = float(-(win_probs * win_probs.clamp_min(1e-12).log()).sum().item())
                out.update(
                    {
                        "particle_oracle_acc": oracle_acc,
                        "particle_pooled_acc": pooled_acc,
                        "particle_oracle_gain": oracle_acc - pooled_acc,
                        "particle_wta_win_entropy_norm": win_ent / math.log(float(p)),
                        "particle_wta_max_win_frac": float(win_probs.max().item()),
                        "particle_wta_win_fracs": [float(v) for v in win_probs.tolist()],
                    }
                )
            else:
                out.update(
                    {
                        "particle_oracle_acc": 0.0,
                        "particle_pooled_acc": 0.0,
                        "particle_oracle_gain": 0.0,
                        "particle_wta_win_entropy_norm": 0.0,
                        "particle_wta_max_win_frac": 0.0,
                        "particle_wta_win_fracs": [0.0] * p,
                    }
                )
        return out

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        cycles: int | None = None,
        cache: Trapdoor24KVCache | None = None,
        prefix_only: bool = False,
        smc_mode: SMCMode = "normal",
        normalize: bool | None = None,
        alpha: float | None = None,
        return_diagnostics: bool = False,
        freeze_burrow1_routing: bool = False,
        track_load: bool = False,
        active_mask: torch.Tensor | None = None,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
        aux_targets: torch.Tensor | None = None,
        aux_roles: torch.Tensor | None = None,
        aux_domains: list[str] | None = None,
        diag_targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, None, dict[str, Any] | None]:
        """Run Archerfish-33M returning `(final_hidden, None, diagnostics)` (or `(None, None, None)` if `prefix_only`)."""
        del aux_domains
        if smc_mode not in get_args(SMCMode):
            raise ValueError(f"Unknown smc_mode {smc_mode!r}")

        self._last_microbatch_aux = None
        b, t = input_ids.shape
        device = input_ids.device

        valid_bool: torch.Tensor | None = None
        diag_mask: torch.Tensor | None = None
        if active_mask is not None:
            valid_bool = active_mask.to(device=device, dtype=torch.bool)
            if valid_bool.shape != (b, t):
                raise ValueError(f"Expected active_mask shape {(b, t)}, got {tuple(valid_bool.shape)}")
            diag_mask = valid_bool
        has_active = True
        if return_diagnostics and diag_mask is not None:
            has_active = bool(diag_mask.any().item())

        start_pos = 0 if cache is None else cache.seq_len
        end_pos = start_pos + t
        r_req = self.cfg.default_eval_cycles if cycles is None else int(cycles)
        if r_req < 0 or end_pos > self.cfg.max_seq_len or (cache is not None and end_pos > cache.max_seq_len):
            raise ValueError(f"Invalid cycles={r_req} or end_pos={end_pos} (max_seq_len={self.cfg.max_seq_len})")
        if prefix_only and (cache is None or r_req != 0):
            raise ValueError("prefix_only=True requires a KV cache and cycles=0")
        if cache is not None and (cache.batch_size != b or cache.latch_bank_idx != 1 + self.cfg.r_sync):
            raise ValueError("Incompatible Trapdoor24KVCache shape")

        h_sync, k_mem_full, v_mem_full, doc_ids, dense_mask, start_pos = self._run_front_end(
            input_ids, cache=cache, intra_doc_mask=intra_doc_mask, use_flex_mask=use_flex_mask
        )
        if prefix_only:
            return None, None, None

        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        swiglu_b = self.kernels.backend_for("swiglu")
        moe_dec_b = self.kernels.backend_for("trapdoor_moe_decode")
        rms_free_b = self.kernels.backend_for("archerfish_rms_free")
        anchor_blend_b = self.kernels.backend_for("archerfish_convex_anchor_blend")
        qnorm_rope_b = self.kernels.backend_for("archerfish_qnorm_partial_rope_pack")
        fork_b = self.kernels.backend_for("archerfish_smc_tournament_fork")
        repel_b = self.kernels.backend_for("archerfish_particle_repel_attn")
        cos = self.rope_cos[:, :, start_pos:end_pos, :]
        sin = self.rope_sin[:, :, start_pos:end_pos, :]

        p = self.cfg.n_particles
        d = self.cfg.d_model
        particle_block_mask = (
            self._particle_block_mask(doc_ids, p)
            if (
                r_req > 0
                and qnorm_rope_b == "custom"
                and cache is None
                and doc_ids is not None
                and input_ids.is_cuda
                and t >= 128
                and use_flex_mask
            )
            else None
        )

        if r_req == 0:
            pooled = self.tournament.exit_norm(h_sync, rmsnorm_b)
            h_out = self._coda_exit(
                pooled, h_sync, normalize=normalize, alpha=alpha, rmsnorm_b=rmsnorm_b, swiglu_b=swiglu_b
            )
            diag: dict[str, Any] | None = None
            if return_diagnostics:
                with torch.no_grad():
                    if has_active:
                        hs_act = h_sync.detach().float()[diag_mask] if diag_mask is not None else h_sync.detach().float().reshape(-1, d)
                        h_sync_rms = float(hs_act.pow(2).mean().sqrt().item())
                        ess0 = float(p)
                        cos0 = 1.0
                        surv0 = float(p)
                        surv_frac0 = 1.0
                        uniq0 = 1.0
                    else:
                        h_sync_rms = 0.0
                        ess0 = 0.0
                        cos0 = 0.0
                        surv0 = 0.0
                        surv_frac0 = 0.0
                        uniq0 = 0.0
                    diag = {
                        "r_sync": self.cfg.r_sync,
                        "cycles": 0,
                        "smc_mode": smc_mode,
                        "n_particles": p,
                        "burrow_last_rel_delta": 0.0,
                        "burrow_mean_switch_rate": 0.0,
                        "particle_ess": ess0,
                        "particle_mean_offdiag_cos": cos0,
                        "particle_surviving_ancestors": surv0,
                        "particle_ancestor_survival_frac": surv_frac0,
                        "particle_surviving_ancestors_per_tournament": [],
                        "particle_pred_disagreement": 0.0,
                        "particle_unique_preds": uniq0,
                        "h_sync_rms": h_sync_rms,
                    }
            return h_out, None, diag

        # 1. Seed P=8 orthogonal competing world particles `[B, T, P, D]`
        if smc_mode == "single_particle":
            h_particles = h_sync.unsqueeze(2).expand(b, t, p, d).clone()
        else:
            hs_rms = (
                get_op("archerfish_rms_free", rms_free_b)(h_sync, self.cfg.rmsnorm_eps)  # type: ignore[arg-type]
                if (rms_free_b == "custom" and h_sync.is_cuda)
                else parameter_free_rms(h_sync, self.cfg.rmsnorm_eps)
            )
            seed_gain = 1.0 + torch.tanh(self.w_seed_gain(hs_rms))  # [B, T, P]
            h_particles = h_sync.unsqueeze(2) + seed_gain.unsqueeze(-1) * self.p_offsets.to(h_sync.dtype).view(1, 1, p, d)

        # 2. Execute R SMC steps with fork-and-prune tournaments every `tournament_every` steps (`r = 2, 4, ... < R`)
        use_ckpt = self.cfg.grad_checkpoint_burrow and self.training and torch.is_grad_enabled() and not return_diagnostics
        first_idx: torch.Tensor | None = None
        prev_idx: torch.Tensor | None = None
        prev_parent_slots: torch.Tensor | None = None
        ancestry: torch.Tensor | None = (
            torch.arange(p, device=device).view(1, 1, p).expand(b, t, p) if return_diagnostics else None
        )
        survival_per_tournament: list[float] = []
        switch_rates: list[float] = []
        rel_deltas: list[float] = []
        part_mask = valid_bool.unsqueeze(-1).expand(b, t, p) if valid_bool is not None else None
        diag_part_mask = diag_mask.unsqueeze(-1).expand(b, t, p) if diag_mask is not None else None

        with self._moe_weight_cache(device, n_tokens=b * t * p, cycles=r_req):
            for step in range(1, r_req + 1):
                prev_h = h_particles if return_diagnostics else None
                frozen = first_idx.reshape(b, t * p, self.cfg.top_k) if (freeze_burrow1_routing and step > 1 and first_idx is not None) else None
                do_tournament = (step % self.cfg.tournament_every == 0) and (step < r_req)

                def _run_step(hp, hs, km, vm, c_r, s_r, frz, *, run_tourn=do_tournament):
                    hp_next, ix = self._particle_burrow_step(
                        hp,
                        hs,
                        km,
                        vm,
                        c_r,
                        s_r,
                        start_pos=start_pos,
                        doc_ids=doc_ids,
                        particle_block_mask=particle_block_mask,
                        dense_mask=dense_mask,
                        rmsnorm_b=rmsnorm_b,
                        swiglu_b=swiglu_b,
                        moe_dec_b=moe_dec_b,
                        rms_free_b=rms_free_b,
                        anchor_blend_b=anchor_blend_b,
                        qnorm_rope_b=qnorm_rope_b,
                        frozen_idx=frz,
                    )
                    if run_tourn:
                        f_t = self.fitness(
                            hp_next,
                            km,
                            vm,
                            c_r,
                            s_r,
                            start_pos=start_pos,
                            doc_ids=doc_ids,
                            particle_block_mask=particle_block_mask,
                            dense_mask=dense_mask,
                            rms_backend=rms_free_b,
                            qnorm_rope_backend=qnorm_rope_b,
                        )
                        hp_next = self.tournament.tournament_fork_and_prune(
                            hp_next,
                            f_t,
                            smc_mode=smc_mode,
                            rmsnorm_backend=rmsnorm_b,
                            fork_backend=fork_b,
                            repel_backend=repel_b,
                        )
                    return hp_next, ix

                cur_parent_slots: torch.Tensor | None = None
                if use_ckpt:
                    h_particles, idx = checkpoint(
                        _run_step, h_particles, h_sync, k_mem_full, v_mem_full, cos, sin, frozen, use_reentrant=False
                    )
                elif return_diagnostics:
                    h_particles, idx = self._particle_burrow_step(
                        h_particles,
                        h_sync,
                        k_mem_full,
                        v_mem_full,
                        cos,
                        sin,
                        start_pos=start_pos,
                        doc_ids=doc_ids,
                        particle_block_mask=particle_block_mask,
                        dense_mask=dense_mask,
                        rmsnorm_b=rmsnorm_b,
                        swiglu_b=swiglu_b,
                        moe_dec_b=moe_dec_b,
                        rms_free_b=rms_free_b,
                        anchor_blend_b=anchor_blend_b,
                        qnorm_rope_b=qnorm_rope_b,
                        frozen_idx=frozen,
                    )
                    if do_tournament:
                        f_t = self.fitness(
                            h_particles,
                            k_mem_full,
                            v_mem_full,
                            cos,
                            sin,
                            start_pos=start_pos,
                            doc_ids=doc_ids,
                            particle_block_mask=particle_block_mask,
                            dense_mask=dense_mask,
                            rms_backend=rms_free_b,
                            qnorm_rope_backend=qnorm_rope_b,
                        )
                        h_particles, cur_parent_slots = self.tournament.tournament_fork_and_prune(
                            h_particles,
                            f_t,
                            smc_mode=smc_mode,
                            rmsnorm_backend=rmsnorm_b,
                            fork_backend=fork_b,
                            repel_backend=repel_b,
                            return_parent_indices=True,
                        )
                else:
                    h_particles, idx = _run_step(h_particles, h_sync, k_mem_full, v_mem_full, cos, sin, frozen)

                if track_load:
                    self.particle_moe.record_load(idx, part_mask)
                if step == 1:
                    first_idx = idx.detach()
                if return_diagnostics:
                    with torch.no_grad():
                        if prev_idx is not None:
                            if has_active:
                                prev_cmp = (
                                    prev_idx.gather(
                                        2, prev_parent_slots.unsqueeze(-1).expand(-1, -1, -1, self.cfg.top_k)
                                    )
                                    if prev_parent_slots is not None
                                    else prev_idx
                                )
                                switch_rates.append(_switch_rate(prev_cmp, idx, diag_part_mask))
                            else:
                                switch_rates.append(0.0)
                        prev_idx = idx.detach()
                        prev_parent_slots = cur_parent_slots.detach() if cur_parent_slots is not None else None
                        if cur_parent_slots is not None and ancestry is not None:
                            ancestry = ancestry.gather(2, cur_parent_slots.detach())
                            if has_active:
                                anc_act = ancestry[diag_mask] if diag_mask is not None else ancestry.reshape(-1, p)
                                n_surv = F.one_hot(anc_act, num_classes=p).any(dim=-2).float().sum(dim=-1).mean().item()
                                survival_per_tournament.append(float(n_surv))
                            else:
                                survival_per_tournament.append(0.0)
                        if prev_h is not None:
                            if has_active:
                                cur_f = h_particles.detach().float()
                                prev_f = prev_h.detach().float()
                                if diag_mask is not None:
                                    cur_f = cur_f[diag_mask]
                                    prev_f = prev_f[diag_mask]
                                d_rms = (cur_f - prev_f).pow(2).mean().sqrt()
                                c_rms = cur_f.pow(2).mean().sqrt().clamp_min(1e-6)
                                rel_deltas.append(float((d_rms / c_rms).item()))
                            else:
                                rel_deltas.append(0.0)

        # 3. Final Fitness-Weighted Readout Collapse -> Exit Norm -> Coda
        f_final = self.fitness(
            h_particles,
            k_mem_full,
            v_mem_full,
            cos,
            sin,
            start_pos=start_pos,
            doc_ids=doc_ids,
            particle_block_mask=particle_block_mask,
            dense_mask=dense_mask,
            rms_backend=rms_free_b,
            qnorm_rope_backend=qnorm_rope_b,
        )  # [B, T, P] FP32
        with torch.autocast(device_type=device.type, enabled=False):
            if smc_mode == "no_prune_uniform":
                w_final = torch.full_like(f_final, 1.0 / float(p))
            else:
                w_final = F.softmax(f_final, dim=-1)
            pooled_raw = (w_final.unsqueeze(-1) * h_particles.float()).sum(dim=2).to(h_particles.dtype)

        pooled = self.tournament.exit_norm(pooled_raw, rmsnorm_b)
        h_out = self._coda_exit(
            pooled, h_sync, normalize=normalize, alpha=alpha, rmsnorm_b=rmsnorm_b, swiglu_b=swiglu_b
        )

        # 4. Gated Winner-Take-All Diversity Loss (`N_act <= 2,048`) during training
        if (
            self.training
            and torch.is_grad_enabled()
            and aux_targets is not None
            and self.cfg.wta_loss_coeff > 0.0
        ):
            self._last_microbatch_aux = self._compute_wta_diversity_loss(
                h_particles,
                h_sync,
                aux_targets,
                valid_mask=valid_bool,
                aux_roles=aux_roles,
                normalize=normalize,
                alpha=alpha,
                rmsnorm_b=rmsnorm_b,
                swiglu_b=swiglu_b,
            )

        diag = None
        if return_diagnostics:
            with torch.no_grad():
                if has_active:
                    hp_f = h_particles.detach().float()
                    wf_f = w_final.detach().float()
                    hs_f = h_sync.detach().float()
                    assert ancestry is not None
                    if diag_mask is not None:
                        hp_act = hp_f[diag_mask]
                        wf_act = wf_f[diag_mask]
                        hs_act = hs_f[diag_mask]
                        hp_raw_act = h_particles.detach()[diag_mask]
                        hs_raw_act = h_sync.detach()[diag_mask]
                        ho_raw_act = h_out.detach()[diag_mask]
                        anc_act = ancestry[diag_mask]
                        dt_act = (
                            diag_targets.to(device=device).reshape(b, t)[diag_mask]
                            if diag_targets is not None
                            else None
                        )
                    else:
                        hp_act = hp_f.reshape(-1, p, d)
                        wf_act = wf_f.reshape(-1, p)
                        hs_act = hs_f.reshape(-1, d)
                        hp_raw_act = h_particles.detach().reshape(-1, p, d)
                        hs_raw_act = h_sync.detach().reshape(-1, d)
                        ho_raw_act = h_out.detach().reshape(-1, d)
                        anc_act = ancestry.reshape(-1, p)
                        dt_act = diag_targets.to(device=device).reshape(-1) if diag_targets is not None else None

                    ess = float((1.0 / wf_act.pow(2).sum(dim=-1).clamp_min(1e-8)).mean().item())
                    pnorm = F.normalize(hp_act, dim=-1)
                    gram = torch.einsum("nid,njd->nij", pnorm, pnorm).mean(dim=0)
                    off_mask = ~torch.eye(p, dtype=torch.bool, device=gram.device)
                    offdiag_cos = float(gram[off_mask].mean().item()) if off_mask.any() else 0.0
                    surv_anc = float(F.one_hot(anc_act, num_classes=p).any(dim=-2).float().sum(dim=-1).mean().item())
                    surv_frac = surv_anc / float(p)
                    h_sync_rms = float(hs_act.pow(2).mean().sqrt().item())
                    exit_diag = self._particle_exit_diagnostics(
                        hp_raw_act,
                        hs_raw_act,
                        ho_raw_act,
                        diag_targets_act=dt_act,
                        normalize=normalize,
                        alpha=alpha,
                        rmsnorm_b=rmsnorm_b,
                        swiglu_b=swiglu_b,
                    )
                else:
                    ess = 0.0
                    offdiag_cos = 0.0
                    surv_anc = 0.0
                    surv_frac = 0.0
                    h_sync_rms = 0.0
                    exit_diag = {
                        "particle_pred_disagreement": 0.0,
                        "particle_unique_preds": 0.0,
                    }
                    if diag_targets is not None:
                        exit_diag.update(
                            {
                                "particle_oracle_acc": 0.0,
                                "particle_pooled_acc": 0.0,
                                "particle_oracle_gain": 0.0,
                                "particle_wta_win_entropy_norm": 0.0,
                                "particle_wta_max_win_frac": 0.0,
                                "particle_wta_win_fracs": [0.0] * p,
                            }
                        )

                diag = {
                    "r_sync": self.cfg.r_sync,
                    "cycles": r_req,
                    "smc_mode": smc_mode,
                    "n_particles": p,
                    "burrow_last_rel_delta": rel_deltas[-1] if rel_deltas else 0.0,
                    "burrow_mean_switch_rate": sum(switch_rates) / max(1, len(switch_rates)) if switch_rates else 0.0,
                    "particle_ess": ess,
                    "particle_mean_offdiag_cos": offdiag_cos,
                    "particle_surviving_ancestors": surv_anc,
                    "particle_ancestor_survival_frac": surv_frac,
                    "particle_surviving_ancestors_per_tournament": survival_per_tournament,
                    **exit_diag,
                    "h_sync_rms": h_sync_rms,
                }

        return h_out, None, diag

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        cycles: int | None = None,
        cache: Trapdoor24KVCache | None = None,
        prefix_only: bool = False,
        smc_mode: SMCMode = "normal",
        normalize: bool | None = None,
        alpha: float | None = None,
        return_diagnostics: bool = False,
        freeze_burrow1_routing: bool = False,
        track_load: bool = False,
        active_mask: torch.Tensor | None = None,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
        aux_targets: torch.Tensor | None = None,
        aux_roles: torch.Tensor | None = None,
        aux_domains: list[str] | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any] | None]:
        """Forward pass returning `(logits, loss_or_None, diagnostics)`."""
        standalone_aux = self.training and torch.is_grad_enabled() and targets is not None and aux_targets is None
        eff_aux_targets = targets if standalone_aux else aux_targets
        eff_diag_targets = targets if targets is not None else aux_targets
        h_out, _, diag = self.forward_hidden(
            input_ids,
            cycles=cycles,
            cache=cache,
            prefix_only=prefix_only,
            smc_mode=smc_mode,
            normalize=normalize,
            alpha=alpha,
            return_diagnostics=return_diagnostics,
            freeze_burrow1_routing=freeze_burrow1_routing,
            track_load=track_load,
            active_mask=active_mask,
            intra_doc_mask=intra_doc_mask,
            use_flex_mask=use_flex_mask,
            aux_targets=eff_aux_targets,
            aux_roles=aux_roles,
            aux_domains=aux_domains,
            diag_targets=eff_diag_targets if return_diagnostics else None,
        )
        if prefix_only or h_out is None:
            return None, None, diag

        logits = F.linear(h_out, self.tok_emb.weight)
        loss: torch.Tensor | None = None
        if targets is not None:
            ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
            if standalone_aux:
                aux = self.consume_microbatch_aux_loss()
                loss = ce + (aux if aux is not None else 0.0)
            else:
                loss = ce
        return logits, loss, diag

    @torch.no_grad()
    def generate_asymmetric(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        cycles_answer: int | None = None,
        eos_id: int | None = None,
        smc_mode: SMCMode = "normal",
        compare_options: Any = None,
    ) -> torch.Tensor:
        """Exact `R=0` prompt prefill (`12.00 MiB` KV cache) + `R`-step hard SMC tournament decode."""
        if smc_mode not in get_args(SMCMode):
            raise ValueError(f"Unknown smc_mode {smc_mode!r}")
        if compare_options is not None:
            raise ValueError(f"Archerfish33Transformer does not support compare_options={compare_options!r}")
        if max_new_tokens <= 0:
            return torch.empty((prompt_ids.shape[0], 0), dtype=torch.long, device=prompt_ids.device)

        b, p_len = prompt_ids.shape
        device = prompt_ids.device
        r_ans = self.cfg.default_eval_cycles if cycles_answer is None else int(cycles_answer)
        stop_id = self.cfg.eos_id if eos_id is None else int(eos_id)
        max_len = min(self.cfg.max_seq_len, p_len + max_new_tokens)
        cache = self.make_cache(batch_size=b, max_seq_len=max_len, device=device)

        if p_len > 1:
            self.forward(prompt_ids[:, :-1], cycles=0, cache=cache, prefix_only=True)
        logits, _, _ = self.forward(prompt_ids[:, -1:], cycles=r_ans, cache=cache, smc_mode=smc_mode)
        assert logits is not None
        next_tok = logits[:, -1].argmax(dim=-1, keepdim=True)
        out_tokens = [next_tok]
        finished = next_tok.squeeze(-1) == stop_id

        for _ in range(max_new_tokens - 1):
            if bool(finished.all().item()) or cache.seq_len >= max_len:
                break
            step_logits, _, _ = self.forward(next_tok, cycles=r_ans, cache=cache, smc_mode=smc_mode)
            assert step_logits is not None
            next_tok = step_logits[:, -1].argmax(dim=-1, keepdim=True)
            next_tok = torch.where(finished.unsqueeze(-1), next_tok.new_full((), stop_id), next_tok)
            out_tokens.append(next_tok)
            finished |= next_tok.squeeze(-1) == stop_id

        return torch.cat(out_tokens, dim=1)

    @torch.no_grad()
    def routing_diagnostics(
        self,
        input_ids: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        *,
        cycles: int | None = None,
        targets: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Measure particle ESS, diversity, ancestry survival, disagreement, optional oracle/WTA stats & MoE health."""
        r = self.cfg.default_eval_cycles if cycles is None else int(cycles)
        was_training = self.training
        self.eval()
        self.reset_load_stats()
        try:
            _, _, diag = self.forward_hidden(
                input_ids,
                cycles=r,
                return_diagnostics=True,
                track_load=True,
                active_mask=active_mask,
                use_flex_mask=False,
                diag_targets=targets,
            )
            load = self.update_load_balance_biases(0.0)
        finally:
            self.train(was_training)
        assert diag is not None
        stats: dict[str, float] = {
            "cycles": float(r),
            "particle_ess": float(diag["particle_ess"]),
            "particle_mean_offdiag_cos": float(diag["particle_mean_offdiag_cos"]),
            "particle_surviving_ancestors": float(diag["particle_surviving_ancestors"]),
            "particle_ancestor_survival_frac": float(diag["particle_ancestor_survival_frac"]),
            "particle_pred_disagreement": float(diag["particle_pred_disagreement"]),
            "particle_unique_preds": float(diag["particle_unique_preds"]),
            "burrow_last_rel_delta": float(diag["burrow_last_rel_delta"]),
            "burrow_mean_switch_rate": float(diag["burrow_mean_switch_rate"]),
            "h_sync_rms": float(diag["h_sync_rms"]),
            **{k: float(v) for k, v in load.items()},
        }
        for key in (
            "particle_oracle_acc",
            "particle_pooled_acc",
            "particle_oracle_gain",
            "particle_wta_win_entropy_norm",
            "particle_wta_max_win_frac",
        ):
            if key in diag:
                stats[key] = float(diag[key])
        return stats
