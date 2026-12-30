"""Portia-28M (`28,247,401` params) — Bidirectional `W = 8` Future-Canvas Block Looper.

Architecture:
  - Front End: Trapdoor-24M donor (`Prelude(1,024)` + shared `Sync(1,024) x 4` + `SyncAnchor` + `MemoryLatch`,
    fixed `12.0 MiB` BF16 KV cache @ `B=1, T=2,048`).
  - Training (`1.0x` Memory Strided Block Partitioning):
      * Plain streams: random phase `u ~ Uniform{0..W-1}` disjoint `W=8` blocks (cut cleanly at `<|eos|>` boundaries).
      * Binpack reasoning/twin domains: anchors `a_m` pinned to exact `role == 2` (`ROLE_ANSWER`) starts.
      * Strict block-causal Latch mask: all `W=8` canvas slots of block `m` share anchor `a_m` and attend ONLY
        to `j <= a_m` within `doc_ids[j] == doc_ids[a_m]` (zero future target leakage).
  - Eval / Cached Inference:
      * Each anchor position `t` opens a full `W=8` future draft canvas `[F_0..F_7]` seeded exclusively from
        `h_sync[t]` and attending to `K_mem[<=t]`, reading `w = 0` for exact cached-decode parity and
        `w = 0..7` + `accept_probs` for lossless self-speculative multi-token block decoding.
  - Per-Cycle Loop (`C in {4, 6, 8}`, `C = 6` primary):
      * Gear A: Trapdoor-24M 4-lane Sinkhorn `mHC` + block-causal Latch Cross-Attention + `32+1` top-2 Micro-MoE.
      * Gear B (Future-to-Past Canvas Sync): bidirectional `8x8` self-attention with relative horizon bias `B_rel`
        + centered acausal finite difference `p'_{w+1} - p'_{w-1}` + SwiGLU (`1,024`) broadcast to all 4 lanes.
  - Exit: Weighted 4-lane readout -> `RMS(pool) + 0.1 * RMS(h_sync)` -> Coda SwiGLU (1,280) -> Final norm
    + calibrated Block Acceptance Gate (`W_accept [1, 512] + b_accept [1]`).
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from functools import cache
from typing import Any, Literal, get_args

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import models.trapdoor24.kernels  # noqa: F401
import models.portia28.kernels  # noqa: F401
from models.mantis50.model import Mantis50Transformer
from models.mantis_turbo.model import exit_boundary
from models.portia28.config import PORTIA28_ARCH, Portia28ModelConfig
from models.portia28.kernels.reference import (
    CANVAS_MODE_CAUSAL,
    CANVAS_MODE_DIAGONAL_ISOLATED,
    CANVAS_MODE_NORMAL,
)
from models.trapdoor24.model import (
    PerHeadRMSNorm,
    RMSNorm,
    Trapdoor24KVCache,
)
from shared.blocks import build_intra_doc_dense_mask, compute_doc_ids
from shared.data import ROLE_ANSWER
from shared.kernels.registry import KernelConfig, get_op

CanvasMode = Literal["normal", "causal", "diagonal_isolated"]


def _precompute_rope(max_len: int, rotary_dim: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
    pos = torch.arange(max_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]


def _build_training_block_plan(
    b: int,
    t: int,
    canvas_width: int,
    *,
    doc_ids: torch.Tensor | None,
    aux_roles: torch.Tensor | None,
    phase_u: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Partition each sequence `0..T-1` into disjoint blocks of width `<= W` under a strict `1.0x` slot budget.

    - Cuts blocks at document boundaries (`doc_ids[p] != doc_ids[p-1]`) so no block crosses `<|eos|>`.
    - Pins anchors `a_m` to exact `role == 2` (`ROLE_ANSWER`) starts whenever `aux_roles` is provided.
    - Applies random phase `phase_u in {0..W-1}` to every non-answer segment (`a_m = seg_start + u + m*W`),
      so every document trains uniformly across all `w=0..W-1` without creating extra prefix stub blocks.
    - Enforces per-row `m_cap = max(1, T // W)` (`positions.numel() <= B * T` whenever `T >= W`), prioritizing
      pinned `ROLE_ANSWER` blocks and otherwise keeping blocks in causal prefix order.

    Returns:
        anchor_idx: `[B, M_max]` long anchor index `a_m in [0, T-1]`
        slot_pos: `[B, M_max, W]` long RoPE position `a_m + w`
        slot_valid: `[B, M_max, W]` bool mask of active in-document slots
        inv_slot_idx: `[B, T]` long map from token `t` to its flat slot `m * W + w` (`-1` if uncovered)
    """
    w = int(canvas_width)
    eff_u = 0 if t < w else (int(phase_u) % w)
    m_cap = max(1, t // w)
    ar = torch.arange(t, dtype=torch.long, device=device)
    ar_b = ar.unsqueeze(0).expand(b, t)

    # 1. Forced cuts: position 0, document boundaries, and exact ROLE_ANSWER starts (100% on-device, zero syncs)
    is_cut = torch.zeros((b, t), dtype=torch.bool, device=device)
    is_cut[:, 0] = True
    if doc_ids is not None and t > 1:
        is_cut[:, 1:] |= doc_ids[:, 1:] != doc_ids[:, :-1]
    is_ans_tok: torch.Tensor | None = None
    if aux_roles is not None:
        is_ans_tok = aux_roles == ROLE_ANSWER
        is_cut[:, 0] |= is_ans_tok[:, 0]
        if t > 1:
            is_cut[:, 1:] |= is_ans_tok[:, 1:] & (~is_ans_tok[:, :-1])

    # 2. Segment [seg_start, seg_end) for every position p in [0, T)
    seg_start = torch.cummax(torch.where(is_cut, ar_b, -1), dim=1).values
    if t > 1:
        next_cut_pos = torch.where(is_cut[:, 1:], ar_b[:, 1:], t)
        seg_end_tail = torch.cummin(next_cut_pos.flip(1), dim=1).values.flip(1)
        seg_end = torch.cat((seg_end_tail, torch.full((b, 1), t, dtype=torch.long, device=device)), dim=1)
    else:
        seg_end = torch.full((b, 1), t, dtype=torch.long, device=device)

    # 3. Block anchors & block lengths (random phase eff_u on plain spans, pinned start on ROLE_ANSWER spans)
    offset_in_seg = ar_b - seg_start
    if is_ans_tok is not None:
        seg_is_ans = is_ans_tok.gather(1, seg_start)
        adj_off = torch.where(seg_is_ans, offset_in_seg, offset_in_seg - eff_u)
    else:
        adj_off = offset_in_seg - eff_u
    is_anchor = (adj_off >= 0) & ((adj_off % w) == 0)
    blk_len_all = (seg_end - ar_b).clamp(max=w)

    # 4. Priority selection up to m_cap (prioritizing blocks containing any ROLE_ANSWER token, then causal order)
    if is_ans_tok is not None:
        ans_prefix = torch.cat(
            (torch.zeros((b, 1), dtype=torch.long, device=device), is_ans_tok.long().cumsum(dim=1)), dim=1
        )
        blk_end_all = (ar_b + blk_len_all).clamp(max=t)
        blk_is_ans = (ans_prefix.gather(1, blk_end_all) - ans_prefix.gather(1, ar_b)) > 0
        prio = torch.where(is_anchor, torch.where(blk_is_ans, ar_b, t + ar_b), 2 * t + ar_b)
    else:
        prio = torch.where(is_anchor, t + ar_b, 2 * t + ar_b)

    k_sel = min(m_cap, t)
    top_vals, top_pos = torch.topk(prio, k=k_sel, dim=1, largest=False)
    kept = top_vals < (2 * t)
    sort_key = torch.where(kept, top_pos, t + top_pos)
    order = torch.argsort(sort_key, dim=1)
    kept_sorted = kept.gather(1, order)
    pos_sorted = top_pos.gather(1, order)

    anchor_t = torch.where(kept_sorted, pos_sorted, torch.zeros_like(pos_sorted))
    blen_t = torch.where(kept_sorted, blk_len_all.gather(1, pos_sorted), torch.zeros_like(pos_sorted))
    if k_sel < m_cap:
        pad = m_cap - k_sel
        anchor_t = F.pad(anchor_t, (0, pad))
        blen_t = F.pad(blen_t, (0, pad))

    w_ar = torch.arange(w, dtype=torch.long, device=device).view(1, 1, w)
    pos_t = anchor_t.unsqueeze(-1) + w_ar
    valid_t = w_ar < blen_t.unsqueeze(-1)

    # 5. Build inverse map inv_t: [B, T] -> flat slot m*W + w (-1 if uncovered) via scratch column t
    m_cnt = anchor_t.shape[1]
    flat_pos = pos_t.reshape(b, m_cnt * w)
    flat_val = valid_t.reshape(b, m_cnt * w)
    flat_slot = torch.arange(m_cnt * w, dtype=torch.long, device=device).unsqueeze(0).expand(b, m_cnt * w)
    inv_buf = torch.full((b, t + 1), -1, dtype=torch.long, device=device)
    scatter_pos = torch.where(flat_val, flat_pos, torch.full_like(flat_pos, t))
    inv_buf.scatter_(1, scatter_pos, flat_slot)
    inv_t = inv_buf[:, :t]
    return anchor_t, pos_t, valid_t, inv_t


class FutureCanvasGear(nn.Module):
    """Bidirectional `W=8` Future-Canvas Seeder, `8x8` Self-Attention, Acausal Neighbor-Diff SwiGLU & Acceptance Gate."""

    def __init__(self, cfg: Portia28ModelConfig) -> None:
        super().__init__()
        self.d_model = int(cfg.d_model)
        self.n_q_heads = int(cfg.n_q_heads)
        self.head_dim = int(cfg.head_dim)
        self.canvas_width = int(cfg.canvas_width)
        self.d_ff_canvas = int(cfg.d_ff_canvas)
        self.eps = float(cfg.rmsnorm_eps)

        d, w = self.d_model, self.canvas_width

        # 1. Horizon Canvas Seeder: E_horizon [W, D] + W_canvas_init [D, D]
        self.e_horizon = nn.Parameter(torch.empty(w, d))
        self.w_canvas_init = nn.Linear(d, d, bias=False)

        # 2. Bidirectional 8x8 Canvas Self-Attention
        self.canvas_attn_norm = RMSNorm(d, eps=self.eps)
        self.w_q = nn.Linear(d, d, bias=False)
        self.w_k = nn.Linear(d, d, bias=False)
        self.w_v = nn.Linear(d, d, bias=False)
        self.w_o = nn.Linear(d, d, bias=False)
        self.q_norm = PerHeadRMSNorm(self.head_dim, eps=self.eps)
        self.k_norm = PerHeadRMSNorm(self.head_dim, eps=self.eps)
        self.b_rel = nn.Parameter(torch.empty(w, w))

        # 3. Acausal Neighbor-Diff SwiGLU
        self.canvas_ffn_norm = RMSNorm(d, eps=self.eps)
        self.w_gate = nn.Linear(2 * d, self.d_ff_canvas, bias=False)
        self.w_up = nn.Linear(d, self.d_ff_canvas, bias=False)
        self.w_down = nn.Linear(self.d_ff_canvas, d, bias=False)

        # 4. Block Acceptance Gate: predicts calibrated P(argmax(logits) == y)
        self.w_accept = nn.Linear(d, 1, bias=True)

        self.reset_parameters(cfg.init_std, cfg.residual_init_std)

    def reset_parameters(self, init_std: float, resid_std: float) -> None:
        nn.init.normal_(self.e_horizon, mean=0.0, std=init_std)
        nn.init.normal_(self.w_canvas_init.weight, mean=0.0, std=init_std)
        nn.init.ones_(self.canvas_attn_norm.weight)
        nn.init.normal_(self.w_q.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_k.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_v.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_o.weight, mean=0.0, std=resid_std)
        nn.init.ones_(self.q_norm.weight)
        nn.init.ones_(self.k_norm.weight)
        nn.init.zeros_(self.b_rel)
        nn.init.ones_(self.canvas_ffn_norm.weight)
        nn.init.normal_(self.w_gate.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_up.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_down.weight, mean=0.0, std=resid_std)
        nn.init.zeros_(self.w_accept.weight)
        nn.init.zeros_(self.w_accept.bias)

    def seed_canvas(self, h_anchor: torch.Tensor) -> torch.Tensor:
        """Seed `[B, M, W, D]` draft states from anchor states `h_anchor [B, M, D]`."""
        base = self.w_canvas_init(h_anchor)  # [B, M, D]
        return base.unsqueeze(-2) + self.e_horizon.to(base.dtype).view(1, 1, self.canvas_width, self.d_model)

    def sync_block(
        self,
        lanes_blk: torch.Tensor,
        p_blk: torch.Tensor,
        slot_valid: torch.Tensor | None = None,
        *,
        canvas_mode: CanvasMode,
        rmsnorm_backend: str,
        swiglu_backend: str,
        canvas_attn_backend: str = "torch",
        canvas_diff_backend: str = "torch",
        lane_bcast_backend: str = "torch",
        portia_swiglu_backend: str = "torch",
    ) -> torch.Tensor:
        """Run Gear B (8x8 Canvas Attention + Acausal Neighbor-Diff SwiGLU) and broadcast update to 4 lanes.

        All `W` future draft slots of a block are seeded strictly from `<= a_m` and ALWAYS run unmasked
        across `0..W-1` (matching inference and preventing future EOS / document-length leakage).
        Note: at slot `w = 0`, `causal` and `diagonal_isolated` both sever all incoming future-slot
        dependencies and therefore produce identical `w = 0` logits; they diverge on draft slots `w = 1..W-1`.

        Args:
            lanes_blk: `[M_tot, W, K, D]`
            p_blk: collapsed lane state `[M_tot, W, D]`
            slot_valid: accepted for caller compatibility; intentionally unused inside the canvas
        """
        del slot_valid
        m_tot, w, d = p_blk.shape
        h_n, hd = self.n_q_heads, self.head_dim

        if canvas_mode == "diagonal_isolated":
            mode_id = CANVAS_MODE_DIAGONAL_ISOLATED
        elif canvas_mode == "causal":
            mode_id = CANVAS_MODE_CAUSAL
        else:
            mode_id = CANVAS_MODE_NORMAL

        # 1. Fused PerHeadRMSNorm(Q/K) + 8x8 Canvas Self-Attention + B_rel + P@V
        z_a = self.canvas_attn_norm(p_blk, rmsnorm_backend)
        q_p = self.w_q(z_a).view(m_tot, w, h_n, hd)
        k_p = self.w_k(z_a).view(m_tot, w, h_n, hd)
        v_p = self.w_v(z_a).view(m_tot, w, h_n, hd)
        canvas_attn_fn = get_op("portia_canvas_attn", canvas_attn_backend)  # type: ignore[arg-type]
        attn_out = canvas_attn_fn(
            q_p, k_p, v_p, self.q_norm.weight, self.k_norm.weight, self.b_rel, self.eps, mode_id
        )
        wo_out = self.w_o(attn_out.reshape(m_tot, w, d))

        # 2. Fused residual + canvas_ffn_norm + neighbor finite-diff RMS + concat
        norm_diff_fn = get_op("portia_canvas_norm_diff_cat", canvas_diff_backend)  # type: ignore[arg-type]
        z_norm, gate_in = norm_diff_fn(p_blk, wo_out, self.canvas_ffn_norm.weight, self.eps, mode_id)

        # 3. Neighbor-Diff SwiGLU broadcast back to all 4 lanes
        swiglu_fn = (
            get_op("portia_swiglu", "custom")
            if portia_swiglu_backend == "custom"
            else get_op("swiglu", swiglu_backend)  # type: ignore[arg-type]
        )
        upd = self.w_down(swiglu_fn(self.w_gate(gate_in), self.w_up(z_norm)))
        bcast_fn = get_op("portia_lane_broadcast_add", lane_bcast_backend)  # type: ignore[arg-type]
        return bcast_fn(lanes_blk, upd)


class Portia28Transformer(Mantis50Transformer):
    """Portia-28M (`28,247,401` params) — Bidirectional `W = 8` Future-Canvas Block Looper."""

    ARCH = PORTIA28_ARCH
    prefix_cycles = 0
    uses_microbatch_aux = True
    uses_token_weight_multipliers = True

    def __init__(self, cfg: Portia28ModelConfig, kernels: KernelConfig | None = None) -> None:
        super().__init__(cfg, kernels)
        assert self.base.burrow_core is not None and self.base.burrow_core.uses_mhc
        # Replace Mantis-Turbo's CompareLanes with Portia-28M's Bidirectional Future-Canvas Gear
        self.compare = None  # type: ignore[assignment]
        self.canvas = FutureCanvasGear(cfg)
        self._last_microbatch_aux: torch.Tensor | None = None
        self._last_horizon_weights: torch.Tensor | None = None

        # Extended RoPE table (`max_seq_len + canvas_width`) so future draft offsets `a_m + w` never OOB at `T = max_seq_len`
        rcos, rsin = _precompute_rope(cfg.max_seq_len + cfg.canvas_width, cfg.rotary_dim, cfg.rope_base)
        self.register_buffer("_canvas_rope_cos", rcos, persistent=False)
        self.register_buffer("_canvas_rope_sin", rsin, persistent=False)

    def consume_microbatch_aux_loss(self) -> torch.Tensor | None:
        loss = self._last_microbatch_aux
        self._last_microbatch_aux = None
        return loss

    def consume_token_weight_multipliers(self) -> torch.Tensor | None:
        weights = self._last_horizon_weights
        self._last_horizon_weights = None
        return weights

    def _moe_weight_cache(self, device: torch.device, *, n_tokens: int, cycles: int):
        assert self.base.burrow_core is not None
        if cycles <= 0 or n_tokens <= 1 or not (device.type == "cuda" and hasattr(F, "grouped_mm")):
            return nullcontext()
        mm_dtype = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else next(self.parameters()).dtype
        )
        return self.base.burrow_core.moe.grouped_weight_cache(mm_dtype, fuse_gate_up=True)

    def param_groups(
        self,
        weight_decay: float,
        *,
        use_muon: bool = False,
        muon_weight_decay: float = 0.05,
        core_lr_mult: float = 1.0,
    ) -> list[dict[str, Any]]:
        """Disjoint Muon/AdamW groups: Trapdoor24 + Canvas 2D maps -> Muon; E_horizon/B_rel/norms/accept -> AdamW no-decay."""
        groups = self.base.param_groups(
            weight_decay,
            use_muon=use_muon,
            muon_weight_decay=muon_weight_decay,
            core_lr_mult=core_lr_mult,
        )

        cv = self.canvas
        muon_core: list[nn.Parameter] = [
            cv.w_canvas_init.weight,
            cv.w_q.weight,
            cv.w_k.weight,
            cv.w_v.weight,
            cv.w_o.weight,
            cv.w_gate.weight,
            cv.w_up.weight,
            cv.w_down.weight,
        ]
        adam_decay: list[nn.Parameter] = []
        adam_nodecay: list[nn.Parameter] = [
            cv.e_horizon,
            cv.b_rel,
            cv.q_norm.weight,
            cv.k_norm.weight,
            cv.canvas_attn_norm.weight,
            cv.canvas_ffn_norm.weight,
            cv.w_accept.weight,
            cv.w_accept.bias,
        ]

        if use_muon:
            groups.append(
                {"params": muon_core, "use_muon": True, "weight_decay": muon_weight_decay, "lr_mult": core_lr_mult}
            )
        else:
            adam_decay.extend(muon_core)
        if adam_decay:
            groups.append({"params": adam_decay, "use_muon": False, "weight_decay": weight_decay, "lr_mult": 1.0})
        groups.append({"params": adam_nodecay, "use_muon": False, "weight_decay": 0.0, "lr_mult": 1.0})
        return groups

    def _pool_lanes(self, lanes: torch.Tensor) -> torch.Tensor:
        coda = self.base.coda
        assert coda is not None and coda.w_ro is not None and coda.b_ro is not None
        pool_fn = get_op("portia_lane_pool", self.kernels.backend_for("portia_lane_pool"))  # type: ignore[arg-type]
        return pool_fn(lanes, coda.w_ro, coda.b_ro, self.cfg.rmsnorm_eps)

    @staticmethod
    @cache
    def _latch_flex_kernel():
        from torch.nn.attention.flex_attention import flex_attention

        return torch.compile(flex_attention, dynamic=False)

    @classmethod
    def _block_causal_latch_mask(
        cls, a_exp: torch.Tensor, doc_ids: torch.Tensor | None, k_len: int
    ) -> tuple[Any, Any]:
        from torch.nn.attention.flex_attention import create_block_mask

        b, n_q = a_exp.shape
        eff_docs = doc_ids if doc_ids is not None else torch.zeros((b, k_len), dtype=torch.long, device=a_exp.device)
        a_doc = eff_docs.gather(1, a_exp)

        def mask_mod(bi: Any, _h: Any, qi: Any, ki: Any) -> Any:
            return (ki <= a_exp[bi, qi]) & (eff_docs[bi, ki] == a_doc[bi, qi])

        bmask = create_block_mask(mask_mod, B=b, H=None, Q_LEN=n_q, KV_LEN=k_len, device=a_exp.device)
        return cls._latch_flex_kernel(), bmask

    def _run_canvas_blocks(
        self,
        h_anchor: torch.Tensor,
        slot_pos: torch.Tensor,
        slot_valid: torch.Tensor,
        latch_attn_mask: torch.Tensor | None,
        k_mem_full: torch.Tensor,
        v_mem_full: torch.Tensor,
        *,
        latch_block_mask: Any = None,
        c_req: int,
        canvas_mode: CanvasMode,
        collapse_lanes: bool,
        freeze_burrow1_routing: bool,
        track_load: bool,
        slot_load_mask: torch.Tensor | None,
        return_diagnostics: bool,
        rmsnorm_b: str,
        swiglu_b: str,
        sinkhorn_b: str,
        mhc_sc_b: str,
        mhc_mw_b: str,
        moe_dec_b: str,
    ) -> tuple[torch.Tensor, dict[str, float | int], torch.Tensor]:
        """Execute `c_req` Gear A + Gear B canvas cycles on `[B, M, W]` blocks.

        Returns `(pooled_slots [B, M, W, D], diag_accum, lanes_final [B, M, W, K, D])`, where
        `diag_accum` holds exact chunk-invariant sufficient statistics for switch rate and rel-delta.
        """
        bc = self.base.burrow_core
        assert bc is not None and bc.mhc is not None and bc.p_lane is not None
        b, m_cnt, w = slot_pos.shape
        n_q = m_cnt * w
        d = self.cfg.d_model
        k_l = self.cfg.k_lanes

        # Seed `[B, M, W, D]` draft canvas from anchor states + horizon embeddings
        h_seed = self.canvas.seed_canvas(h_anchor)  # [B, M, W, D]
        h_anchor_exp = h_anchor.unsqueeze(2).expand(b, m_cnt, w, d).reshape(b, n_q, d)
        lanes = (
            h_seed.reshape(b, n_q, d).unsqueeze(-2)
            + bc.p_lane.to(h_seed.dtype).view(1, 1, k_l, d)
        )  # [B, n_q, K, D]

        # Gather exact per-slot RoPE frequencies `[B, 1, n_q, rotary_dim // 2]`
        flat_pos = slot_pos.reshape(b, n_q)
        cos_table = self._canvas_rope_cos[0, 0]  # [max_len+W, r_half]
        sin_table = self._canvas_rope_sin[0, 0]
        q_cos = cos_table[flat_pos].unsqueeze(1)  # [B, 1, n_q, r_half]
        q_sin = sin_table[flat_pos].unsqueeze(1)

        if latch_block_mask is not None:
            k_attn, v_attn = k_mem_full, v_mem_full
        else:
            n_rep = bc.n_q_heads // self.cfg.n_kv_heads
            k_attn = k_mem_full.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_mem_full
            v_attn = v_mem_full.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_mem_full

        sc_fn = get_op("trapdoor_mhc_scatter_combine", mhc_sc_b)  # type: ignore[arg-type]
        mw_fn = get_op("trapdoor_mhc_mix_writeback", mhc_mw_b)  # type: ignore[arg-type]
        read_norm_fn = get_op("portia_mhc_read_norm", self.kernels.backend_for("portia_mhc_read_norm"))  # type: ignore[arg-type]
        q_rope_fn = get_op("portia_q_norm_rope", self.kernels.backend_for("portia_q_norm_rope"))  # type: ignore[arg-type]
        canvas_attn_b = self.kernels.backend_for("portia_canvas_attn")
        canvas_diff_b = self.kernels.backend_for("portia_canvas_norm_diff_cat")
        lane_bcast_b = self.kernels.backend_for("portia_lane_broadcast_add")
        p_swiglu_b = self.kernels.backend_for("portia_swiglu")
        sv_flat = slot_valid.reshape(b * m_cnt, w)

        use_ckpt = self.cfg.grad_checkpoint_burrow and self.training and torch.is_grad_enabled() and not return_diagnostics
        first_idx: torch.Tensor | None = None
        prev_idx: torch.Tensor | None = None
        switch_num = 0.0
        switch_den = 0
        last_delta_sq = 0.0
        last_cur_sq = 0.0
        last_numel = 0

        with self._moe_weight_cache(h_anchor.device, n_tokens=b * n_q, cycles=c_req):
            for cyc in range(c_req):
                prev_lanes = lanes if (return_diagnostics and cyc == c_req - 1) else None
                frozen_for_step = first_idx if (freeze_burrow1_routing and cyc > 0) else None

                def _run_cycle(ln, hs_q, km, vm, frozen):
                    # Gear A: 4-lane mHC + Block-Causal Latch Cross-Attention + 32+1 top-2 Micro-MoE
                    m_mat, alpha_a, beta_a, alpha_m, beta_m, gamma = bc.mhc(
                        ln, hs_q, collapse_lanes=collapse_lanes, sinkhorn_backend=sinkhorn_b
                    )
                    z_a = read_norm_fn(ln, alpha_a, bc.attn_norm.weight, self.cfg.rmsnorm_eps)
                    q_proj = bc.wq(z_a).view(b, n_q, bc.n_q_heads, bc.head_dim)
                    q = q_rope_fn(q_proj, bc.q_norm.weight, q_cos, q_sin, bc.rotary_dim, self.cfg.rmsnorm_eps)
                    if latch_block_mask is not None:
                        flex_fn, bmask = latch_block_mask
                        attn_out = flex_fn(q, km, vm, block_mask=bmask, enable_gqa=(q.shape[1] != km.shape[1]))
                    else:
                        attn_out = F.scaled_dot_product_attention(
                            q, km, vm, attn_mask=latch_attn_mask, is_causal=False
                        )
                    d_attn = bc.wo(attn_out.transpose(1, 2).contiguous().view(b, n_q, d))
                    lanes_mid, u_m = sc_fn(ln, d_attn, beta_a, alpha_m)

                    z_m = bc.mlp_norm(u_m, rmsnorm_b)
                    d_moe, ix = bc.moe(
                        z_m,
                        u_m - hs_q,
                        swiglu_backend=swiglu_b,
                        moe_decode_backend=moe_dec_b,
                        frozen_idx=frozen,
                        track_load=False,
                    )
                    ln_a = mw_fn(lanes_mid, m_mat, hs_q, d_moe, gamma, beta_m)

                    # Gear B: Acausal Bidirectional 8x8 Canvas Sync + Centered Neighbor-Diff SwiGLU
                    ln_blk = ln_a.reshape(b * m_cnt, w, k_l, d)
                    p_blk = self._pool_lanes(ln_blk)
                    ln_b = self.canvas.sync_block(
                        ln_blk,
                        p_blk,
                        sv_flat,
                        canvas_mode=canvas_mode,
                        rmsnorm_backend=rmsnorm_b,
                        swiglu_backend=swiglu_b,
                        canvas_attn_backend=canvas_attn_b,
                        canvas_diff_backend=canvas_diff_b,
                        lane_bcast_backend=lane_bcast_b,
                        portia_swiglu_backend=p_swiglu_b,
                    ).reshape(b, n_q, k_l, d)
                    return ln_b, ix

                if use_ckpt:
                    lanes, idx = checkpoint(
                        _run_cycle,
                        lanes,
                        h_anchor_exp,
                        k_attn,
                        v_attn,
                        frozen_for_step,
                        use_reentrant=False,
                    )
                else:
                    lanes, idx = _run_cycle(lanes, h_anchor_exp, k_attn, v_attn, frozen_for_step)

                if track_load:
                    bc.moe.record_load(idx, slot_load_mask)
                if cyc == 0:
                    first_idx = idx.detach()
                if return_diagnostics:
                    with torch.no_grad():
                        if prev_idx is not None:
                            changed = (idx.sort(dim=-1).values != prev_idx.sort(dim=-1).values).any(dim=-1)
                            if slot_load_mask is not None:
                                changed = changed[slot_load_mask.bool()]
                            switch_num += float(changed.sum().item())
                            switch_den += int(changed.numel())
                        prev_idx = idx.detach()
                        if prev_lanes is not None:
                            cur_f = lanes.detach().float()
                            prev_f = prev_lanes.detach().float()
                            if slot_load_mask is not None:
                                mask_b = slot_load_mask.bool()
                                cur_f = cur_f[mask_b]
                                prev_f = prev_f[mask_b]
                            last_delta_sq += float((cur_f - prev_f).pow(2).sum().item())
                            last_cur_sq += float(cur_f.pow(2).sum().item())
                            last_numel += int(cur_f.numel())

        pooled_slots = self._pool_lanes(lanes).view(b, m_cnt, w, d)
        diag_accum: dict[str, float | int] = {
            "switch_num": switch_num,
            "switch_den": switch_den,
            "last_delta_sq": last_delta_sq,
            "last_cur_sq": last_cur_sq,
            "last_numel": last_numel,
        }
        return pooled_slots, diag_accum, lanes.view(b, m_cnt, w, k_l, d)

    def _run_front_end(
        self,
        input_ids: torch.Tensor,
        *,
        cache: Trapdoor24KVCache | None,
        intra_doc_mask: bool | None,
        use_flex_mask: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, int]:
        m = self.base
        assert m.prelude is not None and m.sync_core is not None and m.sync_anchor is not None and m.latch is not None
        b, t = input_ids.shape
        start_pos = 0 if cache is None else cache.seq_len
        end_pos = start_pos + t

        cos = m.rope_cos[:, :, start_pos:end_pos, :]
        sin = m.rope_sin[:, :, start_pos:end_pos, :]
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

        e = m.prelude(
            m.tok_emb(input_ids),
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
                h_sync, _ = m.sync_anchor(h_sync, e)
            h_sync = self._sync_block(r)(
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

        k_mem, v_mem = m.latch(h_sync, cos, sin, rmsnorm_backend=rmsnorm_b)
        if cache is not None:
            k_mem_full, v_mem_full = cache.update(cache.latch_bank_idx, k_mem, v_mem, start_pos)
            cache.seq_len = end_pos
        else:
            k_mem_full, v_mem_full = k_mem, v_mem

        return h_sync, k_mem_full, v_mem_full, doc_ids, start_pos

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
        m = self.base
        assert m.coda is not None
        eff_norm = self.cfg.exit_normalize if normalize is None else bool(normalize)
        eff_alpha = self.cfg.exit_sync_alpha if alpha is None else float(alpha)
        x = exit_boundary(pooled, h_sync, normalize=eff_norm, alpha=eff_alpha, eps=self.cfg.rmsnorm_eps)
        z = m.coda.coda_norm(x, rmsnorm_b)
        swiglu_fn = (
            get_op("portia_swiglu", "custom")
            if self.kernels.backend_for("portia_swiglu") == "custom"
            else get_op("swiglu", swiglu_b)  # type: ignore[arg-type]
        )
        h_coda = x + m.coda.w_down(swiglu_fn(m.coda.w_gate(z), m.coda.w_up(z)))
        return m.final_norm(h_coda, rmsnorm_b)

    def forward_canvas_block(
        self,
        input_ids: torch.Tensor,
        *,
        cycles: int | None = None,
        cache: Trapdoor24KVCache | None = None,
        canvas_mode: CanvasMode = "normal",
        collapse_lanes: bool = False,
        intra_doc_mask: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run a full `W=8` future canvas at the last token position and return `(block_logits [B,W,V], accept_probs [B,W])`."""
        if canvas_mode not in get_args(CanvasMode):
            raise ValueError(f"Unknown canvas_mode {canvas_mode!r}")
        b, t = input_ids.shape
        c_req = self.cfg.default_eval_cycles if cycles is None else int(cycles)
        h_sync, k_mem_full, v_mem_full, doc_ids, start_pos = self._run_front_end(
            input_ids, cache=cache, intra_doc_mask=intra_doc_mask, use_flex_mask=False
        )
        w = self.cfg.canvas_width
        last_abs = start_pos + t - 1
        h_anchor = h_sync[:, -1:, :]  # [B, 1, D]
        slot_pos = (last_abs + torch.arange(w, device=input_ids.device, dtype=torch.long)).view(1, 1, w).expand(b, 1, w)
        slot_valid = torch.ones((b, 1, w), dtype=torch.bool, device=input_ids.device)

        k_len = k_mem_full.shape[2]
        latch_mask: torch.Tensor | None = None
        if doc_ids is not None:
            same_doc = doc_ids == doc_ids[:, -1:]  # [B, k_len]
            latch_mask = same_doc.view(b, 1, 1, k_len).expand(b, 1, w, k_len)

        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        swiglu_b = self.kernels.backend_for("swiglu")
        pooled_slots, _, _ = self._run_canvas_blocks(
            h_anchor,
            slot_pos,
            slot_valid,
            latch_mask,
            k_mem_full,
            v_mem_full,
            c_req=c_req,
            canvas_mode=canvas_mode,
            collapse_lanes=collapse_lanes,
            freeze_burrow1_routing=False,
            track_load=False,
            slot_load_mask=None,
            return_diagnostics=False,
            rmsnorm_b=rmsnorm_b,
            swiglu_b=swiglu_b,
            sinkhorn_b=self.kernels.backend_for("trapdoor_sinkhorn"),
            mhc_sc_b=self.kernels.backend_for("trapdoor_mhc_scatter_combine"),
            mhc_mw_b=self.kernels.backend_for("trapdoor_mhc_mix_writeback"),
            moe_dec_b=self.kernels.backend_for("trapdoor_moe_decode"),
        )
        # Match forward(t=1) bit-for-bit on slot 0 (identical [B, 1, D] coda & LM head path)
        p_0 = pooled_slots[:, 0, :1, :]  # [B, 1, D]
        h_out_0 = self._coda_exit(p_0, h_anchor, normalize=None, alpha=None, rmsnorm_b=rmsnorm_b, swiglu_b=swiglu_b)
        logits_0 = F.linear(h_out_0, self.tok_emb.weight)  # [B, 1, V]
        if w > 1:
            p_rest = pooled_slots[:, 0, 1:, :]  # [B, W-1, D]
            hs_rest = h_anchor.expand(b, w - 1, self.cfg.d_model)
            h_out_rest = self._coda_exit(
                p_rest, hs_rest, normalize=None, alpha=None, rmsnorm_b=rmsnorm_b, swiglu_b=swiglu_b
            )
            logits_rest = F.linear(h_out_rest, self.tok_emb.weight)  # [B, W-1, V]
            h_out_w = torch.cat((h_out_0, h_out_rest), dim=1)
            block_logits = torch.cat((logits_0, logits_rest), dim=1)
        else:
            h_out_w = h_out_0
            block_logits = logits_0
        with torch.autocast(device_type=input_ids.device.type, enabled=False):
            accept_probs = torch.sigmoid(
                F.linear(h_out_w.float(), self.canvas.w_accept.weight.float(), self.canvas.w_accept.bias.float()).squeeze(-1)
            )  # [B, W]
        return block_logits, accept_probs

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        cycles: int | None = None,
        cache: Trapdoor24KVCache | None = None,
        prefix_only: bool = False,
        canvas_mode: CanvasMode = "normal",
        collapse_lanes: bool = False,
        normalize: bool | None = None,
        alpha: float | None = None,
        return_diagnostics: bool = False,
        freeze_burrow1_routing: bool = False,
        compare_options: Any = None,
        track_load: bool = False,
        active_mask: torch.Tensor | None = None,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
        use_strided_canvas: bool | None = None,
        aux_targets: torch.Tensor | None = None,
        aux_roles: torch.Tensor | None = None,
        aux_domains: list[str] | None = None,
    ) -> tuple[torch.Tensor | None, None, dict[str, Any] | None]:
        """Forward pass returning `(final_hidden, None, diagnostics)` (or `(None, None, None)` if `prefix_only`)."""
        del aux_domains
        if canvas_mode not in get_args(CanvasMode):
            raise ValueError(f"Unknown canvas_mode {canvas_mode!r}")
        if compare_options is not None:
            raise ValueError(f"Portia28Transformer does not support compare_options={compare_options!r}")

        self._last_microbatch_aux = None
        self._last_horizon_weights = None
        b, t = input_ids.shape
        diag_mask: torch.Tensor | None = None
        valid_bool: torch.Tensor | None = None
        if active_mask is not None:
            valid_bool = active_mask.to(device=input_ids.device, dtype=torch.bool)
            if valid_bool.shape != (b, t):
                raise ValueError(f"Expected active_mask shape {(b, t)}, got {tuple(valid_bool.shape)}")
            if return_diagnostics:
                diag_mask = valid_bool if bool(valid_bool.any().item()) else None

        start_pos = 0 if cache is None else cache.seq_len
        end_pos = start_pos + t
        c_req = self.cfg.default_eval_cycles if cycles is None else int(cycles)

        if c_req < 0 or end_pos > self.cfg.max_seq_len or (cache is not None and end_pos > cache.max_seq_len):
            raise ValueError(f"Invalid cycles={c_req} or end_pos={end_pos} (max_seq_len={self.cfg.max_seq_len})")
        if prefix_only and (cache is None or c_req != 0):
            raise ValueError("prefix_only=True requires a KV cache and cycles=0")
        if cache is not None:
            self._validate_cache(cache, b, c_req)

        h_sync, k_mem_full, v_mem_full, doc_ids, start_pos = self._run_front_end(
            input_ids, cache=cache, intra_doc_mask=intra_doc_mask, use_flex_mask=use_flex_mask
        )
        if prefix_only:
            return None, None, None

        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        swiglu_b = self.kernels.backend_for("swiglu")
        sinkhorn_b = self.kernels.backend_for("trapdoor_sinkhorn")
        mhc_sc_b = self.kernels.backend_for("trapdoor_mhc_scatter_combine")
        mhc_mw_b = self.kernels.backend_for("trapdoor_mhc_mix_writeback")
        moe_dec_b = self.kernels.backend_for("trapdoor_moe_decode")

        w = self.cfg.canvas_width
        d = self.cfg.d_model
        k_l = self.cfg.k_lanes
        k_len = k_mem_full.shape[2]
        kv_pos = torch.arange(k_len, device=input_ids.device, dtype=torch.long)

        switch_num = 0.0
        switch_den = 0
        last_delta_sq = 0.0
        last_cur_sq = 0.0
        last_numel = 0
        tok_covered: torch.Tensor | None = None

        run_strided = (self.training and cache is None) if use_strided_canvas is None else bool(use_strided_canvas)
        if run_strided and cache is not None:
            raise ValueError("use_strided_canvas=True is not supported with a KV cache")

        if run_strided:
            # 1.0x-memory strided W=8 block partitioning (random phase u on plain spans, pinned role==2 starts on twins)
            phase_u = int(torch.randint(0, w, (1,)).item())
            anchor_idx, slot_pos, slot_valid, inv_slot_idx = _build_training_block_plan(
                b,
                t,
                w,
                doc_ids=doc_ids,
                aux_roles=aux_roles,
                phase_u=phase_u,
                device=input_ids.device,
            )
            m_cnt = anchor_idx.shape[1]
            h_anchor = h_sync.gather(1, anchor_idx.unsqueeze(-1).expand(b, m_cnt, d))  # [B, M, D]

            # Strict block-causal Latch mask: slot (m, w) attends ONLY to j <= a_m within doc_ids[j] == doc_ids[a_m]
            a_exp = anchor_idx.unsqueeze(-1).expand(b, m_cnt, w).reshape(b, m_cnt * w)  # [B, n_q]
            n_q = m_cnt * w
            latch_block_mask = None
            latch_mask: torch.Tensor | None = None
            if use_flex_mask and input_ids.is_cuda and n_q == k_len and n_q >= 128:
                latch_block_mask = self._block_causal_latch_mask(a_exp, doc_ids, k_len)
            else:
                allow = kv_pos.view(1, 1, k_len) <= a_exp.unsqueeze(-1)  # [B, n_q, T]
                if doc_ids is not None:
                    a_doc = doc_ids.gather(1, a_exp)  # [B, n_q]
                    allow = allow & (doc_ids.unsqueeze(1) == a_doc.unsqueeze(-1))
                latch_mask = allow.unsqueeze(1)  # [B, 1, n_q, T]

            # Map per-token active_mask onto flat valid slots so MoE load tracking excludes padding/dummy slots
            slot_load_mask = slot_valid.reshape(b, m_cnt * w)
            if valid_bool is not None:
                clamped_pos = slot_pos.reshape(b, m_cnt * w).clamp(max=t - 1)
                slot_load_mask = slot_load_mask & valid_bool.gather(1, clamped_pos)

            pooled_slots, diag_acc, lanes_slots = self._run_canvas_blocks(
                h_anchor,
                slot_pos,
                slot_valid,
                latch_mask,
                k_mem_full,
                v_mem_full,
                latch_block_mask=latch_block_mask,
                c_req=c_req,
                canvas_mode=canvas_mode,
                collapse_lanes=collapse_lanes,
                freeze_burrow1_routing=freeze_burrow1_routing,
                track_load=track_load,
                slot_load_mask=slot_load_mask,
                return_diagnostics=return_diagnostics,
                rmsnorm_b=rmsnorm_b,
                swiglu_b=swiglu_b,
                sinkhorn_b=sinkhorn_b,
                mhc_sc_b=mhc_sc_b,
                mhc_mw_b=mhc_mw_b,
                moe_dec_b=moe_dec_b,
            )
            switch_num = float(diag_acc["switch_num"])
            switch_den = int(diag_acc["switch_den"])
            last_delta_sq = float(diag_acc["last_delta_sq"])
            last_cur_sq = float(diag_acc["last_cur_sq"])
            last_numel = int(diag_acc["last_numel"])

            tok_covered = inv_slot_idx >= 0
            safe_inv = inv_slot_idx.clamp_min(0)
            pooled = pooled_slots.reshape(b, m_cnt * w, d).gather(
                1, safe_inv.unsqueeze(-1).expand(b, t, d)
            )
            h_exit_sync = (
                h_anchor.unsqueeze(2)
                .expand(b, m_cnt, w, d)
                .reshape(b, m_cnt * w, d)
                .gather(1, safe_inv.unsqueeze(-1).expand(b, t, d))
            )
            lanes_for_diag = lanes_slots.reshape(b, m_cnt * w, k_l, d).gather(
                1, safe_inv.view(b, t, 1, 1).expand(b, t, k_l, d)
            )
            pooled = torch.where(tok_covered.unsqueeze(-1), pooled, h_sync)
            h_exit_sync = torch.where(tok_covered.unsqueeze(-1), h_exit_sync, h_sync)

            # Horizon discount weights `gamma ** w` (0 on uncovered budget-trimmed/phase-skipped tokens)
            horizon_off = (safe_inv % w).to(torch.float32)
            hw = torch.pow(float(self.cfg.horizon_gamma), horizon_off)
            self._last_horizon_weights = torch.where(tok_covered, hw, torch.zeros_like(hw))
        else:
            # Eval / cached inference / dense-anchor SFT: each position `p` is an anchor opening a full W=8 canvas
            # and reading w=0. Guarantees bit-exact parity between full-sequence eval and cached incremental decode!
            chunk = max(1, int(self.cfg.eval_chunk_tokens))
            pooled_chunks: list[torch.Tensor] = []
            lanes_chunks: list[torch.Tensor] = []
            w_arange = torch.arange(w, device=input_ids.device, dtype=torch.long)

            for c0 in range(0, t, chunk):
                c1 = min(t, c0 + chunk)
                nc = c1 - c0
                h_anc = h_sync[:, c0:c1, :]  # [B, nc, D]
                abs_anchors = start_pos + torch.arange(c0, c1, device=input_ids.device, dtype=torch.long)  # [nc]
                slot_pos = (abs_anchors.unsqueeze(-1) + w_arange.unsqueeze(0)).unsqueeze(0).expand(b, nc, w)
                slot_valid = torch.ones((b, nc, w), dtype=torch.bool, device=input_ids.device)

                if doc_ids is not None:
                    a_exp = abs_anchors.unsqueeze(-1).expand(nc, w).reshape(1, nc * w)  # [1, nc*W]
                    allow = kv_pos.view(1, 1, k_len) <= a_exp.unsqueeze(-1)  # [1, nc*W, k_len]
                    a_doc = doc_ids[:, start_pos + c0 : start_pos + c1].unsqueeze(-1).expand(b, nc, w).reshape(b, nc * w)
                    allow = allow.expand(b, nc * w, k_len) & (doc_ids.unsqueeze(1) == a_doc.unsqueeze(-1))
                    latch_mask = allow.unsqueeze(1)
                elif cache is not None and t == 1:
                    latch_mask = None
                else:
                    a_exp = abs_anchors.unsqueeze(-1).expand(nc, w).reshape(1, nc * w)
                    allow = kv_pos.view(1, 1, k_len) <= a_exp.unsqueeze(-1)
                    latch_mask = allow.unsqueeze(1)

                slot_load_mask: torch.Tensor | None = None
                if (track_load or return_diagnostics) and valid_bool is not None:
                    # Only record w=0 slot mask for per-token diagnostics / eval load parity
                    slot_load_mask = torch.zeros((b, nc, w), dtype=torch.bool, device=input_ids.device)
                    slot_load_mask[:, :, 0] = valid_bool[:, c0:c1]
                    slot_load_mask = slot_load_mask.reshape(b, nc * w)
                elif track_load or return_diagnostics:
                    slot_load_mask = torch.zeros((b, nc, w), dtype=torch.bool, device=input_ids.device)
                    slot_load_mask[:, :, 0] = True
                    slot_load_mask = slot_load_mask.reshape(b, nc * w)

                p_sl, diag_acc, ln_sl = self._run_canvas_blocks(
                    h_anc,
                    slot_pos,
                    slot_valid,
                    latch_mask,
                    k_mem_full,
                    v_mem_full,
                    c_req=c_req,
                    canvas_mode=canvas_mode,
                    collapse_lanes=collapse_lanes,
                    freeze_burrow1_routing=freeze_burrow1_routing,
                    track_load=track_load,
                    slot_load_mask=slot_load_mask,
                    return_diagnostics=return_diagnostics,
                    rmsnorm_b=rmsnorm_b,
                    swiglu_b=swiglu_b,
                    sinkhorn_b=sinkhorn_b,
                    mhc_sc_b=mhc_sc_b,
                    mhc_mw_b=mhc_mw_b,
                    moe_dec_b=moe_dec_b,
                )
                pooled_chunks.append(p_sl[:, :, 0, :])  # exact w=0 output!
                lanes_chunks.append(ln_sl[:, :, 0, :, :])
                if return_diagnostics:
                    switch_num += float(diag_acc["switch_num"])
                    switch_den += int(diag_acc["switch_den"])
                    last_delta_sq += float(diag_acc["last_delta_sq"])
                    last_cur_sq += float(diag_acc["last_cur_sq"])
                    last_numel += int(diag_acc["last_numel"])

            pooled = torch.cat(pooled_chunks, dim=1) if len(pooled_chunks) > 1 else pooled_chunks[0]
            h_exit_sync = h_sync
            lanes_for_diag = torch.cat(lanes_chunks, dim=1) if len(lanes_chunks) > 1 else lanes_chunks[0]

        h_out = self._coda_exit(
            pooled, h_exit_sync, normalize=normalize, alpha=alpha, rmsnorm_b=rmsnorm_b, swiglu_b=swiglu_b
        )

        # Calibrated Block Acceptance Gate auxiliary BCE supervision during training
        if (
            self.training
            and torch.is_grad_enabled()
            and aux_targets is not None
            and self.cfg.accept_loss_coeff > 0.0
        ):
            acc_mask = valid_bool if valid_bool is not None else torch.ones((b, t), dtype=torch.bool, device=h_out.device)
            if tok_covered is not None:
                acc_mask = acc_mask & tok_covered
            acc_mask = acc_mask & (aux_targets != -100)
            with torch.no_grad():
                pred_ids = F.linear(h_out, self.tok_emb.weight).argmax(dim=-1)
                match_tgt = (pred_ids == aux_targets).float()
            with torch.autocast(device_type=h_out.device.type, enabled=False):
                acc_logits = F.linear(
                    h_out.float(), self.canvas.w_accept.weight.float(), self.canvas.w_accept.bias.float()
                ).squeeze(-1)
                acc_m = acc_mask.float()
                acc_per = F.binary_cross_entropy_with_logits(acc_logits, match_tgt, reduction="none")
                acc_bce = (acc_per * acc_m).sum() / acc_m.sum().clamp_min(1.0)
            self._last_microbatch_aux = float(self.cfg.accept_loss_coeff) * acc_bce

        diag: dict[str, Any] | None = None
        if return_diagnostics:
            with torch.no_grad():
                lf_full = lanes_for_diag.detach().float()
                hs_full = h_sync.detach().float()
                pl_full = pooled.detach().float()
                acc_prob_full = torch.sigmoid(
                    F.linear(
                        h_out.detach().float(),
                        self.canvas.w_accept.weight.detach().float(),
                        self.canvas.w_accept.bias.detach().float(),
                    ).squeeze(-1)
                )
                if diag_mask is not None:
                    lf = lf_full[diag_mask]
                    hs_act = hs_full[diag_mask]
                    pl_act = pl_full[diag_mask]
                    ap_act = acc_prob_full[diag_mask]
                else:
                    lf = lf_full.reshape(-1, k_l, d)
                    hs_act = hs_full.reshape(-1, d)
                    pl_act = pl_full.reshape(-1, d)
                    ap_act = acc_prob_full.reshape(-1)
                lnorm = F.normalize(lf, dim=-1)
                gram = torch.einsum("nid,njd->nij", lnorm, lnorm).mean(dim=0)
                off_mask = ~torch.eye(k_l, dtype=torch.bool, device=gram.device)
                lane_rms = lf.pow(2).mean(dim=-1).sqrt().mean(dim=0)
                if last_numel > 0:
                    delta_rms = math.sqrt(last_delta_sq / last_numel)
                    cur_rms = max(math.sqrt(last_cur_sq / last_numel), 1e-6)
                    last_rel_delta = delta_rms / cur_rms
                else:
                    last_rel_delta = 0.0
                mean_switch_rate = (switch_num / switch_den) if switch_den > 0 else 0.0
                diag = {
                    "r_sync": self.cfg.r_sync,
                    "cycles": c_req,
                    "canvas_mode": canvas_mode,
                    "canvas_width": w,
                    "burrow_last_rel_delta": last_rel_delta,
                    "burrow_mean_switch_rate": mean_switch_rate,
                    "lane_mean_offdiag_cos": float(gram[off_mask].mean().item()) if off_mask.any() else 0.0,
                    "lane_rms_min": float(lane_rms.min().item()),
                    "lane_rms_max": float(lane_rms.max().item()),
                    "canvas_accept_prob_mean": float(ap_act.mean().item()),
                    "h_sync_rms": float(hs_act.pow(2).mean().sqrt().item()),
                    "pooled_rms": float(pl_act.pow(2).mean().sqrt().item()),
                }

        return h_out, None, diag

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        cycles: int | None = None,
        cache: Trapdoor24KVCache | None = None,
        prefix_only: bool = False,
        canvas_mode: CanvasMode = "normal",
        collapse_lanes: bool = False,
        normalize: bool | None = None,
        alpha: float | None = None,
        return_diagnostics: bool = False,
        freeze_burrow1_routing: bool = False,
        compare_options: Any = None,
        track_load: bool = False,
        active_mask: torch.Tensor | None = None,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
        use_strided_canvas: bool | None = None,
        aux_targets: torch.Tensor | None = None,
        aux_roles: torch.Tensor | None = None,
        aux_domains: list[str] | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any] | None]:
        eff_aux_targets = aux_targets if aux_targets is not None else targets
        h_out, _, diag = self.forward_hidden(
            input_ids,
            cycles=cycles,
            cache=cache,
            prefix_only=prefix_only,
            canvas_mode=canvas_mode,
            collapse_lanes=collapse_lanes,
            normalize=normalize,
            alpha=alpha,
            return_diagnostics=return_diagnostics,
            freeze_burrow1_routing=freeze_burrow1_routing,
            compare_options=compare_options,
            track_load=track_load,
            active_mask=active_mask,
            intra_doc_mask=intra_doc_mask,
            use_flex_mask=use_flex_mask,
            use_strided_canvas=use_strided_canvas,
            aux_targets=eff_aux_targets,
            aux_roles=aux_roles,
            aux_domains=aux_domains,
        )
        if h_out is None:
            return None, None, diag
        logits = F.linear(h_out, self.tok_emb.weight)
        loss: torch.Tensor | None = None
        if targets is not None:
            hw = self.consume_token_weight_multipliers()
            if hw is not None:
                valid_t = targets != -100
                safe_t = torch.where(valid_t, targets, torch.zeros_like(targets))
                eff_w = hw.to(device=logits.device, dtype=torch.float32) * valid_t.float()
                denom = eff_w.sum()
                per_tok_ce = F.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    safe_t.reshape(-1),
                    reduction="none",
                ).view_as(targets)
                loss = (per_tok_ce * eff_w).sum() / denom.clamp_min(1.0)
            else:
                ce_fn = get_op("cross_entropy", self.kernels.backend_for("cross_entropy"))  # type: ignore[arg-type]
                loss = ce_fn(h_out, self.tok_emb.weight, targets)
            aux = self.consume_microbatch_aux_loss()
            if aux is not None:
                loss = loss + aux
        return logits, loss, diag

    @torch.no_grad()
    def routing_diagnostics(self, ids: torch.Tensor, active_mask: torch.Tensor) -> dict[str, Any]:
        _, _, stats = self.forward_hidden(
            ids,
            cycles=self.cfg.default_eval_cycles,
            active_mask=active_mask,
            return_diagnostics=True,
            use_flex_mask=False,
        )
        assert stats is not None
        return {
            k: stats[k]
            for k in (
                "burrow_mean_switch_rate",
                "canvas_accept_prob_mean",
                "lane_mean_offdiag_cos",
                "burrow_last_rel_delta",
            )
            if k in stats
        }

    @torch.no_grad()
    def generate_asymmetric(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        cycles_answer: int | None = None,
        eos_id: int | None = None,
        canvas_mode: CanvasMode = "normal",
        collapse_lanes: bool = False,
        compare_options: Any = None,
    ) -> torch.Tensor:
        b, p_len = prompt_ids.shape
        if not p_len or max_new_tokens < 0:
            raise ValueError("Expected a nonempty prompt and nonnegative generation length")
        if compare_options is not None:
            raise ValueError(f"Portia28Transformer does not support compare_options={compare_options!r}")
        if max_new_tokens == 0:
            return prompt_ids[:, :0]

        device = prompt_ids.device
        param_dtype = next(self.parameters()).dtype
        use_cuda_bf16 = device.type == "cuda" and param_dtype == torch.float32
        cache_dtype = torch.bfloat16 if use_cuda_bf16 else param_dtype
        c_ans = self.cfg.default_eval_cycles if cycles_answer is None else int(cycles_answer)
        cache = self.make_cache(batch_size=b, max_seq_len=p_len + max_new_tokens + 1, dtype=cache_dtype, device=device)

        step_kw = {"canvas_mode": canvas_mode, "collapse_lanes": collapse_lanes}
        stop_id = self.cfg.eos_id if eos_id is None else int(eos_id)
        out_tokens: list[torch.Tensor] = []

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda_bf16):
            if p_len > 1:
                self.forward(prompt_ids[:, :-1], cycles=0, cache=cache, prefix_only=True)
            logits, _, _ = self.forward(prompt_ids[:, -1:], cycles=c_ans, cache=cache, **step_kw)
            assert logits is not None
            next_tok = logits[:, -1].argmax(dim=-1, keepdim=True)
            out_tokens.append(next_tok)
            if not (b == 1 and int(next_tok.item()) == stop_id):
                for _ in range(max_new_tokens - 1):
                    logits, _, _ = self.forward(next_tok, cycles=c_ans, cache=cache, **step_kw)
                    assert logits is not None
                    next_tok = logits[:, -1].argmax(dim=-1, keepdim=True)
                    out_tokens.append(next_tok)
                    if b == 1 and int(next_tok.item()) == stop_id:
                        break
        return torch.cat(out_tokens, dim=1)

    @torch.no_grad()
    def generate_block_speculative(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        cycles_answer: int | None = None,
        eos_id: int | None = None,
        accept_threshold: float = 0.5,
        canvas_mode: CanvasMode = "normal",
        collapse_lanes: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Lossless self-speculative multi-token block decoding (exact greedy match to `generate_asymmetric`)."""
        b, p_len = prompt_ids.shape
        if b != 1:
            raise ValueError("generate_block_speculative currently supports batch_size=1")
        if not p_len or max_new_tokens <= 0:
            return prompt_ids[:, :0], {"draft_steps": 0.0, "tokens_per_step": 0.0}

        device = prompt_ids.device
        param_dtype = next(self.parameters()).dtype
        use_cuda_bf16 = device.type == "cuda" and param_dtype == torch.float32
        cache_dtype = torch.bfloat16 if use_cuda_bf16 else param_dtype
        c_ans = self.cfg.default_eval_cycles if cycles_answer is None else int(cycles_answer)
        w = self.cfg.canvas_width
        stop_id = self.cfg.eos_id if eos_id is None else int(eos_id)
        cache = self.make_cache(
            batch_size=1, max_seq_len=p_len + max_new_tokens + w + 1, dtype=cache_dtype, device=device
        )

        emitted: list[int] = []
        draft_steps = 0

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda_bf16):
            if p_len > 1:
                self.forward(prompt_ids[:, :-1], cycles=0, cache=cache, prefix_only=True)
            cur_tok = prompt_ids[:, -1:]

            while len(emitted) < max_new_tokens:
                draft_steps += 1
                block_logits, acc_probs = self.forward_canvas_block(
                    cur_tok,
                    cycles=c_ans,
                    cache=cache,
                    canvas_mode=canvas_mode,
                    collapse_lanes=collapse_lanes,
                )
                preds = block_logits[0].argmax(dim=-1).tolist()  # [W]
                probs = acc_probs[0].tolist()  # [W]

                # Slot 0 is ALWAYS exact greedy!
                tok0 = int(preds[0])
                emitted.append(tok0)
                if tok0 == stop_id or len(emitted) >= max_new_tokens:
                    break

                # Collect speculative draft suffix from slots 1..W-1 above accept_threshold
                draft_rest: list[int] = []
                for wi in range(1, w):
                    if len(emitted) + len(draft_rest) >= max_new_tokens:
                        break
                    if probs[wi] < accept_threshold:
                        break
                    draft_rest.append(int(preds[wi]))
                    if preds[wi] == stop_id:
                        break

                if not draft_rest:
                    cur_tok = torch.tensor([[tok0]], dtype=torch.long, device=device)
                    continue

                # Verify drafted tokens [tok0, draft_rest[:-1]] in one batched pass!
                verify_inp = torch.tensor([[tok0, *draft_rest[:-1]]], dtype=torch.long, device=device)
                base_len = cache.seq_len
                ver_logits, _, _ = self.forward(
                    verify_inp,
                    cycles=c_ans,
                    cache=cache,
                    canvas_mode=canvas_mode,
                    collapse_lanes=collapse_lanes,
                )
                assert ver_logits is not None
                ver_preds = ver_logits[0].argmax(dim=-1).tolist()  # verifies draft_rest[0..]

                accepted = 0
                next_seed: int | None = None
                for k_i, drafted_tok in enumerate(draft_rest):
                    ver_tok = int(ver_preds[k_i])
                    if ver_tok == drafted_tok:
                        emitted.append(drafted_tok)
                        accepted += 1
                        if drafted_tok == stop_id or len(emitted) >= max_new_tokens:
                            next_seed = None
                            break
                    else:
                        # First mismatch: emit the exact verified token and rewind KV cache cleanly!
                        emitted.append(ver_tok)
                        cache.seq_len = base_len + k_i + 1
                        next_seed = None if (ver_tok == stop_id or len(emitted) >= max_new_tokens) else ver_tok
                        break
                else:
                    # All drafted tokens accepted! Advance cursor cleanly to the last accepted draft token.
                    next_seed = draft_rest[-1]

                if len(emitted) >= max_new_tokens or emitted[-1] == stop_id or next_seed is None:
                    break
                cur_tok = torch.tensor([[next_seed]], dtype=torch.long, device=device)

        out = torch.tensor([emitted], dtype=torch.long, device=device)
        return out, {
            "draft_steps": float(draft_steps),
            "tokens_per_step": len(emitted) / max(1, draft_steps),
        }
