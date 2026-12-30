"""PistolShrimp-26M (`26,355,776` params) — "Inverted Trapdoor" 32-Piston World-Model Prefill Loop.

Architecture:
  - Stage 1 (Token Encoder, `13,898,816` params): Tied `Emb` + `4` untied dense causal blocks (`Blk_1024`)
    + raw verification `Latch` (`K_raw, V_raw` evicted immediately after prefill!).
  - Piston Compressor (`541,248` params): `P_seed [32, 512]` + `PistonInitCrossAttn` over `(K_raw, V_raw)`.
  - Stage 2 (Shared `PistonLoopCore`, `8,374,464` params, `R_piston in {8, 12, 16}` at prefill):
    Bidirectional `32x32` Piston Self-Attn + Raw-Latch Verification Cross-Attn + `Exp_256(E=16, S=1, top_k=2)`
    Micro-MoE + `SyncAnchor` anchored to `P^{(0)}`.
  - Stage 3 (`1`-Layer Fast Answer Decoder, `3,541,248` params, `0` loops per decoded token):
    `128`-tok Local Sliding Causal Self-Attn + `32`-Piston World Cross-Attn + SwiGLU(`1,280`) + `final_norm`.

Causality & Zero-Leakage Segment-Boundary Piston Folding:
  - Never crosses `<|eos|>` document boundaries; `P_prev` resets at every document start.
  - Structured / twin domains (`.role.bin` `aux_roles`): folds the entire prompt `[doc_start .. ans_start]`
    inclusive into `32` World Pistons and decodes `[ans_start .. doc_end]` via Stage 3 (matching inference!).
  - Plain streams: folds fixed `256`-token chunks causally, detaching `P_prev` across chunk folds (`O(1)` BPTT
    memory) while preserving full gradients from Chunk `c+1`'s Stage-3 decoder into Chunk `c`'s Stage 1+2.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from functools import cache
from typing import Any, Literal, get_args

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import models.pistolshrimp26.kernels  # noqa: F401
from models.pistolshrimp26.config import PISTOLSHRIMP26_ARCH, PistolShrimp26ModelConfig
from models.trapdoor24.model import (
    BurrowMicroMoEFFN,
    ConvexAnchorGate,
    DensePartialRoPEBlock,
    PerHeadRMSNorm,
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

PistonMode = Literal["normal", "zero_loops", "mask_pistons"]


def _build_local_window_block_mask(doc_ids: torch.Tensor, local_window: int) -> Any:
    """Build a reusable `flex_attention` BlockMask for Stage-3 local sliding causal intra-doc attention."""
    from torch.nn.attention.flex_attention import create_block_mask

    b, t = doc_ids.shape

    def mask_mod(bi: Any, _h: Any, qi: Any, ki: Any) -> Any:
        return (qi >= ki) & (qi - ki < local_window) & (doc_ids[bi, qi] == doc_ids[bi, ki])

    return create_block_mask(mask_mod, B=b, H=None, Q_LEN=t, KV_LEN=t, device=doc_ids.device)


def _switch_rate(prev_idx: torch.Tensor, cur_idx: torch.Tensor) -> float:
    same = (prev_idx.unsqueeze(-1) == cur_idx.unsqueeze(-2)).any(dim=-1)
    return float((~same).float().mean().item())


@dataclass(frozen=True)
class _FoldSegment:
    """One causal piston-folding span `[fold_start, fold_end]` consumed by `[cons_start, cons_end]`."""

    batch_idx: int
    fold_start: int
    fold_end: int  # inclusive!
    cons_start: int
    cons_end: int  # inclusive!
    carry_from: int | None  # index of prior `_FoldSegment` in same doc (detached during fold)


def _build_segment_plan(
    batch_size: int,
    seq_len: int,
    chunk_size: int,
    *,
    doc_ids: torch.Tensor | None,
    aux_roles: torch.Tensor | None,
    prompt_end: int | list[int] | tuple[int, ...] | torch.Tensor | None,
    eval_last_trigger: bool,
) -> list[_FoldSegment]:
    """Build strictly causal, document-isolated piston fold segments without reading any future tokens.

    Guarantees:
      - Every consumer token `t` in `[cons_start, cons_end]` only reads pistons folded from `[fold_start, fold_end]`
        where `fold_end <= t` and every token in `[fold_start, fold_end]` has the same `doc_id` as `t`.
      - When `prompt_end` is explicitly given (scalar or per-row sequence/tensor), folds `[doc_start..prompt_end]`
        once with no carry (matching cached prefill) and feeds the solved pistons to `[prompt_end..doc_end]`.
      - When `aux_roles` marks `ROLE_ANSWER (2)` inside a document, folds the complete prompt `[doc_start..ans_start]`
        once with no carry for `[ans_start..doc_end]` (matching inference at every prompt length!), while keeping
        causal detached `chunk_size` folds for any prompt-only tokens strictly preceding `ans_start`.
      - On plain streams, divides each document into causal `chunk_size`-token chunks so Chunk `c` is folded and
        consumed by Chunk `c+1` (with `P_prev` detached across chunk folds).
      - When `eval_last_trigger=True` (unmasked single-prompt eval with no explicit `prompt_end`/`aux_roles`),
        also folds `[doc_start..seq_len-1]` for the final position `seq_len-1` so `final_hidden(x)[:, -1]` matches
        `generate_asymmetric(x)` bit-for-bit without affecting any earlier position `< seq_len-1`!
    """
    segments: list[_FoldSegment] = []
    if doc_ids is not None and aux_roles is not None and doc_ids.device == aux_roles.device:
        # Single fused GPU->CPU transfer instead of two sequential sync round-trips
        both_cpu = torch.stack(
            (doc_ids.detach().to(torch.int32), aux_roles.detach().to(torch.int32)), dim=0
        ).cpu().tolist()
        docs_cpu, roles_cpu = both_cpu[0], both_cpu[1]
    else:
        docs_cpu = doc_ids.detach().cpu().tolist() if doc_ids is not None else None
        roles_cpu = aux_roles.detach().cpu().tolist() if aux_roles is not None else None
    prompt_ends: list[int] | None = None
    if prompt_end is not None:
        if isinstance(prompt_end, int):
            prompt_ends = [prompt_end] * batch_size
        elif isinstance(prompt_end, torch.Tensor):
            pe_list = [int(v) for v in prompt_end.detach().cpu().reshape(-1).tolist()]
            if len(pe_list) == 1:
                prompt_ends = pe_list * batch_size
            elif len(pe_list) == batch_size:
                prompt_ends = pe_list
            else:
                raise ValueError(f"Expected prompt_end length {batch_size}, got {len(pe_list)}")
        else:
            pe_list = [int(v) for v in prompt_end]
            if len(pe_list) != batch_size:
                raise ValueError(f"Expected prompt_end length {batch_size}, got {len(pe_list)}")
            prompt_ends = pe_list

    for b in range(batch_size):
        d_row = docs_cpu[b] if docs_cpu is not None else None
        r_row = roles_cpu[b] if roles_cpu is not None else None
        row_pe = prompt_ends[b] if prompt_ends is not None else None

        # Partition row into document spans `[d0, d1]` inclusive
        doc_spans: list[tuple[int, int]] = []
        if d_row is None:
            doc_spans.append((0, seq_len - 1))
        else:
            d0 = 0
            for pos in range(1, seq_len):
                if d_row[pos] != d_row[pos - 1]:
                    doc_spans.append((d0, pos - 1))
                    d0 = pos
            doc_spans.append((d0, seq_len - 1))

        for d0, d1 in doc_spans:
            # Explicit prompt_end trigger (e.g., prompt-answer eval / parity check / batched loglikelihood)
            if row_pe is not None and d0 <= row_pe <= d1:
                segments.append(
                    _FoldSegment(
                        batch_idx=b,
                        fold_start=d0,
                        fold_end=row_pe,
                        cons_start=row_pe,
                        cons_end=d1,
                        carry_from=None,
                    )
                )
                continue

            # Structured / twin domain trigger: first ROLE_ANSWER position inside this document
            ans_start: int | None = None
            if r_row is not None:
                for pos in range(d0, d1 + 1):
                    if r_row[pos] == ROLE_ANSWER:
                        ans_start = pos
                        break

            if ans_start is not None:
                # Optional causal detached chunk folds strictly for pre-answer prompt tokens (< ans_start)
                prev_seg: int | None = None
                p_cur = d0
                while p_cur + chunk_size <= ans_start - 1:
                    c_end = p_cur + chunk_size - 1
                    next_end = min(ans_start - 1, c_end + chunk_size)
                    seg_idx = len(segments)
                    segments.append(
                        _FoldSegment(
                            batch_idx=b,
                            fold_start=p_cur,
                            fold_end=c_end,
                            cons_start=c_end + 1,
                            cons_end=next_end,
                            carry_from=prev_seg,
                        )
                    )
                    prev_seg = seg_idx
                    p_cur += chunk_size

                # One complete prompt fold `[d0..ans_start]` with no carry (matches cached prefill at any prompt len!)
                segments.append(
                    _FoldSegment(
                        batch_idx=b,
                        fold_start=d0,
                        fold_end=ans_start,
                        cons_start=ans_start,
                        cons_end=d1,
                        carry_from=None,
                    )
                )
                continue

            # Plain stream: fixed causal `chunk_size` chunks `[d0, d0+C-1] -> consumed by [d0+C, d0+2C-1]`
            prev_seg = None
            c0 = d0
            while c0 + chunk_size <= d1:
                c_end = c0 + chunk_size - 1
                cons_end = min(d1, c_end + chunk_size)
                seg_idx = len(segments)
                segments.append(
                    _FoldSegment(
                        batch_idx=b,
                        fold_start=c0,
                        fold_end=c_end,
                        cons_start=c_end + 1,
                        cons_end=cons_end,
                        carry_from=prev_seg,
                    )
                )
                prev_seg = seg_idx
                c0 += chunk_size

            # Single-prompt eval trigger: fold full `[d0..d1]` for the last token `d1` only (zero effect on `< d1`)
            if eval_last_trigger and d1 == seq_len - 1:
                segments.append(
                    _FoldSegment(
                        batch_idx=b,
                        fold_start=d0,
                        fold_end=d1,
                        cons_start=d1,
                        cons_end=d1,
                        carry_from=None,
                    )
                )

    return segments


class PistolShrimp26KVCache:
    """Ultra-compact live generation cache (`<= 0.16 MiB` BF16 @ `B=1`): 128-tok local ring + 32 pre-projected pistons.

    Raw Stage-1 prompt `(K_raw, V_raw)` is evicted completely after prefill finishes!
    """

    def __init__(
        self,
        batch_size: int,
        local_window: int,
        n_pistons: int,
        n_kv_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.batch_size = int(batch_size)
        self.local_window = int(local_window)
        self.n_pistons = int(n_pistons)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self._seq_len = 0  # total absolute tokens seen (used for RoPE positions & ring indexing)
        self.ring_filled = 0  # number of valid entries in local ring buffer (`<= local_window`)
        self.has_pistons = False
        self._ring_doc_ids: torch.Tensor | None = None
        self._eos_count: torch.Tensor | None = None

        # Fixed-size 128-token local sliding window ring buffer (`0.125 MiB` BF16 at B=1)
        self.k_local = torch.empty(
            (batch_size, n_kv_heads, local_window, head_dim), device=device, dtype=dtype
        )
        self.v_local = torch.empty(
            (batch_size, n_kv_heads, local_window, head_dim), device=device, dtype=dtype
        )
        # Pre-projected 32-piston world KV (`32 KiB` BF16 at B=1)
        self.k_piston = torch.zeros(
            (batch_size, n_kv_heads, n_pistons, head_dim), device=device, dtype=dtype
        )
        self.v_piston = torch.zeros(
            (batch_size, n_kv_heads, n_pistons, head_dim), device=device, dtype=dtype
        )

    @property
    def seq_len(self) -> int:
        return self._seq_len

    @seq_len.setter
    def seq_len(self, value: int) -> None:
        val = int(value)
        if val == 0:
            self.reset()
        else:
            self._seq_len = val

    def reset(self) -> None:
        """Reset all cache state so callers (e.g. `shared/bench.py`) reusing a cache start cleanly."""
        self._seq_len = 0
        self.ring_filled = 0
        self.has_pistons = False
        self._ring_doc_ids = None
        self._eos_count = None

    def set_pistons(self, k_p: torch.Tensor, v_p: torch.Tensor) -> None:
        self.k_piston.copy_(k_p.to(self.k_piston.dtype))
        self.v_piston.copy_(v_p.to(self.v_piston.dtype))
        self.has_pistons = True

    def advance_doc_ids(self, input_ids: torch.Tensor, eos_id: int) -> torch.Tensor:
        """Compute per-token document IDs continuing from `_eos_count` and advance `_eos_count`."""
        b = input_ids.shape[0]
        is_eos = (input_ids == int(eos_id)).to(torch.int32)
        if self._eos_count is None or self._eos_count.device != input_ids.device:
            prev_eos = torch.zeros((b, 1), dtype=torch.int32, device=input_ids.device)
        else:
            prev_eos = self._eos_count
        cs = prev_eos + is_eos.cumsum(dim=-1, dtype=torch.int32)
        self._eos_count = cs[:, -1:].clone()
        return cs - is_eos

    def seed_local(
        self,
        k_tail: torch.Tensor,
        v_tail: torch.Tensor,
        *,
        total_len: int,
        doc_ids_tail: torch.Tensor | None = None,
    ) -> None:
        """Seed the local ring buffer with the final `min(total_len, local_window)` prompt tokens."""
        t_tail = k_tail.shape[2]
        w = self.local_window
        if t_tail > w:
            k_tail = k_tail[:, :, -w:, :]
            v_tail = v_tail[:, :, -w:, :]
            if doc_ids_tail is not None:
                doc_ids_tail = doc_ids_tail[:, -w:]
            t_tail = w
        start_abs = total_len - t_tail
        slot_idx = (torch.arange(start_abs, total_len, device=self.k_local.device) % w)
        self.k_local.index_copy_(2, slot_idx, k_tail.to(self.k_local.dtype))
        self.v_local.index_copy_(2, slot_idx, v_tail.to(self.v_local.dtype))
        if doc_ids_tail is not None:
            if self._ring_doc_ids is None or self._ring_doc_ids.device != self.k_local.device:
                self._ring_doc_ids = torch.zeros((self.batch_size, w), dtype=torch.int32, device=self.k_local.device)
            self._ring_doc_ids.index_copy_(1, slot_idx, doc_ids_tail.to(torch.int32))
        else:
            self._ring_doc_ids = None
        self._seq_len = int(total_len)
        self.ring_filled = min(w, t_tail)

    def ordered_local(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Return existing local ring entries `(K, V, doc_ids_or_None)` in chronological order."""
        n_prev = self.ring_filled
        if n_prev == 0:
            empty_kv = self.k_local[:, :, :0, :]
            empty_d = (
                self._ring_doc_ids[:, :0] if self._ring_doc_ids is not None else None
            )
            return empty_kv, empty_kv, empty_d
        oldest = self._seq_len - n_prev
        idx = torch.arange(oldest, self._seq_len, device=self.k_local.device) % self.local_window
        k_prev = self.k_local.index_select(2, idx)
        v_prev = self.v_local.index_select(2, idx)
        d_prev = self._ring_doc_ids.index_select(1, idx) if self._ring_doc_ids is not None else None
        return k_prev, v_prev, d_prev

    def append_local(
        self,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Append `t_new` tokens into ring slots `abs_pos % local_window` and return active `(K, V, docs)`."""
        t_new = k_new.shape[2]
        w = self.local_window
        start_abs = self._seq_len
        if t_new > w:
            k_new = k_new[:, :, -w:, :]
            v_new = v_new[:, :, -w:, :]
            if doc_ids is not None:
                doc_ids = doc_ids[:, -w:]
            start_abs = self._seq_len + (t_new - w)
            write_n = w
        else:
            write_n = t_new

        if write_n == 1:
            s0 = start_abs % w
            self.k_local[:, :, s0 : s0 + 1, :].copy_(k_new.to(self.k_local.dtype))
            self.v_local[:, :, s0 : s0 + 1, :].copy_(v_new.to(self.v_local.dtype))
            if doc_ids is not None:
                if self._ring_doc_ids is None or self._ring_doc_ids.device != self.k_local.device:
                    self._ring_doc_ids = torch.zeros(
                        (self.batch_size, w), dtype=torch.int32, device=self.k_local.device
                    )
                self._ring_doc_ids[:, s0 : s0 + 1].copy_(doc_ids.to(torch.int32))
        else:
            slot_idx = torch.arange(start_abs, start_abs + write_n, device=self.k_local.device) % w
            self.k_local.index_copy_(2, slot_idx, k_new.to(self.k_local.dtype))
            self.v_local.index_copy_(2, slot_idx, v_new.to(self.v_local.dtype))
            if doc_ids is not None:
                if self._ring_doc_ids is None or self._ring_doc_ids.device != self.k_local.device:
                    self._ring_doc_ids = torch.zeros(
                        (self.batch_size, w), dtype=torch.int32, device=self.k_local.device
                    )
                self._ring_doc_ids.index_copy_(1, slot_idx, doc_ids.to(torch.int32))

        self._seq_len += t_new
        self.ring_filled = min(w, self.ring_filled + write_n)
        d_out = self._ring_doc_ids[:, : self.ring_filled] if self._ring_doc_ids is not None else None
        return self.k_local[:, :, : self.ring_filled, :], self.v_local[:, :, : self.ring_filled, :], d_out

    def persistent_bytes(self) -> int:
        return int(
            self.k_local.numel() * self.k_local.element_size()
            + self.v_local.numel() * self.v_local.element_size()
            + self.k_piston.numel() * self.k_piston.element_size()
            + self.v_piston.numel() * self.v_piston.element_size()
        )


class PistonInitCrossAttn(nn.Module):
    """Cross-attention from `32` piston queries into raw Stage-1 Latch `(K_raw, V_raw)` (`524,864` params)."""

    def __init__(self, cfg: PistolShrimp26ModelConfig) -> None:
        super().__init__()
        self.d_model = int(cfg.d_model)
        self.n_q_heads = int(cfg.n_q_heads)
        self.n_kv_heads = int(cfg.n_kv_heads)
        self.head_dim = int(cfg.head_dim)
        self.n_rep = self.n_q_heads // self.n_kv_heads

        self.norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.q_norm = PerHeadRMSNorm(cfg.head_dim, eps=cfg.rmsnorm_eps)

        self.reset_parameters(cfg.init_std, cfg.residual_init_std)

    def reset_parameters(self, init_std: float, resid_std: float) -> None:
        nn.init.ones_(self.norm.weight)
        nn.init.normal_(self.wq.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.wo.weight, mean=0.0, std=resid_std)
        nn.init.ones_(self.q_norm.weight)

    def forward(
        self,
        p_state: torch.Tensor,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
        k_valid: torch.Tensor | None = None,
        rmsnorm_backend: str = "torch",
        xattn_backend: str = "torch",
    ) -> torch.Tensor:
        """Query `[N, M, D]` pistons against `[N, H_kv, L, hd]` raw Latch KV."""
        n, m, d = p_state.shape
        z = self.norm(p_state, rmsnorm_backend)
        q_p = self.wq(z).view(n, m, self.n_q_heads, self.head_dim)
        eff_valid = k_valid
        if eff_valid is None and attn_mask is not None and attn_mask.ndim == 4:
            eff_valid = attn_mask[:, 0, 0, :]
        xattn_fn = get_op("pistol_q_norm_xattn", xattn_backend)  # type: ignore[arg-type]
        out = xattn_fn(q_p, self.q_norm.weight, k_raw, v_raw, eff_valid, self.q_norm.eps)
        return self.wo(out.reshape(n, m, d))


class PistonLoopCore(nn.Module):
    """Shared Stage-2 `PistonLoopCore` (`8,374,464` params): 32x32 Self-Attn + Raw-Latch Verify + 16+1 MoE + SyncAnchor."""

    def __init__(self, cfg: PistolShrimp26ModelConfig) -> None:
        super().__init__()
        self.d_model = int(cfg.d_model)
        self.n_q_heads = int(cfg.n_q_heads)
        self.head_dim = int(cfg.head_dim)

        # 1. Bidirectional 32x32 Piston Self-Attn (`8Q / 8KV`, 1,049,216 params)
        self.p_norm1 = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.self_wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.self_wk = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.self_wv = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.self_wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.self_q_norm = PerHeadRMSNorm(cfg.head_dim, eps=cfg.rmsnorm_eps)
        self.self_k_norm = PerHeadRMSNorm(cfg.head_dim, eps=cfg.rmsnorm_eps)

        # 2. Raw-Latch Verification Cross-Attn (`524,864` params)
        self.verify_xattn = PistonInitCrossAttn(cfg)

        # 3. `Exp_256(E=16, S=1, top_k=2)` + `p_norm3` (`6,701,568` params)
        self.p_norm3 = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.moe = BurrowMicroMoEFFN(cfg.to_trapdoor_moe_config())

        # 4. Convex SyncAnchor (`98,816` params)
        self.sync_anchor = ConvexAnchorGate(
            cfg.d_model, cfg.anchor_bottleneck, cfg.init_sync_anchor_bias, cfg.rmsnorm_eps
        )

        self.reset_parameters(cfg.init_std, cfg.residual_init_std)

    def reset_parameters(self, init_std: float, resid_std: float) -> None:
        nn.init.ones_(self.p_norm1.weight)
        for proj in (self.self_wq, self.self_wk, self.self_wv):
            nn.init.normal_(proj.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.self_wo.weight, mean=0.0, std=resid_std)
        nn.init.ones_(self.self_q_norm.weight)
        nn.init.ones_(self.self_k_norm.weight)
        self.verify_xattn.reset_parameters(init_std, resid_std)
        nn.init.ones_(self.p_norm3.weight)
        self.moe.reset_parameters(init_std, resid_std)

    def forward_step(
        self,
        p_state: torch.Tensor,
        p0: torch.Tensor,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
        k_valid: torch.Tensor | None = None,
        rmsnorm_backend: str = "torch",
        swiglu_backend: str = "torch",
        moe_decode_backend: str = "torch",
        rms_pair_backend: str = "torch",
        sigmoid_blend_backend: str = "torch",
        piston_sa_backend: str = "torch",
        xattn_backend: str = "torch",
        small_moe_backend: str = "torch",
        pistol_swiglu_backend: str = "torch",
        cached_small_w: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        frozen_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n, m, d = p_state.shape
        # 1. Anchor to initial piston seed P0
        if rms_pair_backend == "custom" or sigmoid_blend_backend == "custom":
            sa = self.sync_anchor
            gate_in = get_op("pistol_rms_pair_cat", rms_pair_backend)(p_state, p0, sa.rmsnorm_eps)  # type: ignore[arg-type]
            raw_g = sa.w_up(F.silu(sa.w_down(gate_in)))
            p_state = get_op("pistol_sigmoid_blend", sigmoid_blend_backend)(raw_g, p_state, p0)  # type: ignore[arg-type]
        else:
            p_state, _ = self.sync_anchor(p_state, p0)

        # 2. Bidirectional 32x32 Piston Self-Attention
        z1 = self.p_norm1(p_state, rmsnorm_backend)
        q_p = self.self_wq(z1).view(n, m, self.n_q_heads, self.head_dim)
        k_p = self.self_wk(z1).view(n, m, self.n_q_heads, self.head_dim)
        v_p = self.self_wv(z1).view(n, m, self.n_q_heads, self.head_dim)
        sa_fn = get_op("pistol_piston_self_attn", piston_sa_backend)  # type: ignore[arg-type]
        sa_out = sa_fn(q_p, k_p, v_p, self.self_q_norm.weight, self.self_k_norm.weight, self.self_q_norm.eps)
        p_state = p_state + self.self_wo(sa_out.reshape(n, m, d))

        # 3. Raw-Latch Verification Cross-Attention
        p_state = p_state + self.verify_xattn(
            p_state,
            k_raw,
            v_raw,
            attn_mask=attn_mask,
            k_valid=k_valid,
            rmsnorm_backend=rmsnorm_backend,
            xattn_backend=xattn_backend,
        )

        # 4. 16+1 top-2 Micro-MoE
        z3 = self.p_norm3(p_state, rmsnorm_backend)
        if small_moe_backend == "custom" and z3.is_cuda and (n * m) <= 512:
            moe = self.moe
            delta = parameter_free_rms(p_state - p0, moe.rmsnorm_eps)
            idx, weights = moe.route(torch.cat((z3, delta), dim=-1), frozen_idx)
            sw_fn = (
                get_op("pistol_swiglu", "custom")
                if pistol_swiglu_backend == "custom"
                else get_op("swiglu", swiglu_backend)  # type: ignore[arg-type]
            )
            y_shared = moe.shared_w_down(sw_fn(moe.shared_w_gate(z3), moe.shared_w_up(z3)))
            if cached_small_w is not None:
                wg_c, wu_c, wd_c = cached_small_w
            else:
                wg_c = moe.w_gate.to(z3.dtype)
                wu_c = moe.w_up.to(z3.dtype)
                wd_c = moe.w_down.to(z3.dtype)
            small_moe_fn = get_op("pistol_small_moe", small_moe_backend)  # type: ignore[arg-type]
            y_routed = small_moe_fn(
                z3.reshape(n * m, d),
                idx.reshape(n * m, -1),
                weights.reshape(n * m, -1),
                wg_c,
                wu_c,
                wd_c,
            ).view(n, m, d)
            d_moe = y_shared + y_routed
        else:
            d_moe, idx = self.moe(
                z3,
                p_state - p0,
                swiglu_backend=swiglu_backend,
                moe_decode_backend=moe_decode_backend,
                frozen_idx=frozen_idx,
                track_load=False,
            )
        return p_state + d_moe, idx


class FastAnswerDecoder(nn.Module):
    """Stage-3 `1`-Layer Fast Answer Decoder (`3,541,248` params, `0` loops per decoded token)."""

    def __init__(self, cfg: PistolShrimp26ModelConfig) -> None:
        super().__init__()
        self.d_model = int(cfg.d_model)
        self.n_q_heads = int(cfg.n_q_heads)
        self.n_kv_heads = int(cfg.n_kv_heads)
        self.head_dim = int(cfg.head_dim)
        self.rotary_dim = int(cfg.rotary_dim)
        self.local_window = int(cfg.local_window)
        self.n_rep = self.n_q_heads // self.n_kv_heads
        kv_dim = cfg.kv_dim

        # 1. 128-tok Local Sliding Causal Self-Attn (`787,072` params)
        self.dec_norm1 = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.local_wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.local_wk = nn.Linear(cfg.d_model, kv_dim, bias=False)
        self.local_wv = nn.Linear(cfg.d_model, kv_dim, bias=False)
        self.local_wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.local_q_norm = PerHeadRMSNorm(cfg.head_dim, eps=cfg.rmsnorm_eps)
        self.local_k_norm = PerHeadRMSNorm(cfg.head_dim, eps=cfg.rmsnorm_eps)

        # 2. 32-Piston World Cross-Attn (`787,072` params)
        self.dec_norm2 = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.world_wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.world_wk = nn.Linear(cfg.d_model, kv_dim, bias=False)
        self.world_wv = nn.Linear(cfg.d_model, kv_dim, bias=False)
        self.world_wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.world_q_norm = PerHeadRMSNorm(cfg.head_dim, eps=cfg.rmsnorm_eps)
        self.world_k_norm = PerHeadRMSNorm(cfg.head_dim, eps=cfg.rmsnorm_eps)

        # 3. SwiGLU (`f = 1,280`) + `dec_norm3` + `final_norm` (`1,967,104` params)
        self.dec_norm3 = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff_dec, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff_dec, bias=False)
        self.w_down = nn.Linear(cfg.d_ff_dec, cfg.d_model, bias=False)
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)

        self.reset_parameters(cfg.init_std, cfg.residual_init_std)

    def reset_parameters(self, init_std: float, resid_std: float) -> None:
        for norm in (
            self.dec_norm1,
            self.dec_norm2,
            self.dec_norm3,
            self.final_norm,
            self.local_q_norm,
            self.local_k_norm,
            self.world_q_norm,
            self.world_k_norm,
        ):
            nn.init.ones_(norm.weight)
        for proj in (
            self.local_wq,
            self.local_wk,
            self.local_wv,
            self.world_wq,
            self.world_wk,
            self.world_wv,
            self.w_gate,
            self.w_up,
        ):
            nn.init.normal_(proj.weight, mean=0.0, std=init_std)
        for out_proj in (self.local_wo, self.world_wo, self.w_down):
            nn.init.normal_(out_proj.weight, mean=0.0, std=resid_std)

    def project_pistons_kv(self, p_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pre-project solved `[N, M, D]` pistons into `[N, H_kv, M, hd]` `(K_p, V_p)`."""
        n, m, _ = p_state.shape
        kp = self.world_k_norm(self.world_wk(p_state).view(n, m, self.n_kv_heads, self.head_dim).transpose(1, 2))
        vp = self.world_wv(p_state).view(n, m, self.n_kv_heads, self.head_dim).transpose(1, 2)
        return kp, vp

    @staticmethod
    @cache
    def _local_flex_kernel():
        from torch.nn.attention.flex_attention import flex_attention

        return torch.compile(flex_attention, dynamic=False)

    @staticmethod
    @cache
    def _local_block_mask_fn():
        return torch.compile(_build_local_window_block_mask)

    def _local_window_block_mask(self, b: int, t: int, doc_ids: torch.Tensor | None, device: torch.device):
        eff_docs = doc_ids if doc_ids is not None else torch.zeros((b, t), dtype=torch.long, device=device)
        return self._local_block_mask_fn()(eff_docs, self.local_window)

    def forward_sequence(
        self,
        y_emb: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None,
        segments: list[_FoldSegment],
        piston_states: list[torch.Tensor],
        mask_pistons: bool,
        rmsnorm_backend: str,
        swiglu_backend: str,
        use_flex_mask: bool = True,
        world_xattn_backend: str = "torch",
        pistol_swiglu_backend: str = "torch",
        prebuilt_seg_meta: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Full-sequence Stage-3 decode with 128-tok local sliding window & per-segment 32-piston cross-attn."""
        b, t, d = y_emb.shape
        device = y_emb.device

        # 1. 128-token Local Sliding Causal Self-Attention (strictly intra-doc when doc_ids is present)
        z1 = self.dec_norm1(y_emb, rmsnorm_backend)
        q = self.local_wq(z1).view(b, t, self.n_q_heads, self.head_dim).transpose(1, 2)
        k = self.local_wk(z1).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.local_wv(z1).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_partial_rope_single(self.local_q_norm(q), cos, sin, self.rotary_dim)
        k = apply_partial_rope_single(self.local_k_norm(k), cos, sin, self.rotary_dim)

        if use_flex_mask and y_emb.is_cuda and t >= 128:
            bmask = self._local_window_block_mask(b, t, doc_ids, device)
            local_out = self._local_flex_kernel()(q, k, v, block_mask=bmask, enable_gqa=(self.n_rep > 1))
        else:
            pos = torch.arange(t, device=device)
            diff = pos.unsqueeze(1) - pos.unsqueeze(0)  # [T, T], i - j
            win_mask = (diff >= 0) & (diff < self.local_window)  # [T, T]
            if doc_ids is not None:
                same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)  # [B, T, T]
                local_mask = (win_mask.unsqueeze(0) & same_doc).unsqueeze(1)  # [B, 1, T, T]
            else:
                local_mask = win_mask.view(1, 1, t, t)

            k_exp = k.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k
            v_exp = v.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v
            local_out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=local_mask, is_causal=False)
        y = y_emb + self.local_wo(local_out.transpose(1, 2).contiguous().view(b, t, d))

        # 2. 32-Piston World Cross-Attention (zeroed for Chunk 0 or when `mask_pistons=True`)
        if not mask_pistons and segments:
            z2 = self.dec_norm2(y, rmsnorm_backend)
            p_stack = torch.cat(piston_states, dim=0)  # [N_seg, M, D]
            kp_all, vp_all = self.project_pistons_kv(p_stack)
            if world_xattn_backend == "custom" and y.is_cuda:
                seg_grid = [[-1] * t for _ in range(b)]
                if prebuilt_seg_meta is not None:
                    seg_b, seg_c0, seg_c1 = prebuilt_seg_meta
                    for seg_idx, seg in enumerate(segments):
                        c0, c1 = seg.cons_start, seg.cons_end + 1
                        if c0 < c1:
                            seg_grid[seg.batch_idx][c0:c1] = [seg_idx] * (c1 - c0)
                else:
                    sb_list: list[int] = []
                    sc0_list: list[int] = []
                    sc1_list: list[int] = []
                    for seg_idx, seg in enumerate(segments):
                        c0, c1 = seg.cons_start, seg.cons_end + 1
                        sb_list.append(seg.batch_idx)
                        sc0_list.append(c0)
                        sc1_list.append(c1)
                        if c0 < c1:
                            seg_grid[seg.batch_idx][c0:c1] = [seg_idx] * (c1 - c0)
                    meta_t = torch.tensor((sb_list, sc0_list, sc1_list), dtype=torch.int32, device=device)
                    seg_b, seg_c0, seg_c1 = meta_t[0].contiguous(), meta_t[1].contiguous(), meta_t[2].contiguous()
                seg_of_tok = torch.tensor(seg_grid, dtype=torch.int32, device=device)
                qw_p = self.world_wq(z2).view(b, t, self.n_q_heads, self.head_dim)
                world_fn = get_op("pistol_world_cross_attn", world_xattn_backend)  # type: ignore[arg-type]
                world_ctx = world_fn(
                    qw_p,
                    self.world_q_norm.weight,
                    kp_all,
                    vp_all,
                    seg_of_tok,
                    seg_b,
                    seg_c0,
                    seg_c1,
                    self.world_q_norm.eps,
                ).reshape(b, t, d)
            else:
                qw_all = self.world_q_norm(
                    self.world_wq(z2).view(b, t, self.n_q_heads, self.head_dim).transpose(1, 2)
                )
                if self.n_rep > 1:
                    kp_all = kp_all.repeat_interleave(self.n_rep, dim=1)
                    vp_all = vp_all.repeat_interleave(self.n_rep, dim=1)
                world_ctx = torch.zeros_like(y)
                for seg_idx, seg in enumerate(segments):
                    c0, c1 = seg.cons_start, seg.cons_end + 1
                    if c0 >= c1:
                        continue
                    q_s = qw_all[seg.batch_idx : seg.batch_idx + 1, :, c0:c1, :]
                    kp_s = kp_all[seg_idx : seg_idx + 1]
                    vp_s = vp_all[seg_idx : seg_idx + 1]
                    ctx_s = F.scaled_dot_product_attention(q_s, kp_s, vp_s, is_causal=False)
                    world_ctx[seg.batch_idx : seg.batch_idx + 1, c0:c1, :] = (
                        ctx_s.transpose(1, 2).contiguous().view(1, c1 - c0, d)
                    )
            y = y + self.world_wo(world_ctx)

        # 3. SwiGLU(1,280) + final_norm
        z3 = self.dec_norm3(y, rmsnorm_backend)
        swiglu_fn = (
            get_op("pistol_swiglu", "custom")
            if pistol_swiglu_backend == "custom"
            else get_op("swiglu", swiglu_backend)  # type: ignore[arg-type]
        )
        y = y + self.w_down(swiglu_fn(self.w_gate(z3), self.w_up(z3)))
        return self.final_norm(y, rmsnorm_backend)

    def forward_prefill_cached(
        self,
        y_emb: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: PistolShrimp26KVCache,
        *,
        doc_ids: torch.Tensor | None,
        mask_pistons: bool,
        prefix_only: bool,
        rmsnorm_backend: str,
        swiglu_backend: str,
    ) -> torch.Tensor | None:
        """Seed the local ring buffer on prefill and return full `[B, T, D]` causal states (pistons at `-1` only)."""
        b, t, d = y_emb.shape
        device = y_emb.device
        w_loc = self.local_window
        seed_start = max(0, t - w_loc)

        if prefix_only:
            z1 = self.dec_norm1(y_emb[:, seed_start:t, :], rmsnorm_backend)
            t_tail = t - seed_start
            k = self.local_wk(z1).view(b, t_tail, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.local_wv(z1).view(b, t_tail, self.n_kv_heads, self.head_dim).transpose(1, 2)
            k = apply_partial_rope_single(
                self.local_k_norm(k),
                cos[:, :, seed_start:t, :],
                sin[:, :, seed_start:t, :],
                self.rotary_dim,
            )
            doc_tail = doc_ids[:, seed_start:t] if doc_ids is not None else None
            cache.seed_local(k, v, total_len=t, doc_ids_tail=doc_tail)
            return None

        z1 = self.dec_norm1(y_emb, rmsnorm_backend)
        q = self.local_wq(z1).view(b, t, self.n_q_heads, self.head_dim).transpose(1, 2)
        k = self.local_wk(z1).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.local_wv(z1).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_partial_rope_single(self.local_q_norm(q), cos, sin, self.rotary_dim)
        k = apply_partial_rope_single(self.local_k_norm(k), cos, sin, self.rotary_dim)

        doc_tail = doc_ids[:, seed_start:t] if doc_ids is not None else None
        cache.seed_local(k[:, :, seed_start:t, :], v[:, :, seed_start:t, :], total_len=t, doc_ids_tail=doc_tail)

        pos = torch.arange(t, device=device)
        diff = pos.unsqueeze(1) - pos.unsqueeze(0)
        win_mask = (diff >= 0) & (diff < w_loc)
        if doc_ids is not None:
            same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)
            local_mask = (win_mask.unsqueeze(0) & same_doc).unsqueeze(1)
        else:
            local_mask = win_mask.view(1, 1, t, t)

        k_exp = k.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k
        v_exp = v.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v
        local_out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=local_mask, is_causal=False)
        y = y_emb + self.local_wo(local_out.transpose(1, 2).contiguous().view(b, t, d))

        # Apply the solved prompt pistons ONLY at the trigger position `t - 1` so positions `< t - 1` remain causal!
        if cache.has_pistons and not mask_pistons:
            y_last = y[:, -1:, :]
            z2 = self.dec_norm2(y_last, rmsnorm_backend)
            qw = self.world_q_norm(self.world_wq(z2).view(b, 1, self.n_q_heads, self.head_dim).transpose(1, 2))
            kp = cache.k_piston.to(qw.dtype)
            vp = cache.v_piston.to(qw.dtype)
            if self.n_rep > 1:
                kp = kp.repeat_interleave(self.n_rep, dim=1)
                vp = vp.repeat_interleave(self.n_rep, dim=1)
            world_out = F.scaled_dot_product_attention(qw, kp, vp, is_causal=False)
            y_last_upd = y_last + self.world_wo(world_out.transpose(1, 2).contiguous().view(b, 1, d))
            y = y_last_upd if t == 1 else torch.cat((y[:, :-1, :], y_last_upd), dim=1)

        z3 = self.dec_norm3(y, rmsnorm_backend)
        swiglu_fn = get_op("swiglu", swiglu_backend)  # type: ignore[arg-type]
        y = y + self.w_down(swiglu_fn(self.w_gate(z3), self.w_up(z3)))
        return self.final_norm(y, rmsnorm_backend)

    def forward_cached(
        self,
        y_emb: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: PistolShrimp26KVCache,
        *,
        step_doc_ids: torch.Tensor | None = None,
        mask_pistons: bool,
        apply_pistons: bool = True,
        rmsnorm_backend: str,
        swiglu_backend: str,
    ) -> torch.Tensor:
        """Fast 0-loop cached Stage-3 step (exact single-token & multi-token ring-wrap attention)."""
        b, t, d = y_emb.shape
        device = y_emb.device
        z1 = self.dec_norm1(y_emb, rmsnorm_backend)
        q = self.local_wq(z1).view(b, t, self.n_q_heads, self.head_dim).transpose(1, 2)
        k = self.local_wk(z1).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.local_wv(z1).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_partial_rope_single(self.local_q_norm(q), cos, sin, self.rotary_dim)
        k = apply_partial_rope_single(self.local_k_norm(k), cos, sin, self.rotary_dim)

        prev_len = cache.seq_len
        if t == 1:
            # Single-token fast path: slot overwritten is strictly outside this token's `local_window`.
            k_ring, v_ring, ring_docs = cache.append_local(k, v, doc_ids=step_doc_ids)
            k_exp = k_ring.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k_ring
            v_exp = v_ring.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v_ring
            attn_mask: torch.Tensor | None = None
            if step_doc_ids is not None and ring_docs is not None:
                same_doc = (step_doc_ids[:, :, None] == ring_docs[:, None, :])[:, None, :, :]
                if not bool(same_doc.all().item()):
                    attn_mask = same_doc
            local_out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_mask, is_causal=False)
        else:
            # Multi-token continuation: attend over existing ring + new block BEFORE overwriting wrapped slots!
            k_prev, v_prev, prev_docs = cache.ordered_local()
            n_prev = k_prev.shape[2]
            k_cat = torch.cat((k_prev.to(k.dtype), k), dim=2) if n_prev > 0 else k
            v_cat = torch.cat((v_prev.to(v.dtype), v), dim=2) if n_prev > 0 else v
            k_exp = k_cat.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k_cat
            v_exp = v_cat.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v_cat

            q_abs = torch.arange(prev_len, prev_len + t, device=device)
            k_abs = torch.arange(prev_len - n_prev, prev_len + t, device=device)
            diff = q_abs.unsqueeze(1) - k_abs.unsqueeze(0)
            mask = ((diff >= 0) & (diff < self.local_window)).view(1, 1, t, n_prev + t)
            if step_doc_ids is not None and prev_docs is not None:
                cat_docs = torch.cat((prev_docs, step_doc_ids), dim=1) if n_prev > 0 else step_doc_ids
                same_doc = (step_doc_ids[:, :, None] == cat_docs[:, None, :])[:, None, :, :]
                mask = mask & same_doc
            local_out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=mask, is_causal=False)
            cache.append_local(k, v, doc_ids=step_doc_ids)

        y = y_emb + self.local_wo(local_out.transpose(1, 2).contiguous().view(b, t, d))

        if apply_pistons and cache.has_pistons and not mask_pistons:
            z2 = self.dec_norm2(y, rmsnorm_backend)
            qw = self.world_q_norm(self.world_wq(z2).view(b, t, self.n_q_heads, self.head_dim).transpose(1, 2))
            kp = cache.k_piston.to(qw.dtype)
            vp = cache.v_piston.to(qw.dtype)
            if self.n_rep > 1:
                kp = kp.repeat_interleave(self.n_rep, dim=1)
                vp = vp.repeat_interleave(self.n_rep, dim=1)
            world_out = F.scaled_dot_product_attention(qw, kp, vp, is_causal=False)
            y = y + self.world_wo(world_out.transpose(1, 2).contiguous().view(b, t, d))

        z3 = self.dec_norm3(y, rmsnorm_backend)
        swiglu_fn = get_op("swiglu", swiglu_backend)  # type: ignore[arg-type]
        y = y + self.w_down(swiglu_fn(self.w_gate(z3), self.w_up(z3)))
        return self.final_norm(y, rmsnorm_backend)


class PistolShrimp26Transformer(nn.Module):
    """PistolShrimp-26M (`26,355,776` params) — "Inverted Trapdoor" 32-Piston World-Model Prefill Loop."""

    ARCH = PISTOLSHRIMP26_ARCH
    prefix_cycles = 12
    uses_microbatch_aux = True
    uses_aux_token_weights = True
    uses_eval_aux_roles = True

    def __init__(self, cfg: PistolShrimp26ModelConfig, kernels: KernelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.kernels = kernels or KernelConfig()
        self._last_microbatch_aux: torch.Tensor | None = None

        # Stage 1: Token Encoder (Emb + 4 untied dense causal blocks + raw verification Latch)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=cfg.init_std)

        td_cfg = cfg.to_trapdoor_moe_config()
        self.encoder_blocks = nn.ModuleList(
            [DensePartialRoPEBlock(td_cfg, cfg.d_ff_enc) for _ in range(cfg.n_enc_blocks)]
        )
        self._init_encoder_blocks(cfg.init_std, cfg.residual_init_std)

        self.latch = TrapdoorMemoryLatch(td_cfg)
        nn.init.ones_(self.latch.norm.weight)
        nn.init.normal_(self.latch.wk.weight, mean=0.0, std=cfg.init_std)
        nn.init.normal_(self.latch.wv.weight, mean=0.0, std=cfg.init_std)
        nn.init.ones_(self.latch.k_norm.weight)

        # Piston Compressor
        self.p_seed = nn.Parameter(torch.empty(cfg.n_pistons, cfg.d_model))
        nn.init.normal_(self.p_seed, mean=0.0, std=cfg.init_std)
        self.piston_init = PistonInitCrossAttn(cfg)

        # Stage 2: Shared PistonLoopCore
        self.piston_core = PistonLoopCore(cfg)

        # Stage 3: 1-Layer Fast Answer Decoder
        self.decoder = FastAnswerDecoder(cfg)

        # RoPE buffers (matching Trapdoor24 frequency spectrum via `head_dim`)
        rcos, rsin = build_rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_base, torch.device("cpu"))
        self.register_buffer("rope_cos", rcos, persistent=False)
        self.register_buffer("rope_sin", rsin, persistent=False)
        self._block_mask_fn = None

    def _init_encoder_blocks(self, init_std: float, resid_std: float) -> None:
        for blk in self.encoder_blocks:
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
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        **_kwargs: Any,
    ) -> PistolShrimp26KVCache:
        del max_seq_len  # Fixed-size 128-tok local ring + 32 pistons independent of prompt length!
        dev = self.tok_emb.weight.device if device is None else torch.device(device)
        dt = self.tok_emb.weight.dtype if dtype is None else dtype
        if dt == torch.float32 and dev.type == "cuda" and torch.is_autocast_enabled("cuda"):
            dt = torch.get_autocast_dtype("cuda")
        return PistolShrimp26KVCache(
            batch_size=batch_size,
            local_window=self.cfg.local_window,
            n_pistons=self.cfg.n_pistons,
            n_kv_heads=self.cfg.n_kv_heads,
            head_dim=self.cfg.head_dim,
            device=dev,
            dtype=dt,
        )

    def _rope_slice(self, start_pos: int, end_pos: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(cos, sin)` for `[start_pos, end_pos)`, computing on the fly past `max_seq_len` for streaming."""
        if end_pos <= self.rope_cos.shape[2]:
            return self.rope_cos[:, :, start_pos:end_pos, :], self.rope_sin[:, :, start_pos:end_pos, :]
        inv_freq = 1.0 / (
            self.cfg.rope_base
            ** (torch.arange(0, self.cfg.head_dim, 2, device=device, dtype=torch.float32) / self.cfg.head_dim)
        )
        pos = torch.arange(start_pos, end_pos, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        t_len = end_pos - start_pos
        return freqs.cos().view(1, 1, t_len, -1), freqs.sin().view(1, 1, t_len, -1)

    @staticmethod
    @cache
    def _doc_block_mask_fn():
        return torch.compile(build_intra_doc_block_mask)

    def _document_mask(self, doc_ids: torch.Tensor):
        return CompiledFlexAttention(self._doc_block_mask_fn()(doc_ids))

    def _moe_weight_cache(self, device: torch.device, *, n_tokens: int, cycles: int):
        if cycles <= 0 or n_tokens <= 1 or not (device.type == "cuda" and hasattr(F, "grouped_mm")):
            return nullcontext()
        mm_dtype = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else next(self.parameters()).dtype
        )
        return self.piston_core.moe.grouped_weight_cache(mm_dtype, fuse_gate_up=True)

    @torch.no_grad()
    def reset_load_stats(self) -> None:
        self.piston_core.moe.reset_load_stats()

    @torch.no_grad()
    def update_load_balance_biases(self, eta: float, *, zero_center: bool = False) -> dict[str, float]:
        return self.piston_core.moe.update_load_balance_bias(eta, zero_center=zero_center)

    def param_groups(
        self,
        weight_decay: float,
        *,
        use_muon: bool = False,
        muon_weight_decay: float = 0.05,
        core_lr_mult: float = 1.0,
    ) -> list[dict[str, Any]]:
        """Disjoint Muon/AdamW groups adhering strictly to Section 1.2 & Section 7.2 rules."""
        muon_outer: list[nn.Parameter] = [
            self.latch.wk.weight,
            self.latch.wv.weight,
            self.piston_init.wq.weight,
            self.piston_init.wo.weight,
            self.decoder.local_wq.weight,
            self.decoder.local_wk.weight,
            self.decoder.local_wv.weight,
            self.decoder.local_wo.weight,
            self.decoder.world_wq.weight,
            self.decoder.world_wk.weight,
            self.decoder.world_wv.weight,
            self.decoder.world_wo.weight,
            self.decoder.w_gate.weight,
            self.decoder.w_up.weight,
            self.decoder.w_down.weight,
        ]
        for blk in self.encoder_blocks:
            muon_outer.extend(
                [
                    blk.wq.weight,
                    blk.wk.weight,
                    blk.wv.weight,
                    blk.wo.weight,
                    blk.w_gate.weight,
                    blk.w_up.weight,
                    blk.w_down.weight,
                ]
            )

        pc = self.piston_core
        muon_core: list[nn.Parameter] = [
            pc.self_wq.weight,
            pc.self_wk.weight,
            pc.self_wv.weight,
            pc.self_wo.weight,
            pc.verify_xattn.wq.weight,
            pc.verify_xattn.wo.weight,
            pc.moe.shared_w_gate.weight,
            pc.moe.shared_w_up.weight,
            pc.moe.shared_w_down.weight,
            pc.moe.w_gate,
            pc.moe.w_up,
            pc.moe.w_down,
        ]

        adam_decay: list[nn.Parameter] = [
            pc.sync_anchor.w_down.weight,
            pc.sync_anchor.w_up.weight,
            pc.moe.router.weight,
        ]

        adam_nodecay: list[nn.Parameter] = [
            self.tok_emb.weight,
            self.p_seed,
            self.latch.norm.weight,
            self.latch.k_norm.weight,
            self.piston_init.norm.weight,
            self.piston_init.q_norm.weight,
            pc.p_norm1.weight,
            pc.self_q_norm.weight,
            pc.self_k_norm.weight,
            pc.verify_xattn.norm.weight,
            pc.verify_xattn.q_norm.weight,
            pc.p_norm3.weight,
            pc.sync_anchor.w_up.bias,
            self.decoder.dec_norm1.weight,
            self.decoder.local_q_norm.weight,
            self.decoder.local_k_norm.weight,
            self.decoder.dec_norm2.weight,
            self.decoder.world_q_norm.weight,
            self.decoder.world_k_norm.weight,
            self.decoder.dec_norm3.weight,
            self.decoder.final_norm.weight,
        ]
        for blk in self.encoder_blocks:
            adam_nodecay.extend(
                [
                    blk.attn_norm.weight,
                    blk.mlp_norm.weight,
                    blk.q_norm.weight,
                    blk.k_norm.weight,
                ]
            )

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

    def _run_encoder(
        self,
        input_ids: torch.Tensor,
        *,
        intra_doc_mask: bool | None,
        use_flex_mask: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run Stage 1 (`Emb` + `4` untied causal blocks + `Latch`), returning `(h_enc, K_raw, V_raw, doc_ids)`."""
        b, t = input_ids.shape
        cos = self.rope_cos[:, :, :t, :]
        sin = self.rope_sin[:, :, :t, :]
        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        swiglu_b = self.kernels.backend_for("swiglu")

        use_intra = self.cfg.intra_doc_mask if intra_doc_mask is None else bool(intra_doc_mask)
        doc_ids: torch.Tensor | None = None
        block_mask = None
        dense_mask = None
        if use_intra:
            doc_ids = compute_doc_ids(input_ids, eos_id=self.cfg.eos_id)
            if input_ids.is_cuda and t >= 128 and use_flex_mask:
                block_mask = self._document_mask(doc_ids)
            else:
                dense_mask = build_intra_doc_dense_mask(doc_ids)

        h = self.tok_emb(input_ids)
        for blk in self.encoder_blocks:
            h = blk(
                h,
                cos,
                sin,
                rmsnorm_backend=rmsnorm_b,
                swiglu_backend=swiglu_b,
                block_mask=block_mask,
                dense_mask=dense_mask,
            )
        k_raw, v_raw = self.latch(h, cos, sin, rmsnorm_backend=rmsnorm_b)
        return h, k_raw, v_raw, doc_ids

    def _run_piston_loop(
        self,
        p_init_base: torch.Tensor,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor,
        *,
        r_piston: int,
        attn_mask: torch.Tensor | None,
        k_valid: torch.Tensor | None = None,
        freeze_burrow1_routing: bool,
        track_load: bool,
        load_mask: torch.Tensor | None,
        return_diagnostics: bool,
        use_outer_moe_cache: bool = False,
        cached_small_w: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[float], list[float]]:
        """Compress `(K_raw, V_raw)` into `32` World Pistons and execute `r_piston` Stage-2 loop ticks."""
        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        swiglu_b = self.kernels.backend_for("swiglu")
        moe_dec_b = self.kernels.backend_for("trapdoor_moe_decode")
        rms_pair_b = self.kernels.backend_for("pistol_rms_pair_cat")
        sig_blend_b = self.kernels.backend_for("pistol_sigmoid_blend")
        piston_sa_b = self.kernels.backend_for("pistol_piston_self_attn")
        xattn_b = self.kernels.backend_for("pistol_q_norm_xattn")
        small_moe_b = self.kernels.backend_for("pistol_small_moe")
        p_swiglu_b = self.kernels.backend_for("pistol_swiglu")

        p0 = p_init_base + self.piston_init(
            p_init_base,
            k_raw,
            v_raw,
            attn_mask=attn_mask,
            k_valid=k_valid,
            rmsnorm_backend=rmsnorm_b,
            xattn_backend=xattn_b,
        )
        p_state = p0
        if r_piston <= 0:
            return p_state, [], []

        use_ckpt = self.cfg.grad_checkpoint_burrow and self.training and torch.is_grad_enabled() and not return_diagnostics
        first_idx: torch.Tensor | None = None
        prev_idx: torch.Tensor | None = None
        switch_rates: list[float] = []
        rel_deltas: list[float] = []

        n_rows = p_state.shape[0] * p_state.shape[1]
        use_small_moe = small_moe_b == "custom" and p_state.is_cuda and n_rows <= 512
        if use_small_moe and cached_small_w is None:
            moe = self.piston_core.moe
            cached_small_w = (
                moe.w_gate.to(p_state.dtype),
                moe.w_up.to(p_state.dtype),
                moe.w_down.to(p_state.dtype),
            )
        moe_ctx = (
            nullcontext()
            if (use_outer_moe_cache or use_small_moe)
            else self._moe_weight_cache(p_state.device, n_tokens=n_rows, cycles=r_piston)
        )
        with moe_ctx:
            if use_ckpt:
                # Checkpoint all r_piston cycles of the wave in ONE frame (16x less Python checkpoint overhead)
                def _run_wave_cycles(ps_in, p_anc, kr, vr):
                    ps = ps_in
                    f_idx = None
                    idxs: list[torch.Tensor] = []
                    for r_i in range(r_piston):
                        ps, idx_i = self.piston_core.forward_step(
                            ps,
                            p_anc,
                            kr,
                            vr,
                            attn_mask=attn_mask,
                            k_valid=k_valid,
                            rmsnorm_backend=rmsnorm_b,
                            swiglu_backend=swiglu_b,
                            moe_decode_backend=moe_dec_b,
                            rms_pair_backend=rms_pair_b,
                            sigmoid_blend_backend=sig_blend_b,
                            piston_sa_backend=piston_sa_b,
                            xattn_backend=xattn_b,
                            small_moe_backend=small_moe_b,
                            pistol_swiglu_backend=p_swiglu_b,
                            cached_small_w=cached_small_w,
                            frozen_idx=f_idx if (freeze_burrow1_routing and r_i > 0) else None,
                        )
                        if r_i == 0:
                            f_idx = idx_i.detach()
                        if track_load:
                            idxs.append(idx_i.detach())
                    if track_load:
                        return ps, torch.stack(idxs, dim=0)
                    return ps, ps.new_empty((0,), dtype=torch.long)

                p_state, idx_stack = checkpoint(
                    _run_wave_cycles, p_state, p0, k_raw, v_raw, use_reentrant=False
                )
                if track_load:
                    for r_i in range(r_piston):
                        self.piston_core.moe.record_load(idx_stack[r_i], active_mask=load_mask)
            else:
                for r in range(r_piston):
                    p_prev = p_state if return_diagnostics else None
                    frozen = first_idx if (freeze_burrow1_routing and r > 0) else None
                    p_state, idx = self.piston_core.forward_step(
                        p_state,
                        p0,
                        k_raw,
                        v_raw,
                        attn_mask=attn_mask,
                        k_valid=k_valid,
                        rmsnorm_backend=rmsnorm_b,
                        swiglu_backend=swiglu_b,
                        moe_decode_backend=moe_dec_b,
                        rms_pair_backend=rms_pair_b,
                        sigmoid_blend_backend=sig_blend_b,
                        piston_sa_backend=piston_sa_b,
                        xattn_backend=xattn_b,
                        small_moe_backend=small_moe_b,
                        pistol_swiglu_backend=p_swiglu_b,
                        cached_small_w=cached_small_w,
                        frozen_idx=frozen,
                    )

                    if track_load:
                        self.piston_core.moe.record_load(idx, active_mask=load_mask)
                    if r == 0:
                        first_idx = idx.detach()
                    if return_diagnostics:
                        with torch.no_grad():
                            if prev_idx is not None:
                                same = (prev_idx.unsqueeze(-1) == idx.unsqueeze(-2)).any(dim=-1)
                                changed = ~same
                                if load_mask is not None:
                                    changed = changed[load_mask.bool()]
                                if changed.numel() > 0:
                                    switch_rates.append(float(changed.float().mean().item()))
                            prev_idx = idx.detach()
                            if p_prev is not None:
                                cur_f = p_state.detach().float()
                                prev_f = p_prev.detach().float()
                                if load_mask is not None:
                                    mask_b = load_mask.bool()
                                    cur_f = cur_f[mask_b]
                                    prev_f = prev_f[mask_b]
                                if cur_f.numel() > 0:
                                    d_rms = (cur_f - prev_f).pow(2).mean().sqrt()
                                    c_rms = cur_f.pow(2).mean().sqrt().clamp_min(1e-6)
                                    rel_deltas.append(float((d_rms / c_rms).item()))

        return p_state, switch_rates, rel_deltas

    def _compute_stage1_aux_loss(
        self,
        h_enc: torch.Tensor,
        targets: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None,
        token_weights: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Zero-extra-param Stage-1 auxiliary LM loss via tied `tok_emb.weight`."""
        b, t, _ = h_enc.shape
        device = h_enc.device
        valid_y = targets.ne(-100)
        mask = (valid_mask.to(device=device, dtype=torch.bool) & valid_y) if valid_mask is not None else valid_y
        w_tok = (
            token_weights.to(device=device, dtype=torch.float32) * mask.float()
            if token_weights is not None
            else mask.float()
        )
        z_enc = F.linear(parameter_free_rms(h_enc, self.cfg.rmsnorm_eps), self.tok_emb.weight)
        with torch.autocast(device_type=device.type, enabled=False):
            flat_w = w_tok.reshape(-1)
            flat_y = torch.where(valid_y, targets, torch.zeros_like(targets)).reshape(-1).long()
            ce_per = F.cross_entropy(z_enc.float().reshape(b * t, -1), flat_y, reduction="none")
            ce = (ce_per * flat_w).sum() / flat_w.sum().clamp_min(1e-6)
        return float(self.cfg.stage1_aux_loss_coeff) * ce

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        cycles: int | None = None,
        cache: PistolShrimp26KVCache | None = None,
        prefix_only: bool = False,
        piston_mode: PistonMode = "normal",
        prompt_end: int | list[int] | tuple[int, ...] | torch.Tensor | None = None,
        return_diagnostics: bool = False,
        freeze_burrow1_routing: bool = False,
        track_load: bool = False,
        active_mask: torch.Tensor | None = None,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
        aux_targets: torch.Tensor | None = None,
        aux_roles: torch.Tensor | None = None,
        aux_domains: list[str] | None = None,
        aux_token_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, None, dict[str, Any] | None]:
        """Run PistolShrimp-26M returning `(final_hidden, None, diagnostics)` (or `(None, None, None)` if `prefix_only`)."""
        del aux_domains
        if piston_mode not in get_args(PistonMode):
            raise ValueError(f"Unknown piston_mode {piston_mode!r}")

        self._last_microbatch_aux = None
        b, t = input_ids.shape
        device = input_ids.device

        valid_bool: torch.Tensor | None = None
        diag_mask: torch.Tensor | None = None
        if active_mask is not None:
            valid_bool = active_mask.to(device=device, dtype=torch.bool)
            if valid_bool.shape != (b, t):
                raise ValueError(f"Expected active_mask shape {(b, t)}, got {tuple(valid_bool.shape)}")
            if return_diagnostics:
                diag_mask = valid_bool if bool(valid_bool.any().item()) else None

        r_req = 0 if piston_mode == "zero_loops" else (self.cfg.default_eval_cycles if cycles is None else int(cycles))
        if r_req < 0:
            raise ValueError(f"cycles/r_piston must be >= 0, got {r_req}")

        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        swiglu_b = self.kernels.backend_for("swiglu")
        mask_pistons = piston_mode == "mask_pistons"
        use_intra = self.cfg.intra_doc_mask if intra_doc_mask is None else bool(intra_doc_mask)

        # Cached inference path: either prefill prompt (when `not cache.has_pistons`) or 0-loop Stage-3 decode!
        if cache is not None:
            if cache.batch_size != b:
                raise ValueError(f"Cache batch_size={cache.batch_size} != input batch_size={b}")
            if not cache.has_pistons:
                # Prefill: run Stage 1 + Stage 2 ONCE over prompt, cache 32 pistons, EVICT raw Stage-1 KV!
                if t > self.cfg.max_seq_len:
                    raise ValueError(f"Prompt length {t} exceeds max_seq_len={self.cfg.max_seq_len}")
                _, k_raw, v_raw, doc_ids = self._run_encoder(
                    input_ids, intra_doc_mask=use_intra, use_flex_mask=False
                )
                step_doc_ids = cache.advance_doc_ids(input_ids, eos_id=self.cfg.eos_id)
                eff_doc_ids = step_doc_ids if use_intra else None

                piston_attn_mask: torch.Tensor | None = None
                if eff_doc_ids is not None:
                    same_last_doc = eff_doc_ids == eff_doc_ids[:, -1:]  # [B, T]
                    if not bool(same_last_doc.all().item()):
                        piston_attn_mask = same_last_doc.view(b, 1, 1, t).expand(b, 1, self.cfg.n_pistons, t)

                p_seed_b = self.p_seed.to(k_raw.dtype).unsqueeze(0).expand(b, -1, -1)
                p_solved, _, _ = self._run_piston_loop(
                    p_seed_b,
                    k_raw,
                    v_raw,
                    r_piston=r_req,
                    attn_mask=piston_attn_mask,
                    freeze_burrow1_routing=freeze_burrow1_routing,
                    track_load=track_load,
                    load_mask=None,
                    return_diagnostics=return_diagnostics,
                )
                kp, vp = self.decoder.project_pistons_kv(p_solved)
                cache.set_pistons(kp, vp)
                del k_raw, v_raw, doc_ids  # Raw Stage-1 KV evicted!

                cos_p, sin_p = self._rope_slice(0, t, device)
                h_prefill_out = self.decoder.forward_prefill_cached(
                    self.tok_emb(input_ids),
                    cos_p,
                    sin_p,
                    cache,
                    doc_ids=eff_doc_ids,
                    mask_pistons=mask_pistons,
                    prefix_only=prefix_only,
                    rmsnorm_backend=rmsnorm_b,
                    swiglu_backend=swiglu_b,
                )
                if prefix_only:
                    return None, None, None
                return h_prefill_out, None, None

            # Cached 0-loop Stage-3 generation step (`>600 tok/s`, streams past `max_seq_len` cleanly!)
            start_pos = cache.seq_len
            end_pos = start_pos + t
            cos, sin = self._rope_slice(start_pos, end_pos, device)
            step_doc_ids = cache.advance_doc_ids(input_ids, eos_id=self.cfg.eos_id)
            h_out = self.decoder.forward_cached(
                self.tok_emb(input_ids),
                cos,
                sin,
                cache,
                step_doc_ids=step_doc_ids if use_intra else None,
                mask_pistons=mask_pistons,
                apply_pistons=True,
                rmsnorm_backend=rmsnorm_b,
                swiglu_backend=swiglu_b,
            )
            return h_out, None, None

        # Full-sequence parallel path (training & full-sequence evaluation)
        if t > self.cfg.max_seq_len:
            raise ValueError(f"Sequence length {t} exceeds max_seq_len={self.cfg.max_seq_len}")
        if prefix_only:
            raise ValueError("prefix_only=True requires a PistolShrimp26KVCache")

        h_enc, k_raw, v_raw, doc_ids = self._run_encoder(
            input_ids, intra_doc_mask=intra_doc_mask, use_flex_mask=use_flex_mask
        )

        eval_last_trigger = (not self.training) and (aux_roles is None) and (prompt_end is None) and (not use_intra)
        segments = _build_segment_plan(
            b,
            t,
            self.cfg.chunk_size,
            doc_ids=doc_ids,
            aux_roles=aux_roles,
            prompt_end=prompt_end,
            eval_last_trigger=eval_last_trigger,
        )

        # Group segments into dependency waves so segments in the same wave run in ONE batched Stage-2 call!
        piston_states: list[torch.Tensor | None] = [None] * len(segments)
        switch_rates: list[float] = []
        rel_deltas: list[float] = []

        prebuilt_seg_meta: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if segments and not mask_pistons:
            # Build segment metadata [3, N_seg] in ONE H2D transfer (reused by both on-GPU load masks and Stage 3)
            meta_t = torch.tensor(
                (
                    [seg.batch_idx for seg in segments],
                    [seg.cons_start for seg in segments],
                    [seg.cons_end + 1 for seg in segments],
                ),
                dtype=torch.int32,
                device=device,
            )
            seg_b_t = meta_t[0].contiguous()
            seg_c0_t = meta_t[1].contiguous()
            seg_c1_t = meta_t[2].contiguous()
            prebuilt_seg_meta = (seg_b_t, seg_c0_t, seg_c1_t)

            # Compute per-segment active-token flags 100% on GPU (eliminates 28-109 .item() syncs per microbatch!)
            seg_has_valid: torch.Tensor | None = None
            if valid_bool is not None and (track_load or return_diagnostics):
                valid_prefix = F.pad(valid_bool.to(torch.int32).cumsum(dim=1), (1, 0))
                sb_l = seg_b_t.long()
                seg_has_valid = (valid_prefix[sb_l, seg_c1_t.long()] - valid_prefix[sb_l, seg_c0_t.long()]) > 0

            # Compute topological wave depth for each segment
            wave_of: list[int] = [0] * len(segments)
            max_wave = 0
            for idx_s, seg in enumerate(segments):
                if seg.carry_from is not None:
                    w_d = wave_of[seg.carry_from] + 1
                    wave_of[idx_s] = w_d
                    if w_d > max_wave:
                        max_wave = w_d

            p_seed_row = self.p_seed.to(k_raw.dtype).unsqueeze(0)  # [1, M, D]
            use_small_outer = self.kernels.backend_for("pistol_small_moe") == "custom" and k_raw.is_cuda
            cached_small_w: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
            if use_small_outer and r_req > 0:
                moe = self.piston_core.moe
                cached_small_w = (
                    moe.w_gate.to(k_raw.dtype),
                    moe.w_up.to(k_raw.dtype),
                    moe.w_down.to(k_raw.dtype),
                )
            outer_ctx = (
                nullcontext()
                if use_small_outer
                else self._moe_weight_cache(device, n_tokens=len(segments) * self.cfg.n_pistons, cycles=r_req)
            )
            with outer_ctx:
                for w_idx in range(max_wave + 1):
                    wave_ids = [i for i, w_d in enumerate(wave_of) if w_d == w_idx]
                    if not wave_ids:
                        continue
                    n_w = len(wave_ids)
                    seg_lens = [segments[i].fold_end - segments[i].fold_start + 1 for i in wave_ids]
                    max_len_w = max(seg_lens)
                    all_full_len = all(sl == max_len_w for sl in seg_lens)

                    # Fast contiguous slice when all rows share identical aligned chunk bounds (plain streams!)
                    first_seg = segments[wave_ids[0]]
                    aligned_plain = (
                        all_full_len
                        and n_w == b
                        and all(
                            segments[sid].batch_idx == li
                            and segments[sid].fold_start == first_seg.fold_start
                            for li, sid in enumerate(wave_ids)
                        )
                    )
                    if aligned_plain:
                        k_batch = k_raw[:, :, first_seg.fold_start : first_seg.fold_end + 1, :].contiguous()
                        v_batch = v_raw[:, :, first_seg.fold_start : first_seg.fold_end + 1, :].contiguous()
                        k_valid_w: torch.Tensor | None = None
                    else:
                        k_batch = torch.zeros(
                            (n_w, self.cfg.n_kv_heads, max_len_w, self.cfg.head_dim),
                            device=device,
                            dtype=k_raw.dtype,
                        )
                        v_batch = torch.zeros_like(k_batch)
                        k_valid_w = None if all_full_len else torch.zeros((n_w, max_len_w), device=device, dtype=torch.bool)
                        for local_i, seg_id in enumerate(wave_ids):
                            seg = segments[seg_id]
                            seg_len = seg_lens[local_i]
                            k_batch[local_i, :, :seg_len, :] = k_raw[seg.batch_idx, :, seg.fold_start : seg.fold_end + 1, :]
                            v_batch[local_i, :, :seg_len, :] = v_raw[seg.batch_idx, :, seg.fold_start : seg.fold_end + 1, :]
                            if k_valid_w is not None:
                                k_valid_w[local_i, :seg_len] = True

                    p_base_list: list[torch.Tensor] = []
                    for seg_id in wave_ids:
                        seg = segments[seg_id]
                        if seg.carry_from is not None:
                            prev_p = piston_states[seg.carry_from]
                            assert prev_p is not None
                            # Detach P_prev across chunk folds (plan binding fix: O(1) BPTT memory!)
                            p_base_list.append(prev_p.detach() + p_seed_row)
                        else:
                            p_base_list.append(p_seed_row)

                    p_init_batch = torch.cat(p_base_list, dim=0)  # [n_w, M, D]

                    # Per-segment mask expanded across pistons (100% on GPU, zero .item() syncs!)
                    load_mask_w: torch.Tensor | None = None
                    if seg_has_valid is not None:
                        wave_idx_t = torch.tensor(wave_ids, dtype=torch.long, device=device)
                        load_mask_w = seg_has_valid.index_select(0, wave_idx_t).unsqueeze(1).expand(
                            n_w, self.cfg.n_pistons
                        )

                    p_out_batch, sr_w, rd_w = self._run_piston_loop(
                        p_init_batch,
                        k_batch,
                        v_batch,
                        r_piston=r_req,
                        attn_mask=None,
                        k_valid=k_valid_w,
                        freeze_burrow1_routing=freeze_burrow1_routing,
                        track_load=track_load,
                        load_mask=load_mask_w,
                        return_diagnostics=return_diagnostics,
                        use_outer_moe_cache=True,
                        cached_small_w=cached_small_w,
                    )
                    for local_i, seg_id in enumerate(wave_ids):
                        piston_states[seg_id] = p_out_batch[local_i : local_i + 1]
                    switch_rates.extend(sr_w)
                    if rd_w:
                        rel_deltas.append(rd_w[-1])

        resolved_pistons: list[torch.Tensor] = (
            [p for p in piston_states if p is not None] if not mask_pistons else []
        )
        cos = self.rope_cos[:, :, :t, :]
        sin = self.rope_sin[:, :, :t, :]
        h_out = self.decoder.forward_sequence(
            self.tok_emb(input_ids),
            cos,
            sin,
            doc_ids=doc_ids,
            segments=segments if not mask_pistons else [],
            piston_states=resolved_pistons,
            mask_pistons=mask_pistons,
            rmsnorm_backend=rmsnorm_b,
            swiglu_backend=swiglu_b,
            use_flex_mask=use_flex_mask,
            world_xattn_backend=self.kernels.backend_for("pistol_world_cross_attn"),
            pistol_swiglu_backend=self.kernels.backend_for("pistol_swiglu"),
            prebuilt_seg_meta=prebuilt_seg_meta,
        )

        # Stage-1 Auxiliary LM Loss during training (plan binding fix: trains Stage-1 directly on all tokens!)
        if (
            self.training
            and torch.is_grad_enabled()
            and aux_targets is not None
            and self.cfg.stage1_aux_loss_coeff > 0.0
        ):
            self._last_microbatch_aux = self._compute_stage1_aux_loss(
                h_enc, aux_targets, valid_mask=valid_bool, token_weights=aux_token_weights
            )

        diag: dict[str, Any] | None = None
        if return_diagnostics:
            with torch.no_grad():
                he_f = h_enc.detach().float()
                ho_f = h_out.detach().float()
                if diag_mask is not None:
                    he_act = he_f[diag_mask]
                    ho_act = ho_f[diag_mask]
                else:
                    he_act = he_f.reshape(-1, self.cfg.d_model)
                    ho_act = ho_f.reshape(-1, self.cfg.d_model)

                # Filter piston RMS strictly to segments whose consumer span overlaps diag_mask (mask-invariant!)
                active_pistons: list[torch.Tensor] = []
                for seg_id, seg in enumerate(segments):
                    p_t = piston_states[seg_id]
                    if p_t is None:
                        continue
                    if diag_mask is not None and not bool(
                        diag_mask[seg.batch_idx, seg.cons_start : seg.cons_end + 1].any().item()
                    ):
                        continue
                    active_pistons.append(p_t.detach().float())
                if active_pistons:
                    p_all = torch.cat(active_pistons, dim=0)
                    piston_rms = float(p_all.pow(2).mean().sqrt().item())
                else:
                    piston_rms = 0.0

                diag = {
                    "r_piston": r_req,
                    "cycles": r_req,
                    "piston_mode": piston_mode,
                    "n_pistons": self.cfg.n_pistons,
                    "n_active_segments": len(active_pistons),
                    "burrow_last_rel_delta": sum(rel_deltas) / max(1, len(rel_deltas)) if rel_deltas else 0.0,
                    "burrow_mean_switch_rate": sum(switch_rates) / max(1, len(switch_rates)) if switch_rates else 0.0,
                    "piston_rms": piston_rms,
                    "h_enc_rms": float(he_act.pow(2).mean().sqrt().item()),
                    "h_dec_rms": float(ho_act.pow(2).mean().sqrt().item()),
                }

        return h_out, None, diag

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        cycles: int | None = None,
        cache: PistolShrimp26KVCache | None = None,
        prefix_only: bool = False,
        piston_mode: PistonMode = "normal",
        prompt_end: int | list[int] | tuple[int, ...] | torch.Tensor | None = None,
        return_diagnostics: bool = False,
        freeze_burrow1_routing: bool = False,
        track_load: bool = False,
        active_mask: torch.Tensor | None = None,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
        aux_targets: torch.Tensor | None = None,
        aux_roles: torch.Tensor | None = None,
        aux_domains: list[str] | None = None,
        aux_token_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any] | None]:
        """Forward pass returning `(logits, loss_or_None, diagnostics)`."""
        standalone_aux = self.training and torch.is_grad_enabled() and targets is not None and aux_targets is None
        eff_aux_targets = targets if standalone_aux else aux_targets
        h_out, _, diag = self.forward_hidden(
            input_ids,
            cycles=cycles,
            cache=cache,
            prefix_only=prefix_only,
            piston_mode=piston_mode,
            prompt_end=prompt_end,
            return_diagnostics=return_diagnostics,
            freeze_burrow1_routing=freeze_burrow1_routing,
            track_load=track_load,
            active_mask=active_mask,
            intra_doc_mask=intra_doc_mask,
            use_flex_mask=use_flex_mask,
            aux_targets=eff_aux_targets,
            aux_roles=aux_roles,
            aux_domains=aux_domains,
            aux_token_weights=aux_token_weights,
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
        piston_mode: PistonMode = "normal",
        compare_options: Any = None,
    ) -> torch.Tensor:
        """Inverted-Trapdoor generation: run `R_piston` loops ONCE on prompt, evict raw KV, decode with 0 loops!"""
        if piston_mode not in get_args(PistonMode):
            raise ValueError(f"Unknown piston_mode {piston_mode!r}")
        if compare_options is not None:
            raise ValueError(f"PistolShrimp26Transformer does not support compare_options={compare_options!r}")
        if max_new_tokens <= 0:
            return torch.empty((prompt_ids.shape[0], 0), dtype=torch.long, device=prompt_ids.device)

        b, p_len = prompt_ids.shape
        device = prompt_ids.device
        r_piston = self.cfg.default_eval_cycles if cycles_answer is None else int(cycles_answer)
        cache = self.make_cache(batch_size=b, device=device)

        # 1. One-shot prompt prefill: Stage 1 + Stage 2 (R_piston loops) -> 32 solved pistons; raw KV evicted!
        logits_pre, _, _ = self.forward(
            prompt_ids, cycles=r_piston, cache=cache, piston_mode=piston_mode, intra_doc_mask=False
        )
        assert logits_pre is not None
        next_tok = logits_pre[:, -1].argmax(dim=-1, keepdim=True)
        out_tokens = [next_tok]
        finished = torch.zeros(b, dtype=torch.bool, device=device)
        if eos_id is not None:
            finished |= next_tok.squeeze(-1) == eos_id

        # 2. Fast 1-layer Stage-3 decode (0 loops per emitted token, fixed <=0.16 MiB live cache, unlimited streaming!)
        for _ in range(max_new_tokens - 1):
            if bool(finished.all().item()):
                break
            step_logits, _, _ = self.forward(
                next_tok, cycles=0, cache=cache, piston_mode=piston_mode, intra_doc_mask=False
            )
            assert step_logits is not None
            next_tok = step_logits[:, -1].argmax(dim=-1, keepdim=True)
            out_tokens.append(next_tok)
            if eos_id is not None:
                finished |= next_tok.squeeze(-1) == eos_id

        return torch.cat(out_tokens, dim=1)

    @torch.no_grad()
    def routing_diagnostics(
        self,
        input_ids: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        *,
        cycles: int | None = None,
        aux_roles: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Measure Stage-2 piston loop health, MoE load entropy, and piston RMS on a validation cohort."""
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
                aux_roles=aux_roles,
                use_flex_mask=False,
            )
            load = self.update_load_balance_biases(0.0)
        finally:
            self.train(was_training)
        assert diag is not None
        return {
            "r_piston": float(r),
            "n_active_segments": float(diag["n_active_segments"]),
            "burrow_last_rel_delta": float(diag["burrow_last_rel_delta"]),
            "burrow_mean_switch_rate": float(diag["burrow_mean_switch_rate"]),
            "piston_rms": float(diag["piston_rms"]),
            "h_enc_rms": float(diag["h_enc_rms"]),
            "h_dec_rms": float(diag["h_dec_rms"]),
            **{k: float(v) for k, v in load.items()},
        }
