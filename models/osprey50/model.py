"""Osprey-50M (`osprey50`): 32K long-context reasoning with Read Once, Loop Many (ROLM).

Architecture (50,068,592 stored parameters — exact Mantis-Raptor parameter layout):
  - Front End: Prelude + 4 untied Sync blocks with 1,024-position causal sliding windows
    and existing local RoPE (first 16 channel pairs, base 10,000, dim=64 convention).
  - Global Memory Latch: RMSNorm + K/V projection + K-norm + separate FP32 32-dim global RoPE
    table (base 1,000,000 over the 32 rotated channels; remaining 32 channels unrotated).
  - Recurrent Core (6 / 9 / 12 cycles): Gear A (4-lane mHC + global cross-attention + 1 shared &
    32 routed experts) alternating with Gear B (rank-32 lane comparison + dense + 32 routed experts).
  - Inference: Bounded 37 MiB BF16 KV ring cache at 32K; ROLM on eligible `<work>` tokens only,
    with exact attention on prompt prefill, direct answers, opening marker, and final `<answer>`.
  - Training: Exact attention with block-sparse local sliding-window FlexAttention, supervised query
    compaction, query + vocab tiling (default 256), and optional front-end/cycle/tile checkpointing.
"""

from __future__ import annotations

import hashlib
import math
from contextlib import nullcontext
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import models.osprey50.kernels  # noqa: F401
from models.mantis50.cli import custom_kernels as mantis50_custom_kernels
from models.mantis_raptor.model import MantisRaptorTransformer, RaptorRouting
from models.mantis_turbo.model import GearMode, exit_boundary
from models.osprey50.cache import Osprey50KVCache, ROLMSummaryState, chunk_partition
from models.osprey50.config import (
    ANSWER_ID,
    BOS_ID,
    CLOSE_ID,
    DIRECT_ID,
    EOS_ID,
    OPEN_ID,
    OSPREY50_EXACT_PARAMS,
    OSPREY_ARCH,
    REASON_ID,
    Osprey50ModelConfig,
    ROLMConfig,
)
from shared.blocks import (
    CompiledFlexAttention,
    apply_partial_rope_single,
    build_rope_cache,
    compute_doc_ids,
)
from shared.kernels.registry import KernelConfig, get_op


def osprey50_custom_kernels() -> KernelConfig:
    """Raptor's verified Blackwell kernels plus Osprey's native CUDA ROLM router."""
    base = mantis50_custom_kernels(dense_decode=False)
    overrides = dict(base.overrides)
    overrides["osprey_rolm_refresh"] = "custom"
    overrides["osprey_rolm_route"] = "custom"
    return KernelConfig(overrides=overrides)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_local_sliding_dense_mask(doc_ids: torch.Tensor, window: int) -> torch.Tensor:
    """Build `[B, 1, T, T]` causal intra-document sliding-window boolean mask."""
    b, t = doc_ids.shape
    same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
    pos = torch.arange(t, device=doc_ids.device)
    offset = pos[:, None] - pos[None, :]
    win = (offset >= 0) & (offset < window)
    return (same_doc & win[None, :, :])[:, None, :, :]


class _LocalCompiledFlex(CompiledFlexAttention):
    """Per-(B, T) static FlexAttention cache for local 1K sliding-window masks (avoids #166926)."""

    def __init__(self, block_mask: Any, shape_key: tuple[int, int]) -> None:
        super().__init__(block_mask)
        self._shape_key = shape_key

    @staticmethod
    @cache
    def _kernel_for(shape_key: tuple[int, int]):
        del shape_key
        from torch.nn.attention.flex_attention import flex_attention

        def _flex_local(q, k, v, *, block_mask, enable_gqa=False):
            return flex_attention(q, k, v, block_mask=block_mask, enable_gqa=enable_gqa)

        return torch.compile(_flex_local, dynamic=False)

    def kernel(self):  # type: ignore[override]
        return self._kernel_for(self._shape_key)


class _FullDocCompiledFlex(CompiledFlexAttention):
    """Per-(B, T) static FlexAttention cache for full-sequence intra-doc global masks."""

    def __init__(self, block_mask: Any, shape_key: tuple[int, int]) -> None:
        super().__init__(block_mask)
        self._shape_key = shape_key

    @staticmethod
    @cache
    def _kernel_for(shape_key: tuple[int, int]):
        del shape_key
        from torch.nn.attention.flex_attention import flex_attention

        def _flex_full_doc(q, k, v, *, block_mask, enable_gqa=False):
            return flex_attention(q, k, v, block_mask=block_mask, enable_gqa=enable_gqa)

        return torch.compile(_flex_full_doc, dynamic=False)

    def kernel(self):  # type: ignore[override]
        return self._kernel_for(self._shape_key)


def _build_local_sliding_block_mask(doc_ids: torch.Tensor, window: int) -> CompiledFlexAttention:
    from torch.nn.attention.flex_attention import create_block_mask

    b, t = doc_ids.shape
    win = int(window)

    def mask_mod(batch_idx: Any, _head_idx: Any, q_idx: Any, kv_idx: Any) -> Any:
        return (
            (doc_ids[batch_idx, q_idx] == doc_ids[batch_idx, kv_idx])
            & (q_idx >= kv_idx)
            & ((q_idx - kv_idx) < win)
        )

    bm = create_block_mask(mask_mod, B=b, H=None, Q_LEN=t, KV_LEN=t, device=doc_ids.device)
    return _LocalCompiledFlex(bm, (b, t))


def _build_global_compacted_dense_mask(
    doc_ids: torch.Tensor,
    q_pos: torch.Tensor,
    *,
    local_window: int | None = None,
) -> torch.Tensor:
    """Build `[B, 1, M, T]` exact causal intra-document mask for compacted query positions `q_pos[B, M]`."""
    b, t = doc_ids.shape
    q_docs = doc_ids.gather(1, q_pos)  # [B, M]
    same_doc = q_docs[:, :, None] == doc_ids[:, None, :]  # [B, M, T]
    kv_pos = torch.arange(t, device=doc_ids.device).view(1, 1, t)
    qp = q_pos[:, :, None]
    causal = kv_pos <= qp
    if local_window is not None:
        causal = causal & ((qp - kv_pos) < local_window)
    return (same_doc & causal)[:, None, :, :]


@dataclass
class OspreyGenerationResult:
    """Structured output of phase-aware Osprey-50M generation."""

    generated_ids: list[int]
    work_ids: list[int]
    answer_ids: list[int]
    stop_reason: str
    mode: str
    prompt_tokens: int
    work_tokens: int
    answer_tokens: int
    rolm_steps: int
    exact_steps: int
    rolm_fallbacks: int
    prefill_ms: float
    work_ms: float
    answer_ms: float
    total_ms: float
    cache_bytes: int


class Osprey50Transformer(MantisRaptorTransformer):
    """Osprey-50M (`50,068,592` params): 1K local front end + 32K global latch + two-gear ROLM loop."""

    ARCH = OSPREY_ARCH

    def __init__(
        self,
        cfg: Osprey50ModelConfig,
        kernels: KernelConfig | None = None,
    ) -> None:
        super().__init__(cfg, kernels)
        # Separate FP32 global RoPE table over the 32 rotated dimensions:
        # frequency 1,000,000^(-2j/32) for j = 0..15 (do NOT slice a 64-dim table).
        g_cos, g_sin = build_rope_cache(
            cfg.max_seq_len,
            cfg.rotary_dim,
            cfg.global_rope_base,
            torch.device("cpu"),
        )
        self.register_buffer("global_rope_cos", g_cos, persistent=False)
        self.register_buffer("global_rope_sin", g_sin, persistent=False)

    def _document_mask(self, doc_ids: torch.Tensor) -> CompiledFlexAttention:
        from shared.blocks import build_intra_doc_block_mask

        return _FullDocCompiledFlex(build_intra_doc_block_mask(doc_ids), (doc_ids.shape[0], doc_ids.shape[1]))

    def make_cache(
        self,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
        **_ignored: Any,
    ) -> Osprey50KVCache:
        return Osprey50KVCache(
            batch_size=batch_size,
            max_seq_len=self.cfg.max_seq_len if max_seq_len is None else max_seq_len,
            local_window=self.cfg.local_window,
            n_local_banks=1 + self.cfg.sync_blocks,
            n_kv_heads=self.cfg.n_kv_heads,
            head_dim=self.cfg.head_dim,
            dtype=dtype,
            device=device,
        )

    def _validate_cache(self, cache: Any, batch_size: int, cycles: int) -> None:
        if cache.batch_size != batch_size:
            raise ValueError("Cache batch size does not match the input")

    def _global_rope_at(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather `[B, 1, M, rotary_dim//2]` global RoPE angles for per-row positions `[B, M]`."""
        b, m = positions.shape
        cos_tab = self.global_rope_cos[0, 0]  # [max_seq_len, rotary_dim // 2]
        sin_tab = self.global_rope_sin[0, 0]
        flat = positions.reshape(-1)
        cos = cos_tab.index_select(0, flat).view(b, 1, m, -1)
        sin = sin_tab.index_select(0, flat).view(b, 1, m, -1)
        return cos, sin

    def _encode_frontend_and_latch(
        self,
        input_ids: torch.Tensor,
        *,
        cache: Osprey50KVCache | None = None,
        doc_ids: torch.Tensor | None = None,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
        prefill_chunk_size: int = 512,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run Prelude + 4 local-window Sync blocks + Global Latch.

        Returns `(h_sync, k_mem_full, v_mem_full, resolved_doc_ids)`.
        """
        b, t = input_ids.shape
        start_pos = 0 if cache is None else cache.seq_len
        end_pos = start_pos + t
        if end_pos > self.cfg.max_seq_len or (cache is not None and end_pos > cache.max_seq_len):
            raise ValueError(
                f"Sequence end_pos={end_pos} exceeds max_seq_len={self.cfg.max_seq_len}"
            )

        m = self.base
        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        swiglu_b = self.kernels.backend_for("swiglu")

        # Chunk long cached prefills so dense sliding-window masks stay small (<2 MiB).
        if cache is not None and t > prefill_chunk_size:
            h_chunks: list[torch.Tensor] = []
            for s0 in range(0, t, prefill_chunk_size):
                s1 = min(t, s0 + prefill_chunk_size)
                h_part, k_full, v_full, _ = self._encode_frontend_and_latch(
                    input_ids[:, s0:s1],
                    cache=cache,
                    doc_ids=None,
                    intra_doc_mask=False,
                    use_flex_mask=use_flex_mask,
                    prefill_chunk_size=prefill_chunk_size,
                )
                h_chunks.append(h_part)
            return torch.cat(h_chunks, dim=1), k_full, v_full, None

        local_cos = m.rope_cos[:, :, start_pos:end_pos, :]
        local_sin = m.rope_sin[:, :, start_pos:end_pos, :]
        global_cos = self.global_rope_cos[:, :, start_pos:end_pos, :]
        global_sin = self.global_rope_sin[:, :, start_pos:end_pos, :]

        local_block_mask = None
        local_dense_mask = None
        resolved_doc_ids: torch.Tensor | None = None

        if cache is None:
            use_intra = self.cfg.intra_doc_mask if intra_doc_mask is None else bool(intra_doc_mask)
            if doc_ids is not None:
                resolved_doc_ids = doc_ids
            elif use_intra:
                resolved_doc_ids = compute_doc_ids(input_ids, eos_id=self.cfg.eos_id)
            else:
                resolved_doc_ids = torch.zeros((b, t), dtype=torch.long, device=input_ids.device)
            if input_ids.is_cuda and t >= 128 and use_flex_mask:
                local_block_mask = _build_local_sliding_block_mask(resolved_doc_ids, self.cfg.local_window)
            else:
                local_dense_mask = _build_local_sliding_dense_mask(resolved_doc_ids, self.cfg.local_window)
        elif t > 1:
            # Attend against chronological [old_tail, incoming] before ring eviction.
            prev_len = min(start_pos, self.cfg.local_window - 1)
            q_pos = torch.arange(start_pos, end_pos, device=input_ids.device)
            k_pos = torch.arange(start_pos - prev_len, end_pos, device=input_ids.device)
            offset = q_pos[:, None] - k_pos[None, :]
            local_dense_mask = ((offset >= 0) & (offset < self.cfg.local_window))[None, None, :, :]

        use_ckpt_fe = self.cfg.grad_checkpoint_frontend and self.training and torch.is_grad_enabled() and cache is None

        def _run_prelude(x_emb: torch.Tensor) -> torch.Tensor:
            return m.prelude(
                x_emb,
                local_cos,
                local_sin,
                rmsnorm_backend=rmsnorm_b,
                swiglu_backend=swiglu_b,
                block_mask=local_block_mask,
                dense_mask=local_dense_mask,
                cache=cache,
                bank_idx=0,
                start_pos=start_pos,
            )

        x_emb = m.tok_emb(input_ids)
        e = checkpoint(_run_prelude, x_emb, use_reentrant=False) if use_ckpt_fe else _run_prelude(x_emb)

        h_sync = e
        for r in range(self.cfg.r_sync):
            layer = self._sync_block(r)
            bank_idx = 1 + r

            def _run_sync(hs: torch.Tensor, anch: torch.Tensor, _r: int = r, _layer: nn.Module = layer, _bank: int = bank_idx) -> torch.Tensor:
                if _r > 0:
                    hs, _ = m.sync_anchor(hs, anch)
                return _layer(
                    hs,
                    local_cos,
                    local_sin,
                    rmsnorm_backend=rmsnorm_b,
                    swiglu_backend=swiglu_b,
                    block_mask=local_block_mask,
                    dense_mask=local_dense_mask,
                    cache=cache,
                    bank_idx=_bank,
                    start_pos=start_pos,
                )

            if use_ckpt_fe:
                h_sync = checkpoint(_run_sync, h_sync, e, use_reentrant=False)
            else:
                h_sync = _run_sync(h_sync, e)

        k_mem, v_mem = m.latch(h_sync, global_cos, global_sin, rmsnorm_backend=rmsnorm_b)
        if cache is not None:
            k_mem_full, v_mem_full = cache.update(cache.latch_bank_idx, k_mem, v_mem, start_pos)
            cache.seq_len = end_pos
        else:
            k_mem_full, v_mem_full = k_mem, v_mem

        return h_sync, k_mem_full, v_mem_full, resolved_doc_ids

    def _run_recurrent_loop(
        self,
        h_sync_q: torch.Tensor,
        k_mem_full: torch.Tensor,
        v_mem_full: torch.Tensor,
        q_cos: torch.Tensor,
        q_sin: torch.Tensor,
        *,
        cycles: int,
        global_block_mask: Any = None,
        global_dense_mask: torch.Tensor | None = None,
        is_cached: bool = False,
        start_pos: int = 0,
        gear: GearMode = "compare",
        collapse_lanes: bool = False,
        freeze_burrow1_routing: bool = False,
        compare_options: Any = None,
        track_load: bool = False,
        active_mask: torch.Tensor | None = None,
        return_diagnostics: bool = False,
        rolm_config: ROLMConfig | None = None,
        in_work: bool = False,
        cache: Osprey50KVCache | None = None,
        local_only_control: bool = False,
        capture_route_ids: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any] | None, list[torch.Tensor], list[torch.Tensor]]:
        """Execute `cycles` of alternating Gear A + Gear B on query states `h_sync_q[B, M, D]`."""
        m = self.base
        core = m.burrow_core
        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        swiglu_b = self.kernels.backend_for("swiglu")
        sinkhorn_b = self.kernels.backend_for("trapdoor_sinkhorn")
        mhc_sc_b = self.kernels.backend_for("trapdoor_mhc_scatter_combine")
        mhc_mw_b = self.kernels.backend_for("trapdoor_mhc_mix_writeback")
        moe_dec_b = self.kernels.backend_for("trapdoor_moe_decode")
        cmp_prep_b = self.kernels.backend_for("mantis_compare_prep")
        cmp_wb_b = self.kernels.backend_for("mantis_compare_writeback")
        cmp_dec_b = self.kernels.backend_for("mantis_compare_decode")
        rolm_refresh_b = self.kernels.backend_for("osprey_rolm_refresh")
        rolm_route_b = self.kernels.backend_for("osprey_rolm_route")

        live_len = k_mem_full.shape[2]
        use_rolm = (
            rolm_config is not None
            and is_cached
            and h_sync_q.shape[1] == 1
            and not torch.is_grad_enabled()
            and not local_only_control
            and rolm_config.is_eligible(live_len, cycles, in_work=in_work)
        )
        refresh_cycles = rolm_config.refresh_cycles_for(cycles) if use_rolm and rolm_config is not None else None

        use_ckpt_a = self.cfg.grad_checkpoint_burrow and self.training and torch.is_grad_enabled()
        use_ckpt_b = (
            (self.cfg.grad_checkpoint_compare or self.cfg.grad_checkpoint_burrow)
            and self.training
            and torch.is_grad_enabled()
        )

        lanes_init = h_sync_q.unsqueeze(-2) + core.p_lane.to(h_sync_q.dtype).view(1, 1, self.cfg.k_lanes, -1)

        def _execute(enable_rolm: bool) -> tuple[torch.Tensor, dict[str, Any], list[torch.Tensor], list[torch.Tensor], bool]:
            lanes = lanes_init
            first_idx: torch.Tensor | None = None
            prev_idx: torch.Tensor | None = None
            first_b_ids = prev_b_ids = None
            switch_rates: list[float] = []
            b_switch_rates: list[float] = []
            rel_deltas: list[float] = []
            b_stats_list: list[dict[str, float]] = []
            a_ids_captured: list[torch.Tensor] = []
            b_ids_captured: list[torch.Tensor] = []

            rolm_state: ROLMSummaryState | None = None
            rolm_selected_chunks: list[list[list[int]]] = []
            rolm_queries: list[torch.Tensor] = []
            rolm_refresh_run: list[int] = []
            rolm_route_run: list[int] = []
            nonfinite_detected = False

            cur_cycle = 0
            refresh_fn = get_op("osprey_rolm_refresh", rolm_refresh_b) if enable_rolm else None
            route_fn = get_op("osprey_rolm_route", rolm_route_b) if enable_rolm else None

            def _routed_cross_attn(
                u_a: torch.Tensor,
                keys: torch.Tensor,
                values: torch.Tensor,
                cos: torch.Tensor,
                sin: torch.Tensor,
                **kwargs: Any,
            ) -> torch.Tensor:
                nonlocal rolm_state, nonfinite_detected
                assert rolm_config is not None and refresh_cycles is not None
                assert refresh_fn is not None and route_fn is not None
                b_sz, t_q, _ = u_a.shape
                z_a = core.attn_norm(u_a, kwargs.get("rmsnorm_backend", rmsnorm_b))
                q = core.wq(z_a).view(b_sz, t_q, core.n_q_heads, core.head_dim).transpose(1, 2)
                q = apply_partial_rope_single(core.q_norm(q), cos, sin, core.rotary_dim)
                q_step = q[:, :, 0, :]  # [B, H_q, D]
                if return_diagnostics:
                    rolm_queries.append(q_step.detach().float())

                if cur_cycle in refresh_cycles:
                    save_sum = rolm_config.needs_summary_save(cur_cycle, cycles, refresh_cycles)
                    use_fp16 = bool(rolm_config.summary_fp16 and q_step.is_cuda)
                    out_h, q0, m0, v0, g0 = refresh_fn(
                        q_step,
                        keys,
                        values,
                        header=rolm_config.header,
                        tail=rolm_config.tail,
                        max_chunks=rolm_config.max_chunks,
                        save_summary=save_sum,
                        summary_fp16=use_fp16,
                    )
                    rolm_refresh_run.append(cur_cycle)
                    if save_sum:
                        assert q0 is not None and m0 is not None and v0 is not None and g0 is not None
                        if not (torch.isfinite(m0).all() and torch.isfinite(v0).all() and torch.isfinite(g0).all()):
                            nonfinite_detected = True
                        w, nc = chunk_partition(keys.shape[2], rolm_config.header, rolm_config.tail, rolm_config.max_chunks)
                        rolm_state = ROLMSummaryState(
                            q0=q0,
                            m0=m0,
                            v0=v0,
                            g0=g0,
                            header=rolm_config.header,
                            tail=rolm_config.tail,
                            n_chunks=nc,
                            chunk_width=w,
                            live_len=keys.shape[2],
                        )
                        if cache is not None:
                            cache.rolm_state = rolm_state
                else:
                    assert rolm_state is not None, "ROLM route cycle reached without an active refresh anchor"
                    out_h, best = route_fn(
                        q_step,
                        keys,
                        values,
                        rolm_state.q0,
                        rolm_state.m0,
                        rolm_state.v0,
                        rolm_state.g0,
                        header=rolm_config.header,
                        tail=rolm_config.tail,
                        max_chunks=rolm_config.max_chunks,
                        frozen_reuse=(rolm_config.mode == "frozen_reuse"),
                    )
                    rolm_route_run.append(cur_cycle)
                    if return_diagnostics:
                        rolm_selected_chunks.append(best.detach().cpu().tolist())

                if not torch.isfinite(out_h).all():
                    nonfinite_detected = True
                return core.wo(out_h.reshape(b_sz, 1, core.n_q_heads * core.head_dim))

            # Mask global memory to local window on cached t==1 decode if local_only_control is active.
            eff_k, eff_v = k_mem_full, v_mem_full
            eff_is_cached = is_cached
            if local_only_control and is_cached and h_sync_q.shape[1] == 1 and live_len > self.cfg.local_window:
                eff_k = k_mem_full[:, :, live_len - self.cfg.local_window :, :]
                eff_v = v_mem_full[:, :, live_len - self.cfg.local_window :, :]

            ctx = patch.object(core, "_cross_attn", _routed_cross_attn) if enable_rolm else nullcontext()
            with self._moe_weight_cache(h_sync_q.device), ctx:
                for cyc in range(1, cycles + 1):
                    cur_cycle = cyc
                    prev_bar = lanes.mean(dim=-2) if return_diagnostics else None
                    frozen_for_step = first_idx if (freeze_burrow1_routing and cyc > 1) else None

                    def _run_gear_a(st, hs, keys, values, frozen):
                        ln, ix, _ = core.step_mhc(
                            st,
                            hs,
                            keys,
                            values,
                            q_cos,
                            q_sin,
                            rmsnorm_backend=rmsnorm_b,
                            swiglu_backend=swiglu_b,
                            sinkhorn_backend=sinkhorn_b,
                            mhc_scatter_backend=mhc_sc_b,
                            mhc_mix_backend=mhc_mw_b,
                            moe_decode_backend=moe_dec_b,
                            block_mask=global_block_mask,
                            dense_mask=global_dense_mask,
                            is_cached=eff_is_cached,
                            start_pos=start_pos,
                            collapse_lanes=collapse_lanes,
                            frozen_idx=frozen,
                            track_load=False,
                        )
                        return ln, ix

                    if use_ckpt_a:
                        lanes, idx = checkpoint(
                            _run_gear_a, lanes, h_sync_q, eff_k, eff_v, frozen_for_step, use_reentrant=False
                        )
                    else:
                        lanes, idx = _run_gear_a(lanes, h_sync_q, eff_k, eff_v, frozen_for_step)

                    if capture_route_ids:
                        a_ids_captured.append(idx.detach())
                    elif track_load:
                        core.moe.record_load(idx, active_mask)

                    run_b = not (gear == "skip" or (gear == "skip_last" and cyc == cycles))
                    if run_b:
                        lanes, b_stats, b_ids = self.compare.step(
                            lanes,
                            cycle=cyc,
                            first_ids=first_b_ids,
                            options=compare_options,
                            track_load=(track_load and not capture_route_ids),
                            active_mask=active_mask,
                            checkpointed=use_ckpt_b and not return_diagnostics,
                            mode=gear,
                            swiglu_backend=swiglu_b,
                            prep_backend=cmp_prep_b,
                            writeback_backend=cmp_wb_b,
                            decode_backend=cmp_dec_b,
                            return_stats=return_diagnostics,
                        )
                        if b_ids is not None:
                            if capture_route_ids:
                                b_ids_captured.append(b_ids.detach())
                            if cyc == 1:
                                first_b_ids = b_ids.detach()
                            if return_diagnostics:
                                if prev_b_ids is not None:
                                    b_switch_rates.append(
                                        self._route_switch_rate(prev_b_ids, b_ids, active_mask)
                                    )
                                prev_b_ids = b_ids.detach()
                        if b_stats is not None:
                            b_stats_list.append(b_stats)

                    if enable_rolm and (nonfinite_detected or not torch.isfinite(lanes).all()):
                        nonfinite_detected = True
                        break

                    if cyc == 1:
                        first_idx = idx.detach()
                    if return_diagnostics and prev_bar is not None:
                        with torch.no_grad():
                            cur_bar = lanes.mean(dim=-2)
                            delta_rms = (cur_bar.float() - prev_bar.float()).pow(2).mean().sqrt()
                            cur_rms = cur_bar.float().pow(2).mean().sqrt().clamp_min(1e-6)
                            rel_deltas.append(float((delta_rms / cur_rms).item()))
                            if prev_idx is not None:
                                switch_rates.append(
                                    self._route_switch_rate(prev_idx, idx, active_mask)
                                )
                            prev_idx = idx.detach()

            info: dict[str, Any] = {}
            if return_diagnostics:
                with torch.no_grad():
                    lf = lanes.detach().float()
                    lnorm = F.normalize(lf, dim=-1)
                    gram = torch.einsum("btid,btjd->btij", lnorm, lnorm).mean(dim=(0, 1))
                    off_mask = ~torch.eye(self.cfg.k_lanes, dtype=torch.bool, device=gram.device)
                    lane_rms_per = lf.pow(2).mean(dim=-1).sqrt().mean(dim=(0, 1))
                    info = {
                        "r_sync": self.cfg.r_sync,
                        "cycles": cycles,
                        "burrow_last_rel_delta": rel_deltas[-1] if rel_deltas else 0.0,
                        "burrow_mean_switch_rate": sum(switch_rates) / max(1, len(switch_rates)) if switch_rates else 0.0,
                        "lane_mean_offdiag_cos": float(gram[off_mask].mean().item()),
                        "lane_rms_min": float(lane_rms_per.min().item()),
                        "lane_rms_max": float(lane_rms_per.max().item()),
                        "h_sync_rms": float(h_sync_q.detach().float().pow(2).mean().sqrt().item()),
                        "rolm_used": enable_rolm,
                        "rolm_refresh_cycles": rolm_refresh_run,
                        "rolm_route_cycles": rolm_route_run,
                        "rolm_selected_chunks": rolm_selected_chunks,
                        "rolm_summary_bytes": rolm_state.state_bytes() if rolm_state is not None else 0,
                    }
                    if len(rolm_queries) >= 2:
                        q_cos_adj = [
                            float(F.cosine_similarity(rolm_queries[i - 1], rolm_queries[i], dim=-1).mean().item())
                            for i in range(1, len(rolm_queries))
                        ]
                        info["rolm_query_cosines"] = q_cos_adj
                    if first_b_ids is not None:
                        info["a_switch_rates"] = switch_rates
                        info["b_switch_rates"] = b_switch_rates
                        info["compare_by_cycle"] = b_stats_list
                    if b_stats_list:
                        for key in b_stats_list[0]:
                            info[key] = sum(d[key] for d in b_stats_list) / len(b_stats_list)
            return lanes, info, a_ids_captured, b_ids_captured, nonfinite_detected

        if cache is not None:
            cache.clear_rolm()

        lanes, diag, a_ids, b_ids, nonfinite = _execute(use_rolm)
        fallback_triggered = False
        if use_rolm and nonfinite and rolm_config is not None and rolm_config.fallback_to_exact:
            if cache is not None:
                cache.clear_rolm()
            lanes, diag, a_ids, b_ids, _ = _execute(False)
            fallback_triggered = True

        if cache is not None:
            cache.clear_rolm()

        if return_diagnostics:
            diag["rolm_fallback"] = fallback_triggered
            return lanes, diag, a_ids, b_ids
        return lanes, ({"rolm_fallback": True} if fallback_triggered else None), a_ids, b_ids

    @staticmethod
    def _route_switch_rate(
        previous: torch.Tensor,
        current: torch.Tensor,
        active_mask: torch.Tensor | None,
    ) -> float:
        changed = (current.sort(dim=-1).values != previous.sort(dim=-1).values).any(dim=-1)
        if active_mask is not None:
            changed = changed[active_mask.bool()]
        return float(changed.float().mean().item()) if changed.numel() else 0.0

    def _exit_coda(
        self,
        lanes: torch.Tensor,
        h_sync_q: torch.Tensor,
        *,
        cycles: int,
        normalize: bool | None = None,
        alpha: float | None = None,
    ) -> torch.Tensor:
        m = self.base
        coda = m.coda
        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        swiglu_b = self.kernels.backend_for("swiglu")
        pooled = self._pool_lanes(lanes)
        eff_norm = self.cfg.exit_normalize if normalize is None else bool(normalize)
        eff_alpha = self.cfg.exit_sync_alpha if alpha is None else float(alpha)
        x = exit_boundary(
            pooled,
            h_sync_q,
            normalize=eff_norm,
            alpha=eff_alpha,
            eps=self.cfg.rmsnorm_eps,
        )
        z = coda.coda_norm(x, rmsnorm_b)
        swiglu_fn = get_op("swiglu", swiglu_b)  # type: ignore[arg-type]
        h_coda = x + coda.w_down(swiglu_fn(coda.w_gate(z), coda.w_up(z)))
        return m.final_norm(h_coda, rmsnorm_b)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        cycles: int | None = None,
        cache: Osprey50KVCache | None = None,
        prefix_only: bool = False,
        gear: GearMode = "compare",
        normalize: bool | None = None,
        alpha: float | None = None,
        return_diagnostics: bool = False,
        collapse_lanes: bool = False,
        freeze_burrow1_routing: bool = False,
        compare_options: Any = None,
        track_load: bool = False,
        active_mask: torch.Tensor | None = None,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
        doc_ids: torch.Tensor | None = None,
        query_positions: torch.Tensor | None = None,
        rolm_config: ROLMConfig | None = None,
        in_work: bool = False,
        local_only_control: bool = False,
        prefill_chunk_size: int = 512,
    ) -> tuple[torch.Tensor | None, None, dict[str, Any] | None]:
        """Full forward pass returning `(h_out, None, diag)` (or `(None, None, None)` if `prefix_only`)."""
        b, t = input_ids.shape
        start_pos = 0 if cache is None else cache.seq_len
        c_req = self.cfg.default_eval_cycles if cycles is None else int(cycles)
        if c_req < 0:
            raise ValueError(f"cycles must be non-negative, got {c_req}")
        if prefix_only and (cache is None or c_req != 0):
            raise ValueError("prefix_only=True requires a KV cache and cycles=0")
        if cache is not None:
            self._validate_cache(cache, b, c_req)

        h_sync, k_mem_full, v_mem_full, resolved_doc_ids = self._encode_frontend_and_latch(
            input_ids,
            cache=cache,
            doc_ids=doc_ids,
            intra_doc_mask=intra_doc_mask,
            use_flex_mask=use_flex_mask,
            prefill_chunk_size=prefill_chunk_size,
        )
        if prefix_only:
            return None, None, None

        if query_positions is not None:
            if cache is not None:
                raise ValueError("query_positions compaction is only supported on uncached forwards")
            if query_positions.ndim == 1:
                q_pos = query_positions.unsqueeze(0).expand(b, -1)
            else:
                q_pos = query_positions
            h_sync_q = h_sync.gather(1, q_pos.unsqueeze(-1).expand(-1, -1, self.cfg.d_model))
            q_cos, q_sin = self._global_rope_at(q_pos)
            assert resolved_doc_ids is not None
            loc_lim = self.cfg.local_window if local_only_control else None
            g_block = None
            g_dense = _build_global_compacted_dense_mask(resolved_doc_ids, q_pos, local_window=loc_lim)
        else:
            h_sync_q = h_sync
            end_pos = start_pos + t
            q_cos = self.global_rope_cos[:, :, start_pos:end_pos, :]
            q_sin = self.global_rope_sin[:, :, start_pos:end_pos, :]
            g_block = None
            g_dense = None
            if cache is None:
                assert resolved_doc_ids is not None
                loc_lim = self.cfg.local_window if local_only_control else None
                if input_ids.is_cuda and use_flex_mask and t >= 128:
                    if loc_lim is None:
                        g_block = self._document_mask(resolved_doc_ids)
                    else:
                        g_block = _build_local_sliding_block_mask(resolved_doc_ids, loc_lim)
                else:
                    q_all = torch.arange(t, device=input_ids.device).unsqueeze(0).expand(b, -1)
                    g_dense = _build_global_compacted_dense_mask(resolved_doc_ids, q_all, local_window=loc_lim)
            elif local_only_control and t > 1:
                q_all = torch.arange(start_pos, end_pos, device=input_ids.device)
                k_all = torch.arange(0, end_pos, device=input_ids.device)
                off = q_all[:, None] - k_all[None, :]
                g_dense = ((off >= 0) & (off < self.cfg.local_window))[None, None, :, :]

        lanes, diag, _, _ = self._run_recurrent_loop(
            h_sync_q,
            k_mem_full,
            v_mem_full,
            q_cos,
            q_sin,
            cycles=c_req,
            global_block_mask=g_block,
            global_dense_mask=g_dense,
            is_cached=cache is not None,
            start_pos=start_pos,
            gear=gear,
            collapse_lanes=collapse_lanes,
            freeze_burrow1_routing=freeze_burrow1_routing,
            compare_options=compare_options,
            track_load=track_load,
            active_mask=active_mask,
            return_diagnostics=return_diagnostics,
            rolm_config=rolm_config,
            in_work=in_work,
            cache=cache,
            local_only_control=local_only_control,
        )

        h_out = self._exit_coda(lanes, h_sync_q, cycles=c_req, normalize=normalize, alpha=alpha)
        if return_diagnostics and diag is not None:
            with torch.no_grad():
                diag["pooled_rms"] = float(self._pool_lanes(lanes).detach().float().pow(2).mean().sqrt().item())
        return h_out, None, diag

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        cycles: int | None = None,
        cache: Osprey50KVCache | None = None,
        prefix_only: bool = False,
        gear: GearMode = "compare",
        normalize: bool | None = None,
        alpha: float | None = None,
        return_diagnostics: bool = False,
        collapse_lanes: bool = False,
        freeze_burrow1_routing: bool = False,
        compare_options: Any = None,
        track_load: bool = False,
        active_mask: torch.Tensor | None = None,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
        doc_ids: torch.Tensor | None = None,
        query_positions: torch.Tensor | None = None,
        rolm_config: ROLMConfig | None = None,
        in_work: bool = False,
        local_only_control: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any] | None]:
        h_out, _, diag = self.forward_hidden(
            input_ids,
            cycles=cycles,
            cache=cache,
            prefix_only=prefix_only,
            gear=gear,
            normalize=normalize,
            alpha=alpha,
            return_diagnostics=return_diagnostics,
            collapse_lanes=collapse_lanes,
            freeze_burrow1_routing=freeze_burrow1_routing,
            compare_options=compare_options,
            track_load=track_load,
            active_mask=active_mask,
            intra_doc_mask=intra_doc_mask,
            use_flex_mask=use_flex_mask,
            doc_ids=doc_ids,
            query_positions=query_positions,
            rolm_config=rolm_config,
            in_work=in_work,
            local_only_control=local_only_control,
        )
        if h_out is None:
            return None, None, diag
        logits = F.linear(h_out, self.tok_emb.weight)
        loss: torch.Tensor | None = None
        if targets is not None:
            ce_fn = get_op("cross_entropy", self.kernels.backend_for("cross_entropy"))  # type: ignore[arg-type]
            loss = ce_fn(h_out, self.tok_emb.weight, targets)
        return logits, loss, diag

    def forward_tiled_loss(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        token_weights: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        cycles: int,
        doc_ids: torch.Tensor | None = None,
        z_loss_coeff: float = 1e-4,
        query_tile_size: int | None = None,
        compact_queries: bool = True,
        track_load: bool = True,
        use_flex_mask: bool = True,
        intra_doc_mask: bool | None = None,
        compare_options: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
        """Exact training forward with supervised query compaction, tiled recurrence & tiled vocab CE.

        Never materializes `[B, T, vocab_size]` logits on long contexts, keeps original positions for
        RoPE and `same_doc(i, j) & j <= i`, and records one router load count per real assignment.

        Returns `(weighted_ce_sum, unweighted_ce_sum_detached, active_count, z_loss_sum)` in FP32.
        """
        b, t = input_ids.shape
        device = input_ids.device
        tile_size = int(self.cfg.query_tile_size if query_tile_size is None else query_tile_size)

        h_sync, k_mem_full, v_mem_full, resolved_doc_ids = self._encode_frontend_and_latch(
            input_ids,
            cache=None,
            doc_ids=doc_ids,
            intra_doc_mask=intra_doc_mask,
            use_flex_mask=use_flex_mask,
        )
        assert resolved_doc_ids is not None

        sel_mask = valid_mask.bool() & (token_weights > 0)
        active_count = int(sel_mask.sum().item())
        if active_count == 0:
            zero = h_sync.sum() * 0.0
            return zero.float(), torch.zeros((), device=device, dtype=torch.float32), 0, zero.float()

        # Compact only active query rows (including the final prompt token predicting OPEN/ANSWER).
        if compact_queries:
            per_row_idx = [sel_mask[i].nonzero(as_tuple=False).squeeze(-1) for i in range(b)]
            m_max = max(int(idx.numel()) for idx in per_row_idx)
        else:
            m_max = t

        if compact_queries and m_max < t:
            q_pos = torch.zeros((b, m_max), dtype=torch.long, device=device)
            q_valid = torch.zeros((b, m_max), dtype=torch.bool, device=device)
            q_targets = torch.zeros((b, m_max), dtype=targets.dtype, device=device)
            q_weights = torch.zeros((b, m_max), dtype=torch.float32, device=device)
            for i, idx in enumerate(per_row_idx):
                n_i = int(idx.numel())
                if n_i > 0:
                    q_pos[i, :n_i] = idx
                    q_valid[i, :n_i] = True
                    q_targets[i, :n_i] = targets[i, idx]
                    q_weights[i, :n_i] = token_weights[i, idx].float()
            h_selected = h_sync.gather(1, q_pos.unsqueeze(-1).expand(-1, -1, self.cfg.d_model))
        else:
            q_pos = torch.arange(t, dtype=torch.long, device=device).unsqueeze(0).expand(b, -1)
            q_valid = sel_mask
            q_targets = targets
            q_weights = torch.where(sel_mask, token_weights.float(), torch.zeros_like(token_weights, dtype=torch.float32))
            h_selected = h_sync

        total_m = q_pos.shape[1]
        use_ckpt_tile = bool(self.cfg.grad_checkpoint_tile and self.training and torch.is_grad_enabled())

        weighted_ce_total = torch.zeros((), device=device, dtype=torch.float32)
        unweighted_ce_total = torch.zeros((), device=device, dtype=torch.float32)
        z_loss_total = torch.zeros((), device=device, dtype=torch.float32)

        for s0 in range(0, total_m, tile_size):
            s1 = min(total_m, s0 + tile_size)
            h_tile = h_selected[:, s0:s1, :]
            pos_tile = q_pos[:, s0:s1]
            val_tile = q_valid[:, s0:s1]
            tgt_tile = q_targets[:, s0:s1]
            w_tile = q_weights[:, s0:s1]

            cos_tile, sin_tile = self._global_rope_at(pos_tile)
            # Compacted query tiles (<= 256 queries) dispatch directly to fused memory-efficient SDPA:
            # 2 MiB bool mask @ 8K (8 MiB @ 32K), zero Dynamo recompiles, 100% checkpoint-deterministic.
            g_block = None
            g_dense = _build_global_compacted_dense_mask(resolved_doc_ids, pos_tile)

            def _tile_body(
                ht: torch.Tensor,
                km: torch.Tensor,
                vm: torch.Tensor,
                _cos: torch.Tensor = cos_tile,
                _sin: torch.Tensor = sin_tile,
                _gb: Any = g_block,
                _gd: torch.Tensor | None = g_dense,
                _tgt: torch.Tensor = tgt_tile,
                _w: torch.Tensor = w_tile,
                _val: torch.Tensor = val_tile,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                lanes, _, a_ids, b_ids = self._run_recurrent_loop(
                    ht,
                    km,
                    vm,
                    _cos,
                    _sin,
                    cycles=cycles,
                    global_block_mask=_gb,
                    global_dense_mask=_gd,
                    is_cached=False,
                    start_pos=0,
                    compare_options=compare_options,
                    track_load=False,
                    active_mask=_val,
                    capture_route_ids=track_load,
                )
                h_out = self._exit_coda(lanes, ht, cycles=cycles)
                logits_f = F.linear(h_out, self.tok_emb.weight).float()
                flat_logits = logits_f.reshape(-1, logits_f.shape[-1])
                flat_tgt = _tgt.reshape(-1)
                flat_val = _val.reshape(-1)
                flat_w = torch.where(flat_val, _w.reshape(-1), torch.zeros_like(_w.reshape(-1)))
                safe_tgt = torch.where(flat_val, flat_tgt, torch.zeros_like(flat_tgt))
                per_tok = F.cross_entropy(flat_logits, safe_tgt, reduction="none")
                ce_w = (per_tok * flat_w).sum()
                ce_raw = (per_tok.detach() * flat_val.float()).sum()
                if z_loss_coeff > 0.0:
                    lse = torch.logsumexp(flat_logits, dim=-1)
                    z_s = (float(z_loss_coeff) * (lse * lse) * flat_val.float()).sum()
                else:
                    z_s = torch.zeros((), device=ht.device, dtype=torch.float32)
                empty_ids = torch.empty((0,), device=ht.device, dtype=torch.long)
                a_stack = torch.stack(a_ids, dim=0) if a_ids else empty_ids
                b_stack = torch.stack(b_ids, dim=0) if b_ids else empty_ids
                return ce_w, ce_raw, z_s, a_stack, b_stack

            if use_ckpt_tile:
                ce_w, ce_raw, z_s, a_stack, b_stack = checkpoint(
                    _tile_body, h_tile, k_mem_full, v_mem_full, use_reentrant=False
                )
            else:
                ce_w, ce_raw, z_s, a_stack, b_stack = _tile_body(h_tile, k_mem_full, v_mem_full)

            # Mutable router load recording always happens strictly outside checkpoint().
            if track_load:
                if a_stack.numel() > 0:
                    for cyc_idx in range(a_stack.shape[0]):
                        self.base.burrow_core.moe.record_load(a_stack[cyc_idx], val_tile)
                if b_stack.numel() > 0:
                    for cyc_idx in range(b_stack.shape[0]):
                        self.compare.moe.record_load(b_stack[cyc_idx], val_tile)

            weighted_ce_total = weighted_ce_total + ce_w
            unweighted_ce_total = unweighted_ce_total + ce_raw.detach()
            z_loss_total = z_loss_total + z_s

        return weighted_ce_total, unweighted_ce_total, active_count, z_loss_total

    @torch.no_grad()
    def generate_osprey(
        self,
        prompt_ids: list[int] | torch.Tensor,
        *,
        mode: str = "reason",
        max_work_tokens: int = 512,
        max_answer_tokens: int = 128,
        cycles: int | None = None,
        rolm_config: ROLMConfig | None = None,
        local_only_control: bool = False,
        prefill_chunk_size: int = 512,
        include_mode_token: bool = True,
        eos_id: int = EOS_ID,
    ) -> OspreyGenerationResult:
        """Phase-aware greedy decoding enforcing exact prefill/answer and ROLM-only work spans.

        Prompt contract:
          - `reason`: `[BOS, ..., REASON]` -> generates `OPEN <work> CLOSE ANSWER <answer> EOS`
          - `direct`: `[BOS, ..., DIRECT]` -> generates `ANSWER <answer> EOS`
        """
        import time

        if mode not in ("reason", "direct"):
            raise ValueError(f"Unknown mode={mode!r}; expected 'reason' or 'direct'")
        c_req = self.cfg.default_eval_cycles if cycles is None else int(cycles)
        device = next(self.parameters()).device
        param_dtype = next(self.parameters()).dtype
        use_cuda_bf16 = device.type == "cuda" and param_dtype == torch.float32
        cache_dtype = torch.bfloat16 if use_cuda_bf16 else param_dtype

        if isinstance(prompt_ids, torch.Tensor):
            if prompt_ids.ndim == 2:
                if prompt_ids.shape[0] != 1:
                    raise ValueError("generate_osprey handles batch size 1 per request")
                ids_list = [int(x) for x in prompt_ids[0].tolist()]
            else:
                ids_list = [int(x) for x in prompt_ids.tolist()]
        else:
            ids_list = [int(x) for x in prompt_ids]

        if not ids_list:
            raise ValueError("Prompt cannot be empty")
        if include_mode_token:
            expected_mode_id = REASON_ID if mode == "reason" else DIRECT_ID
            if ids_list[-1] != expected_mode_id:
                ids_list = [*ids_list, expected_mode_id]

        # Reserve space explicitly before accepting the request (no silent evidence eviction).
        reserved_completion = (max_work_tokens + max_answer_tokens + 4) if mode == "reason" else (max_answer_tokens + 2)
        total_budget = len(ids_list) + reserved_completion
        if total_budget > self.cfg.max_seq_len:
            raise ValueError(
                f"Request exceeds max_seq_len ({self.cfg.max_seq_len}): "
                f"prompt={len(ids_list)} + completion_budget={reserved_completion} = {total_budget}"
            )

        prompt_tensor = torch.tensor([ids_list], dtype=torch.long, device=device)
        cache = self.make_cache(
            batch_size=1,
            max_seq_len=total_budget,
            dtype=cache_dtype,
            device=device,
        )

        def _sync_time() -> float:
            if device.type == "cuda":
                torch.cuda.synchronize()
            return time.perf_counter()

        t_start = _sync_time()
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda_bf16):
            if len(ids_list) > 1:
                self.forward_hidden(
                    prompt_tensor[:, :-1],
                    cycles=0,
                    cache=cache,
                    prefix_only=True,
                    prefill_chunk_size=prefill_chunk_size,
                )
        t_prefill = _sync_time()

        # State machine:
        #   reason: await_open -> in_work -> await_answer -> in_answer -> done
        #   direct: await_answer -> in_answer -> done
        phase = "await_open" if mode == "reason" else "await_answer"
        cur_input = prompt_tensor[:, -1:]
        generated: list[int] = []
        work_ids: list[int] = []
        answer_ids: list[int] = []
        rolm_steps = 0
        exact_steps = 0
        rolm_fallbacks = 0
        work_time = 0.0
        answer_time = 0.0
        stop_reason = "budget_exceeded"

        eff_rolm = rolm_config if rolm_config is not None else ROLMConfig.four_read()

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda_bf16):
            for _ in range(reserved_completion):
                in_work = phase == "in_work"
                step_t0 = _sync_time()
                logits, _, diag = self.forward(
                    cur_input,
                    cycles=c_req,
                    cache=cache,
                    rolm_config=eff_rolm if in_work else None,
                    in_work=in_work,
                    local_only_control=local_only_control,
                    return_diagnostics=False,
                )
                step_dt = _sync_time() - step_t0
                assert logits is not None
                next_id = int(logits[0, -1].argmax(dim=-1).item())
                generated.append(next_id)

                did_fallback = bool(diag and diag.get("rolm_fallback"))
                if did_fallback:
                    rolm_fallbacks += 1
                if in_work and not local_only_control and eff_rolm.is_eligible(cache.seq_len, c_req, in_work=True) and not did_fallback:
                    rolm_steps += 1
                else:
                    exact_steps += 1

                if phase in ("await_open", "in_work"):
                    work_time += step_dt
                else:
                    answer_time += step_dt

                if next_id == eos_id:
                    stop_reason = "eos" if phase == "in_answer" else "early_eos"
                    break

                if phase == "await_open":
                    if next_id != OPEN_ID:
                        stop_reason = "malformed_missing_open"
                        break
                    phase = "in_work"
                elif phase == "in_work":
                    if next_id == CLOSE_ID:
                        phase = "await_answer"
                    elif next_id in (OPEN_ID, ANSWER_ID, REASON_ID, DIRECT_ID, BOS_ID):
                        stop_reason = "malformed_control_in_work"
                        break
                    else:
                        work_ids.append(next_id)
                        if len(work_ids) > max_work_tokens:
                            stop_reason = "work_budget_exceeded"
                            break
                elif phase == "await_answer":
                    if next_id != ANSWER_ID:
                        stop_reason = "malformed_missing_answer"
                        break
                    phase = "in_answer"
                elif phase == "in_answer":
                    if next_id in (OPEN_ID, CLOSE_ID, ANSWER_ID, REASON_ID, DIRECT_ID, BOS_ID):
                        stop_reason = "malformed_control_in_answer"
                        break
                    answer_ids.append(next_id)
                    if len(answer_ids) > max_answer_tokens:
                        stop_reason = "answer_budget_exceeded"
                        break

                cur_input = torch.tensor([[next_id]], dtype=torch.long, device=device)

        t_end = _sync_time()
        return OspreyGenerationResult(
            generated_ids=generated,
            work_ids=work_ids,
            answer_ids=answer_ids,
            stop_reason=stop_reason,
            mode=mode,
            prompt_tokens=len(ids_list),
            work_tokens=len(work_ids),
            answer_tokens=len(answer_ids),
            rolm_steps=rolm_steps,
            exact_steps=exact_steps,
            rolm_fallbacks=rolm_fallbacks,
            prefill_ms=(t_prefill - t_start) * 1e3,
            work_ms=work_time * 1e3,
            answer_ms=answer_time * 1e3,
            total_ms=(t_end - t_start) * 1e3,
            cache_bytes=cache.persistent_bytes(),
        )

    @torch.no_grad()
    def generate_asymmetric(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        cycles_answer: int | None = None,
        eos_id: int | None = None,
        gear: GearMode = "compare",
        compare_options: Any = None,
        rolm_config: ROLMConfig | None = None,
        local_only_control: bool = False,
    ) -> torch.Tensor:
        """Hula-compatible asymmetric greedy decoding with bounded local KV cache."""
        b, p_len = prompt_ids.shape
        if not p_len or max_new_tokens < 0:
            raise ValueError("Expected a nonempty prompt and nonnegative generation length")
        if max_new_tokens == 0:
            return prompt_ids[:, :0]
        device = prompt_ids.device
        param_dtype = next(self.parameters()).dtype
        use_cuda_bf16 = device.type == "cuda" and param_dtype == torch.float32
        cache_dtype = torch.bfloat16 if use_cuda_bf16 else param_dtype
        c_ans = self.cfg.default_eval_cycles if cycles_answer is None else int(cycles_answer)
        cache = self.make_cache(
            batch_size=b,
            max_seq_len=p_len + max_new_tokens + 1,
            dtype=cache_dtype,
            device=device,
        )

        # Track whether batch=1 is currently inside an explicit `<work>` span.
        in_work = False
        if b == 1:
            for tid in prompt_ids[0].tolist():
                if tid == OPEN_ID:
                    in_work = True
                elif tid == CLOSE_ID:
                    in_work = False

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda_bf16):
            if p_len > 1:
                self.forward_hidden(
                    prompt_ids[:, :-1],
                    cycles=0,
                    cache=cache,
                    prefix_only=True,
                )
            logits, _, _ = self.forward(
                prompt_ids[:, -1:],
                cycles=c_ans,
                cache=cache,
                gear=gear,
                compare_options=compare_options,
                rolm_config=rolm_config if (b == 1 and in_work) else None,
                in_work=(b == 1 and in_work),
                local_only_control=local_only_control,
            )
            assert logits is not None
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = [next_tok]
            stop_eos = self.cfg.eos_id if eos_id is None else eos_id

            for _ in range(max_new_tokens - 1):
                if b == 1:
                    tid = int(next_tok.item())
                    if tid == stop_eos:
                        break
                    if tid == OPEN_ID:
                        in_work = True
                    elif tid == CLOSE_ID:
                        in_work = False
                logits, _, _ = self.forward(
                    next_tok,
                    cycles=c_ans,
                    cache=cache,
                    gear=gear,
                    compare_options=compare_options,
                    rolm_config=rolm_config if (b == 1 and in_work) else None,
                    in_work=(b == 1 and in_work),
                    local_only_control=local_only_control,
                )
                assert logits is not None
                next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                generated.append(next_tok)
        return torch.cat(generated, dim=1)


def load_raptor_donor(
    model: Osprey50Transformer,
    donor_path: Path | str,
    *,
    allow_osprey_donor: bool = True,
    prefer_ema: bool = True,
) -> dict[str, Any]:
    """Strictly load learned weights from a Mantis-Raptor (or Osprey) checkpoint into `model`.

    When `prefer_ema=True` and the donor checkpoint is a raw training checkpoint carrying
    `ema_state["shadow"]` (e.g., `mantis_raptor_continue_1b_l40s_v1/ckpt_final.pt`), extracts
    the EMA shadow weights automatically. Ignores only non-persistent RoPE buffers; verifies
    exact parameter key parity and returns donor metadata including SHA-256.
    """
    path = Path(donor_path)
    if not path.is_file():
        raise FileNotFoundError(f"Donor checkpoint not found: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    donor_arch = str(ckpt.get("arch") or ckpt.get("model_config", {}).get("arch", ""))
    allowed = {"mantis_raptor", OSPREY_ARCH} if allow_osprey_donor else {"mantis_raptor"}
    if donor_arch not in allowed:
        raise ValueError(f"Expected donor arch in {sorted(allowed)}, got {donor_arch!r} from {path}")

    raw_sd = dict(ckpt["model_state_dict"])
    used_ema_shadow = False
    ema_shadow = ckpt.get("ema_state", {}).get("shadow") if isinstance(ckpt.get("ema_state"), dict) else None
    if prefer_ema and not bool(ckpt.get("is_ema", False)) and isinstance(ema_shadow, dict):
        for k, v in ema_shadow.items():
            if k in raw_sd:
                raw_sd[k] = v.to(dtype=raw_sd[k].dtype)
        used_ema_shadow = True

    # Strip any legacy RoPE buffers if serialized; every learned parameter and load_balance_bias must match strictly.
    filtered = {
        k: v
        for k, v in raw_sd.items()
        if not k.endswith(("rope_cos", "rope_sin", "global_rope_cos", "global_rope_sin"))
    }
    incompatible = model.load_state_dict(filtered, strict=True)
    assert not incompatible.missing_keys and not incompatible.unexpected_keys
    if model.count_parameters() != OSPREY50_EXACT_PARAMS and model.cfg.d_model == 512:
        raise RuntimeError(f"Unexpected Osprey parameter count: {model.count_parameters():,}")

    return {
        "donor_path": str(path),
        "donor_sha256": _file_sha256(path),
        "donor_arch": donor_arch,
        "donor_is_ema": bool(ckpt.get("is_ema", False)) or used_ema_shadow,
        "donor_used_ema_shadow": used_ema_shadow,
        "donor_step": int(ckpt.get("step", 0)),
        "donor_tokens_seen": int(ckpt.get("tokens_seen", 0)),
        "donor_tokenizer_sha256": ckpt.get("tokenizer_sha256")
        or ckpt.get("provenance", {}).get("tokenizer_sha256"),
        "param_count": model.count_parameters(),
    }


def fork_raptor_checkpoint(
    donor_path: Path | str,
    output_path: Path | str,
    *,
    max_seq_len: int = 32_768,
    local_window: int = 1_024,
) -> dict[str, Any]:
    """Create a fresh Osprey-50M initialization checkpoint from a 1B Mantis-Raptor EMA checkpoint."""
    from shared.provenance import CKPT_SCHEMA_VERSION, build_provenance

    cfg = Osprey50ModelConfig(max_seq_len=max_seq_len, local_window=local_window)
    model = Osprey50Transformer(cfg)
    donor_info = load_raptor_donor(model, donor_path, allow_osprey_donor=False)
    donor_ckpt = torch.load(Path(donor_path), map_location="cpu", weights_only=False)

    provenance = build_provenance(
        arch=OSPREY_ARCH,
        stage="init_from_raptor",
        recipe="osprey50_fork_v1",
        run_id=Path(output_path).parent.name,
        tokenizer_sha256=donor_info["donor_tokenizer_sha256"],
        parent_path=str(donor_path),
        parent_state=donor_ckpt,
    )
    payload: dict[str, Any] = {
        "ckpt_schema_version": CKPT_SCHEMA_VERSION,
        "arch": OSPREY_ARCH,
        "model_state_dict": model.state_dict(),
        "model_config": cfg.to_dict(),
        "step": 0,
        "tokens_seen": 0,
        "cumulative_flops": 0.0,
        "is_ema": False,
        "donor": donor_info,
        "provenance": provenance,
    }
    if donor_info["donor_tokenizer_sha256"]:
        payload["tokenizer_sha256"] = donor_info["donor_tokenizer_sha256"]

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(out)
    return {**donor_info, "output_path": str(out), "max_seq_len": max_seq_len, "local_window": local_window}
