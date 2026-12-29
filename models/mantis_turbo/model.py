"""Mantis-Turbo (`25.65M`) — Production Two-Gear Alternating A/B Looped Micro-MoE Transformer.

Architecture:
  - Front End: Prelude -> Sync x 4 -> h_sync -> Causal K,V Latch (reused from Trapdoor-24M, 12 MiB KV @ T=2048)
  - Gear A (Fetch & Route): Trapdoor-24M 32-expert Micro-MoE Burrow Core + 4-lane mHC
  - Gear B (Compare & Write): Parameter-free lane RMS -> 4-lane peer attention -> gated signed lane write
  - Exit: Weighted 4-lane collapse -> RMSNorm(p) + alpha * RMSNorm(h_sync) -> Token-wise Coda SwiGLU -> Final norm
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Any, Literal, get_args

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import models.mantis_turbo.kernels  # noqa: F401
import models.trapdoor24.kernels  # noqa: F401
from models.mantis_turbo.config import MantisTurboModelConfig
from models.mantis_turbo.kernels.reference import MODE_CONTEXT_ONLY, MODE_TO_ID
from models.trapdoor24.model import (
    Trapdoor24KVCache,
    Trapdoor24Transformer,
    parameter_free_rms,
)
from shared.blocks import build_intra_doc_block_mask, build_intra_doc_dense_mask, compute_doc_ids
from shared.kernels.registry import KernelConfig, get_op

GearMode = Literal["compare", "uniform", "flip_diff", "zero_diff", "skip", "skip_last"]


def lane_inputs(
    unit: torch.Tensor,
    read: torch.Tensor,
    peers: torch.Tensor,
    *,
    diff_floor: float = 0.01,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two FP32 reductions without materializing `[..., 4, 4, D]` peer difference tensors.

    Returns `(context, diff_norm, diff_raw_sq_mean, floor_term)` in FP32.
    """
    coeff = read - (read.unsqueeze(-2) @ peers).squeeze(-2)
    context, diff = (torch.stack((read, coeff), dim=-2) @ unit).unbind(-2)
    power = unit.square().mean(dim=(-2, -1)).unsqueeze(-1)
    diff_sq_mean = diff.square().mean(dim=-1, keepdim=True)
    floor_term = diff_floor * power
    denom = (diff_sq_mean + floor_term + eps).sqrt()
    return parameter_free_rms(context, eps), diff / denom, diff_sq_mean, floor_term


def exit_boundary(
    pooled: torch.Tensor,
    h_sync: torch.Tensor,
    *,
    normalize: bool,
    alpha: float,
    eps: float = 1e-6,
    correction=None,
) -> torch.Tensor:
    """Apply `RMSNorm(p) + alpha * RMSNorm(h_sync)` (or identity when `normalize=False, alpha=0`)."""
    pf = pooled.float()
    residual = parameter_free_rms(pf, eps) if normalize else pf
    if correction is not None:
        residual = residual + correction(residual)
    if alpha != 0.0:
        residual = residual + float(alpha) * parameter_free_rms(h_sync.float(), eps)
    return residual.to(pooled.dtype)


class CompareLanes(nn.Module):
    """Gear B: compare normalized 4 lanes via peer attention and apply one signed gated update."""

    def __init__(self, cfg: MantisTurboModelConfig) -> None:
        super().__init__()
        if cfg.k_lanes != 4:
            raise ValueError(f"Mantis-Turbo requires four lanes, got {cfg.k_lanes}")
        self.rank = int(cfg.compare_rank)
        self.context_only = bool(cfg.compare_context_only)
        self.diff_floor = float(cfg.compare_diff_floor)
        self.rmsnorm_eps = float(cfg.rmsnorm_eps)

        d = cfg.d_model
        self.qk = nn.Linear(d, 2 * self.rank, bias=False)
        self.read = nn.Parameter(torch.zeros(self.rank))
        self.write = nn.Parameter(torch.zeros(self.rank))
        self.read_bias = nn.Parameter(torch.tensor([0.6, 0.2, -0.2, -0.6], dtype=torch.float32))
        # Asymmetric write bias lets an initially uniform downstream read see B from step one.
        self.write_bias = nn.Parameter(torch.tensor([-0.4, -0.2, 0.2, 0.6], dtype=torch.float32))

        self.gate = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, d, bias=False)
        self.down = nn.Linear(d, d, bias=False)

        self.reset_parameters(cfg.init_std, cfg.residual_init_std)
        self.register_buffer("diagonal", torch.eye(4, dtype=torch.bool), persistent=False)

    def reset_parameters(self, init_std: float, resid_std: float) -> None:
        nn.init.normal_(self.qk.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.gate.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.up.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.down.weight, mean=0.0, std=resid_std)
        nn.init.zeros_(self.read)
        nn.init.zeros_(self.write)
        with torch.no_grad():
            self.read_bias.copy_(torch.tensor([0.6, 0.2, -0.2, -0.6], dtype=torch.float32))
            self.write_bias.copy_(torch.tensor([-0.4, -0.2, 0.2, 0.6], dtype=torch.float32))

    def _moe_weight_cache(self, device: torch.device):
        if not (device.type == "cuda" and hasattr(F, "grouped_mm")):
            return nullcontext()
        mm_dtype = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else next(self.parameters()).dtype
        )
        return self.base.burrow_core.moe.grouped_weight_cache(mm_dtype, fuse_gate_up=True)

    def forward(
        self,
        lanes: torch.Tensor,
        *,
        mode: GearMode = "compare",
        swiglu_backend: str = "torch",
        prep_backend: str = "torch",
        writeback_backend: str = "torch",
        decode_backend: str = "torch",
        return_stats: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float] | None]:
        mode_id = MODE_CONTEXT_ONLY if self.context_only else MODE_TO_ID[mode]

        # Fast path 1: single-launch 1-wave Blackwell N=1 decode kernel for the entire Gear B
        if (
            decode_backend == "custom"
            and (not return_stats)
            and (not torch.is_grad_enabled())
            and (not torch.compiler.is_compiling())
            and lanes.is_cuda
            and lanes.numel() == 4 * self.gate.in_features
            and self.gate.in_features == 512
            and self.rank == 32
        ):
            dec_fn = get_op("mantis_compare_decode", "custom")
            lanes_next = dec_fn(
                lanes,
                self.qk.weight,
                self.read,
                self.write,
                self.read_bias,
                self.write_bias,
                self.gate.weight,
                self.up.weight,
                self.down.weight,
                diff_floor=self.diff_floor,
                eps=self.rmsnorm_eps,
                mode_id=mode_id,
            )
            return lanes_next, None

        # Fast path 2: fused CUDA prep + dense FFN + fused CUDA writeback (training & batched decode)
        if prep_backend == "custom" and (not return_stats) and lanes.is_cuda:
            in_autocast = torch.is_autocast_enabled("cuda")
            out_bf16 = (
                (torch.get_autocast_dtype("cuda") == torch.bfloat16)
                if in_autocast
                else (self.gate.weight.dtype == torch.bfloat16)
            )
            qk_in = lanes if (in_autocast or lanes.dtype == self.qk.weight.dtype) else lanes.to(self.qk.weight.dtype)
            qk_raw = self.qk(qk_in)
            prep_fn = get_op("mantis_compare_prep", prep_backend)  # type: ignore[arg-type]
            g_in, u_in, write = prep_fn(
                lanes,
                qk_raw,
                self.read,
                self.write,
                self.read_bias,
                self.write_bias,
                diff_floor=self.diff_floor,
                eps=self.rmsnorm_eps,
                mode_id=mode_id,
                out_bf16=out_bf16,
            )
            swiglu_fn = get_op("swiglu", swiglu_backend)  # type: ignore[arg-type]
            update = self.down(swiglu_fn(self.gate(g_in), self.up(u_in)))
            wb_fn = get_op("mantis_compare_writeback", writeback_backend)  # type: ignore[arg-type]
            lanes_next = wb_fn(lanes, update, write)
            return lanes_next, None

        # Reference/PyTorch path (also used when return_stats=True for telemetry)
        # Controller math stays strictly FP32; only the three dense FFN projections use outer autocast.
        with torch.autocast(device_type=lanes.device.type, enabled=False):
            unit = parameter_free_rms(lanes.float(), self.rmsnorm_eps)
            q, k = F.linear(unit, self.qk.weight.float()).chunk(2, dim=-1)
            scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.rank)
            if mode == "uniform":
                scores = torch.zeros_like(scores)
            peers = scores.masked_fill(self.diagonal, -torch.inf).softmax(dim=-1)
            read = (q @ self.read.float() + self.read_bias.float()).softmax(dim=-1)
            write = (k @ self.write.float() + self.write_bias.float()).tanh()
            context, diff, diff_sq_mean, floor_term = lane_inputs(
                unit, read, peers, diff_floor=self.diff_floor, eps=self.rmsnorm_eps
            )

        if self.context_only:
            diff_in = context
        elif mode == "flip_diff":
            diff_in = -diff
        elif mode == "zero_diff":
            diff_in = torch.zeros_like(diff)
        else:
            diff_in = diff

        swiglu_fn = get_op("swiglu", swiglu_backend)  # type: ignore[arg-type]
        w_dtype = self.gate.weight.dtype
        g_in = diff_in if diff_in.dtype == w_dtype else diff_in.to(w_dtype)
        u_in = context if context.dtype == w_dtype else context.to(w_dtype)
        update = self.down(swiglu_fn(self.gate(g_in), self.up(u_in)))

        if writeback_backend == "custom" and (not return_stats) and lanes.is_cuda:
            wb_fn = get_op("mantis_compare_writeback", writeback_backend)  # type: ignore[arg-type]
            return wb_fn(lanes, update, write), None

        delta = write.unsqueeze(-1) * update.float().unsqueeze(-2)
        lanes_next = (lanes.float() + delta).to(lanes.dtype)

        stats: dict[str, float] | None = None
        if return_stats:
            with torch.no_grad():
                lane_rms = lanes.detach().float().pow(2).mean(dim=-1).sqrt().clamp_min(1e-6)
                delta_rms = delta.detach().pow(2).mean(dim=-1).sqrt()
                mean_drift = delta.detach().mean(dim=-2).pow(2).mean().sqrt()
                stats = {
                    "compare_diff_raw_rms": float(diff_sq_mean.detach().sqrt().mean().item()),
                    "compare_below_floor_frac": float((diff_sq_mean.detach() < floor_term.detach()).float().mean().item()),
                    "compare_rel_update_rms": float((delta_rms / lane_rms).mean().item()),
                    "compare_mean_drift_rms": float(mean_drift.item()),
                    "compare_write_abs_mean": float(write.detach().abs().mean().item()),
                }
        return lanes_next, stats

    def step(self, lanes, *, cycle, first_ids, options, track_load, active_mask, checkpointed, **kwargs):
        """Run Gear B and optionally return this cycle's expert IDs to the outer loop."""
        if options is not None:
            raise ValueError("Routed comparison controls require Mantis-Raptor")
        if checkpointed:
            out, stats = checkpoint(self, lanes, use_reentrant=False, **kwargs)
        else:
            out, stats = self(lanes, **kwargs)
        return out, stats, None


def _switch_rate(previous, current, active_mask):
    changed = (current.sort(dim=-1).values != previous.sort(dim=-1).values).any(dim=-1)
    if active_mask is not None:
        changed = changed[active_mask.bool()]
    return float(changed.float().mean().item()) if changed.numel() else 0.0


class MantisTurboTransformer(nn.Module):
    """Production Mantis-Turbo (`25,652,976` params) alternating Gear A / Gear B looped transformer."""

    ARCH = "mantis_turbo"
    prefix_cycles = 0
    compare_cls = CompareLanes

    def __init__(self, cfg: MantisTurboModelConfig, kernels: KernelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.kernels = kernels or KernelConfig()
        self.base = Trapdoor24Transformer(cfg.to_trapdoor_config(), self.kernels)
        self.compare = self.compare_cls(cfg)

    @property
    def tok_emb(self) -> nn.Embedding:
        return self.base.tok_emb

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def reset_load_stats(self) -> None:
        self.base.reset_load_stats()

    def update_load_balance_biases(
        self, eta: float, *, zero_center: bool = False
    ) -> dict[str, float]:
        return self.base.update_load_balance_biases(eta, zero_center=zero_center)

    def make_cache(
        self,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
        **_ignored: Any,
    ) -> Trapdoor24KVCache:
        return self.base.make_cache(batch_size=batch_size, max_seq_len=max_seq_len, dtype=dtype, device=device)

    def param_groups(
        self,
        weight_decay: float,
        *,
        use_muon: bool = False,
        muon_weight_decay: float = 0.05,
        core_lr_mult: float = 1.0,
    ) -> list[dict[str, Any]]:
        """Delegate base parameters to Trapdoor-24M and partition Gear B cleanly (Muon vs AdamW)."""
        groups = self.base.param_groups(
            weight_decay,
            use_muon=use_muon,
            muon_weight_decay=muon_weight_decay,
            core_lr_mult=core_lr_mult,
        )
        b = self.compare
        for params, muon, decay in (
            ([b.qk.weight], False, weight_decay),
            ([b.read, b.write, b.read_bias, b.write_bias], False, 0.0),
            (
                [b.gate.weight, b.up.weight, b.down.weight],
                use_muon,
                muon_weight_decay if use_muon else weight_decay,
            ),
        ):
            trainable = [p for p in params if p.requires_grad]
            if trainable:
                groups.append(
                    {
                        "params": trainable,
                        "use_muon": muon,
                        "weight_decay": decay,
                        "lr_mult": core_lr_mult if muon else 1.0,
                    }
                )
        return groups

    def _document_mask(self, doc_ids: torch.Tensor):
        return build_intra_doc_block_mask(doc_ids)

    def _sync_block(self, index: int):
        return self.base.sync_core

    def _validate_cache(self, cache: Trapdoor24KVCache, batch_size: int, cycles: int) -> None:
        if cache.batch_size != batch_size:
            raise ValueError("Cache batch size does not match the input")

    def _publish_snapshot(self, lanes, h_sync, cos, sin, backend, cache, start_pos):
        """Variants with a nonzero prefix depth publish their additional KV here."""
        raise NotImplementedError("This model has only the Sync memory")

    def _cycle_memory(self, cycle, original, snapshot):
        # A single-memory model always uses the usual causal attention mask.
        return original[0], original[1], False

    def _pool_lanes(self, lanes: torch.Tensor) -> torch.Tensor:
        coda = self.base.coda
        normed_lanes = parameter_free_rms(lanes, self.cfg.rmsnorm_eps).float()
        scores = torch.einsum("btkd,kd->btk", normed_lanes, coda.w_ro.float()) + coda.b_ro.float()
        w_out = F.softmax(scores, dim=-1)
        return (lanes.float() * w_out.unsqueeze(-1)).sum(dim=-2).to(lanes.dtype)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        cycles: int | None = None,
        cache: Trapdoor24KVCache | None = None,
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
    ) -> tuple[torch.Tensor | None, None, dict[str, Any] | None]:
        """Forward pass returning `(final_hidden, None, diagnostics)` (or `(None, None, None)` if `prefix_only`)."""
        if gear not in get_args(GearMode):
            raise ValueError(f"Unknown gear mode {gear!r}")
        if self.compare.context_only and gear not in ("compare", "skip", "skip_last"):
            raise ValueError("Peer interventions require the comparison architecture (compare_context_only=False)")

        b, t = input_ids.shape
        start_pos = 0 if cache is None else cache.seq_len
        end_pos = start_pos + t
        c_req = self.cfg.default_eval_cycles if cycles is None else int(cycles)

        if c_req < 0 or end_pos > self.cfg.max_seq_len or (cache is not None and end_pos > cache.max_seq_len):
            raise ValueError(f"Invalid cycles={c_req} or end_pos={end_pos} (max_seq_len={self.cfg.max_seq_len})")
        if prefix_only and (cache is None or c_req != self.prefix_cycles):
            raise ValueError(f"prefix_only=True requires a KV cache and cycles={self.prefix_cycles}")
        if cache is not None:
            self._validate_cache(cache, b, c_req)

        m = self.base
        assert m.prelude is not None and m.sync_core is not None and m.sync_anchor is not None
        assert m.latch is not None and m.burrow_core is not None and m.coda is not None
        assert m.burrow_core.p_lane is not None and m.coda.w_ro is not None and m.coda.b_ro is not None

        cos = m.rope_cos[:, :, start_pos:end_pos, :]
        sin = m.rope_sin[:, :, start_pos:end_pos, :]
        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        swiglu_b = self.kernels.backend_for("swiglu")
        sinkhorn_b = self.kernels.backend_for("trapdoor_sinkhorn")
        mhc_sc_b = self.kernels.backend_for("trapdoor_mhc_scatter_combine")
        mhc_mw_b = self.kernels.backend_for("trapdoor_mhc_mix_writeback")
        moe_dec_b = self.kernels.backend_for("trapdoor_moe_decode")
        cmp_prep_b = self.kernels.backend_for("mantis_compare_prep")
        cmp_wb_b = self.kernels.backend_for("mantis_compare_writeback")
        cmp_dec_b = self.kernels.backend_for("mantis_compare_decode")

        use_intra = self.cfg.intra_doc_mask if intra_doc_mask is None else bool(intra_doc_mask)
        block_mask = None
        dense_mask = None
        if cache is None and use_intra:
            doc_ids = compute_doc_ids(input_ids, eos_id=self.cfg.eos_id)
            if input_ids.is_cuda and t >= 128 and use_flex_mask:
                block_mask = self._document_mask(doc_ids)
            else:
                dense_mask = build_intra_doc_dense_mask(doc_ids)

        # 1. Prelude + 2. Sync x R_sync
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

        # 3. Causal Memory Latch (populated on every token so future cached steps can burrow)
        k_mem, v_mem = m.latch(h_sync, cos, sin, rmsnorm_backend=rmsnorm_b)
        if cache is not None:
            k_mem_full, v_mem_full = cache.update(cache.latch_bank_idx, k_mem, v_mem, start_pos)
            if not self.prefix_cycles:
                cache.seq_len = end_pos
        else:
            k_mem_full, v_mem_full = k_mem, v_mem

        if prefix_only and not self.prefix_cycles:
            return None, None, None

        # 4. Alternating Two-Gear Burrow: (Gear A -> Gear B) x cycles
        lanes = h_sync.unsqueeze(-2) + m.burrow_core.p_lane.to(h_sync.dtype).view(1, 1, self.cfg.k_lanes, -1)

        first_idx: torch.Tensor | None = None
        prev_idx: torch.Tensor | None = None
        first_b_ids = prev_b_ids = None
        switch_rates: list[float] = []
        b_switch_rates: list[float] = []
        rel_deltas: list[float] = []
        b_stats_list: list[dict[str, float]] = []

        use_ckpt_a = self.cfg.grad_checkpoint_burrow and self.training and torch.is_grad_enabled()
        use_ckpt_b = (
            (self.cfg.grad_checkpoint_compare or self.cfg.grad_checkpoint_burrow)
            and self.training
            and torch.is_grad_enabled()
        )

        snapshot = None
        with self._moe_weight_cache(input_ids.device):
            for cyc in range(1, c_req + 1):
                prev_bar = lanes.mean(dim=-2) if return_diagnostics else None
                frozen_for_step = first_idx if (freeze_burrow1_routing and cyc > 1) else None

                km, vm, local_only = self._cycle_memory(cyc, (k_mem_full, v_mem_full), snapshot)

                # Bind changing inputs explicitly so checkpoint replay reads the same bank and mask.
                def _run_gear_a(st, hs, keys, values, frozen, diagonal):
                    ln, ix, _ = m.burrow_core.step_mhc(
                        st, hs, keys, values, cos, sin,
                        rmsnorm_backend=rmsnorm_b, swiglu_backend=swiglu_b,
                        sinkhorn_backend=sinkhorn_b, mhc_scatter_backend=mhc_sc_b,
                        mhc_mix_backend=mhc_mw_b, moe_decode_backend=moe_dec_b,
                        block_mask=None if diagonal else block_mask,
                        dense_mask=torch.eye(t, dtype=torch.bool, device=st.device)[None, None] if diagonal else dense_mask,
                        is_cached=cache is not None and not diagonal, start_pos=start_pos,
                        collapse_lanes=collapse_lanes, frozen_idx=frozen,
                        track_load=False,
                    )
                    return ln, ix

                args = (lanes, h_sync, km, vm, frozen_for_step, local_only)
                if use_ckpt_a:
                    lanes, idx = checkpoint(_run_gear_a, *args, use_reentrant=False)
                else:
                    lanes, idx = _run_gear_a(*args)
                if track_load:
                    m.burrow_core.moe.record_load(idx, active_mask)

                run_b = not (gear == "skip" or (gear == "skip_last" and cyc == c_req))
                if run_b:
                    lanes, b_stats, b_ids = self.compare.step(
                        lanes, cycle=cyc, first_ids=first_b_ids, options=compare_options,
                        track_load=track_load, active_mask=active_mask,
                        checkpointed=use_ckpt_b and not return_diagnostics,
                        mode=gear, swiglu_backend=swiglu_b, prep_backend=cmp_prep_b,
                        writeback_backend=cmp_wb_b, decode_backend=cmp_dec_b,
                        return_stats=return_diagnostics,
                    )
                    if b_ids is not None:
                        if cyc == 1:
                            first_b_ids = b_ids.detach()
                        if return_diagnostics:
                            if prev_b_ids is not None:
                                b_switch_rates.append(_switch_rate(prev_b_ids, b_ids, active_mask))
                            prev_b_ids = b_ids.detach()
                    if b_stats is not None:
                        b_stats_list.append(b_stats)

                if cyc == self.prefix_cycles:
                    snapshot = self._publish_snapshot(lanes, h_sync, cos, sin, rmsnorm_b, cache, start_pos)
                    if prefix_only:
                        return None, None, None

                if cyc == 1:
                    first_idx = idx.detach()
                if return_diagnostics and prev_bar is not None:
                    with torch.no_grad():
                        cur_bar = lanes.mean(dim=-2)
                        delta_rms = (cur_bar.float() - prev_bar.float()).pow(2).mean().sqrt()
                        cur_rms = cur_bar.float().pow(2).mean().sqrt().clamp_min(1e-6)
                        rel_deltas.append(float((delta_rms / cur_rms).item()))
                        if prev_idx is not None:
                            switch_rates.append(_switch_rate(prev_idx, idx, active_mask))
                        prev_idx = idx.detach()

        # 5. Weighted Lane Collapse + Normalized Exit Boundary + Token-Wise Coda SwiGLU
        coda = m.coda
        pooled = self._pool_lanes(lanes)

        eff_norm = self.cfg.exit_normalize if normalize is None else bool(normalize)
        eff_alpha = self.cfg.exit_sync_alpha if alpha is None else float(alpha)
        x = exit_boundary(
            pooled, h_sync, normalize=eff_norm, alpha=eff_alpha, eps=self.cfg.rmsnorm_eps,
            correction=getattr(self, "cycle6_correction", None) if c_req == 6 else None,
        )

        z = coda.coda_norm(x, rmsnorm_b)
        swiglu_fn = get_op("swiglu", swiglu_b)  # type: ignore[arg-type]
        h_coda = x + coda.w_down(swiglu_fn(coda.w_gate(z), coda.w_up(z)))
        h_out = m.final_norm(h_coda, rmsnorm_b)

        diag: dict[str, Any] | None = None
        if return_diagnostics:
            with torch.no_grad():
                lf = lanes.detach().float()
                lnorm = F.normalize(lf, dim=-1)
                gram = torch.einsum("btid,btjd->btij", lnorm, lnorm).mean(dim=(0, 1))
                off_mask = ~torch.eye(self.cfg.k_lanes, dtype=torch.bool, device=gram.device)
                lane_rms_per = lf.pow(2).mean(dim=-1).sqrt().mean(dim=(0, 1))
                diag = {
                    "r_sync": self.cfg.r_sync,
                    "cycles": c_req,
                    "burrow_last_rel_delta": rel_deltas[-1] if rel_deltas else 0.0,
                    "burrow_mean_switch_rate": sum(switch_rates) / max(1, len(switch_rates)) if switch_rates else 0.0,
                    "lane_mean_offdiag_cos": float(gram[off_mask].mean().item()),
                    "lane_rms_min": float(lane_rms_per.min().item()),
                    "lane_rms_max": float(lane_rms_per.max().item()),
                    "h_sync_rms": float(h_sync.detach().float().pow(2).mean().sqrt().item()),
                    "pooled_rms": float(pooled.detach().float().pow(2).mean().sqrt().item()),
                }
                if first_b_ids is not None:
                    diag["a_switch_rates"] = switch_rates
                    diag["b_switch_rates"] = b_switch_rates
                    diag["compare_by_cycle"] = b_stats_list
                if b_stats_list:
                    for key in b_stats_list[0]:
                        diag[key] = sum(d[key] for d in b_stats_list) / len(b_stats_list)

        return h_out, None, diag

    def _moe_weight_cache(self, device: torch.device):
        if not (device.type == "cuda" and hasattr(F, "grouped_mm")):
            return nullcontext()
        mm_dtype = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else next(self.parameters()).dtype
        )
        return self.base.burrow_core.moe.grouped_weight_cache(mm_dtype, fuse_gate_up=True)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        cycles: int | None = None,
        cache: Trapdoor24KVCache | None = None,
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
        )
        if h_out is None:
            return None, None, diag
        logits = F.linear(h_out, self.tok_emb.weight)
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
        cycles_answer: int | None = None,
        eos_id: int | None = None,
        gear: GearMode = "compare",
        compare_options: Any = None,
    ) -> torch.Tensor:
        """Run only the cycles needed to populate all memory banks on the prompt prefix."""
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
        cache = self.make_cache(batch_size=b, max_seq_len=p_len + max_new_tokens + 1, dtype=cache_dtype, device=device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda_bf16):
            if p_len > 1:
                prefix_gear = "compare" if gear == "skip_last" and c_ans > self.prefix_cycles else gear
                self.forward(
                    prompt_ids[:, :-1],
                    cycles=self.prefix_cycles,
                    gear=prefix_gear,
                    compare_options=compare_options,
                    cache=cache,
                    prefix_only=True,
                )

            logits, _, _ = self.forward(
                prompt_ids[:, -1:],
                cycles=c_ans,
                cache=cache,
                gear=gear,
                compare_options=compare_options,
            )
            assert logits is not None
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = [next_tok]
            stop_eos = self.cfg.eos_id if eos_id is None else eos_id

            for _ in range(max_new_tokens - 1):
                if b == 1 and int(next_tok.item()) == stop_eos:
                    break
                logits, _, _ = self.forward(
                    next_tok,
                    cycles=c_ans,
                    cache=cache,
                    gear=gear,
                    compare_options=compare_options,
                )
                assert logits is not None
                next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                generated.append(next_tok)
        return torch.cat(generated, dim=1)
