"""Weaver-29M (`28.34M` pretrain / `28.61M` w/ CTC) — Snap-to-Grid FSQ Discrete Micro-Opcode Loop.

Architecture:
  - Front End: Trapdoor-24M donor (`Prelude(1,024)` + shared `Sync(1,024) x 4` + `SyncAnchor` + `MemoryLatch`,
    fixed `12.0 MiB` BF16 KV cache @ `B=1, T=2,048`)
  - Gear A (Fetch & Route): Trapdoor-24M 4-lane Sinkhorn `mHC` + Latch Cross-Attention + `32+1` top-2 Micro-MoE
  - Gear B (Snap-to-Grid FSQ Discrete Micro-Opcode Tape):
      1. Emit `8` discrete symbolic bytes (`32` four-level grid values in `{-1.5, -0.5, +0.5, +1.5}`) via
         lookup-free Finite Scalar Quantization (STE) in FP32 (`0` codebook collapse, `100%` gradient pass-through).
      2. Project `(k_c, v_c)` ONCE per emitted opcode and append to the per-token Micro-Tape (`~6x` lower
         activation memory and compute than re-projecting the full tape every cycle).
      3. Read full history `0..c` via 4-head cross-attention, fuse with continuous lane state via `d_ff=1,920`
         SwiGLU, and apply a signed asymmetric 4-lane writeback.
      4. Optional Stage-2 `W_ctc_bridge [512, 512]` (`use_ctc_bridge=True`) maps symbolic tape states to tied
         vocabulary logits for Loop-Fuel CTC alignment and `/xray` opcode decoding (`0` dead pretrain params).
  - Exit: Weighted 4-lane readout -> `RMS(pool) + 0.1 * RMS(h_sync)` -> Coda SwiGLU (1,280) -> Final norm.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Any, Literal, get_args

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import models.trapdoor24.kernels  # noqa: F401
import models.weaver29.kernels  # noqa: F401
from models.mantis50.model import Mantis50Transformer
from models.mantis_turbo.model import _switch_rate, exit_boundary
from models.trapdoor24.model import Trapdoor24KVCache
from models.weaver29.config import WEAVER29_ARCH, Weaver29ModelConfig
from models.weaver29.kernels.reference import (
    FSQ_MODE_CONTINUOUS,
    FSQ_MODE_CORRUPT,
    FSQ_MODE_SNAP,
)
from shared.blocks import RMSNorm, build_intra_doc_dense_mask, compute_doc_ids
from shared.kernels.registry import KernelConfig, get_op

FSQMode = Literal["fsq", "continuous_bypass", "corrupt_tape_step"]


class FSQOpcodeTapeGear(nn.Module):
    """Gear B: 8-group Lookup-Free FSQ emitter, cached-KV 4-head Micro-Tape reader, and signed 4-lane SwiGLU."""

    def __init__(self, cfg: Weaver29ModelConfig) -> None:
        super().__init__()
        self.d_model = int(cfg.d_model)
        self.k_lanes = int(cfg.k_lanes)
        self.n_groups = int(cfg.n_fsq_groups)
        self.group_dim = int(cfg.fsq_group_dim)
        self.fsq_dim = int(cfg.fsq_dim)
        self.max_tape_steps = int(cfg.max_tape_steps)
        self.n_tape_heads = int(cfg.n_tape_heads)
        self.tape_head_dim = int(cfg.tape_head_dim)
        self.tape_dim = int(cfg.tape_dim)
        self.d_ff_sym = int(cfg.d_ff_sym)
        self.eps = float(cfg.rmsnorm_eps)
        self.use_ctc_bridge = bool(cfg.use_ctc_bridge)

        d, fd, td = self.d_model, self.fsq_dim, self.tape_dim

        # 1. Lookup-Free 4-level FSQ Bottleneck
        self.w_to_fsq = nn.Linear(d, fd, bias=False)
        self.fsq_scale = nn.Parameter(torch.ones(fd))
        self.fsq_shift = nn.Parameter(torch.zeros(fd))
        self.w_from_fsq = nn.Linear(fd, d, bias=False)
        # Continuous sinusoidal basis projection `[max_tape_steps, tape_head_dim]`:
        # every row receives gradient at any depth C >= 2 and extrapolates smoothly to OOD C=20..28+.
        self.e_step = nn.Parameter(torch.empty(self.max_tape_steps, self.tape_head_dim))
        n_pairs = self.max_tape_steps // 2
        if n_pairs > 0:
            denom = max(1, n_pairs - 1)
            step_freqs = 1.0 / (64.0 ** (torch.arange(n_pairs, dtype=torch.float32) / float(denom)))
        else:
            step_freqs = torch.empty(0, dtype=torch.float32)
        self.register_buffer("_step_freqs", step_freqs, persistent=False)

        # 2. 4-Head Micro-Tape Cross-Reader
        self.tape_norm = RMSNorm(d, eps=self.eps)
        self.w_q_t = nn.Linear(d, td, bias=False)
        self.w_k_t = nn.Linear(d, td, bias=False)
        self.w_v_t = nn.Linear(d, td, bias=False)
        self.w_o_t = nn.Linear(td, d, bias=False)

        # 3. Symbolic-Continuous SwiGLU & Signed 4-Lane Writeback
        self.w_gate = nn.Linear(d, self.d_ff_sym, bias=False)
        self.w_up = nn.Linear(d, self.d_ff_sym, bias=False)
        self.w_down = nn.Linear(self.d_ff_sym, d, bias=False)
        self.w_write = nn.Linear(d, self.k_lanes, bias=True)

        # 4. Optional Stage-2 X-Ray CTC Alignment Bridge (omitted in pretraining -> zero dead params)
        self.w_ctc_bridge: nn.Linear | None = (
            nn.Linear(d, d, bias=False) if self.use_ctc_bridge else None
        )

        self.reset_parameters(cfg.init_std, cfg.residual_init_std)

    def reset_parameters(self, init_std: float, resid_std: float) -> None:
        nn.init.normal_(self.w_to_fsq.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_from_fsq.weight, mean=0.0, std=init_std)
        # Zero-init continuous step projection so any subspace orthogonal to training depths stays strictly 0 (zero OOD noise).
        nn.init.zeros_(self.e_step)
        nn.init.normal_(self.w_q_t.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_k_t.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_v_t.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_o_t.weight, mean=0.0, std=resid_std)
        nn.init.normal_(self.w_gate.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_up.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_down.weight, mean=0.0, std=resid_std)
        nn.init.normal_(self.w_write.weight, mean=0.0, std=init_std)
        if self.w_ctc_bridge is not None:
            nn.init.normal_(self.w_ctc_bridge.weight, mean=0.0, std=init_std)
        with torch.no_grad():
            self.fsq_scale.fill_(1.0)
            self.fsq_shift.zero_()
            if self.k_lanes == 4:
                self.w_write.bias.copy_(torch.tensor([-0.4, -0.2, 0.2, 0.6], dtype=torch.float32))
            else:
                self.w_write.bias.copy_(torch.linspace(-0.4, 0.6, self.k_lanes, dtype=torch.float32))

    @staticmethod
    def pack_opcodes(z_snap: torch.Tensor, n_groups: int, group_dim: int) -> torch.Tensor:
        """Pack quantized grid values in `{-1.5, -0.5, +0.5, +1.5}` into integer opcodes `[B, T, n_groups]`."""
        levels = (z_snap.detach().float() + 1.5).round().clamp(0, 3).long()
        levels = levels.view(*z_snap.shape[:-1], n_groups, group_dim)
        codes = torch.zeros(levels.shape[:-1], dtype=torch.long, device=levels.device)
        for m in range(group_dim):
            codes = codes | (levels[..., m] << (2 * m))
        return codes

    def step_basis(self, step_idx: int) -> torch.Tensor:
        """Unit-norm continuous Fourier step basis `[max_tape_steps]` in FP32 for any `step_idx >= 0`."""
        m = self.max_tape_steps
        n_pairs = m // 2
        pos = float(step_idx) + 0.5
        parts: list[torch.Tensor] = []
        if n_pairs > 0:
            angles = pos * self._step_freqs.float()
            parts.extend((angles.sin(), angles.cos()))
        if m % 2 == 1:
            parts.append(torch.ones(1, dtype=torch.float32, device=self.e_step.device))
        return torch.cat(parts, dim=0) / math.sqrt(float(n_pairs + (m % 2)))

    def step_key_for(self, step_idx: int, dtype: torch.dtype) -> torch.Tensor:
        """Compute continuous, OOD-extrapolable step key `[1, 1, 1, tape_head_dim]`."""
        with torch.autocast(device_type=self.e_step.device.type, enabled=False):
            phi = self.step_basis(step_idx)
            key = torch.matmul(phi, self.e_step.float())
        return key.to(dtype).view(1, 1, 1, self.tape_head_dim)

    def emit_step(
        self,
        p_a: torch.Tensor,
        *,
        step_idx: int,
        fsq_mode: FSQMode,
        corrupt_step: int,
        rms_free_backend: str = "torch",
        fsq_quant_backend: str = "torch",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize `p_a` via 4-level FSQ STE and project `(sym_vec, k_c, v_c, z_snap)` ONCE for step `step_idx`."""
        b, t, _ = p_a.shape
        out_dtype = p_a.dtype

        if fsq_mode == "continuous_bypass":
            mode_id = FSQ_MODE_CONTINUOUS
        elif fsq_mode == "corrupt_tape_step" and step_idx == corrupt_step:
            mode_id = FSQ_MODE_CORRUPT
        else:
            mode_id = FSQ_MODE_SNAP

        rms_fn = get_op("weaver_rms_free", rms_free_backend)  # type: ignore[arg-type]
        fsq_fn = get_op("weaver_fsq_quant", fsq_quant_backend)  # type: ignore[arg-type]

        # Strict FP32 FSQ snap-to-grid
        with torch.autocast(device_type=p_a.device.type, enabled=False):
            u_in = rms_fn(p_a, self.eps, out_dtype=torch.float32)
            z_lin = F.linear(u_in, self.w_to_fsq.weight.float())
            z_fsq, z_snap = fsq_fn(
                z_lin, self.fsq_scale, self.fsq_shift, mode_id=mode_id, out_dtype=out_dtype
            )

        sym_vec = self.w_from_fsq(z_fsq)  # [B, T, d_model]
        step_key = self.step_key_for(step_idx, sym_vec.dtype)
        k_c = self.w_k_t(sym_vec).view(b, t, self.n_tape_heads, self.tape_head_dim) + step_key
        v_c = self.w_v_t(sym_vec).view(b, t, self.n_tape_heads, self.tape_head_dim)
        return sym_vec, k_c, v_c, z_snap.detach()

    def read_and_update(
        self,
        lanes: torch.Tensor,
        p_a: torch.Tensor,
        k_tape: torch.Tensor,
        v_tape: torch.Tensor,
        *,
        rmsnorm_backend: str,
        swiglu_backend: str,
        tape_attn_backend: str = "torch",
        lane_scatter_backend: str = "torch",
        weaver_swiglu_backend: str = "torch",
    ) -> torch.Tensor:
        """Read cached tape `(k_tape, v_tape)` `[B, T, H, c, Dh]` and apply signed 4-lane SwiGLU update."""
        b, t, _ = p_a.shape

        z_a = self.tape_norm(p_a, rmsnorm_backend)
        q_t = self.w_q_t(z_a).view(b, t, self.n_tape_heads, self.tape_head_dim)
        tape_attn_fn = get_op("weaver_tape_attn", tape_attn_backend)  # type: ignore[arg-type]
        attn = tape_attn_fn(q_t, k_tape, v_tape)
        ctx_sym = self.w_o_t(attn.reshape(b, t, self.tape_dim))

        swiglu_fn = (
            get_op("weaver_swiglu", "custom")
            if weaver_swiglu_backend == "custom"
            else get_op("swiglu", swiglu_backend)  # type: ignore[arg-type]
        )
        u_sym = self.w_down(swiglu_fn(self.w_gate(ctx_sym), self.w_up(z_a)))

        scatter_fn = get_op("weaver_lane_scatter_add", lane_scatter_backend)  # type: ignore[arg-type]
        return scatter_fn(lanes, ctx_sym, u_sym, self.w_write.weight, self.w_write.bias, self.eps)


class Weaver29Transformer(Mantis50Transformer):
    """Weaver-29M (`28,344,556` pretrain / `28,606,700` w/ CTC) — Snap-to-Grid FSQ Discrete Micro-Opcode Loop."""

    ARCH = WEAVER29_ARCH
    prefix_cycles = 0

    def __init__(self, cfg: Weaver29ModelConfig, kernels: KernelConfig | None = None) -> None:
        super().__init__(cfg, kernels)
        # Replace Mantis-Turbo's CompareLanes with Weaver-29M's FSQ Discrete Micro-Opcode Tape Gear.
        self.compare = None  # type: ignore[assignment]
        self.fsq_gear = FSQOpcodeTapeGear(cfg)

    def _moe_weight_cache(self, device: torch.device):
        assert self.base.burrow_core is not None
        if not (device.type == "cuda" and hasattr(F, "grouped_mm")):
            return nullcontext()
        mm_dtype = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else next(self.parameters()).dtype
        )
        return self.base.burrow_core.moe.grouped_weight_cache(mm_dtype, fuse_gate_up=True)

    def enable_ctc_bridge(self) -> nn.Linear:
        """Attach Stage-2 `W_ctc_bridge [d_model, d_model]` in place (idempotent) for Loop-Fuel CTC alignment."""
        if self.fsq_gear.w_ctc_bridge is not None:
            self.cfg.use_ctc_bridge = True
            self.fsq_gear.use_ctc_bridge = True
            return self.fsq_gear.w_ctc_bridge
        ref_param = self.fsq_gear.w_from_fsq.weight
        bridge = nn.Linear(self.cfg.d_model, self.cfg.d_model, bias=False).to(
            device=ref_param.device, dtype=ref_param.dtype
        )
        nn.init.normal_(bridge.weight, mean=0.0, std=self.cfg.init_std)
        self.fsq_gear.w_ctc_bridge = bridge
        self.fsq_gear.use_ctc_bridge = True
        self.cfg.use_ctc_bridge = True
        return bridge

    def ctc_logits(self, sym_tape: torch.Tensor) -> torch.Tensor:
        """Project `[..., C, d_model]` symbolic tape vectors to `[..., C, vocab_size]` CTC logits."""
        if self.fsq_gear.w_ctc_bridge is None:
            raise RuntimeError("ctc_logits() requires Weaver29ModelConfig(use_ctc_bridge=True)")
        proj = self.fsq_gear.w_ctc_bridge(sym_tape)
        return F.linear(proj, self.tok_emb.weight)

    def param_groups(
        self,
        weight_decay: float,
        *,
        use_muon: bool = False,
        muon_weight_decay: float = 0.05,
        core_lr_mult: float = 1.0,
    ) -> list[dict[str, Any]]:
        """Disjoint Muon/AdamW groups: Trapdoor24 donor + Weaver TapeReader/SymFFN -> Muon; FSQ rank-32 & norms -> AdamW."""
        groups = self.base.param_groups(
            weight_decay,
            use_muon=use_muon,
            muon_weight_decay=muon_weight_decay,
            core_lr_mult=core_lr_mult,
        )

        fg = self.fsq_gear
        muon_core: list[nn.Parameter] = [
            fg.w_q_t.weight,
            fg.w_k_t.weight,
            fg.w_v_t.weight,
            fg.w_o_t.weight,
            fg.w_gate.weight,
            fg.w_up.weight,
            fg.w_down.weight,
        ]
        if fg.w_ctc_bridge is not None:
            muon_core.append(fg.w_ctc_bridge.weight)

        # Rank-32 FSQ projections & 4-lane write head -> AdamW decay (never Muon!)
        adam_decay: list[nn.Parameter] = [
            fg.w_to_fsq.weight,
            fg.w_from_fsq.weight,
            fg.w_write.weight,
        ]
        # 1D norms/scales/shifts/biases + step keys -> AdamW zero-decay
        adam_nodecay: list[nn.Parameter] = [
            fg.fsq_scale,
            fg.fsq_shift,
            fg.e_step,
            fg.tape_norm.weight,
            fg.w_write.bias,
        ]

        if use_muon:
            groups.append(
                {"params": muon_core, "use_muon": True, "weight_decay": muon_weight_decay, "lr_mult": core_lr_mult}
            )
        else:
            adam_decay.extend(muon_core)
        groups.append({"params": adam_decay, "use_muon": False, "weight_decay": weight_decay, "lr_mult": 1.0})
        groups.append({"params": adam_nodecay, "use_muon": False, "weight_decay": 0.0, "lr_mult": 1.0})
        return groups

    def _pool_lanes(self, lanes: torch.Tensor) -> torch.Tensor:
        coda = self.base.coda
        assert coda is not None and coda.w_ro is not None and coda.b_ro is not None
        pool_fn = get_op("weaver_lane_pool", self.kernels.backend_for("weaver_lane_pool"))  # type: ignore[arg-type]
        return pool_fn(lanes, coda.w_ro, coda.b_ro, self.cfg.rmsnorm_eps)

    def _gear_b_step(
        self,
        lanes: torch.Tensor,
        k_tape_list: list[torch.Tensor],
        v_tape_list: list[torch.Tensor],
        *,
        step_idx: int,
        fsq_mode: FSQMode,
        corrupt_step: int,
        rmsnorm_backend: str,
        swiglu_backend: str,
        use_ckpt: bool,
        return_tape: bool,
        need_snap: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Run one complete Gear B step (lane pool -> FSQ emit -> K/V append & stack -> tape read & SwiGLU).

        When `use_ckpt=True`, both FSQ emission and tape stacking run inside activation checkpoints so saved
        tape memory scales linearly `O(C)` instead of quadratically `O(C^2)` across cycles.
        """
        sym_out: torch.Tensor | None = None
        snap_out: torch.Tensor | None = None
        rms_free_b = self.kernels.backend_for("weaver_rms_free")
        fsq_quant_b = self.kernels.backend_for("weaver_fsq_quant")
        tape_attn_b = self.kernels.backend_for("weaver_tape_attn")
        lane_scatter_b = self.kernels.backend_for("weaver_lane_scatter_add")
        w_swiglu_b = self.kernels.backend_for("weaver_swiglu")

        if use_ckpt:
            if return_tape:
                def _emit_with_tape(st: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                    pa = self._pool_lanes(st)
                    sv, kc, vc, _ = self.fsq_gear.emit_step(
                        pa,
                        step_idx=step_idx,
                        fsq_mode=fsq_mode,
                        corrupt_step=corrupt_step,
                        rms_free_backend=rms_free_b,
                        fsq_quant_backend=fsq_quant_b,
                    )
                    return sv, kc, vc

                sym_out, k_c, v_c = checkpoint(_emit_with_tape, lanes, use_reentrant=False)
                if need_snap:
                    with torch.no_grad():
                        _, _, _, snap_out = self.fsq_gear.emit_step(
                            self._pool_lanes(lanes.detach()),
                            step_idx=step_idx,
                            fsq_mode=fsq_mode,
                            corrupt_step=corrupt_step,
                            rms_free_backend=rms_free_b,
                            fsq_quant_backend=fsq_quant_b,
                        )
            else:
                def _emit_kv(st: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                    pa = self._pool_lanes(st)
                    _, kc, vc, _ = self.fsq_gear.emit_step(
                        pa,
                        step_idx=step_idx,
                        fsq_mode=fsq_mode,
                        corrupt_step=corrupt_step,
                        rms_free_backend=rms_free_b,
                        fsq_quant_backend=fsq_quant_b,
                    )
                    return kc, vc

                k_c, v_c = checkpoint(_emit_kv, lanes, use_reentrant=False)

            k_tape_list.append(k_c)
            v_tape_list.append(v_c)

            def _read_stacked(st: torch.Tensor, *kv_items: torch.Tensor) -> torch.Tensor:
                n_steps = len(kv_items) // 2
                kt = torch.stack(kv_items[:n_steps], dim=3)
                vt = torch.stack(kv_items[n_steps:], dim=3)
                pa = self._pool_lanes(st)
                return self.fsq_gear.read_and_update(
                    st,
                    pa,
                    kt,
                    vt,
                    rmsnorm_backend=rmsnorm_backend,
                    swiglu_backend=swiglu_backend,
                    tape_attn_backend=tape_attn_b,
                    lane_scatter_backend=lane_scatter_b,
                    weaver_swiglu_backend=w_swiglu_b,
                )

            lanes_next = checkpoint(_read_stacked, lanes, *k_tape_list, *v_tape_list, use_reentrant=False)
            return lanes_next, sym_out, snap_out

        p_a = self._pool_lanes(lanes)
        sym_vec, k_c, v_c, z_snap = self.fsq_gear.emit_step(
            p_a,
            step_idx=step_idx,
            fsq_mode=fsq_mode,
            corrupt_step=corrupt_step,
            rms_free_backend=rms_free_b,
            fsq_quant_backend=fsq_quant_b,
        )
        k_tape_list.append(k_c)
        v_tape_list.append(v_c)
        if return_tape:
            sym_out = sym_vec
        if need_snap:
            snap_out = z_snap
        k_tape = torch.stack(k_tape_list, dim=3)
        v_tape = torch.stack(v_tape_list, dim=3)
        lanes_next = self.fsq_gear.read_and_update(
            lanes,
            p_a,
            k_tape,
            v_tape,
            rmsnorm_backend=rmsnorm_backend,
            swiglu_backend=swiglu_backend,
            tape_attn_backend=tape_attn_b,
            lane_scatter_backend=lane_scatter_b,
            weaver_swiglu_backend=w_swiglu_b,
        )
        return lanes_next, sym_out, snap_out

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        cycles: int | None = None,
        cache: Trapdoor24KVCache | None = None,
        prefix_only: bool = False,
        gear: str = "compare",
        fsq_mode: FSQMode = "fsq",
        corrupt_step: int = 2,
        normalize: bool | None = None,
        alpha: float | None = None,
        return_diagnostics: bool = False,
        return_tape: bool = False,
        collapse_lanes: bool = False,
        freeze_burrow1_routing: bool = False,
        compare_options: Any = None,
        track_load: bool = False,
        active_mask: torch.Tensor | None = None,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
    ) -> tuple[torch.Tensor | None, None, dict[str, Any] | None]:
        """Forward pass returning `(final_hidden, None, diagnostics)` (or `(None, None, None)` if `prefix_only`)."""
        if gear != "compare":
            raise ValueError(f"Weaver29Transformer does not support gear={gear!r}")
        if fsq_mode not in get_args(FSQMode):
            raise ValueError(f"Unknown fsq_mode {fsq_mode!r}")
        if compare_options is not None:
            raise ValueError(f"Weaver29Transformer does not support compare_options={compare_options!r}")

        b, t = input_ids.shape
        start_pos = 0 if cache is None else cache.seq_len
        end_pos = start_pos + t
        c_req = self.cfg.default_eval_cycles if cycles is None else int(cycles)

        if c_req < 0 or end_pos > self.cfg.max_seq_len or (cache is not None and end_pos > cache.max_seq_len):
            raise ValueError(f"Invalid cycles={c_req} or end_pos={end_pos} (max_seq_len={self.cfg.max_seq_len})")
        if prefix_only and (cache is None or c_req != 0):
            raise ValueError("prefix_only=True requires a KV cache and cycles=0")
        if cache is not None:
            self._validate_cache(cache, b, c_req)

        diag_mask: torch.Tensor | None = None
        if active_mask is not None:
            diag_mask = active_mask.to(device=input_ids.device, dtype=torch.bool)
            if diag_mask.shape != (b, t):
                raise ValueError(f"Expected active_mask shape {(b, t)}, got {tuple(diag_mask.shape)}")

        m = self.base
        assert m.prelude is not None and m.sync_core is not None and m.sync_anchor is not None
        assert m.latch is not None and m.burrow_core is not None and m.coda is not None
        assert m.burrow_core.p_lane is not None

        cos = m.rope_cos[:, :, start_pos:end_pos, :]
        sin = m.rope_sin[:, :, start_pos:end_pos, :]
        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        swiglu_b = self.kernels.backend_for("swiglu")
        sinkhorn_b = self.kernels.backend_for("trapdoor_sinkhorn")
        mhc_sc_b = self.kernels.backend_for("trapdoor_mhc_scatter_combine")
        mhc_mw_b = self.kernels.backend_for("trapdoor_mhc_mix_writeback")
        moe_dec_b = self.kernels.backend_for("trapdoor_moe_decode")

        use_intra = self.cfg.intra_doc_mask if intra_doc_mask is None else bool(intra_doc_mask)
        block_mask = None
        dense_mask = None
        if cache is not None:
            all_doc_ids = cache.update_doc_ids(input_ids, self.cfg.eos_id, start_pos)
            if use_intra:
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

        # 1. Prelude + 2. Shared Sync x 4 + SyncAnchor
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

        # 3. Causal Memory Latch (fixed 12.0 MiB BF16 KV @ B=1, T=2048)
        k_mem, v_mem = m.latch(h_sync, cos, sin, rmsnorm_backend=rmsnorm_b)
        if cache is not None:
            k_mem_full, v_mem_full = cache.update(cache.latch_bank_idx, k_mem, v_mem, start_pos)
            cache.seq_len = end_pos
        else:
            k_mem_full, v_mem_full = k_mem, v_mem

        if prefix_only:
            return None, None, None

        # 4. Initialize 4 mHC lanes and run Alternating Gear A (MoE) -> Gear B (FSQ Micro-Opcode Tape)
        lanes = h_sync.unsqueeze(-2) + m.burrow_core.p_lane.to(h_sync.dtype).view(1, 1, self.cfg.k_lanes, -1)

        k_tape_list: list[torch.Tensor] = []
        v_tape_list: list[torch.Tensor] = []
        sym_tape_list: list[torch.Tensor] = []
        snap_list: list[torch.Tensor] = []

        use_ckpt_a = self.cfg.grad_checkpoint_burrow and self.training and torch.is_grad_enabled()
        use_ckpt_b = (
            (self.cfg.grad_checkpoint_compare or self.cfg.grad_checkpoint_burrow)
            and self.training
            and torch.is_grad_enabled()
        )
        first_idx: torch.Tensor | None = None
        prev_idx: torch.Tensor | None = None
        switch_rates: list[float] = []
        rel_deltas: list[float] = []

        with self._moe_weight_cache(input_ids.device):
            for cyc in range(c_req):
                prev_bar = lanes.mean(dim=-2) if return_diagnostics else None
                frozen_for_step = first_idx if (freeze_burrow1_routing and cyc > 0) else None

                # --- Gear A: Trapdoor24 mHC + Latch Cross-Attn + 32+1 Micro-MoE ---
                def _run_gear_a(st, hs, keys, values, frozen):
                    ln, ix, _ = m.burrow_core.step_mhc(
                        st,
                        hs,
                        keys,
                        values,
                        cos,
                        sin,
                        rmsnorm_backend=rmsnorm_b,
                        swiglu_backend=swiglu_b,
                        sinkhorn_backend=sinkhorn_b,
                        mhc_scatter_backend=mhc_sc_b,
                        mhc_mix_backend=mhc_mw_b,
                        moe_decode_backend=moe_dec_b,
                        block_mask=block_mask,
                        dense_mask=dense_mask,
                        is_cached=cache is not None,
                        start_pos=start_pos,
                        collapse_lanes=collapse_lanes,
                        frozen_idx=frozen,
                        track_load=False,
                    )
                    return ln, ix

                if use_ckpt_a:
                    lanes, idx = checkpoint(
                        _run_gear_a, lanes, h_sync, k_mem_full, v_mem_full, frozen_for_step, use_reentrant=False
                    )
                else:
                    lanes, idx = _run_gear_a(lanes, h_sync, k_mem_full, v_mem_full, frozen_for_step)
                if track_load:
                    m.burrow_core.moe.record_load(idx, active_mask)
                if cyc == 0:
                    first_idx = idx.detach()
                if return_diagnostics:
                    if prev_idx is not None:
                        switch_rates.append(_switch_rate(prev_idx, idx, active_mask))
                    prev_idx = idx.detach()

                # --- Gear B: Snap-to-Grid FSQ + Cached-KV Micro-Tape Cross-Reader + SwiGLU ---
                lanes, sym_vec, z_snap = self._gear_b_step(
                    lanes,
                    k_tape_list,
                    v_tape_list,
                    step_idx=cyc,
                    fsq_mode=fsq_mode,
                    corrupt_step=corrupt_step,
                    rmsnorm_backend=rmsnorm_b,
                    swiglu_backend=swiglu_b,
                    use_ckpt=use_ckpt_b and not return_diagnostics,
                    return_tape=return_tape,
                    need_snap=return_diagnostics or return_tape,
                )
                if sym_vec is not None:
                    sym_tape_list.append(sym_vec)
                if z_snap is not None:
                    snap_list.append(z_snap)

                if return_diagnostics and prev_bar is not None:
                    with torch.no_grad():
                        cur_bar = lanes.detach().float().mean(dim=-2)
                        prev_f = prev_bar.detach().float()
                        if diag_mask is not None:
                            if bool(diag_mask.any().item()):
                                cur_bar = cur_bar[diag_mask]
                                prev_f = prev_f[diag_mask]
                                delta_rms = (cur_bar - prev_f).pow(2).mean().sqrt()
                                cur_rms = cur_bar.pow(2).mean().sqrt().clamp_min(1e-6)
                                rel_deltas.append(float((delta_rms / cur_rms).item()))
                            else:
                                rel_deltas.append(0.0)
                        else:
                            delta_rms = (cur_bar - prev_f).pow(2).mean().sqrt()
                            cur_rms = cur_bar.pow(2).mean().sqrt().clamp_min(1e-6)
                            rel_deltas.append(float((delta_rms / cur_rms).item()))

        # 5. Weighted Lane Collapse + Normalized Exit Boundary + Token-Wise Coda SwiGLU
        coda = m.coda
        pooled = self._pool_lanes(lanes)
        eff_norm = self.cfg.exit_normalize if normalize is None else bool(normalize)
        eff_alpha = self.cfg.exit_sync_alpha if alpha is None else float(alpha)
        x = exit_boundary(pooled, h_sync, normalize=eff_norm, alpha=eff_alpha, eps=self.cfg.rmsnorm_eps)
        z = coda.coda_norm(x, rmsnorm_b)
        swiglu_fn = (
            get_op("weaver_swiglu", "custom")
            if self.kernels.backend_for("weaver_swiglu") == "custom"
            else get_op("swiglu", swiglu_b)  # type: ignore[arg-type]
        )
        h_coda = x + coda.w_down(swiglu_fn(coda.w_gate(z), coda.w_up(z)))
        h_out = m.final_norm(h_coda, rmsnorm_b)

        diag: dict[str, Any] | None = None
        if return_diagnostics or return_tape:
            diag = {}
            if return_tape and sym_tape_list:
                diag["sym_tape"] = torch.stack(sym_tape_list, dim=2)  # [B, T, C, d_model]
                diag["opcodes"] = torch.stack(
                    [
                        FSQOpcodeTapeGear.pack_opcodes(zs, self.cfg.n_fsq_groups, self.cfg.fsq_group_dim)
                        for zs in snap_list
                    ],
                    dim=2,
                )  # [B, T, C, n_fsq_groups]
            if return_diagnostics:
                with torch.no_grad():
                    has_active = diag_mask is None or bool(diag_mask.any().item())
                    lf_full = lanes.detach().float()
                    hs_full = h_sync.detach().float()
                    pl_full = pooled.detach().float()
                    if has_active:
                        if diag_mask is not None:
                            lf = lf_full[diag_mask]  # [N_act, K, D]
                            hs_act = hs_full[diag_mask]
                            pl_act = pl_full[diag_mask]
                        else:
                            lf = lf_full.reshape(-1, self.cfg.k_lanes, self.cfg.d_model)
                            hs_act = hs_full.reshape(-1, self.cfg.d_model)
                            pl_act = pl_full.reshape(-1, self.cfg.d_model)
                        lnorm = F.normalize(lf, dim=-1)
                        gram = torch.einsum("nid,njd->nij", lnorm, lnorm).mean(dim=0)
                        off_mask = ~torch.eye(self.cfg.k_lanes, dtype=torch.bool, device=gram.device)
                        lane_rms_per = lf.pow(2).mean(dim=-1).sqrt().mean(dim=0)
                        lane_cos = float(gram[off_mask].mean().item())
                        lane_rms_min = float(lane_rms_per.min().item())
                        lane_rms_max = float(lane_rms_per.max().item())
                        h_sync_rms = float(hs_act.pow(2).mean().sqrt().item())
                        pooled_rms = float(pl_act.pow(2).mean().sqrt().item())
                    else:
                        lane_cos = 0.0
                        lane_rms_min = 0.0
                        lane_rms_max = 0.0
                        h_sync_rms = 0.0
                        pooled_rms = 0.0
                    diag.update(
                        {
                            "r_sync": self.cfg.r_sync,
                            "cycles": c_req,
                            "fsq_mode": fsq_mode,
                            "burrow_last_rel_delta": rel_deltas[-1] if rel_deltas else 0.0,
                            "burrow_mean_switch_rate": sum(switch_rates) / max(1, len(switch_rates))
                            if switch_rates
                            else 0.0,
                            "lane_mean_offdiag_cos": lane_cos,
                            "lane_rms_min": lane_rms_min,
                            "lane_rms_max": lane_rms_max,
                            "h_sync_rms": h_sync_rms,
                            "pooled_rms": pooled_rms,
                        }
                    )
                    if snap_list:
                        if has_active:
                            snaps = torch.stack(snap_list, dim=0)  # [C, B, T, fsq_dim]
                            codes_all = torch.stack(
                                [
                                    FSQOpcodeTapeGear.pack_opcodes(zs, self.cfg.n_fsq_groups, self.cfg.fsq_group_dim)
                                    for zs in snap_list
                                ],
                                dim=0,
                            )  # [C, B, T, G]
                            if diag_mask is not None:
                                snaps = snaps[:, diag_mask, :]  # [C, N_act, fsq_dim]
                                codes_all = codes_all[:, diag_mask, :]  # [C, N_act, G]
                            outer_frac = float((snaps.abs() > 1.0).float().mean().item())
                            step_change = (
                                float((snaps[1:] != snaps[:-1]).float().mean().item()) if len(snap_list) > 1 else 0.0
                            )
                            uniq_per_group = sum(
                                int(torch.unique(codes_all[..., g]).numel()) for g in range(self.cfg.n_fsq_groups)
                            ) / float(self.cfg.n_fsq_groups)
                        else:
                            outer_frac = 0.0
                            step_change = 0.0
                            uniq_per_group = 0.0
                        diag["fsq_outer_bin_frac"] = outer_frac
                        diag["fsq_step_change_rate"] = step_change
                        diag["fsq_unique_codes_per_group"] = uniq_per_group

        return h_out, None, diag

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        cycles: int | None = None,
        cache: Trapdoor24KVCache | None = None,
        prefix_only: bool = False,
        gear: str = "compare",
        fsq_mode: FSQMode = "fsq",
        corrupt_step: int = 2,
        normalize: bool | None = None,
        alpha: float | None = None,
        return_diagnostics: bool = False,
        return_tape: bool = False,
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
            fsq_mode=fsq_mode,
            corrupt_step=corrupt_step,
            normalize=normalize,
            alpha=alpha,
            return_diagnostics=return_diagnostics,
            return_tape=return_tape,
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
            ce_backend = self.kernels.backend_for("cross_entropy")
            ce_fn = get_op("cross_entropy", ce_backend)  # type: ignore[arg-type]
            if ce_backend == "ref":
                loss = ce_fn(logits, targets)
            else:
                loss = ce_fn(h_out, self.tok_emb.weight, targets)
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
                "fsq_outer_bin_frac",
                "fsq_step_change_rate",
                "fsq_unique_codes_per_group",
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
        gear: str = "compare",
        fsq_mode: FSQMode = "fsq",
        corrupt_step: int = 2,
        compare_options: Any = None,
    ) -> torch.Tensor:
        b, p_len = prompt_ids.shape
        if not p_len or max_new_tokens < 0:
            raise ValueError("Expected a nonempty prompt and nonnegative generation length")
        if gear != "compare":
            raise ValueError(f"Weaver29Transformer does not support gear={gear!r}")
        if compare_options is not None:
            raise ValueError(f"Weaver29Transformer does not support compare_options={compare_options!r}")
        if max_new_tokens == 0:
            return prompt_ids[:, :0]

        device = prompt_ids.device
        param_dtype = next(self.parameters()).dtype
        use_cuda_bf16 = device.type == "cuda" and param_dtype == torch.float32
        cache_dtype = torch.bfloat16 if use_cuda_bf16 else param_dtype
        c_ans = self.cfg.default_eval_cycles if cycles_answer is None else int(cycles_answer)
        cache = self.make_cache(batch_size=b, max_seq_len=p_len + max_new_tokens + 1, dtype=cache_dtype, device=device)

        step_kw = {"fsq_mode": fsq_mode, "corrupt_step": corrupt_step}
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
