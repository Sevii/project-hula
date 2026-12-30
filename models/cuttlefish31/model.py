"""Cuttlefish-31M (`31,230,772` params) — Prompt-Compiled Fast-Weight Operator Loop.

Architecture:
  - Front End: Trapdoor-24M donor with 2 untied Sync blocks (`[Sync_A, Sync_B, Sync_A, Sync_B]` + paired
    `SyncAnchor_A / SyncAnchor_B`, fixed `12.0 MiB` BF16 KV cache @ `B=1, T=2,048`) + `MemoryLatch`.
  - Per-Cycle Ordering (`Gear A -> Gear B`):
      * Gear A (Fetch & Route): Trapdoor-24M 4-lane Sinkhorn `mHC` + Latch Cross-Attention + `32+1` top-2 Micro-MoE.
      * Gear B (Prompt-Compiled Fast-Weight Operator):
          1. Pool post-Gear-A 4 lanes -> `p_A` via Trapdoor's lane readout weights.
          2. Compile `4` groups x `rank-2` unit vectors `(u_k, v_k)` and damping gates `beta_k in (0, 1)`.
          3. Apply strictly contractive two-sided damped Householder updates in FP32 and retain FP32 recurrent
             state (`64.0 KiB`/token): `M <- (I - 2*beta_k u_k u_k^T) M (I - 2*beta_k v_k v_k^T)` (`||M||_op <= 1`).
          4. Execute 2-step composed operator `M (M z_0)` via sequential matvecs (`M z_0` in `no_square`,
             diagonal recurrent state `diag(M)` in `diagonal`), project back, apply Post-Operator SwiGLU
             (`2,048`), and scatter signed writeback to all 4 lanes.
          5. Gear B activation checkpointing is enabled by default (`checkpoint_gear_b=True`) to keep
             `mb=2` comfortably under the `12.0 GiB` VRAM ceiling.
  - Exit: Weighted 4-lane readout -> `RMS(pool) + 0.1 * RMS(h_sync)` -> Coda SwiGLU (1,280) -> Final norm.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Literal, get_args

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import models.cuttlefish31.kernels  # noqa: F401
import models.trapdoor24.kernels  # noqa: F401
from models.cuttlefish31.config import CUTTLEFISH31_ARCH, Cuttlefish31ModelConfig
from models.cuttlefish31.kernels.reference import (
    OP_MODE_DIAGONAL,
    OP_MODE_FREEZE,
    OP_MODE_NO_SQUARE,
    OP_MODE_NORMAL,
)
from models.mantis50.model import Mantis50Transformer
from models.mantis_turbo.model import _switch_rate, exit_boundary
from models.trapdoor24.model import (
    ConvexAnchorGate,
    RMSNorm,
    Trapdoor24KVCache,
    parameter_free_rms,
)
from shared.blocks import build_intra_doc_dense_mask, compute_doc_ids
from shared.kernels.registry import KernelConfig, get_op

OpMode = Literal["normal", "diagonal", "freeze_c1", "no_square"]


class FastWeightOperatorGear(nn.Module):
    """Token-private `4 x 64x64` damped-Householder fast-weight operator compiler & executor."""

    def __init__(self, cfg: Cuttlefish31ModelConfig) -> None:
        super().__init__()
        self.d_model = int(cfg.d_model)
        self.k_lanes = int(cfg.k_lanes)
        self.n_op_groups = int(cfg.n_op_groups)
        self.op_dim = int(cfg.op_dim)
        self.op_rank = int(cfg.op_rank)
        self.op_subspace_dim = int(cfg.op_subspace_dim)
        self.op_comp_hidden = int(cfg.op_comp_hidden)
        self.op_comp_out_dim = int(cfg.op_comp_out_dim)
        self.d_ff_op = int(cfg.d_ff_op)
        self.eps = float(cfg.rmsnorm_eps)
        self.init_op_beta_bias = float(cfg.init_op_beta_bias)

        # 1. Input norm & subspace bridge (512 <-> 4 x 64)
        self.op_in_norm = RMSNorm(self.d_model, eps=self.eps)
        self.w_sub_in = nn.Linear(self.d_model, self.op_subspace_dim, bias=False)
        self.w_sub_out = nn.Linear(self.op_subspace_dim, self.d_model, bias=False)

        # 2. Operator Compiler MLP: concat(RMS(p_A), RMS(p_A - h_sync)) -> 4 x (2*op_rank*op_dim + op_rank)
        self.w_comp_down = nn.Linear(2 * self.d_model, self.op_comp_hidden, bias=False)
        self.w_comp_up = nn.Linear(self.op_comp_hidden, self.op_comp_out_dim, bias=True)

        # 3. Post-Operator SwiGLU (separate W_gate & W_up for Muon orthogonalization)
        self.w_gate = nn.Linear(self.d_model, self.d_ff_op, bias=False)
        self.w_up = nn.Linear(self.d_model, self.d_ff_op, bias=False)
        self.w_down = nn.Linear(self.d_ff_op, self.d_model, bias=False)

        # 4. Signed 4-lane write head
        self.w_lane_write = nn.Linear(self.d_model, self.k_lanes, bias=True)

        # Non-persistent identity buffer for fast-weight init & diagonal ablation
        self.register_buffer("_eye", torch.eye(self.op_dim, dtype=torch.float32), persistent=False)

        self.reset_parameters(cfg.init_std, cfg.residual_init_std)

    def reset_parameters(self, init_std: float, resid_std: float) -> None:
        nn.init.ones_(self.op_in_norm.weight)
        nn.init.normal_(self.w_sub_in.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_sub_out.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_comp_down.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_gate.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_up.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_down.weight, mean=0.0, std=resid_std)
        nn.init.zeros_(self.w_lane_write.weight)

        per_group = self.op_rank * (2 * self.op_dim + 1)
        vec_dim = 2 * self.op_rank * self.op_dim
        with torch.no_grad():
            # Mandatory fix: non-zero N(0, 0.02) init on (u, v) rows prevents step-0 dead gradients
            # through F.normalize; zero init on beta rows starts cleanly at sigmoid(init_op_beta_bias) = 0.10.
            w_up_view = self.w_comp_up.weight.view(self.n_op_groups, per_group, self.op_comp_hidden)
            nn.init.normal_(w_up_view[:, :vec_dim, :], mean=0.0, std=init_std)
            w_up_view[:, vec_dim:, :].zero_()

            b_view = self.w_comp_up.bias.view(self.n_op_groups, per_group)
            b_view[:, :vec_dim].zero_()
            b_view[:, vec_dim:].fill_(self.init_op_beta_bias)

            if self.k_lanes == 4:
                self.w_lane_write.bias.copy_(torch.tensor([-0.4, -0.2, 0.2, 0.6], dtype=torch.float32))
            else:
                self.w_lane_write.bias.copy_(torch.linspace(-0.4, 0.6, self.k_lanes, dtype=torch.float32))

    def init_operators(self, h_sync: torch.Tensor) -> torch.Tensor:
        """Initialize per-token FP32 fast operators `M^{(0)} = I [B, T, G, d_op, d_op]` (`64 KiB` FP32/tok)."""
        b, t, _ = h_sync.shape
        eye = self._eye.to(device=h_sync.device, dtype=torch.float32)
        return eye.view(1, 1, 1, self.op_dim, self.op_dim).expand(
            b, t, self.n_op_groups, self.op_dim, self.op_dim
        ).clone()

    @staticmethod
    def damped_householder_update(
        m_mat: torch.Tensor,
        u: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
    ) -> torch.Tensor:
        """Apply strictly contractive two-sided damped Householder update in FP32:
        `M <- (I - 2*beta u u^T) M (I - 2*beta v v^T)`.

        Because `||u||_2 = ||v||_2 = 1` and `beta in (0, 1)`, both factors have eigenvalues in
        `[-1, 1]` and spectral norm `<= 1`, guaranteeing `||M'||_op <= ||M||_op <= 1` for all cycles.
        """
        two_beta = (2.0 * beta).unsqueeze(-1)  # [B, T, G, 1, 1]
        # Right Householder factor: M_1 = M (I - 2*beta v v^T) = M - 2*beta (M v) v^T
        mv = torch.einsum("btgij,btgj->btgi", m_mat, v)
        m_mid = m_mat - two_beta * torch.einsum("btgi,btgj->btgij", mv, v)
        # Left Householder factor: M_2 = (I - 2*beta u u^T) M_1 = M_1 - 2*beta u (u^T M_1)
        um = torch.einsum("btgi,btgij->btgj", u, m_mid)
        return m_mid - two_beta * torch.einsum("btgi,btgj->btgij", u, um)

    def step(
        self,
        lanes: torch.Tensor,
        p_a: torch.Tensor,
        m_ops: torch.Tensor,
        h_sync: torch.Tensor,
        *,
        cycle_idx: int,
        op_mode: OpMode,
        rmsnorm_backend: str,
        swiglu_backend: str,
        householder_backend: str = "torch",
        comp_rms_cat_backend: str = "torch",
        rms_free_backend: str = "torch",
        lane_scatter_backend: str = "torch",
        op_swiglu_backend: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compile rank-R damped Householder operator update, execute `M^2 z_0`, and update 4 lanes.

        Returns `(lanes_next [B,T,K,D], m_next [B,T,G,d_op,d_op], beta_mean [B,T] FP32)`.
        """
        b, t, _ = p_a.shape
        g, m_dim, r = self.n_op_groups, self.op_dim, self.op_rank
        per_group = r * (2 * m_dim + 1)

        # 1. Compile rank-R damped Householder parameters (linear maps under active autocast)
        p_norm = self.op_in_norm(p_a, rmsnorm_backend)
        comp_fn = get_op("cuttlefish_comp_rms_cat", comp_rms_cat_backend)  # type: ignore[arg-type]
        comp_in = comp_fn(p_a, h_sync, self.eps)
        raw_comp = self.w_comp_up(F.silu(self.w_comp_down(comp_in))).view(b, t, g, per_group)
        z0_proj = self.w_sub_in(p_norm).view(b, t, g, m_dim)

        # 2. Strict FP32 Householder operator composition & execution (`||M||_op <= 1`)
        if op_mode == "freeze_c1" and cycle_idx >= 1:
            mode_id = OP_MODE_FREEZE
        elif op_mode == "diagonal":
            mode_id = OP_MODE_DIAGONAL
        elif op_mode == "no_square":
            mode_id = OP_MODE_NO_SQUARE
        else:
            mode_id = OP_MODE_NORMAL

        hh_fn = get_op("cuttlefish_householder_step", householder_backend)  # type: ignore[arg-type]
        m_next, z_exec_g, beta_grp = hh_fn(m_ops, raw_comp, z0_proj, op_rank=r, mode_id=mode_id)
        z_exec = z_exec_g.reshape(b, t, self.op_subspace_dim)
        rms_fn = get_op("cuttlefish_rms_free", rms_free_backend)  # type: ignore[arg-type]
        z_exec_norm = rms_fn(z_exec, self.eps, out_dtype=p_a.dtype)
        beta_mean = beta_grp.mean(dim=-1)  # [B, T] FP32

        # 3. Project back, run Post-Operator SwiGLU under active autocast, and write signed residual to 4 lanes
        h_op = self.w_sub_out(z_exec_norm)
        if op_swiglu_backend is not None and op_swiglu_backend != "torch":
            swiglu_fn = get_op("cuttlefish_swiglu", op_swiglu_backend)  # type: ignore[arg-type]
        else:
            swiglu_fn = get_op("swiglu", swiglu_backend)  # type: ignore[arg-type]
        u_op = self.w_down(swiglu_fn(self.w_gate(h_op), self.w_up(p_norm)))

        scatter_fn = get_op("cuttlefish_lane_scatter_add", lane_scatter_backend)  # type: ignore[arg-type]
        lanes_next = scatter_fn(
            lanes, h_op, u_op, self.w_lane_write.weight, self.w_lane_write.bias, self.eps
        )
        return lanes_next, m_next, beta_mean


class Cuttlefish31Transformer(Mantis50Transformer):
    """Cuttlefish-31M (`31,230,772` params) — Prompt-Compiled Fast-Weight Operator Loop."""

    ARCH = CUTTLEFISH31_ARCH
    prefix_cycles = 0

    def __init__(self, cfg: Cuttlefish31ModelConfig, kernels: KernelConfig | None = None) -> None:
        super().__init__(cfg, kernels)
        assert self.base.burrow_core is not None and self.base.burrow_core.uses_mhc
        assert self.base.sync_anchor is not None

        # Pair a 2nd untied SyncAnchor with Sync_B so [Sync_A, Sync_B, Sync_A, Sync_B] matches the exact ledger
        anchors = nn.ModuleList([self.base.sync_anchor])
        for _ in range(1, cfg.sync_blocks):
            anchors.append(
                ConvexAnchorGate(cfg.d_model, cfg.anchor_bottleneck, cfg.init_sync_anchor_bias, cfg.rmsnorm_eps)
            )
        self.base.sync_anchor = anchors  # type: ignore[assignment]

        # Replace Mantis-Turbo's CompareLanes with Cuttlefish-31M's Fast-Weight Operator Gear
        self.compare = None  # type: ignore[assignment]
        self.fast_op = FastWeightOperatorGear(cfg)

    def _sync_block(self, index: int) -> nn.Module:
        return self.base.sync_core[index % self.cfg.sync_blocks]

    def _sync_anchor(self, index: int) -> nn.Module:
        return self.base.sync_anchor[index % self.cfg.sync_blocks]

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
        """Disjoint Muon/AdamW groups: Trapdoor24 trunk/2xSync/MoE + Subspace/OpSwiGLU -> Muon; compiler/write -> AdamW."""
        groups = self.base.param_groups(
            weight_decay,
            use_muon=use_muon,
            muon_weight_decay=muon_weight_decay,
            core_lr_mult=core_lr_mult,
        )

        fo = self.fast_op
        muon_core: list[nn.Parameter] = [
            fo.w_sub_in.weight,
            fo.w_sub_out.weight,
            fo.w_gate.weight,
            fo.w_up.weight,
            fo.w_down.weight,
        ]
        adam_decay: list[nn.Parameter] = [
            fo.w_comp_down.weight,
            fo.w_comp_up.weight,
            fo.w_lane_write.weight,
        ]
        adam_nodecay: list[nn.Parameter] = [
            fo.op_in_norm.weight,
            fo.w_comp_up.bias,
            fo.w_lane_write.bias,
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

    def _pool_lanes(self, lanes: torch.Tensor, *, lane_pool_backend: str = "torch") -> torch.Tensor:
        coda = self.base.coda
        assert coda is not None and coda.w_ro is not None and coda.b_ro is not None
        pool_fn = get_op("cuttlefish_lane_pool", lane_pool_backend)  # type: ignore[arg-type]
        return pool_fn(lanes, coda.w_ro, coda.b_ro, self.cfg.rmsnorm_eps)

    def _gear_b_step(
        self,
        lanes: torch.Tensor,
        m_ops: torch.Tensor,
        h_sync: torch.Tensor,
        *,
        cycle_idx: int,
        op_mode: OpMode,
        rmsnorm_backend: str,
        swiglu_backend: str,
        lane_pool_backend: str = "torch",
        householder_backend: str = "torch",
        comp_rms_cat_backend: str = "torch",
        rms_free_backend: str = "torch",
        lane_scatter_backend: str = "torch",
        op_swiglu_backend: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p_a = self._pool_lanes(lanes, lane_pool_backend=lane_pool_backend)
        return self.fast_op.step(
            lanes,
            p_a,
            m_ops,
            h_sync,
            cycle_idx=cycle_idx,
            op_mode=op_mode,
            rmsnorm_backend=rmsnorm_backend,
            swiglu_backend=swiglu_backend,
            householder_backend=householder_backend,
            comp_rms_cat_backend=comp_rms_cat_backend,
            rms_free_backend=rms_free_backend,
            lane_scatter_backend=lane_scatter_backend,
            op_swiglu_backend=op_swiglu_backend,
        )

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        cycles: int | None = None,
        cache: Trapdoor24KVCache | None = None,
        prefix_only: bool = False,
        op_mode: OpMode = "normal",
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
    ) -> tuple[torch.Tensor | None, None, dict[str, Any] | None]:
        """Forward pass returning `(final_hidden, None, diagnostics)` (or `(None, None, None)` if `prefix_only`)."""
        if op_mode not in get_args(OpMode):
            raise ValueError(f"Unknown op_mode {op_mode!r}")
        if compare_options is not None:
            raise ValueError(f"Cuttlefish31Transformer does not support compare_options={compare_options!r}")

        b, t = input_ids.shape
        diag_mask: torch.Tensor | None = None
        if active_mask is not None:
            diag_mask = active_mask.to(device=input_ids.device, dtype=torch.bool)
            if diag_mask.shape != (b, t):
                raise ValueError(f"Expected active_mask shape {(b, t)}, got {tuple(diag_mask.shape)}")

        start_pos = 0 if cache is None else cache.seq_len
        end_pos = start_pos + t
        c_req = self.cfg.default_eval_cycles if cycles is None else int(cycles)

        if c_req < 0 or end_pos > self.cfg.max_seq_len or (cache is not None and end_pos > cache.max_seq_len):
            raise ValueError(f"Invalid cycles={c_req} or end_pos={end_pos} (max_seq_len={self.cfg.max_seq_len})")
        if prefix_only and (cache is None or c_req != 0):
            raise ValueError("prefix_only=True requires a KV cache and cycles=0")
        if cache is not None:
            self._validate_cache(cache, b, c_req)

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
        cf_hh_b = self.kernels.backend_for("cuttlefish_householder_step")
        cf_pool_b = self.kernels.backend_for("cuttlefish_lane_pool")
        cf_scatter_b = self.kernels.backend_for("cuttlefish_lane_scatter_add")
        cf_comp_b = self.kernels.backend_for("cuttlefish_comp_rms_cat")
        cf_rms_b = self.kernels.backend_for("cuttlefish_rms_free")
        cf_swiglu_b = self.kernels.backend_for("cuttlefish_swiglu")
        bc = m.burrow_core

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

        # 1. Prelude + 2. Alternating [Sync_A, Sync_B, Sync_A, Sync_B] with paired SyncAnchors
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
                h_sync, _ = self._sync_anchor(r)(h_sync, e)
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

        # 4. Initialize 4 lanes + identity fast operators `M^{(0)} = I` and run `c_req` (Gear A -> Gear B) cycles
        lanes = h_sync.unsqueeze(-2) + bc.p_lane.to(h_sync.dtype).view(1, 1, self.cfg.k_lanes, self.cfg.d_model)
        m_ops = self.fast_op.init_operators(h_sync)

        grad_active = self.training and torch.is_grad_enabled() and not return_diagnostics
        use_full_ckpt = self.cfg.grad_checkpoint_burrow and grad_active
        use_gear_b_ckpt = (not use_full_ckpt) and self.cfg.checkpoint_gear_b and grad_active

        first_idx: torch.Tensor | None = None
        prev_idx: torch.Tensor | None = None
        switch_rates: list[float] = []
        rel_deltas: list[float] = []
        beta_hist: list[float] = []
        has_active = True
        if return_diagnostics and diag_mask is not None:
            has_active = bool(diag_mask.any().item())

        with self._moe_weight_cache(input_ids.device, n_tokens=b * t, cycles=c_req):
            for cyc in range(c_req):
                prev_lanes = lanes if return_diagnostics else None
                frozen_for_step = first_idx if (freeze_burrow1_routing and cyc > 0) else None

                def _run_gear_a(ln, hs, km, vm, frozen):
                    ln_a, ix, _ = bc.step_mhc(
                        ln,
                        hs,
                        km,
                        vm,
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
                    return ln_a, ix

                def _run_gear_b(ln_a, mo, hs, _cyc=cyc):
                    return self._gear_b_step(
                        ln_a,
                        mo,
                        hs,
                        cycle_idx=_cyc,
                        op_mode=op_mode,
                        rmsnorm_backend=rmsnorm_b,
                        swiglu_backend=swiglu_b,
                        lane_pool_backend=cf_pool_b,
                        householder_backend=cf_hh_b,
                        comp_rms_cat_backend=cf_comp_b,
                        rms_free_backend=cf_rms_b,
                        lane_scatter_backend=cf_scatter_b,
                        op_swiglu_backend=cf_swiglu_b,
                    )

                def _run_cycle(ln, mo, hs, km, vm, frozen, _cyc=cyc):
                    ln_a, ix = _run_gear_a(ln, hs, km, vm, frozen)
                    ln_b, mo_n, b_m = _run_gear_b(ln_a, mo, hs, _cyc=_cyc)
                    return ln_b, mo_n, ix, b_m

                if use_full_ckpt:
                    lanes, m_ops, idx, beta_mean = checkpoint(
                        _run_cycle,
                        lanes,
                        m_ops,
                        h_sync,
                        k_mem_full,
                        v_mem_full,
                        frozen_for_step,
                        use_reentrant=False,
                    )
                else:
                    lanes_a, idx = _run_gear_a(lanes, h_sync, k_mem_full, v_mem_full, frozen_for_step)
                    if use_gear_b_ckpt:
                        lanes, m_ops, beta_mean = checkpoint(
                            _run_gear_b,
                            lanes_a,
                            m_ops,
                            h_sync,
                            use_reentrant=False,
                        )
                    else:
                        lanes, m_ops, beta_mean = _run_gear_b(lanes_a, m_ops, h_sync)

                if track_load:
                    bc.moe.record_load(idx, active_mask)
                if cyc == 0:
                    first_idx = idx.detach()
                if return_diagnostics:
                    with torch.no_grad():
                        if prev_idx is not None:
                            switch_rates.append(_switch_rate(prev_idx, idx, active_mask))
                        prev_idx = idx.detach()
                        if has_active:
                            b_val = beta_mean.detach()[diag_mask] if diag_mask is not None else beta_mean.detach()
                            beta_hist.append(float(b_val.mean().item()))
                            if prev_lanes is not None:
                                cur_f = lanes.detach().float()
                                prev_f = prev_lanes.detach().float()
                                if diag_mask is not None:
                                    cur_f = cur_f[diag_mask]
                                    prev_f = prev_f[diag_mask]
                                delta_rms = (cur_f - prev_f).pow(2).mean().sqrt()
                                cur_rms = cur_f.pow(2).mean().sqrt().clamp_min(1e-6)
                                rel_deltas.append(float((delta_rms / cur_rms).item()))
                        else:
                            beta_hist.append(0.0)
                            if prev_lanes is not None:
                                rel_deltas.append(0.0)

        # 5. Weighted 4-Lane Readout + Normalized Exit Boundary + Token-Wise Coda SwiGLU
        coda = m.coda
        pooled = self._pool_lanes(lanes, lane_pool_backend=cf_pool_b)
        eff_norm = self.cfg.exit_normalize if normalize is None else bool(normalize)
        eff_alpha = self.cfg.exit_sync_alpha if alpha is None else float(alpha)
        x = exit_boundary(pooled, h_sync, normalize=eff_norm, alpha=eff_alpha, eps=self.cfg.rmsnorm_eps)
        z = coda.coda_norm(x, rmsnorm_b)
        if cf_swiglu_b != "torch":
            swiglu_fn = get_op("cuttlefish_swiglu", cf_swiglu_b)  # type: ignore[arg-type]
        else:
            swiglu_fn = get_op("swiglu", swiglu_b)  # type: ignore[arg-type]
        h_coda = x + coda.w_down(swiglu_fn(coda.w_gate(z), coda.w_up(z)))
        h_out = m.final_norm(h_coda, rmsnorm_b)

        diag: dict[str, Any] | None = None
        if return_diagnostics:
            with torch.no_grad():
                if has_active:
                    lf_full = lanes.detach().float()
                    hs_full = h_sync.detach().float()
                    pl_full = pooled.detach().float()
                    mf_full = m_ops.detach().float()
                    if diag_mask is not None:
                        lf = lf_full[diag_mask]
                        hs_act = hs_full[diag_mask]
                        pl_act = pl_full[diag_mask]
                        mf = mf_full[diag_mask]  # [N_act, G, d_op, d_op]
                    else:
                        lf = lf_full.reshape(-1, self.cfg.k_lanes, self.cfg.d_model)
                        hs_act = hs_full.reshape(-1, self.cfg.d_model)
                        pl_act = pl_full.reshape(-1, self.cfg.d_model)
                        mf = mf_full.reshape(-1, self.cfg.n_op_groups, self.cfg.op_dim, self.cfg.op_dim)

                    lnorm = F.normalize(lf, dim=-1)
                    gram = torch.einsum("nid,njd->nij", lnorm, lnorm).mean(dim=0)
                    off_mask = ~torch.eye(self.cfg.k_lanes, dtype=torch.bool, device=gram.device)
                    lane_rms = lf.pow(2).mean(dim=-1).sqrt().mean(dim=0)

                    eye = self.fast_op._eye.to(device=mf.device, dtype=torch.float32).view(
                        1, 1, self.cfg.op_dim, self.cfg.op_dim
                    )
                    frob_id = (mf - eye).pow(2).sum(dim=(-2, -1)).sqrt().mean() / (self.cfg.op_dim ** 0.5)
                    offdiag_m = mf * (1.0 - eye)
                    offdiag_frac = (
                        offdiag_m.pow(2).sum(dim=(-2, -1))
                        / mf.pow(2).sum(dim=(-2, -1)).clamp_min(1e-8)
                    ).mean()
                    spec_max = torch.linalg.matrix_norm(mf, ord=2).max()

                    lane_cos = float(gram[off_mask].mean().item()) if off_mask.any() else 0.0
                    lane_rms_min = float(lane_rms.min().item())
                    lane_rms_max = float(lane_rms.max().item())
                    op_frob_dist = float(frob_id.item())
                    op_offdiag_frac = float(offdiag_frac.item())
                    op_spec_max = float(spec_max.item())
                    h_sync_rms = float(hs_act.pow(2).mean().sqrt().item())
                    pooled_rms = float(pl_act.pow(2).mean().sqrt().item())
                else:
                    lane_cos = 0.0
                    lane_rms_min = 0.0
                    lane_rms_max = 0.0
                    op_frob_dist = 0.0
                    op_offdiag_frac = 0.0
                    op_spec_max = 0.0
                    h_sync_rms = 0.0
                    pooled_rms = 0.0

                diag = {
                    "r_sync": self.cfg.r_sync,
                    "cycles": c_req,
                    "op_mode": op_mode,
                    "burrow_last_rel_delta": rel_deltas[-1] if rel_deltas else 0.0,
                    "burrow_mean_switch_rate": sum(switch_rates) / max(1, len(switch_rates)) if switch_rates else 0.0,
                    "lane_mean_offdiag_cos": lane_cos,
                    "lane_rms_min": lane_rms_min,
                    "lane_rms_max": lane_rms_max,
                    "op_mean_beta": sum(beta_hist) / max(1, len(beta_hist)) if beta_hist else 0.0,
                    "op_frob_dist_from_id": op_frob_dist,
                    "op_offdiag_energy_frac": op_offdiag_frac,
                    "op_spec_norm_max": op_spec_max,
                    "h_sync_rms": h_sync_rms,
                    "pooled_rms": pooled_rms,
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
        op_mode: OpMode = "normal",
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
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any] | None]:
        h_out, _, diag = self.forward_hidden(
            input_ids,
            cycles=cycles,
            cache=cache,
            prefix_only=prefix_only,
            op_mode=op_mode,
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
                "op_mean_beta",
                "op_frob_dist_from_id",
                "op_offdiag_energy_frac",
                "op_spec_norm_max",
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
        op_mode: OpMode = "normal",
        collapse_lanes: bool = False,
        compare_options: Any = None,
    ) -> torch.Tensor:
        b, p_len = prompt_ids.shape
        if not p_len or max_new_tokens < 0:
            raise ValueError("Expected a nonempty prompt and nonnegative generation length")
        if compare_options is not None:
            raise ValueError(f"Cuttlefish31Transformer does not support compare_options={compare_options!r}")
        if max_new_tokens == 0:
            return prompt_ids[:, :0]

        device = prompt_ids.device
        param_dtype = next(self.parameters()).dtype
        use_cuda_bf16 = device.type == "cuda" and param_dtype == torch.float32
        cache_dtype = torch.bfloat16 if use_cuda_bf16 else param_dtype
        c_ans = self.cfg.default_eval_cycles if cycles_answer is None else int(cycles_answer)
        cache = self.make_cache(batch_size=b, max_seq_len=p_len + max_new_tokens + 1, dtype=cache_dtype, device=device)

        step_kw = {"op_mode": op_mode, "collapse_lanes": collapse_lanes}
        stop_id = self.cfg.eos_id if eos_id is None else int(eos_id)
        out_tokens: list[torch.Tensor] = []

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda_bf16):
            if p_len > 1:
                self.forward(prompt_ids[:, :-1], cycles=0, cache=cache, prefix_only=True)
            logits, _, _ = self.forward(prompt_ids[:, -1:], cycles=c_ans, cache=cache, **step_kw)
            assert logits is not None
            next_tok = logits[:, -1].argmax(dim=-1, keepdim=True)
            out_tokens.append(next_tok)
            finished = next_tok.squeeze(-1) == stop_id
            for _ in range(max_new_tokens - 1):
                if bool(finished.all().item()):
                    break
                logits, _, _ = self.forward(next_tok, cycles=c_ans, cache=cache, **step_kw)
                assert logits is not None
                next_tok = logits[:, -1].argmax(dim=-1, keepdim=True)
                next_tok = torch.where(finished.unsqueeze(-1), next_tok.new_full((), stop_id), next_tok)
                out_tokens.append(next_tok)
                finished |= next_tok.squeeze(-1) == stop_id
        return torch.cat(out_tokens, dim=1)
