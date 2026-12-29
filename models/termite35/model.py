"""Termite-35M (`35.24M`) — 4x4 Toroidal Cellular Automaton with Dark Interior Cells.

Architecture:
  - Front End: Prelude (1,024) -> 4 independent Sync blocks (1,024) + SyncAnchor -> Causal Memory Latch
    (fixed `12.0 MiB` BF16 KV cache @ `B=1, T=2,048` for ANY tick count `R_ticks`)
  - Torus Burrow (`R_ticks` ticks): 16 autonomous `d_cell=128` cells (`2,048`-dim spatial working state):
      1. Perimeter Sensory Cells (`0..7`): project directly to `8Q` heads, apply `Q_sense_norm` + 50% Partial
         RoPE, and read `(K_mem, V_mem)` in ONE standard 8Q/4KV FlashAttention call. Dark Cells (`8..15`) stay
         100% shielded from direct prompt reads.
      2. Toroidal 4-Neighbor Channel: each cell emits rank-32 messages along `(N, S, E, W)`, gathers incoming
         opposite-direction waves from its 4 torus neighbors, gates wave absorption via `g_self`, and applies
         a convex anchor back to `C_seed` via `g_seed`.
      3. Odd/Even Cell-Pinned SwiGLU Specialists (`f_cell=1,152`): 100% dense coalesced `torch.bmm` across
         `[16, N, 128]` with ZERO router sorting or dispatch overhead; stored as separate 3D `[16, ...]`
         tensors so `shared/muon.py` orthogonalizes every `(gear, cell)` matrix independently.
  - Exit: Learned cell-weighted gather (`w_cell` + `w_gather`) -> `RMS(pool) + 0.1 * RMS(h_sync)` -> Coda SwiGLU.
"""

from __future__ import annotations

from typing import Any, Literal, get_args

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import models.trapdoor24.kernels  # noqa: F401
from models.mantis50.model import Mantis50Transformer
from models.mantis_turbo.model import exit_boundary
from models.termite35.config import TERMITE35_ARCH, Termite35ModelConfig
from models.trapdoor24.model import (
    PerHeadRMSNorm,
    Trapdoor24KVCache,
    _cached_causal_sdpa,
    parameter_free_rms,
)
from shared.blocks import (
    apply_partial_rope_single,
    build_intra_doc_dense_mask,
    compute_doc_ids,
    intra_doc_sdpa,
)
from shared.kernels.registry import KernelConfig, get_op

TorusMode = Literal["normal", "sever_channels", "mean_field_collapse", "zero_dark_cells"]


def build_torus_neighbors(rows: int, cols: int) -> torch.Tensor:
    """Return `[rows * cols, 4]` neighbor cell indices ordered `(N, S, E, W)` on a periodic torus."""
    nbrs = []
    for r in range(rows):
        for c in range(cols):
            n_idx = ((r - 1) % rows) * cols + c
            s_idx = ((r + 1) % rows) * cols + c
            e_idx = r * cols + ((c + 1) % cols)
            w_idx = r * cols + ((c - 1) % cols)
            nbrs.append((n_idx, s_idx, e_idx, w_idx))
    return torch.tensor(nbrs, dtype=torch.long)


class TorusCellularAutomaton(nn.Module):
    """4x4 Toroidal Cellular Automaton with 8 sensory cells, 8 dark cells, and Odd/Even bmm specialists."""

    def __init__(self, cfg: Termite35ModelConfig) -> None:
        super().__init__()
        self.d_model = int(cfg.d_model)
        self.rows = int(cfg.grid_rows)
        self.cols = int(cfg.grid_cols)
        self.n_cells = int(cfg.n_cells)
        self.n_sensory = int(cfg.n_sensory_cells)
        self.n_dark = int(cfg.n_dark_cells)
        self.d_cell = int(cfg.d_cell)
        self.comm_rank = int(cfg.comm_rank)
        self.d_ff_cell = int(cfg.d_ff_cell)
        self.head_dim = int(cfg.head_dim)
        self.rotary_dim = int(cfg.rotary_dim)
        self.eps = float(cfg.rmsnorm_eps)

        nc, ns, dc, rc, hd, fc = (
            self.n_cells,
            self.n_sensory,
            self.d_cell,
            self.comm_rank,
            self.head_dim,
            self.d_ff_cell,
        )

        # 1. Torus Scatter Seeder
        self.w_scatter = nn.Linear(self.d_model, nc * dc, bias=False)
        self.e_cell = nn.Parameter(torch.empty(nc, dc))

        # 2. 8-Cell Perimeter Sensory Latch Read (maps 8 perimeter cells -> 8Q heads)
        self.w_q_sense = nn.Parameter(torch.empty(ns, hd, dc))
        self.w_o_sense = nn.Parameter(torch.empty(ns, dc, hd))
        self.q_sense_norm = PerHeadRMSNorm(hd, eps=self.eps)

        # 3. Toroidal 4-Neighbor Rank-32 Wave Channel & Per-Cell Pre-RMSNorms
        self.w_send = nn.Parameter(torch.empty(nc, 4, rc, dc))
        self.w_recv = nn.Parameter(torch.empty(nc, dc, 4 * rc))
        self.g_self = nn.Parameter(torch.empty(nc, dc))
        self.g_seed = nn.Parameter(torch.empty(nc, dc))
        self.cell_norm1 = nn.Parameter(torch.ones(nc, dc))
        self.cell_norm2 = nn.Parameter(torch.ones(nc, dc))

        # 4. Odd/Even Cell-Pinned SwiGLU Specialists (stored as 3D `[nc, ...]` for Muon compatibility)
        self.even_w_gate = nn.Parameter(torch.empty(nc, fc, dc))
        self.even_w_up = nn.Parameter(torch.empty(nc, fc, dc))
        self.even_w_down = nn.Parameter(torch.empty(nc, dc, fc))
        self.odd_w_gate = nn.Parameter(torch.empty(nc, fc, dc))
        self.odd_w_up = nn.Parameter(torch.empty(nc, fc, dc))
        self.odd_w_down = nn.Parameter(torch.empty(nc, dc, fc))

        # 5. Torus Gather Exit
        self.w_gather = nn.Linear(nc * dc, self.d_model, bias=False)
        self.w_cell = nn.Parameter(torch.zeros(nc))

        # Fixed periodic neighbor tables: cell c receives from neighbor (N,S,E,W) the opposite-dir (S,N,W,E) msg!
        self.register_buffer("nbr_idx", build_torus_neighbors(self.rows, self.cols), persistent=False)
        self.register_buffer("opp_dir", torch.tensor([1, 0, 3, 2], dtype=torch.long), persistent=False)

        self.reset_parameters(cfg.init_std, cfg.residual_init_std, cfg.init_g_self, cfg.init_g_seed)

    def reset_parameters(self, init_std: float, resid_std: float, init_g_self: float, init_g_seed: float) -> None:
        nn.init.normal_(self.w_scatter.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.e_cell, mean=0.0, std=init_std)
        nn.init.normal_(self.w_q_sense, mean=0.0, std=init_std)
        nn.init.normal_(self.w_o_sense, mean=0.0, std=resid_std)
        nn.init.normal_(self.w_send, mean=0.0, std=init_std)
        nn.init.normal_(self.w_recv, mean=0.0, std=0.01)
        nn.init.normal_(self.even_w_gate, mean=0.0, std=init_std)
        nn.init.normal_(self.even_w_up, mean=0.0, std=init_std)
        nn.init.normal_(self.even_w_down, mean=0.0, std=resid_std)
        nn.init.normal_(self.odd_w_gate, mean=0.0, std=init_std)
        nn.init.normal_(self.odd_w_up, mean=0.0, std=init_std)
        nn.init.normal_(self.odd_w_down, mean=0.0, std=resid_std)
        nn.init.normal_(self.w_gather.weight, mean=0.0, std=resid_std)
        with torch.no_grad():
            self.g_self.fill_(float(init_g_self))
            self.g_seed.fill_(float(init_g_seed))
            self.cell_norm1.fill_(1.0)
            self.cell_norm2.fill_(1.0)
            self.w_cell.zero_()
            self.q_sense_norm.weight.fill_(1.0)

    def _per_cell_rmsnorm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv * weight.float()).to(x.dtype)

    def seed(self, h_sync: torch.Tensor) -> torch.Tensor:
        b, t, _ = h_sync.shape
        return self.w_scatter(h_sync).view(b, t, self.n_cells, self.d_cell) + self.e_cell.to(h_sync.dtype).view(
            1, 1, self.n_cells, self.d_cell
        )

    def step(
        self,
        c_state: torch.Tensor,
        c_seed: torch.Tensor,
        k_mem: torch.Tensor,
        v_mem: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        tick: int,
        torus_mode: TorusMode,
        swiglu_backend: str,
        block_mask: Any,
        dense_mask: torch.Tensor | None,
        is_cached: bool,
        start_pos: int,
    ) -> torch.Tensor:
        b, t, nc, dc = c_state.shape
        n_tok = b * t

        # 1. Perimeter Sensory Cells (0..n_sensory-1) read Latch in ONE standard 8Q/4KV FlashAttention call
        z_sense = self._per_cell_rmsnorm(c_state[:, :, : self.n_sensory, :], self.cell_norm1[: self.n_sensory])
        q_perim = torch.einsum("btcd,chd->bcth", z_sense, self.w_q_sense)  # [B, n_q_heads, T, head_dim]
        q_perim = apply_partial_rope_single(self.q_sense_norm(q_perim), cos, sin, self.rotary_dim)
        if is_cached:
            attn_perim = _cached_causal_sdpa(q_perim, k_mem, v_mem, start_pos)
        else:
            attn_perim = intra_doc_sdpa(
                q_perim, k_mem, v_mem, block_mask=block_mask, dense_mask=dense_mask, is_causal=True
            )
        sense_upd = torch.einsum("bcth,cdh->btcd", attn_perim, self.w_o_sense)
        # Dark interior cells (n_sensory..nc-1) stay 100% untouched by direct prompt attention
        c_sensed = torch.cat((c_state[:, :, : self.n_sensory, :] + sense_upd, c_state[:, :, self.n_sensory :, :]), dim=2)

        # 2. Local 4-Neighbor Rank-32 Wave Propagation on Torus (FP32 wave & convex gating)
        c_sensed_f = c_sensed.float()
        alpha_seed = torch.sigmoid(self.g_seed.float()).view(1, 1, nc, dc)
        if torus_mode == "sever_channels":
            c_after_wave = c_sensed_f
        else:
            unit_c = parameter_free_rms(c_sensed_f, self.eps)
            msgs_out = torch.einsum("btcd,ckrd->btckr", unit_c, self.w_send.float())  # [B, T, nc, 4, rc]
            if torus_mode == "mean_field_collapse":
                # Global mean across all cells replaces local 4-neighbor spatial wave
                mean_msg = msgs_out.mean(dim=2, keepdim=True).expand_as(msgs_out)
                msgs_in = mean_msg.reshape(b, t, nc, 4 * self.comm_rank)
            else:
                # Gather (South_of_N, North_of_S, West_of_E, East_of_W) incoming messages per cell
                msgs_in = msgs_out[:, :, self.nbr_idx, self.opp_dir, :].reshape(b, t, nc, 4 * self.comm_rank)
            wave = torch.einsum("btcm,cdm->btcd", msgs_in, self.w_recv.float())
            alpha_self = torch.sigmoid(self.g_self.float()).view(1, 1, nc, dc)
            c_after_wave = c_sensed_f + (1.0 - alpha_self) * wave

        c_mid = ((1.0 - alpha_seed) * c_after_wave + alpha_seed * c_seed.float()).to(c_state.dtype)

        # 3. 100% Dense Coalesced Batched GEMM across all 16 Cell-Pinned SwiGLU Specialists (ZERO routing!)
        z_ffn = self._per_cell_rmsnorm(c_mid, self.cell_norm2).reshape(n_tok, nc, dc).transpose(0, 1).contiguous()
        if tick % 2 == 0:
            w_gate, w_up, w_down = self.even_w_gate, self.even_w_up, self.even_w_down
        else:
            w_gate, w_up, w_down = self.odd_w_gate, self.odd_w_up, self.odd_w_down

        in_dtype = z_ffn.dtype
        gate = torch.bmm(z_ffn, w_gate.to(in_dtype).transpose(1, 2))  # [nc, N, fc]
        up = torch.bmm(z_ffn, w_up.to(in_dtype).transpose(1, 2))  # [nc, N, fc]
        swiglu_fn = get_op("swiglu", swiglu_backend)  # type: ignore[arg-type]
        act = swiglu_fn(gate, up)
        upd = torch.bmm(act, w_down.to(in_dtype).transpose(1, 2)).transpose(0, 1).reshape(b, t, nc, dc)
        return c_mid + upd

    def gather(self, c_state: torch.Tensor, *, torus_mode: TorusMode) -> torch.Tensor:
        b, t, nc, dc = c_state.shape
        state = c_state
        if torus_mode == "zero_dark_cells":
            state = torch.cat(
                (state[:, :, : self.n_sensory, :], torch.zeros_like(state[:, :, self.n_sensory :, :])),
                dim=2,
            )
        cell_scale = F.softmax(self.w_cell.float(), dim=0) * float(nc)
        weighted = (state.float() * cell_scale.view(1, 1, nc, 1)).to(state.dtype)
        return self.w_gather(weighted.reshape(b, t, nc * dc))


class Termite35Transformer(Mantis50Transformer):
    """Termite-35M (`35,243,792` params) — 4x4 Toroidal Cellular Automaton with Dark Interior Cells."""

    ARCH = TERMITE35_ARCH
    prefix_cycles = 0

    def __init__(self, cfg: Termite35ModelConfig, kernels: KernelConfig | None = None) -> None:
        super().__init__(cfg, kernels)
        assert self.base.coda is not None
        # Remove unused Trapdoor Burrow/mHC and CompareLanes; replace with 4x4 Torus Cellular Automaton.
        self.base.burrow_core = None
        self.compare = None  # type: ignore[assignment]
        self.base.coda.w_ro = None
        self.base.coda.b_ro = None
        self.base.coda.uses_mhc = False
        self.torus = TorusCellularAutomaton(cfg)

    def reset_load_stats(self) -> None:
        return None

    def update_load_balance_biases(self, eta: float, *, zero_center: bool = False) -> dict[str, float]:
        del eta, zero_center
        return {}

    def param_groups(
        self,
        weight_decay: float,
        *,
        use_muon: bool = False,
        muon_weight_decay: float = 0.05,
        core_lr_mult: float = 1.0,
    ) -> list[dict[str, Any]]:
        """Disjoint Muon/AdamW parameter groups: 2D trunk + 3D Odd/Even specialists -> Muon; comm/gates/norms -> AdamW."""
        muon_front: list[nn.Parameter] = []
        muon_core: list[nn.Parameter] = []
        adam_decay: list[nn.Parameter] = []
        adam_nodecay: list[nn.Parameter] = []

        m = self.base
        assert m.prelude is not None and m.sync_core is not None and m.sync_anchor is not None
        assert m.latch is not None and m.coda is not None

        # 1. Tied embeddings -> AdamW zero-decay
        adam_nodecay.append(m.tok_emb.weight)

        # 2. Prelude & 4 untied Sync blocks
        def _add_dense_blk(blk: nn.Module, is_core: bool) -> None:
            target = muon_core if is_core else muon_front
            for p in blk.parameters():
                if not p.requires_grad:
                    continue
                if p.ndim == 2:
                    target.append(p)
                else:
                    adam_nodecay.append(p)

        _add_dense_blk(m.prelude, is_core=False)
        for blk in m.sync_core:
            _add_dense_blk(blk, is_core=True)

        # SyncAnchor
        for p in m.sync_anchor.parameters():
            (adam_decay if p.ndim >= 2 else adam_nodecay).append(p)

        # Memory Latch
        for p in m.latch.parameters():
            if p.ndim == 2:
                muon_front.append(p)
            else:
                adam_nodecay.append(p)

        # 3. Torus Cellular Automaton
        tr = self.torus
        muon_front.extend((tr.w_scatter.weight, tr.w_gather.weight))
        # Separate 3D `[16, out, in]` Odd/Even SwiGLU specialists -> Muon core (per-cell Newton-Schulz!)
        muon_core.extend(
            (
                tr.even_w_gate,
                tr.even_w_up,
                tr.even_w_down,
                tr.odd_w_gate,
                tr.odd_w_up,
                tr.odd_w_down,
            )
        )
        # Small/high-rank sensory & neighbor communication projections -> AdamW decay
        adam_decay.extend((tr.w_q_sense, tr.w_o_sense, tr.w_send, tr.w_recv))
        # Cell seed embeddings, norms, retention/anchor gates, exit cell weights -> AdamW zero-decay
        adam_nodecay.extend(
            (
                tr.e_cell,
                tr.q_sense_norm.weight,
                tr.g_self,
                tr.g_seed,
                tr.cell_norm1,
                tr.cell_norm2,
                tr.w_cell,
            )
        )

        # 4. Coda SwiGLU & final norm
        adam_nodecay.extend(m.coda.coda_norm.parameters())
        muon_front.extend((m.coda.w_gate.weight, m.coda.w_up.weight, m.coda.w_down.weight))
        adam_nodecay.extend(m.final_norm.parameters())

        groups: list[dict[str, Any]] = []
        if use_muon:
            if muon_front:
                groups.append(
                    {"params": muon_front, "use_muon": True, "weight_decay": muon_weight_decay, "lr_mult": 1.0}
                )
            if muon_core:
                groups.append(
                    {"params": muon_core, "use_muon": True, "weight_decay": muon_weight_decay, "lr_mult": core_lr_mult}
                )
        else:
            adam_decay.extend(muon_front)
            adam_decay.extend(muon_core)

        if adam_decay:
            groups.append({"params": adam_decay, "use_muon": False, "weight_decay": weight_decay, "lr_mult": 1.0})
        if adam_nodecay:
            groups.append({"params": adam_nodecay, "use_muon": False, "weight_decay": 0.0, "lr_mult": 1.0})
        return groups

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        cycles: int | None = None,
        cache: Trapdoor24KVCache | None = None,
        prefix_only: bool = False,
        torus_mode: TorusMode = "normal",
        normalize: bool | None = None,
        alpha: float | None = None,
        return_diagnostics: bool = False,
        compare_options: Any = None,
        track_load: bool = False,
        active_mask: torch.Tensor | None = None,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
    ) -> tuple[torch.Tensor | None, None, dict[str, Any] | None]:
        """Forward pass returning `(final_hidden, None, diagnostics)` (or `(None, None, None)` if `prefix_only`)."""
        del track_load, active_mask
        if torus_mode not in get_args(TorusMode):
            raise ValueError(f"Unknown torus_mode {torus_mode!r}")
        if compare_options is not None:
            raise ValueError(f"Termite35Transformer does not support compare_options={compare_options!r}")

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

        m = self.base
        assert m.prelude is not None and m.sync_core is not None and m.sync_anchor is not None
        assert m.latch is not None and m.coda is not None

        cos = m.rope_cos[:, :, start_pos:end_pos, :]
        sin = m.rope_sin[:, :, start_pos:end_pos, :]
        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        swiglu_b = self.kernels.backend_for("swiglu")

        use_intra = self.cfg.intra_doc_mask if intra_doc_mask is None else bool(intra_doc_mask)
        block_mask = None
        dense_mask = None
        if cache is None and use_intra:
            doc_ids = compute_doc_ids(input_ids, eos_id=self.cfg.eos_id)
            if input_ids.is_cuda and t >= 128 and use_flex_mask:
                block_mask = self._document_mask(doc_ids)
            else:
                dense_mask = build_intra_doc_dense_mask(doc_ids)

        # 1. Prelude + 2. Four independent Sync layers + SyncAnchor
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

        # 4. Seed 4x4 Torus and execute `c_req` cellular ticks
        c_seed = self.torus.seed(h_sync)
        c_state = c_seed
        use_ckpt = self.cfg.grad_checkpoint_burrow and self.training and torch.is_grad_enabled()
        rel_deltas: list[float] = []

        for tick in range(c_req):
            prev_state = c_state if return_diagnostics else None
            if use_ckpt and not return_diagnostics:

                def _ckpt_tick(st, sd, km, vm, _tk=tick):
                    return self.torus.step(
                        st,
                        sd,
                        km,
                        vm,
                        cos,
                        sin,
                        tick=_tk,
                        torus_mode=torus_mode,
                        swiglu_backend=swiglu_b,
                        block_mask=block_mask,
                        dense_mask=dense_mask,
                        is_cached=cache is not None,
                        start_pos=start_pos,
                    )

                c_state = checkpoint(_ckpt_tick, c_state, c_seed, k_mem_full, v_mem_full, use_reentrant=False)
            else:
                c_state = self.torus.step(
                    c_state,
                    c_seed,
                    k_mem_full,
                    v_mem_full,
                    cos,
                    sin,
                    tick=tick,
                    torus_mode=torus_mode,
                    swiglu_backend=swiglu_b,
                    block_mask=block_mask,
                    dense_mask=dense_mask,
                    is_cached=cache is not None,
                    start_pos=start_pos,
                )

            if return_diagnostics and prev_state is not None:
                with torch.no_grad():
                    delta_rms = (c_state.float() - prev_state.float()).pow(2).mean().sqrt()
                    cur_rms = c_state.float().pow(2).mean().sqrt().clamp_min(1e-6)
                    rel_deltas.append(float((delta_rms / cur_rms).item()))

        # 5. Torus Gather + Normalized Exit Boundary + Token-Wise Coda SwiGLU
        coda = m.coda
        pooled = self.torus.gather(c_state, torus_mode=torus_mode)
        eff_norm = self.cfg.exit_normalize if normalize is None else bool(normalize)
        eff_alpha = self.cfg.exit_sync_alpha if alpha is None else float(alpha)
        x = exit_boundary(pooled, h_sync, normalize=eff_norm, alpha=eff_alpha, eps=self.cfg.rmsnorm_eps)
        z = coda.coda_norm(x, rmsnorm_b)
        swiglu_fn = get_op("swiglu", swiglu_b)  # type: ignore[arg-type]
        h_coda = x + coda.w_down(swiglu_fn(coda.w_gate(z), coda.w_up(z)))
        h_out = m.final_norm(h_coda, rmsnorm_b)

        diag: dict[str, Any] | None = None
        if return_diagnostics:
            with torch.no_grad():
                cf = c_state.detach().float()
                nc = self.cfg.n_cells
                ns = self.cfg.n_sensory_cells
                cnorm = F.normalize(cf, dim=-1)
                gram = torch.einsum("btid,btjd->btij", cnorm, cnorm).mean(dim=(0, 1))
                off_mask = ~torch.eye(nc, dtype=torch.bool, device=gram.device)
                cell_rms_per = cf.pow(2).mean(dim=-1).sqrt().mean(dim=(0, 1))
                sense_rms = float(cf[:, :, :ns, :].pow(2).mean().sqrt().item())
                dark_rms = float(cf[:, :, ns:, :].pow(2).mean().sqrt().item())
                exit_probs = F.softmax(self.torus.w_cell.detach().float(), dim=0)
                diag = {
                    "r_sync": self.cfg.r_sync,
                    "cycles": c_req,
                    "torus_mode": torus_mode,
                    "burrow_last_rel_delta": rel_deltas[-1] if rel_deltas else 0.0,
                    "lane_mean_offdiag_cos": float(gram[off_mask].mean().item()),
                    "lane_rms_min": float(cell_rms_per.min().item()),
                    "lane_rms_max": float(cell_rms_per.max().item()),
                    "sensory_rms": sense_rms,
                    "dark_rms": dark_rms,
                    "dark_to_sensory_rms_ratio": dark_rms / max(sense_rms, 1e-6),
                    "dark_exit_weight_share": float(exit_probs[ns:].sum().item()),
                    "h_sync_rms": float(h_sync.detach().float().pow(2).mean().sqrt().item()),
                    "pooled_rms": float(pooled.detach().float().pow(2).mean().sqrt().item()),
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
        torus_mode: TorusMode = "normal",
        normalize: bool | None = None,
        alpha: float | None = None,
        return_diagnostics: bool = False,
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
            torus_mode=torus_mode,
            normalize=normalize,
            alpha=alpha,
            return_diagnostics=return_diagnostics,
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
    def routing_diagnostics(self, ids: torch.Tensor, active_mask: torch.Tensor) -> dict[str, Any]:
        del active_mask
        _, _, stats = self.forward_hidden(
            ids,
            cycles=self.cfg.default_eval_cycles,
            return_diagnostics=True,
            use_flex_mask=False,
        )
        assert stats is not None
        return {
            k: stats[k]
            for k in (
                "lane_mean_offdiag_cos",
                "sensory_rms",
                "dark_rms",
                "dark_to_sensory_rms_ratio",
                "dark_exit_weight_share",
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
        torus_mode: TorusMode = "normal",
        compare_options: Any = None,
    ) -> torch.Tensor:
        b, p_len = prompt_ids.shape
        if not p_len or max_new_tokens < 0:
            raise ValueError("Expected a nonempty prompt and nonnegative generation length")
        if compare_options is not None:
            raise ValueError(f"Termite35Transformer does not support compare_options={compare_options!r}")
        if max_new_tokens == 0:
            return prompt_ids[:, :0]

        device = prompt_ids.device
        param_dtype = next(self.parameters()).dtype
        use_cuda_bf16 = device.type == "cuda" and param_dtype == torch.float32
        cache_dtype = torch.bfloat16 if use_cuda_bf16 else param_dtype
        c_ans = self.cfg.default_eval_cycles if cycles_answer is None else int(cycles_answer)
        cache = self.make_cache(batch_size=b, max_seq_len=p_len + max_new_tokens + 1, dtype=cache_dtype, device=device)

        stop_id = self.cfg.eos_id if eos_id is None else int(eos_id)
        out_tokens: list[torch.Tensor] = []

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda_bf16):
            if p_len > 1:
                self.forward(prompt_ids[:, :-1], cycles=0, cache=cache, prefix_only=True)
            logits, _, _ = self.forward(prompt_ids[:, -1:], cycles=c_ans, cache=cache, torus_mode=torus_mode)
            assert logits is not None
            next_tok = logits[:, -1].argmax(dim=-1, keepdim=True)
            out_tokens.append(next_tok)
            if not (b == 1 and int(next_tok.item()) == stop_id):
                for _ in range(max_new_tokens - 1):
                    logits, _, _ = self.forward(next_tok, cycles=c_ans, cache=cache, torus_mode=torus_mode)
                    assert logits is not None
                    next_tok = logits[:, -1].argmax(dim=-1, keepdim=True)
                    out_tokens.append(next_tok)
                    if b == 1 and int(next_tok.item()) == stop_id:
                        break
        return torch.cat(out_tokens, dim=1)
