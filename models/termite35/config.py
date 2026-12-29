"""Configuration, exact parameter/FLOP accounting, and continuation recipe for Termite-35M."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from models.mantis50.continuation import Mantis50ContinuationConfig
from models.mantis50.model import Mantis50ModelConfig
from models.trapdoor24.config import Trapdoor24ModelConfig

TERMITE35_ARCH = "termite35"
TERMITE35_EXACT_PARAMS = 34_718_480
TorusLayout = Literal["half_rows", "deep_interior"]


@dataclass
class Termite35ModelConfig(Mantis50ModelConfig):
    """Termite-35M (`34,718,480` params) — 4x4 Toroidal Cellular Automaton with Dark Interior Cells.

    Front End: Prelude (1,024) -> 4 independent Sync blocks (1,024) + SyncAnchor -> Causal Memory Latch (12 MiB KV @ T=2048)
    Torus Burrow (`R_ticks` ticks): 16 autonomous `d_cell=128` cells (`2,048`-dim spatial working state):
      - 8 Sensory Cells (`0..7`): seeded from `h_sync` + `e_cell`, each owning 1 `64`-dim query head, executing
        in ONE standard 8Q/4KV FlashAttention call (with Q_sense_norm + 50% Partial RoPE) over `(K_mem, V_mem)`.
      - 8 Dark Interior Cells (`8..15`): seeded exclusively from prompt-independent `e_cell[8:]` and never attend
        to the prompt directly; reachable only via 4-neighbor `(N, S, E, W)` rank-32 spatial wave propagation.
        Supports `"half_rows"` (baseline: all 8 dark cells at hop 1) and `"deep_interior"` (6 hop-1 relay dark
        cells + 2 hop-2 deep interior dark cells on the periodic 4x4 torus).
      - Odd/Even Cell-Pinned SwiGLU Specialists (`f_cell=1,152`): 100% coalesced `torch.bmm` with ZERO
        MoE router sorting or gather/scatter overhead (`27.0 MiB` BF16 total, L2-resident on RTX 5070 Ti).
    Exit: Learned cell-weighted gather -> `RMS(pool) + 0.1 * RMS(h_sync)` -> Coda SwiGLU (1,280) -> Final norm.
    """

    # Front-end & Coda widths (matching Trapdoor24 trunk with 4 untied Sync blocks)
    d_ff_prelude: int = 1_024
    d_ff_sync: int = 1_024
    d_ff_coda: int = 1_280

    # Zero sparse MoE routers (replaced by 16 cell-pinned dense bmm specialists)
    n_routed_experts: int = 0
    n_shared_experts: int = 0

    # 4x4 Toroidal Cellular Automaton hyperparameters
    grid_rows: int = 4
    grid_cols: int = 4
    torus_layout: TorusLayout = "half_rows"
    d_cell: int = 128
    comm_rank: int = 32
    d_ff_cell: int = 1_152
    init_g_self: float = 1.0
    init_g_seed: float = -2.2

    # Cellular automaton tick depth triple: (6, 8, 10) -> R=8 default eval (4 even/odd specialist pairs)
    default_eval_cycles: int = 8
    max_train_cycles: int = 10

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.n_routed_experts != 0 or self.n_shared_experts != 0:
            raise ValueError(
                f"Termite-35M is router-free (no MoE), got routed={self.n_routed_experts}, shared={self.n_shared_experts}"
            )
        if self.grid_rows < 2 or self.grid_cols < 2:
            raise ValueError(f"Torus grid must be at least 2x2, got {self.grid_rows}x{self.grid_cols}")
        if self.n_cells <= self.n_q_heads:
            raise ValueError(
                f"Torus n_cells={self.n_cells} must exceed n_q_heads={self.n_q_heads} so dark interior cells exist"
            )
        if self.d_cell < 1 or self.comm_rank < 1 or self.d_ff_cell < 1:
            raise ValueError("d_cell, comm_rank, and d_ff_cell must be positive")
        if 4 * self.comm_rank != self.d_cell:
            raise ValueError(
                f"4 * comm_rank ({4 * self.comm_rank}) must equal d_cell ({self.d_cell}) for neighbor pack projection"
            )
        if self.torus_layout not in ("half_rows", "deep_interior"):
            raise ValueError(f"Unknown torus_layout {self.torus_layout!r}; expected 'half_rows' or 'deep_interior'")

    @property
    def depth_triple(self) -> tuple[int, int, int]:
        """Native (shallow, mid, deep) tick triple aligned with `default_eval_cycles` and `max_train_cycles`."""
        mid = int(self.default_eval_cycles)
        deep = max(mid, int(self.max_train_cycles))
        step = max(1, deep - mid) if deep > mid else 0
        shallow = max(1, mid - step) if step else mid
        return (shallow, mid, deep)

    @property
    def arch(self) -> str:
        return TERMITE35_ARCH

    @property
    def mode(self) -> str:
        return TERMITE35_ARCH

    @property
    def n_cells(self) -> int:
        return self.grid_rows * self.grid_cols

    @property
    def n_sensory_cells(self) -> int:
        return self.n_q_heads

    @property
    def n_dark_cells(self) -> int:
        return self.n_cells - self.n_sensory_cells

    @property
    def torus_dim(self) -> int:
        return self.n_cells * self.d_cell

    def to_trapdoor_config(self) -> Trapdoor24ModelConfig:
        """Build the donor Trapdoor24 config with a minimal dummy MoE (immediately deleted in __init__)."""
        return Trapdoor24ModelConfig(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            n_q_heads=self.n_q_heads,
            n_kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
            rotary_pct=self.rotary_pct,
            d_ff_prelude=self.d_ff_prelude,
            d_ff_sync=self.d_ff_sync,
            d_ff_coda=self.d_ff_coda,
            anchor_bottleneck=self.anchor_bottleneck,
            n_routed_experts=1,
            n_shared_experts=0,
            d_expert=16,
            top_k=1,
            k_lanes=self.k_lanes,
            mhc_sig_dim=self.mhc_sig_dim,
            mhc_delta_dim=self.mhc_delta_dim,
            mhc_hidden_dim=self.mhc_hidden_dim,
            sinkhorn_iters=self.sinkhorn_iters,
            load_balance_clamp=self.load_balance_clamp,
            r_sync=self.r_sync,
            default_eval_burrow=self.default_eval_cycles,
            max_train_burrow=self.donor_max_train_burrow,
            max_seq_len=self.max_seq_len,
            rope_base=self.rope_base,
            rmsnorm_eps=self.rmsnorm_eps,
            eos_id=self.eos_id,
            dropout=self.dropout,
            init_std=self.init_std,
            init_sync_anchor_bias=self.init_sync_anchor_bias,
            mode="trapdoor24",
            slot_mode="none",
            intra_doc_mask=self.intra_doc_mask,
            grad_checkpoint_burrow=False,
        )

    def torus_param_count(self) -> int:
        d = self.d_model
        nc = self.n_cells
        ns = self.n_sensory_cells
        dc = self.d_cell
        rc = self.comm_rank
        hd = self.head_dim
        fc = self.d_ff_cell

        scatter = (ns * dc) * d + nc * dc
        sense = ns * hd * dc + ns * dc * hd + hd + ns * dc
        comm = nc * 4 * rc * dc + nc * dc * (4 * rc) + 3 * nc * dc
        ffn = 2 * nc * 3 * fc * dc
        gather = d * (nc * dc) + nc
        return scatter + sense + comm + ffn + gather

    def expected_param_count(self) -> int:
        d = self.d_model
        kv = self.kv_dim
        hd = self.head_dim
        emb = self.vocab_size * d
        attn_full = 2 * d * d + 2 * d * kv
        qk_std = 2 * hd

        prelude = attn_full + qk_std + 3 * d * self.d_ff_prelude + 2 * d
        sync_blk = attn_full + qk_std + 3 * d * self.d_ff_sync + 2 * d
        sync_anchor = (2 * d) * self.anchor_bottleneck + self.anchor_bottleneck * d + d
        latch = d + 2 * d * kv + hd
        coda = d + 3 * d * self.d_ff_coda + d

        return (
            emb
            + prelude
            + self.sync_blocks * sync_blk
            + sync_anchor
            + latch
            + coda
            + self.torus_param_count()
        )

    def training_flops_per_token(self, seq_len: int, cycles: int | None = None) -> float:
        """Exact Mantis-50M convention training FLOPs/token (6x active non-emb params + attention)."""
        c = self.default_eval_cycles if cycles is None else int(cycles)
        d = self.d_model
        kv = self.kv_dim
        hd = self.head_dim
        nc = self.n_cells
        ns = self.n_sensory_cells
        dc = self.d_cell
        rc = self.comm_rank
        fc = self.d_ff_cell

        attn_full = 2 * d * d + 2 * d * kv
        qk_std = 2 * hd
        prelude = attn_full + qk_std + 3 * d * self.d_ff_prelude + 2 * d
        sync_blk = attn_full + qk_std + 3 * d * self.d_ff_sync + 2 * d
        sync_anchor = (2 * d) * self.anchor_bottleneck + self.anchor_bottleneck * d + d
        latch = (d + 2 * d * kv + hd) if c > 0 else 0
        coda = d + 3 * d * self.d_ff_coda + d

        scatter = (ns * dc) * d + nc * dc
        gather = d * (nc * dc) + nc
        sense_step = ns * hd * dc + ns * dc * hd + hd + ns * dc
        comm_step = nc * 4 * rc * dc + nc * dc * (4 * rc) + 3 * nc * dc
        ffn_step = nc * 3 * fc * dc  # One gear (even OR odd) executes per tick
        tick_active = sense_step + comm_step + ffn_step

        active_non_emb = (
            prelude
            + self.sync_blocks * sync_blk
            + (self.sync_blocks - 1) * sync_anchor
            + latch
            + scatter
            + c * tick_active
            + gather
            + coda
        )
        n_attn_blocks = 1 + self.sync_blocks + c
        attn_flops = 6.0 * n_attn_blocks * seq_len * d
        lm_head_flops = 6.0 * self.vocab_size * d
        return float(6.0 * active_non_emb + attn_flops + lm_head_flops)


@dataclass(frozen=True)
class Termite35TrainConfig(Mantis50ContinuationConfig):
    model: Termite35ModelConfig = field(default_factory=Termite35ModelConfig)
    runs_dir: str = "runs/termite35"
    zero_center_balance_bias: bool = False  # No MoE routers in Termite-35M

    @classmethod
    def resume(cls, path, name):
        return cls._resume(path, name, TERMITE35_ARCH, Termite35ModelConfig)
