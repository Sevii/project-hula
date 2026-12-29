"""Configuration, exact parameter/FLOP accounting, and continuation recipe for Cuttlefish-31M."""

from __future__ import annotations

from dataclasses import dataclass, field

from models.mantis50.continuation import Mantis50ContinuationConfig
from models.mantis50.model import Mantis50ModelConfig
from models.trapdoor24.config import Trapdoor24ModelConfig

CUTTLEFISH31_ARCH = "cuttlefish31"
CUTTLEFISH31_EXACT_PARAMS = 31_230_772


@dataclass
class Cuttlefish31ModelConfig(Mantis50ModelConfig):
    """Cuttlefish-31M (`31,230,772` params) — Prompt-Compiled Fast-Weight Operator Loop.

    Front End: Trapdoor-24M donor with 2 untied Sync blocks (`[Sync_A, Sync_B, Sync_A, Sync_B]` + paired
        `SyncAnchor_A / SyncAnchor_B`, fixed `12.0 MiB` BF16 KV cache @ `B=1, T=2,048`) + `MemoryLatch`.
    Gear A (Fetch & Route): Trapdoor-24M 4-lane Sinkhorn `mHC` + Latch Cross-Attention + `32+1` top-2 Micro-MoE.
    Gear B (Prompt-Compiled Fast-Weight Operator):
      - `4` token-private `64x64` FP32 fast-weight transition matrices `M_0..M_3` (`64.0 KiB` FP32/token transient).
      - Operator Compiler MLP emitting `4 x (u_1, v_1, u_2, v_2, beta_1, beta_2)` with non-zero `(u, v)` init
        (preventing step-0 dead gradients) and strictly contractive two-sided damped Householder updates:
        `M <- (I - 2*beta_k u_k u_k^T) M (I - 2*beta_k v_k v_k^T)` (`||M||_op <= 1` for all `C -> inf`).
      - Multi-hop transitive execution `M (M z_0)` via sequential matvecs + Post-Operator SwiGLU (`2,048`)
        + signed 4-lane writeback.
      - Mandatory Gear B gradient checkpointing (`checkpoint_gear_b=True`) for `mb=2 <= 12 GiB` VRAM headroom.
    Exit: Weighted 4-lane readout -> `RMS(pool) + 0.1 * RMS(h_sync)` -> Coda SwiGLU (1,280) -> Final norm.
    """

    # Match Trapdoor-24M trunk (2 untied Sync blocks alternating for r_sync=4, 32+1 top-2 Micro-MoE)
    d_ff_prelude: int = 1_024
    d_ff_sync: int = 1_024
    d_ff_coda: int = 1_280
    n_routed_experts: int = 32
    n_shared_experts: int = 1
    d_expert: int = 256
    top_k: int = 2

    # Fast-Weight Operator hyperparameters
    n_op_groups: int = 4
    op_dim: int = 64
    op_rank: int = 2
    op_comp_hidden: int = 256
    d_ff_op: int = 2_048
    init_op_beta_bias: float = -2.1972245773362196  # sigmoid = 0.10
    checkpoint_gear_b: bool = True  # Mandatory Gear B activation checkpointing for <= 12 GiB VRAM

    # Native (6, 9, 12) cycle depth triple
    default_eval_cycles: int = 9
    max_train_cycles: int = 12

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.n_op_groups < 1 or self.op_dim < 2:
            raise ValueError("n_op_groups must be >= 1 and op_dim >= 2")
        if self.op_rank < 1 or self.op_comp_hidden < 1 or self.d_ff_op < 1:
            raise ValueError("op_rank, op_comp_hidden, and d_ff_op must be >= 1")

    @property
    def depth_triple(self) -> tuple[int, int, int]:
        """Native (shallow, mid, deep) cycle triple aligned with `default_eval_cycles` and `max_train_cycles`."""
        mid = int(self.default_eval_cycles)
        deep = max(mid, int(self.max_train_cycles))
        step = max(1, deep - mid) if deep > mid else 0
        shallow = max(1, mid - step) if step else mid
        return (shallow, mid, deep)

    @property
    def arch(self) -> str:
        return CUTTLEFISH31_ARCH

    @property
    def mode(self) -> str:
        return CUTTLEFISH31_ARCH

    @property
    def sync_blocks(self) -> int:
        # 2 untied Sync blocks + 2 paired SyncAnchors executing [Sync_A, Sync_B, Sync_A, Sync_B]
        return 2

    @property
    def op_subspace_dim(self) -> int:
        return self.n_op_groups * self.op_dim

    @property
    def op_comp_out_dim(self) -> int:
        # Per group: op_rank * (u[op_dim], v[op_dim], beta[1])
        return self.n_op_groups * self.op_rank * (2 * self.op_dim + 1)

    def to_trapdoor_config(self) -> Trapdoor24ModelConfig:
        return super().to_trapdoor_config()

    def fast_op_param_count(self) -> int:
        d = self.d_model
        sub = self.op_subspace_dim
        comp_out = self.op_comp_out_dim
        op_norm = d
        subspace = 2 * d * sub
        compiler = (2 * d) * self.op_comp_hidden + self.op_comp_hidden * comp_out + comp_out
        post_ffn = 3 * d * self.d_ff_op
        lane_write = self.k_lanes * d + self.k_lanes
        return op_norm + subspace + compiler + post_ffn + lane_write

    def expected_param_count(self) -> int:
        d = self.d_model
        kv = self.kv_dim
        hd = self.head_dim
        sync_blk = 2 * d * (d + kv) + 2 * hd + 3 * d * self.d_ff_sync + 2 * d
        sync_anchor = (2 * d) * self.anchor_bottleneck + self.anchor_bottleneck * d + d
        extra_sync = (self.sync_blocks - 1) * (sync_blk + sync_anchor)
        return self.to_trapdoor_config().expected_param_count() + extra_sync + self.fast_op_param_count()

    def fast_op_flops_per_token(self, cycles: int) -> float:
        """Exact Gear B training FLOPs/token (6x active params + fast-weight matrix ops)."""
        if cycles <= 0:
            return 0.0
        d = self.d_model
        g = self.n_op_groups
        m = self.op_dim
        r = self.op_rank
        param_ops = self.fast_op_param_count()
        # Per cycle fast-weight ops: r two-sided Householder updates (4*g*m^2 each) + sequential M(M z_0) (2*g*m^2)
        matrix_ops = g * (4 * r * m * m + 2 * m * m)
        return float(6.0 * cycles * (param_ops + matrix_ops))

    def training_flops_per_token(self, seq_len: int, cycles: int | None = None) -> float:
        c = self.default_eval_cycles if cycles is None else int(cycles)
        base_td = self.to_trapdoor_config().training_flops_per_token(seq_len, r_burrow=c)
        return float(base_td + self.fast_op_flops_per_token(c))


@dataclass(frozen=True)
class Cuttlefish31TrainConfig(Mantis50ContinuationConfig):
    model: Cuttlefish31ModelConfig = field(default_factory=Cuttlefish31ModelConfig)
    runs_dir: str = "runs/cuttlefish31"
    zero_center_balance_bias: bool = True

    @classmethod
    def resume(cls, path, name):
        return cls._resume(path, name, CUTTLEFISH31_ARCH, Cuttlefish31ModelConfig)
