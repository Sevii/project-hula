"""Configuration, exact parameter/FLOP accounting, and continuation recipe for Weaver-29M."""

from __future__ import annotations

from dataclasses import dataclass, field

from models.mantis50.continuation import Mantis50ContinuationConfig
from models.mantis50.model import Mantis50ModelConfig
from models.trapdoor24.config import Trapdoor24ModelConfig

WEAVER29_ARCH = "weaver29"
WEAVER29_EXACT_PARAMS = 28_344_556
WEAVER29_CTC_EXACT_PARAMS = 28_606_700


@dataclass
class Weaver29ModelConfig(Mantis50ModelConfig):
    """Weaver-29M (`28,344,556` pretrain / `28,606,700` w/ CTC bridge) — Snap-to-Grid FSQ Micro-Opcode Loop.

    Front End: Trapdoor-24M donor (`Prelude(1,024)` + shared `Sync(1,024) x 4` + `SyncAnchor` + `MemoryLatch`,
        fixed `12.0 MiB` BF16 KV cache @ `B=1, T=2,048`)
    Gear A (Fetch & Route): Trapdoor-24M 4-lane Sinkhorn `mHC` + Latch Cross-Attention + `32+1` top-2 Micro-MoE
    Gear B (FSQ Discrete Micro-Opcode Tape):
      - Lookup-Free 8-group Finite Scalar Quantization (`8` groups x `4` channels x `4` levels `{-1.5, -0.5, +0.5, +1.5}`
        = `8` discrete symbolic bytes per cycle via STE)
      - Cached-KV 4-head Micro-Tape Cross-Reader (`(k_c, v_c)` projected once per emitted opcode step!)
      - Symbolic-Continuous SwiGLU (`d_ff_sym = 1,920`) + signed 4-lane writeback
      - Optional Stage-2 X-Ray CTC Alignment Bridge (`use_ctc_bridge=True` adds `W_ctc_bridge [512, 512]`,
        omitted during pretraining so zero parameters are dead)
    Exit: Weighted 4-lane readout -> `RMS(pool) + 0.1 * RMS(h_sync)` -> Coda SwiGLU (1,280) -> Final norm.
    """

    # Match Trapdoor-24M donor trunk (1 shared Sync block looped r_sync=4, 32+1 top-2 Micro-MoE)
    d_ff_prelude: int = 1_024
    d_ff_sync: int = 1_024
    d_ff_coda: int = 1_280
    n_routed_experts: int = 32
    n_shared_experts: int = 1
    d_expert: int = 256
    top_k: int = 2

    # 8-Group Lookup-Free FSQ & Micro-Opcode Tape hyperparameters
    n_fsq_groups: int = 8
    fsq_group_dim: int = 4  # 4 levels/channel -> 4^4 = 256 discrete byte opcodes per group
    max_tape_steps: int = 32
    n_tape_heads: int = 4
    tape_head_dim: int = 64
    d_ff_sym: int = 1_920
    use_ctc_bridge: bool = False  # Keep False in pretraining (zero dead params); enable in Stage-2 Path A / X-Ray

    # Default eval/train cycle depth (evaluate OOD stretch out to C = 20..28)
    default_eval_cycles: int = 9
    max_train_cycles: int = 12

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.n_fsq_groups < 1 or self.fsq_group_dim < 1:
            raise ValueError("n_fsq_groups and fsq_group_dim must be >= 1")
        if self.max_tape_steps < 1:
            raise ValueError("max_tape_steps must be >= 1")
        if self.n_tape_heads < 1 or self.tape_head_dim < 1:
            raise ValueError("n_tape_heads and tape_head_dim must be >= 1")
        if self.d_ff_sym < 1:
            raise ValueError("d_ff_sym must be >= 1")

    @property
    def arch(self) -> str:
        return WEAVER29_ARCH

    @property
    def mode(self) -> str:
        return "weaver29_ctc" if self.use_ctc_bridge else WEAVER29_ARCH

    @property
    def sync_blocks(self) -> int:
        # Weaver-29M inherits Trapdoor24's single shared Sync block looped r_sync=4 times.
        return 1

    @property
    def fsq_dim(self) -> int:
        return self.n_fsq_groups * self.fsq_group_dim

    @property
    def tape_dim(self) -> int:
        return self.n_tape_heads * self.tape_head_dim

    def to_trapdoor_config(self) -> Trapdoor24ModelConfig:
        return super().to_trapdoor_config()

    def fsq_gear_param_count(self) -> int:
        d = self.d_model
        fd = self.fsq_dim
        td = self.tape_dim
        fsq = d * fd + 2 * fd + fd * d + self.max_tape_steps * self.tape_head_dim
        reader = d + 4 * d * td
        sym_ffn = 3 * d * self.d_ff_sym + self.k_lanes * d + self.k_lanes
        ctc = (d * d) if self.use_ctc_bridge else 0
        return fsq + reader + sym_ffn + ctc

    def expected_param_count(self) -> int:
        return self.to_trapdoor_config().expected_param_count() + self.fsq_gear_param_count()

    def fsq_gear_flops_per_token(self, cycles: int) -> float:
        """Exact Gear B training FLOPs/token (6x active params + tape attention across c=1..C)."""
        if cycles <= 0:
            return 0.0
        d = self.d_model
        fd = self.fsq_dim
        td = self.tape_dim
        # Per cycle: w_to_fsq, w_from_fsq, cached (k_c, v_c) once, q_t, o_t, sym SwiGLU, lane write
        per_cycle_params = (
            2 * d * fd
            + 2 * fd
            + 4 * d * td
            + d
            + 3 * d * self.d_ff_sym
            + self.k_lanes * d
            + self.k_lanes
        )
        # Tape attention dot-products across c=1..C: sum_{c=1}^C c = C*(C+1)/2
        tape_attn_ops = 2.0 * td * (cycles * (cycles + 1) / 2.0)
        return float(6.0 * (cycles * per_cycle_params + tape_attn_ops))

    def training_flops_per_token(self, seq_len: int, cycles: int | None = None) -> float:
        c = self.default_eval_cycles if cycles is None else int(cycles)
        base_td = self.to_trapdoor_config().training_flops_per_token(seq_len, r_burrow=c)
        return float(base_td + self.fsq_gear_flops_per_token(c))


@dataclass(frozen=True)
class Weaver29TrainConfig(Mantis50ContinuationConfig):
    model: Weaver29ModelConfig = field(default_factory=Weaver29ModelConfig)
    runs_dir: str = "runs/weaver29"
    zero_center_balance_bias: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.model.use_ctc_bridge:
            raise ValueError(
                "use_ctc_bridge=True is trained only in Stage-2 iCoT (--ctc-coeff > 0); "
                "keep use_ctc_bridge=False during pretraining to avoid untrained parameters"
            )

    @classmethod
    def resume(cls, path, name):
        return cls._resume(path, name, WEAVER29_ARCH, Weaver29ModelConfig)
