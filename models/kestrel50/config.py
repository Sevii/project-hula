"""Configuration, exact parameter/FLOP accounting, and Mantis-50M continuation recipe for Kestrel-50M."""

from __future__ import annotations

from dataclasses import dataclass, field

from models.mantis50.continuation import Mantis50ContinuationConfig
from models.mantis50.model import Mantis50ModelConfig

KESTREL50_ARCH = "kestrel50"
KESTREL50_EXACT_PARAMS = 50_461_840


@dataclass
class Kestrel50ModelConfig(Mantis50ModelConfig):
    """Kestrel-50M (`50,461,840` params) — Dual-gear post-fetch FiLM looped transformer.

    Front End: Prelude (1,536) -> 4 independent Sync blocks (1,536) -> Causal Memory Latch (12 MiB KV @ T=2048)
    Gear A (Fetch): 4-lane mHC + Cross-Attn + Cycle-1 post-fetch top-4 of 32 specialists -> dense 512 decoupled FiLM-SwiGLU
    Gear B (Compare): CompareLanes rank-32 peer attn + Cycle-1 top-4 of 32 dual-input specialists -> dense 512 mult FiLM-SwiGLU
    Exit: Weighted 4-lane readout -> RMS(pool) + 0.1 RMS(h_sync) -> Coda (1,792) -> Final norm -> Tied LM head
    """

    # Gear A specialist bank (replaces Trapdoor MoE; no shared expert)
    n_routed_experts: int = 32
    n_shared_experts: int = 0
    # Gear B specialist bank
    n_compare_experts: int = 32
    d_expert: int = 256
    top_k: int = 4

    # Dense L2-resident recurrent FiLM-SwiGLU widths (1.50 MiB BF16 each at 512)
    d_ff_burrow: int = 512
    d_ff_compare: int = 512
    group_size: int = 64
    prior_bound: float = 2.0
    init_gain: float = 0.1

    # Architectural levers & pilot ablations
    decouple_film: bool = True
    mid_refresh: bool = False  # Optional single mid-loop refresh at cycle = (C // 2) + 1

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.n_shared_experts != 0:
            raise ValueError(f"Kestrel-50M replaces the shared expert with dense FiLM-SwiGLU, got {self.n_shared_experts}")
        if self.compare_context_only:
            raise ValueError("Kestrel-50M requires signed peer comparison (compare_context_only=False)")
        if self.d_ff_burrow % self.group_size != 0:
            raise ValueError(f"d_ff_burrow={self.d_ff_burrow} must be divisible by group_size={self.group_size}")
        if self.d_ff_compare % self.group_size != 0:
            raise ValueError(f"d_ff_compare={self.d_ff_compare} must be divisible by group_size={self.group_size}")
        if not (1 <= self.top_k <= self.n_routed_experts):
            raise ValueError(f"Invalid top_k={self.top_k} for n_routed_experts={self.n_routed_experts}")
        if not (1 <= self.top_k <= self.n_compare_experts):
            raise ValueError(f"Invalid top_k={self.top_k} for n_compare_experts={self.n_compare_experts}")

    @property
    def arch(self) -> str:
        return KESTREL50_ARCH

    @property
    def mode(self) -> str:
        if self.mid_refresh and not self.decouple_film:
            return "kestrel50_mid_refresh_coupled"
        if self.mid_refresh:
            return "kestrel50_mid_refresh"
        if not self.decouple_film:
            return "kestrel50_coupled"
        return KESTREL50_ARCH

    @property
    def n_groups_burrow(self) -> int:
        return self.d_ff_burrow // self.group_size

    @property
    def n_groups_compare(self) -> int:
        return self.d_ff_compare // self.group_size

    def _bank_param_count(self, n_experts: int, d_ff: int) -> int:
        d = self.d_model
        de = self.d_expert
        router = n_experts * (2 * d)
        experts = n_experts * (2 * de * d + d_ff * de)
        dense_ffn = 3 * d * d_ff
        gains = 2 * (d_ff // self.group_size)
        return router + experts + dense_ffn + gains

    def gear_a_film_param_count(self) -> int:
        return self._bank_param_count(self.n_routed_experts, self.d_ff_burrow)

    def compare_ctrl_param_count(self) -> int:
        return self.d_model * (2 * self.compare_rank) + 2 * self.compare_rank + 2 * self.k_lanes

    def compare_param_count(self) -> int:
        return self.compare_ctrl_param_count() + self._bank_param_count(
            self.n_compare_experts, self.d_ff_compare
        )

    def expected_param_count(self) -> int:
        td = self.to_trapdoor_config()
        # Trapdoor BurrowMicroMoEFFN params that Kestrel-50M removes before installing gear_a_film.
        old_moe = (
            td.n_routed_experts * (2 * td.d_model)
            + 3 * td.d_model * td.d_expert * (td.n_shared_experts + td.n_routed_experts)
        )
        d = self.d_model
        sync_blk = 2 * d * (d + self.kv_dim) + 2 * self.head_dim + 3 * d * self.d_ff_sync + 2 * d
        extra_sync = (self.sync_blocks - 1) * sync_blk
        return (
            td.expected_param_count()
            - old_moe
            + extra_sync
            + self.gear_a_film_param_count()
            + self.compare_param_count()
        )

    def _bank_setup_active(self, n_experts: int, d_ff: int) -> int:
        d = self.d_model
        de = self.d_expert
        return n_experts * (2 * d) + self.top_k * (2 * de * d + d_ff * de)

    def _bank_step_active(self, d_ff: int) -> int:
        return 3 * self.d_model * d_ff + 2 * (d_ff // self.group_size)

    def compare_flops_per_token(self) -> float:
        """Per-cycle Gear B FLOPs (controller + dense FiLM-SwiGLU, excluding one-time setup)."""
        k, d, rk = self.k_lanes, self.d_model, self.compare_rank
        per_lane = d * (2 * rk) + 2 * rk
        active = k * per_lane + 2 * k + self._bank_step_active(self.d_ff_compare)
        return float(6 * (active + k * k * (rk + 1) + 2 * k * d))

    def training_flops_per_token(self, seq_len: int, cycles: int | None = None) -> float:
        """Exact Mantis-50M convention training FLOPs/token (6x active params + attention)."""
        c = self.default_eval_cycles if cycles is None else int(cycles)
        td = self.to_trapdoor_config()
        base_td = td.training_flops_per_token(seq_len, r_burrow=c)
        if c <= 0:
            return float(base_td)
        old_a_ffn = td.n_routed_experts * (2 * td.d_model) + 3 * td.d_model * td.d_expert * (
            td.n_shared_experts + td.top_k
        )
        n_prep = 2 if (self.mid_refresh and c >= 2) else 1
        setup_a = n_prep * self._bank_setup_active(self.n_routed_experts, self.d_ff_burrow)
        setup_b = n_prep * self._bank_setup_active(self.n_compare_experts, self.d_ff_compare)
        step_a = self._bank_step_active(self.d_ff_burrow)
        delta_a = setup_a + c * (step_a - old_a_ffn)
        return float(base_td + 6 * (delta_a + setup_b) + c * self.compare_flops_per_token())


@dataclass(frozen=True)
class Kestrel50TrainConfig(Mantis50ContinuationConfig):
    model: Kestrel50ModelConfig = field(default_factory=Kestrel50ModelConfig)
    runs_dir: str = "runs/kestrel50"
    zero_center_balance_bias: bool = True

    @classmethod
    def resume(cls, path, name):
        return cls._resume(path, name, KESTREL50_ARCH, Kestrel50ModelConfig)
