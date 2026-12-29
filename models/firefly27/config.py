"""Configuration, exact parameter/FLOP accounting, and continuation recipe for Firefly-27M."""

from __future__ import annotations

from dataclasses import dataclass, field

from models.mantis50.continuation import Mantis50ContinuationConfig
from models.mantis50.model import Mantis50ModelConfig
from models.trapdoor24.config import Trapdoor24ModelConfig

FIREFLY27_ARCH = "firefly27"
FIREFLY27_EXACT_PARAMS = 27_144_888


@dataclass
class Firefly27ModelConfig(Mantis50ModelConfig):
    """Firefly-27M (`27,144,888` params) — Kuramoto Phase-Synchronized Unitary Oscillator Loop.

    Front End: Trapdoor-24M donor (`Prelude(1,024)` + shared `Sync(1,024) x 4` + `SyncAnchor` + `MemoryLatch`,
        fixed `12.0 MiB` BF16 KV cache @ `B=1, T=2,048`) with static key phase rotation on the 50% Content-NoPE
        slice `K_mem[..., 32:64]` (zero extra KV cache bytes!).
    Gear A (Phase-Modulated Fetch & Route): Dynamic query phase rotation `phi_q(sin(Theta))` on `Q_burrow[..., 32:64]`
        so native FlashAttention/SDPA computes phase-modulated content attention
        `sum_p r_{q,p} r_{k,p} cos(alpha_{q,p} - alpha_{k,p} + phi_{q,p} - phi_{k,p})`, combined with
        Trapdoor-24M 4-lane Sinkhorn `mHC` + `32+1` top-2 Micro-MoE.
    Gear B (Rank-32 Kuramoto Oscillator & Unitary Rotation):
      - `4` lanes x `256` 2D oscillator pairs with evolving FP32 phase angles `Theta in (-pi, pi]`.
      - Exact O(n_osc * R) trigonometric Kuramoto coupling `sin(theta_j - theta_i)` via `(A_osc, B_osc, G_lane)`.
      - Strictly unitary `2x2` planar lane rotation (`||L_rot||_2 == ||L||_2`) + Phase-Gated SwiGLU (`1,024`).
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

    # Kuramoto Phase-Synchronized Unitary Oscillator hyperparameters
    kuramoto_rank: int = 32
    d_ff_phase: int = 1_024
    omega_init_span: float = 0.15
    g_lane_init_offdiag: float = 0.05

    # Native (6, 9, 12) cycle depth triple (OOD stretch eval out to C = 18, 24, 30)
    default_eval_cycles: int = 9
    max_train_cycles: int = 12

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.d_model % 2 != 0:
            raise ValueError(f"d_model={self.d_model} must be even for 2D oscillator pairing")
        if self.nope_dim < 2 or self.nope_dim % 2 != 0:
            raise ValueError(
                f"Content-NoPE head dimension ({self.nope_dim}) must be a positive even integer"
            )
        if self.kuramoto_rank < 1:
            raise ValueError(f"kuramoto_rank must be >= 1, got {self.kuramoto_rank}")
        if self.d_ff_phase < 1:
            raise ValueError(f"d_ff_phase must be >= 1, got {self.d_ff_phase}")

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
        return FIREFLY27_ARCH

    @property
    def mode(self) -> str:
        return FIREFLY27_ARCH

    @property
    def sync_blocks(self) -> int:
        # Firefly-27M inherits Trapdoor-24M's single shared Sync block looped r_sync=4 times.
        return 1

    @property
    def n_osc(self) -> int:
        return self.d_model // 2

    @property
    def nope_dim(self) -> int:
        return self.head_dim - self.rotary_dim

    @property
    def n_nope_pairs(self) -> int:
        return self.nope_dim // 2

    def to_trapdoor_config(self) -> Trapdoor24ModelConfig:
        return super().to_trapdoor_config()

    def kuramoto_param_count(self) -> int:
        d = self.d_model
        k = self.k_lanes
        n_osc = self.n_osc
        n_pairs = self.n_nope_pairs
        theta_seed = (k * n_osc) * d
        nope_heads = (self.n_kv_heads * n_pairs) * d + (self.n_q_heads * n_pairs) * n_osc
        omega_drive = n_osc * d + k * n_osc
        coupling = 2 * n_osc * self.kuramoto_rank + k * k
        phase_ffn = 3 * d * self.d_ff_phase
        return theta_seed + nope_heads + omega_drive + coupling + phase_ffn

    def expected_param_count(self) -> int:
        return self.to_trapdoor_config().expected_param_count() + self.kuramoto_param_count()

    def kuramoto_flops_per_token(self, cycles: int) -> float:
        """Exact Gear B training FLOPs/token (Mantis-50M 6x active-parameter convention)."""
        if cycles <= 0:
            return 0.0
        d = self.d_model
        k = self.k_lanes
        n_osc = self.n_osc
        n_pairs = self.n_nope_pairs
        r = self.kuramoto_rank

        # Once per token at Latch/init: w_k_phase + w_theta0
        once_ops = (self.n_kv_heads * n_pairs) * d + (k * n_osc) * d
        # Per cycle: w_q_phase + k-lane w_omega/b_omega + rank-R Kuramoto coupling + k-lane phase SwiGLU
        q_phase_ops = (self.n_q_heads * n_pairs) * n_osc
        omega_ops = k * (n_osc * d + n_osc)
        coupling_ops = 2 * k * (2 * n_osc * r + k * r)
        phase_ffn_ops = k * (3 * d * self.d_ff_phase)
        per_cycle_ops = q_phase_ops + omega_ops + coupling_ops + phase_ffn_ops
        return float(6.0 * (once_ops + cycles * per_cycle_ops))

    def training_flops_per_token(self, seq_len: int, cycles: int | None = None) -> float:
        c = self.default_eval_cycles if cycles is None else int(cycles)
        base_td = self.to_trapdoor_config().training_flops_per_token(seq_len, r_burrow=c)
        return float(base_td + self.kuramoto_flops_per_token(c))


@dataclass(frozen=True)
class Firefly27TrainConfig(Mantis50ContinuationConfig):
    model: Firefly27ModelConfig = field(default_factory=Firefly27ModelConfig)
    runs_dir: str = "runs/firefly27"
    zero_center_balance_bias: bool = True

    @classmethod
    def resume(cls, path, name):
        return cls._resume(path, name, FIREFLY27_ARCH, Firefly27ModelConfig)
