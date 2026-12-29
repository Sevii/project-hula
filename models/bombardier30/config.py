"""Configuration, exact parameter/FLOP accounting, and continuation recipe for Bombardier-30M."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

from models.mantis50.continuation import Mantis50ContinuationConfig
from models.mantis50.model import Mantis50ModelConfig
from models.trapdoor24.config import Trapdoor24ModelConfig

BOMBARDIER30_ARCH = "bombardier30"
BOMBARDIER30_EXACT_PARAMS = 29_522_744


@dataclass
class Bombardier30ModelConfig(Mantis50ModelConfig):
    """Bombardier-30M (`29,522,744` params) — Test-Time Contrastive Energy-Gradient Loop.

    Proposal Generator (`24,833,704` params): `Trapdoor24` donor (`12.00 MiB` BF16 KV cache @ `B=1, T=2,048`,
        exact `R = 0` prefill!), run for `R_warm = 2` burrow steps -> `post_anchor` -> Coda -> `h_0` on unit RMS sphere.
    `2`-Layer Spectral-Normed Energy Critic (`4,196,480` params): `2` untied verification blocks querying `(K_mem, V_mem)`
        with smooth SwiGLU (`f = 1,024`) and double-backward-safe `SDPBackend.MATH`.
    Quadratic Energy Head (`65,536` params): `W_energy [128, 512]`, `E_psi(h) = 0.5 * ||W_energy c_2(h)||_2^2 >= 0`.
    Riemannian Preconditioner (`66,064` params): `W_p1 [64, 512]`, `W_p2 [512, 64] + b_p [512]`, `log_eta [16]`.
    Tangent & Anchor Bridge (`360,960` params): `W_tangent [512, 512]` (`init = I + N(0, 0.005)`) + `SyncAnchor (98,816)`.

    Wave-4 Binding Fixes:
      - Post-Coda Riemannian energy-gradient descent so `h_r` lives in the exact tied-`tok_emb` basin space.
      - `max_forward_batch_size = 1`, `n_sup_train <= 512`, truncated `create_graph=True` on final `2` inner steps.
      - Three-part objective: `L_ce + 0.20 * L_contrast + 0.05 * L_monotone`.
    """

    # Match Trapdoor-24M donor trunk (`24,833,704` params)
    d_ff_prelude: int = 1_024
    d_ff_sync: int = 1_024
    d_ff_coda: int = 1_280
    n_routed_experts: int = 32
    n_shared_experts: int = 1
    d_expert: int = 256
    top_k: int = 2

    # Proposal warm-start & Energy Critic hyperparameters
    r_warm: int = 2
    n_critic_layers: int = 2
    d_ff_critic: int = 1_024
    d_energy_head: int = 128
    precond_bottleneck: int = 64
    max_eta_steps: int = 16
    init_eta: float = 0.15
    precond_max: float = 2.0
    grad_norm_eps: float = 0.1
    tangent_noise_std: float = 0.005
    precond_out_init_std: float = 1e-4

    # Wave-4 training memory & contrastive/monotone loss hyperparameters
    n_sup_train: int = 512
    create_graph_steps: int = 2
    contrast_loss_coeff: float = 0.20
    contrast_margin: float = 1.0
    neg_noise_std: float = 0.30
    monotone_loss_coeff: float = 0.05
    monotone_margin: float = 0.02
    critic_lr_mult: float = 0.5

    # Native R_grad = (4, 6, 8) depth triple (`R_grad = 6` primary eval; OOD stretch 12, 16)
    default_eval_cycles: int = 6
    max_train_cycles: int = 8

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.r_warm < 0:
            raise ValueError(f"r_warm must be >= 0, got {self.r_warm}")
        if self.n_critic_layers < 1:
            raise ValueError(f"n_critic_layers must be >= 1, got {self.n_critic_layers}")
        if self.d_energy_head < 1 or self.precond_bottleneck < 1 or self.max_eta_steps < 1:
            raise ValueError("Critic/preconditioner dimensions must be >= 1")
        if self.n_sup_train < 1:
            raise ValueError(f"n_sup_train must be >= 1, got {self.n_sup_train}")
        if self.create_graph_steps < 1:
            raise ValueError(f"create_graph_steps must be >= 1, got {self.create_graph_steps}")
        if self.contrast_loss_coeff < 0.0 or self.monotone_loss_coeff < 0.0:
            raise ValueError("Auxiliary loss coefficients must be >= 0")

    @property
    def depth_triple(self) -> tuple[int, int, int]:
        """Native (shallow, mid, deep) `R_grad` triple `(4, 6, 8)`."""
        mid = int(self.default_eval_cycles)
        deep = max(mid, int(self.max_train_cycles))
        step = max(1, deep - mid) if deep > mid else 0
        shallow = max(1, mid - step) if step else mid
        return (shallow, mid, deep)

    @property
    def arch(self) -> str:
        return BOMBARDIER30_ARCH

    @property
    def mode(self) -> str:
        return BOMBARDIER30_ARCH

    @property
    def sync_blocks(self) -> int:
        return 1

    def to_trapdoor_config(self) -> Trapdoor24ModelConfig:
        return super().to_trapdoor_config()

    def energy_module_param_count(self) -> int:
        d = self.d_model
        hd = self.head_dim
        critic_blk = (2 * d * d + hd) + 3 * d * self.d_ff_critic + 2 * d
        critic_total = self.n_critic_layers * critic_blk
        energy_head = self.d_energy_head * d
        precond = self.precond_bottleneck * d + d * self.precond_bottleneck + d + self.max_eta_steps
        sync_anchor = (2 * d) * self.anchor_bottleneck + self.anchor_bottleneck * d + d
        bridge = d * d + sync_anchor
        return critic_total + energy_head + precond + bridge

    def expected_param_count(self) -> int:
        return self.to_trapdoor_config().expected_param_count() + self.energy_module_param_count()

    def training_flops_per_token(self, seq_len: int, cycles: int | None = None) -> float:
        """Approximate forward+backward FLOPs/token for `R_warm` proposal + `cycles` inner gradient steps."""
        r_g = self.default_eval_cycles if cycles is None else int(cycles)
        base_td = self.to_trapdoor_config().training_flops_per_token(seq_len, r_burrow=self.r_warm)
        if r_g <= 0:
            return float(base_td)
        d = self.d_model
        critic_params = self.n_critic_layers * (2 * d * d + 3 * d * self.d_ff_critic) + self.d_energy_head * d
        precond_params = 2 * d * self.precond_bottleneck + d * d
        sup_frac = min(1.0, float(self.n_sup_train) / float(max(1, seq_len)))
        # Each inner energy-grad step runs critic forward + backward (3x) + preconditioner; final steps double-backprop
        inner_ops = sup_frac * r_g * (3.0 * critic_params + precond_params + self.n_critic_layers * 0.5 * seq_len * d)
        return float(base_td + 6.0 * inner_ops)


@dataclass(frozen=True)
class Bombardier30TrainConfig(Mantis50ContinuationConfig):
    model: Bombardier30ModelConfig = field(default_factory=Bombardier30ModelConfig)
    runs_dir: str = "runs/bombardier30"
    zero_center_balance_bias: bool = True

    @classmethod
    def resume(cls, path, name):
        return cls._resume(path, name, BOMBARDIER30_ARCH, Bombardier30ModelConfig)
