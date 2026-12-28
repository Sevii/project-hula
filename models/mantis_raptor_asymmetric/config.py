"""Configuration and exact parameter/FLOP accounting for Mantis-Raptor-Asymmetric."""

from dataclasses import dataclass, field

from models.mantis50.model import Mantis50ModelConfig
from models.mantis_raptor.config import MantisRaptorModelConfig, MantisRaptorTrainConfig

RAPTOR_ASYMMETRIC_ARCH = "mantis_raptor_asymmetric"
MANTIS_RAPTOR_ASYMMETRIC_EXACT_PARAMS = 50_068_592


@dataclass
class MantisRaptorAsymmetricModelConfig(MantisRaptorModelConfig):
    # Gear A bank size is `n_routed_experts`; Gear B bank size is `n_compare_experts`.
    n_routed_experts: int = 48
    n_compare_experts: int = 16
    common_init_seed: int | None = None
    zero_center_balance_bias: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.n_compare_experts < self.top_k:
            raise ValueError(
                f"n_compare_experts={self.n_compare_experts} must be >= top_k={self.top_k}"
            )

    @property
    def arch(self):
        return RAPTOR_ASYMMETRIC_ARCH

    @property
    def total_routed_experts(self) -> int:
        return self.n_routed_experts + self.n_compare_experts

    def compare_param_count(self):
        return Mantis50ModelConfig.compare_param_count(
            self
        ) + self.n_compare_experts * self.d_model * (2 + 3 * self.d_expert)

    def compare_flops_per_token(self):
        active = (
            2 * self.d_model * self.n_compare_experts
            + self.top_k * 3 * self.d_model * self.d_expert
        )
        return Mantis50ModelConfig.compare_flops_per_token(self) + 6 * active


@dataclass(frozen=True)
class MantisRaptorAsymmetricTrainConfig(MantisRaptorTrainConfig):
    model: MantisRaptorAsymmetricModelConfig = field(
        default_factory=MantisRaptorAsymmetricModelConfig
    )
    runs_dir: str = "runs/mantis_raptor_asymmetric"

    @classmethod
    def resume(cls, path, name):
        return cls._resume(
            path, name, RAPTOR_ASYMMETRIC_ARCH, MantisRaptorAsymmetricModelConfig
        )
