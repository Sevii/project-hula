"""Two independently routed gears, both shared across depth."""

from dataclasses import dataclass, field

from models.mantis50.continuation import Mantis50ContinuationConfig
from models.mantis50.model import Mantis50ModelConfig

RAPTOR_ARCH = "mantis_raptor"
MANTIS_RAPTOR_EXACT_PARAMS = 50_068_592


@dataclass
class MantisRaptorModelConfig(Mantis50ModelConfig):
    # Counts are per bank. Gear B has no shared expert.
    n_routed_experts: int = 32

    def __post_init__(self):
        super().__post_init__()
        if self.top_k != 2 or self.n_routed_experts < self.top_k:
            raise ValueError("Raptor requires two selections in each bank")
        if self.n_shared_experts != 1 or self.compare_context_only:
            raise ValueError(
                "Raptor requires one shared A expert and the signed comparison"
            )

    @property
    def arch(self):
        return RAPTOR_ARCH

    def compare_param_count(self):
        return super().compare_param_count() + self.n_routed_experts * self.d_model * (
            2 + 3 * self.d_expert
        )

    def compare_flops_per_token(self):
        active = (
            2 * self.d_model * self.n_routed_experts
            + self.top_k * 3 * self.d_model * self.d_expert
        )
        return super().compare_flops_per_token() + 6 * active


@dataclass(frozen=True)
class MantisRaptorTrainConfig(Mantis50ContinuationConfig):
    model: MantisRaptorModelConfig = field(default_factory=MantisRaptorModelConfig)
    runs_dir: str = "runs/mantis_raptor"

    @classmethod
    def resume(cls, path, name):
        return cls._resume(path, name, RAPTOR_ARCH, MantisRaptorModelConfig)
