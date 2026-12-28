"""Configuration and exact parameter accounting for Mantis-Raptor-Adaptive."""

from dataclasses import dataclass
from typing import Literal, get_args

from models.mantis_raptor.config import MantisRaptorModelConfig

RAPTOR_ADAPTIVE_ARCH = "mantis_raptor_adaptive"
ControllerType = Literal["linear", "mlp", "scalar"]
CONTROLLER_TYPES: tuple[ControllerType, ...] = get_args(ControllerType)

# Frozen Raptor (50,068,592) + controller on (512 + 4 static + 5 dynamical = 521) features.
MANTIS_RAPTOR_ADAPTIVE_LINEAR_PARAMS = 50_070_158  # +1,566 (521 -> 3)
MANTIS_RAPTOR_ADAPTIVE_MLP_PARAMS = 50_085_395  # +16,803 (521 -> 32 -> 3)

N_ADAPTIVE_SCALAR_FEATURES = 9


@dataclass
class MantisRaptorAdaptiveModelConfig(MantisRaptorModelConfig):
    controller_type: ControllerType = "mlp"
    controller_hidden: int = 32
    shallow_cycles: int = 6
    deep_cycles: int = 9
    exit_threshold: float = 0.0
    risk_lambda: float = 1.0
    adaptive_enabled: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.controller_type not in CONTROLLER_TYPES:
            raise ValueError(
                f"Unknown controller_type={self.controller_type!r}; expected {CONTROLLER_TYPES}"
            )
        if self.controller_hidden < 1:
            raise ValueError("controller_hidden must be positive")
        if self.shallow_cycles < 2 or self.deep_cycles <= self.shallow_cycles:
            raise ValueError(
                f"Require 2 <= shallow_cycles ({self.shallow_cycles}) < deep_cycles ({self.deep_cycles})"
            )
        if self.risk_lambda < 0.0:
            raise ValueError("risk_lambda must be nonnegative")

    @property
    def arch(self):
        return RAPTOR_ADAPTIVE_ARCH

    @property
    def controller_in_dim(self) -> int:
        return self.d_model + N_ADAPTIVE_SCALAR_FEATURES

    def controller_param_count(self) -> int:
        in_d = self.controller_in_dim
        if self.controller_type == "scalar":
            return in_d + 1
        if self.controller_type == "linear":
            return in_d * 3 + 3
        h = self.controller_hidden
        return (in_d * h + h) + (h * 3 + 3)

    def expected_param_count(self):
        return super().expected_param_count() + self.controller_param_count()
