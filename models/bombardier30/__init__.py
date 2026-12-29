"""Bombardier-30M (`bombardier30`): Test-Time Contrastive Energy-Gradient Loop."""

from models.bombardier30.config import (
    BOMBARDIER30_ARCH,
    BOMBARDIER30_EXACT_PARAMS,
    Bombardier30ModelConfig,
    Bombardier30TrainConfig,
)
from models.bombardier30.model import (
    Bombardier30Transformer,
    EnergyCritic,
    EnergyCriticBlock,
    GradMode,
    RiemannianPreconditioner,
)

__all__ = [
    "BOMBARDIER30_ARCH",
    "BOMBARDIER30_EXACT_PARAMS",
    "Bombardier30ModelConfig",
    "Bombardier30TrainConfig",
    "Bombardier30Transformer",
    "EnergyCritic",
    "EnergyCriticBlock",
    "GradMode",
    "RiemannianPreconditioner",
]
