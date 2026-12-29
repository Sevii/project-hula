"""Scorpion-32M (`32,191,977` params) — Adversarial Thesis-Antithesis ("Devil's Advocate") Loop."""

from models.scorpion32.config import (
    SCORPION32_ARCH,
    SCORPION32_EXACT_PARAMS,
    Scorpion32ModelConfig,
    Scorpion32TrainConfig,
)
from models.scorpion32.model import (
    RefereeReconciliationGate,
    Scorpion32Transformer,
    SkepticBranch,
    SkepticMode,
)

__all__ = [
    "SCORPION32_ARCH",
    "SCORPION32_EXACT_PARAMS",
    "Scorpion32ModelConfig",
    "Scorpion32TrainConfig",
    "Scorpion32Transformer",
    "SkepticBranch",
    "RefereeReconciliationGate",
    "SkepticMode",
]
