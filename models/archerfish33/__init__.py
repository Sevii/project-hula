"""Archerfish-33M (`archerfish33`): Latent SMC Particle Fork-and-Prune Tournament."""

from models.archerfish33.config import (
    ARCHERFISH33_ARCH,
    ARCHERFISH33_EXACT_PARAMS,
    Archerfish33ModelConfig,
    Archerfish33TrainConfig,
)
from models.archerfish33.model import (
    Archerfish33Transformer,
    ParticleFitnessScorer,
    ParticleForkAndRepel,
    SMCMode,
)

__all__ = [
    "ARCHERFISH33_ARCH",
    "ARCHERFISH33_EXACT_PARAMS",
    "Archerfish33ModelConfig",
    "Archerfish33TrainConfig",
    "Archerfish33Transformer",
    "ParticleFitnessScorer",
    "ParticleForkAndRepel",
    "SMCMode",
]
