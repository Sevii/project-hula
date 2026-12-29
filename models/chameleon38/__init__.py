"""Chameleon-38M (`38.27M`) — Continuous-Depth Chebyshev Weight-Manifold Network."""

from models.chameleon38.config import (
    CHAMELEON38_ARCH,
    CHAMELEON38_EXACT_PARAMS,
    Chameleon38ModelConfig,
    Chameleon38TrainConfig,
)
from models.chameleon38.model import (
    ChebMode,
    ChebyshevBurrowBasis,
    Chameleon38Transformer,
)

__all__ = [
    "CHAMELEON38_ARCH",
    "CHAMELEON38_EXACT_PARAMS",
    "ChebMode",
    "ChebyshevBurrowBasis",
    "Chameleon38ModelConfig",
    "Chameleon38TrainConfig",
    "Chameleon38Transformer",
]
