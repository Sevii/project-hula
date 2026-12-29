"""PistolShrimp-26M (`pistolshrimp26`): Inverted Trapdoor 32-Piston World-Model Prefill Loop."""

from models.pistolshrimp26.config import (
    PISTOLSHRIMP26_ARCH,
    PISTOLSHRIMP26_EXACT_PARAMS,
    PistolShrimp26ModelConfig,
    PistolShrimp26TrainConfig,
)
from models.pistolshrimp26.model import (
    FastAnswerDecoder,
    PistonInitCrossAttn,
    PistonLoopCore,
    PistonMode,
    PistolShrimp26KVCache,
    PistolShrimp26Transformer,
)

__all__ = [
    "FastAnswerDecoder",
    "PISTOLSHRIMP26_ARCH",
    "PISTOLSHRIMP26_EXACT_PARAMS",
    "PistonInitCrossAttn",
    "PistonLoopCore",
    "PistonMode",
    "PistolShrimp26KVCache",
    "PistolShrimp26ModelConfig",
    "PistolShrimp26TrainConfig",
    "PistolShrimp26Transformer",
]
