"""Sidewinder-36M (`sidewinder36`): Diagonal Space-Time Wavefront Pipeline + Retro-Splice Rollback."""

from models.sidewinder36.config import (
    SIDEWINDER36_ARCH,
    SIDEWINDER36_EXACT_PARAMS,
    Sidewinder36ModelConfig,
    Sidewinder36TrainConfig,
)
from models.sidewinder36.model import (
    DecodeMode,
    Sidewinder36KVCache,
    Sidewinder36Transformer,
    SidewinderCoda,
    SidewinderCoreBlock,
    Stage1DraftAdapter,
)

__all__ = [
    "DecodeMode",
    "SIDEWINDER36_ARCH",
    "SIDEWINDER36_EXACT_PARAMS",
    "Sidewinder36KVCache",
    "Sidewinder36ModelConfig",
    "Sidewinder36TrainConfig",
    "Sidewinder36Transformer",
    "SidewinderCoda",
    "SidewinderCoreBlock",
    "Stage1DraftAdapter",
]
