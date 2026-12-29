"""Termite-35M (`35.24M`) — 4x4 Toroidal Cellular Automaton with Dark Interior Cells."""

from models.termite35.config import (
    TERMITE35_ARCH,
    TERMITE35_EXACT_PARAMS,
    Termite35ModelConfig,
    Termite35TrainConfig,
)
from models.termite35.model import (
    TorusCellularAutomaton,
    TorusMode,
    Termite35Transformer,
)

__all__ = [
    "TERMITE35_ARCH",
    "TERMITE35_EXACT_PARAMS",
    "Termite35ModelConfig",
    "Termite35TrainConfig",
    "Termite35Transformer",
    "TorusCellularAutomaton",
    "TorusMode",
]
