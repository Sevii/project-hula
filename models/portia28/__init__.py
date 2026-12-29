"""Portia-28M (`28,247,401` params) — Bidirectional W=8 Future-Canvas Block Looper."""

from models.portia28.config import (
    PORTIA28_ARCH,
    PORTIA28_EXACT_PARAMS,
    Portia28ModelConfig,
    Portia28TrainConfig,
)
from models.portia28.model import (
    CanvasMode,
    FutureCanvasGear,
    Portia28Transformer,
)

__all__ = [
    "PORTIA28_ARCH",
    "PORTIA28_EXACT_PARAMS",
    "Portia28ModelConfig",
    "Portia28TrainConfig",
    "Portia28Transformer",
    "FutureCanvasGear",
    "CanvasMode",
]
