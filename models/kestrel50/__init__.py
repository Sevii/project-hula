"""Kestrel-50M (`50.46M`) — Dual-gear post-fetch once-per-token FiLM looped transformer."""

from models.kestrel50.config import (
    KESTREL50_ARCH,
    KESTREL50_EXACT_PARAMS,
    Kestrel50ModelConfig,
    Kestrel50TrainConfig,
)
from models.kestrel50.model import (
    Kestrel50Compare,
    Kestrel50SpecialistBank,
    Kestrel50Transformer,
)

__all__ = [
    "KESTREL50_ARCH",
    "KESTREL50_EXACT_PARAMS",
    "Kestrel50Compare",
    "Kestrel50ModelConfig",
    "Kestrel50SpecialistBank",
    "Kestrel50TrainConfig",
    "Kestrel50Transformer",
]
