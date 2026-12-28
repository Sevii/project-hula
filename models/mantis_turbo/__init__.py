"""Mantis-Turbo (`25.65M`) — Two-Gear Alternating A/B Looped Micro-MoE Transformer."""

from models.mantis_turbo.config import (
    MANTIS_TURBO_EXACT_PARAMS,
    MantisTurboDepthSchedule,
    MantisTurboModelConfig,
    MantisTurboTrainConfig,
)
from models.mantis_turbo.model import CompareLanes, GearMode, MantisTurboTransformer

__all__ = [
    "MANTIS_TURBO_EXACT_PARAMS",
    "GearMode",
    "CompareLanes",
    "MantisTurboDepthSchedule",
    "MantisTurboModelConfig",
    "MantisTurboTrainConfig",
    "MantisTurboTransformer",
]
