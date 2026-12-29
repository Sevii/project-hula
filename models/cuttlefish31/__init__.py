"""Cuttlefish-31M (`31,230,772` params) — Prompt-Compiled Fast-Weight Operator Loop."""

from models.cuttlefish31.config import (
    CUTTLEFISH31_ARCH,
    CUTTLEFISH31_EXACT_PARAMS,
    Cuttlefish31ModelConfig,
    Cuttlefish31TrainConfig,
)
from models.cuttlefish31.model import (
    Cuttlefish31Transformer,
    FastWeightOperatorGear,
    OpMode,
)

__all__ = [
    "CUTTLEFISH31_ARCH",
    "CUTTLEFISH31_EXACT_PARAMS",
    "Cuttlefish31ModelConfig",
    "Cuttlefish31TrainConfig",
    "Cuttlefish31Transformer",
    "FastWeightOperatorGear",
    "OpMode",
]
