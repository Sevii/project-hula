"""Shrew-16M (RouteLoop-16M): 16.62M-parameter tiny heavily-looped micro-MoE transformer."""

from models.shrew16.config import (
    SHREW16_CTRL_DENSE_1PASS_PARAMS,
    SHREW16_CTRL_DENSE_LOOP_PARAMS,
    SHREW16_EXACT_PARAMS,
    Shrew16ModelConfig,
    Shrew16TrainConfig,
)
from models.shrew16.model import (
    ConvexAnchorGate,
    MicroMoEFFN,
    Shrew16KVCache,
    Shrew16Transformer,
)

__all__ = [
    "SHREW16_CTRL_DENSE_1PASS_PARAMS",
    "SHREW16_CTRL_DENSE_LOOP_PARAMS",
    "SHREW16_EXACT_PARAMS",
    "ConvexAnchorGate",
    "MicroMoEFFN",
    "Shrew16KVCache",
    "Shrew16ModelConfig",
    "Shrew16TrainConfig",
    "Shrew16Transformer",
]
