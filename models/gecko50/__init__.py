"""Gecko-50M (Loop-50): 49.16M-parameter depth-recurrent transformer (1 stem + 6 shared core x 1..2 passes + 1 output)."""

from models.gecko50.config import GECKO50_EXACT_PARAMS, Gecko50ModelConfig, Gecko50TrainConfig
from models.gecko50.model import Gecko50KVCache, Gecko50Transformer

__all__ = [
    "GECKO50_EXACT_PARAMS",
    "Gecko50KVCache",
    "Gecko50ModelConfig",
    "Gecko50TrainConfig",
    "Gecko50Transformer",
]
