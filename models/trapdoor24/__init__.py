"""Trapdoor Spider (`trapdoor24` / TrapdoorSpider-24M): 2-Stage Deep-Burrow Looped Micro-MoE."""

from models.trapdoor24.config import (
    TRAPDOOR24_CTRL_1PASS_PARAMS,
    TRAPDOOR24_CTRL_SINGLE_LANE_PARAMS,
    TRAPDOOR24_EXACT_PARAMS,
    Trapdoor24ModelConfig,
    Trapdoor24TrainConfig,
)
from models.trapdoor24.model import Trapdoor24KVCache, Trapdoor24Transformer

__all__ = [
    "TRAPDOOR24_EXACT_PARAMS",
    "TRAPDOOR24_CTRL_SINGLE_LANE_PARAMS",
    "TRAPDOOR24_CTRL_1PASS_PARAMS",
    "Trapdoor24ModelConfig",
    "Trapdoor24TrainConfig",
    "Trapdoor24Transformer",
    "Trapdoor24KVCache",
]
