"""Kestrel-25M: Once-per-token top-4 specialist FiLM conditioning over L2-resident looped Burrow FFN."""

from models.kestrel25.config import Kestrel25ModelConfig, Kestrel25TrainConfig
from models.kestrel25.model import Kestrel25FFN, Kestrel25Transformer

__all__ = [
    "Kestrel25FFN",
    "Kestrel25ModelConfig",
    "Kestrel25TrainConfig",
    "Kestrel25Transformer",
]
