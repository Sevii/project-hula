"""Backward-compatibility shims for legacy `hula.*` imports (code lives in `shared/` and `models/loop30/`)."""

from models.loop30.config import KernelConfig, Loop30ModelConfig, TrainConfig
from models.loop30.model import Loop30KVCache, Loop30Transformer

__all__ = [
    "KernelConfig",
    "Loop30KVCache",
    "Loop30ModelConfig",
    "Loop30Transformer",
    "TrainConfig",
]
