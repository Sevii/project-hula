"""Mantis-Raptor, the dual-router Mantis-50M variant."""

from models.mantis_raptor.config import (
    MANTIS_RAPTOR_EXACT_PARAMS,
    MantisRaptorModelConfig,
    MantisRaptorTrainConfig,
)
from models.mantis_raptor.model import MantisRaptorTransformer, RaptorRouting, Route

__all__ = [
    "MANTIS_RAPTOR_EXACT_PARAMS",
    "MantisRaptorModelConfig",
    "MantisRaptorTrainConfig",
    "MantisRaptorTransformer",
    "RaptorRouting",
    "Route",
]
