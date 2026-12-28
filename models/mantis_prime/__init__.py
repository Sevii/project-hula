"""Mantis-Prime, the single-router Mantis-50M model."""

from models.mantis_prime.config import (
    MANTIS_PRIME_EXACT_PARAMS,
    MantisPrimeModelConfig,
    MantisPrimeTrainConfig,
)
from models.mantis_prime.model import MantisPrimeTransformer

__all__ = [
    "MANTIS_PRIME_EXACT_PARAMS",
    "MantisPrimeModelConfig",
    "MantisPrimeTrainConfig",
    "MantisPrimeTransformer",
]
