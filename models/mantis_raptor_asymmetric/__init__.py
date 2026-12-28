"""Mantis-Raptor-Asymmetric: redistributes 64 routed experts across Gear A and Gear B."""

from models.mantis_raptor_asymmetric.config import (
    MANTIS_RAPTOR_ASYMMETRIC_EXACT_PARAMS,
    RAPTOR_ASYMMETRIC_ARCH,
    MantisRaptorAsymmetricModelConfig,
    MantisRaptorAsymmetricTrainConfig,
)
from models.mantis_raptor_asymmetric.model import (
    AsymmetricRoutedCompare,
    MantisRaptorAsymmetricTransformer,
)

__all__ = [
    "MANTIS_RAPTOR_ASYMMETRIC_EXACT_PARAMS",
    "RAPTOR_ASYMMETRIC_ARCH",
    "AsymmetricRoutedCompare",
    "MantisRaptorAsymmetricModelConfig",
    "MantisRaptorAsymmetricTrainConfig",
    "MantisRaptorAsymmetricTransformer",
]
