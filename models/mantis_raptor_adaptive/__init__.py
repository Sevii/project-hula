"""Mantis-Raptor-Adaptive: 3-class early-exit depth controller on frozen Raptor weights."""

from models.mantis_raptor_adaptive.config import (
    CONTROLLER_TYPES,
    MANTIS_RAPTOR_ADAPTIVE_LINEAR_PARAMS,
    MANTIS_RAPTOR_ADAPTIVE_MLP_PARAMS,
    RAPTOR_ADAPTIVE_ARCH,
    ControllerType,
    MantisRaptorAdaptiveModelConfig,
)
from models.mantis_raptor_adaptive.fit import (
    backbone_digest,
    extract_cycle6_features_and_exits,
    fit_adaptive_controller,
    oracle_audit,
    stage2_multitoken_labels,
    sweep_threshold_and_lambda,
)
from models.mantis_raptor_adaptive.model import (
    ADAPTIVE_MODES,
    AdaptiveDepthController,
    AdaptiveMode,
    MantisRaptorAdaptiveTransformer,
    load_from_raptor_donor,
)

__all__ = [
    "ADAPTIVE_MODES",
    "CONTROLLER_TYPES",
    "MANTIS_RAPTOR_ADAPTIVE_LINEAR_PARAMS",
    "MANTIS_RAPTOR_ADAPTIVE_MLP_PARAMS",
    "RAPTOR_ADAPTIVE_ARCH",
    "AdaptiveDepthController",
    "AdaptiveMode",
    "ControllerType",
    "MantisRaptorAdaptiveModelConfig",
    "MantisRaptorAdaptiveTransformer",
    "backbone_digest",
    "extract_cycle6_features_and_exits",
    "fit_adaptive_controller",
    "load_from_raptor_donor",
    "oracle_audit",
    "stage2_multitoken_labels",
    "sweep_threshold_and_lambda",
]
