"""Firefly-27M (`27,144,888` params) — Kuramoto Phase-Synchronized Unitary Oscillator Loop."""

from models.firefly27.config import (
    FIREFLY27_ARCH,
    FIREFLY27_EXACT_PARAMS,
    Firefly27ModelConfig,
    Firefly27TrainConfig,
)
from models.firefly27.model import (
    Firefly27Transformer,
    KuramotoOscillatorGear,
    PhaseMode,
    PhaseRotatedMemoryLatch,
    apply_nope_phase_rotation,
)

__all__ = [
    "FIREFLY27_ARCH",
    "FIREFLY27_EXACT_PARAMS",
    "Firefly27ModelConfig",
    "Firefly27TrainConfig",
    "Firefly27Transformer",
    "KuramotoOscillatorGear",
    "PhaseMode",
    "PhaseRotatedMemoryLatch",
    "apply_nope_phase_rotation",
]
