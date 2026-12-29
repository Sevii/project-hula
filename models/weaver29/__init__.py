"""Weaver-29M (`28.34M` pretrain / `28.61M` w/ CTC bridge) — Snap-to-Grid FSQ Discrete Micro-Opcode Loop."""

from models.weaver29.config import (
    WEAVER29_ARCH,
    WEAVER29_CTC_EXACT_PARAMS,
    WEAVER29_EXACT_PARAMS,
    Weaver29ModelConfig,
    Weaver29TrainConfig,
)
from models.weaver29.model import (
    FSQMode,
    FSQOpcodeTapeGear,
    Weaver29Transformer,
)

__all__ = [
    "FSQMode",
    "FSQOpcodeTapeGear",
    "WEAVER29_ARCH",
    "WEAVER29_CTC_EXACT_PARAMS",
    "WEAVER29_EXACT_PARAMS",
    "Weaver29ModelConfig",
    "Weaver29TrainConfig",
    "Weaver29Transformer",
]
