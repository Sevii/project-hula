"""Gemma-48M — One pretrained Gemma 4 E2B local block shared across four passes."""

from models.gemma48.config import (
    GEMMA48_COPIED_BLOCK_PARAMS,
    GEMMA48_COPIED_EMBED_PARAMS,
    GEMMA48_COPIED_TOTAL_PARAMS,
    GEMMA48_DONOR_ID,
    GEMMA48_DONOR_LAYER_SCALAR,
    GEMMA48_DONOR_REVISION,
    GEMMA48_EXACT_PARAMS,
    GEMMA48_MATCHED_VOCAB_ROWS,
    Gemma48ModelConfig,
)
from models.gemma48.donor import (
    build_gemma48_arm,
    load_donor_tensors,
    match_hula_gemma_rows,
)
from models.gemma48.model import (
    FRESH_MATRIX_ORDER,
    Gemma4RMSNorm,
    Gemma48Attention,
    Gemma48Block,
    Gemma48KVCache,
    Gemma48MLP,
    Gemma48Transformer,
    init_fresh_weights,
)

__all__ = [
    "FRESH_MATRIX_ORDER",
    "GEMMA48_COPIED_BLOCK_PARAMS",
    "GEMMA48_COPIED_EMBED_PARAMS",
    "GEMMA48_COPIED_TOTAL_PARAMS",
    "GEMMA48_DONOR_ID",
    "GEMMA48_DONOR_LAYER_SCALAR",
    "GEMMA48_DONOR_REVISION",
    "GEMMA48_EXACT_PARAMS",
    "GEMMA48_MATCHED_VOCAB_ROWS",
    "Gemma4RMSNorm",
    "Gemma48Attention",
    "Gemma48Block",
    "Gemma48KVCache",
    "Gemma48MLP",
    "Gemma48ModelConfig",
    "Gemma48Transformer",
    "build_gemma48_arm",
    "init_fresh_weights",
    "load_donor_tensors",
    "match_hula_gemma_rows",
]
