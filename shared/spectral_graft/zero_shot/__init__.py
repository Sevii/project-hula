"""Zero-training ('from zero') Step-0 spectral grafting across the Hula model zoo."""

from shared.spectral_graft.zero_shot.core import (
    ZeroShotConfig,
    align_hula_token_positions_causal,
    build_zero_shot_consensus,
    compile_attention_qkv,
    compile_moe_bank,
    compile_swiglu_matrix,
    fit_ridge_auto,
    spherical_kmeans,
)
from shared.spectral_graft.zero_shot.eval_suite import (
    EmpiricalNgramBaseline,
    Step0EvalBundle,
    build_synthetic_induction_battery,
    evaluate_step0_model,
    model_logits,
)

__all__ = [
    "EmpiricalNgramBaseline",
    "Step0EvalBundle",
    "ZeroShotConfig",
    "align_hula_token_positions_causal",
    "build_synthetic_induction_battery",
    "build_zero_shot_consensus",
    "compile_attention_qkv",
    "compile_moe_bank",
    "compile_swiglu_matrix",
    "evaluate_step0_model",
    "fit_ridge_auto",
    "model_logits",
    "spherical_kmeans",
]
