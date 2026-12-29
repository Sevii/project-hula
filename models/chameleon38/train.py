"""Run the Chameleon-38M 100M pilot, extend it to 1B, or train a fresh 1B/2B model."""

from __future__ import annotations

import argparse
from dataclasses import replace

from models.chameleon38.config import Chameleon38ModelConfig, Chameleon38TrainConfig
from models.chameleon38.model import Chameleon38Transformer
from models.mantis50.cli import parse_pretrain_args
from models.mantis50.training import run_training as run_mantis50_training
from shared.kernels.registry import KernelConfig


def chameleon38_custom_kernels() -> KernelConfig:
    """Blackwell sm_120 custom ops for Chameleon-38M (Chebyshev/mHC/ODE/RoPE/SwiGLU + donor Gear A/B)."""
    ops = (
        "chameleon_cheb_synth",
        "chameleon_mhc_prep",
        "chameleon_lane_combine_rmsnorm",
        "chameleon_qnorm_partial_rope",
        "chameleon_swiglu",
        "chameleon_ode_lerp",
        "chameleon_ortho_loss",
        "trapdoor_sinkhorn",
        "trapdoor_mhc_scatter_combine",
        "trapdoor_mhc_mix_writeback",
        "mantis_compare_prep",
        "mantis_compare_writeback",
        "mantis_compare_decode",
    )
    return KernelConfig(overrides={op: "custom" for op in ops})


def parse_args(argv=None) -> Chameleon38TrainConfig:
    cfg = parse_pretrain_args(
        argv,
        __doc__,
        Chameleon38TrainConfig,
        Chameleon38ModelConfig,
        model_options={
            "n_cheb_bases": {
                "type": int,
                "help": "Number of orthogonal Chebyshev basis blocks K (default: 6)",
            },
            "d_ff_burrow": {
                "type": int,
                "help": "Dense SwiGLU hidden width per virtual Burrow layer (default: 1728)",
            },
            "use_ode_scaling": {
                "action": argparse.BooleanOptionalAction,
                "help": "Apply ODE step scaling dt = min(1.0, ode_ref_depth / L) (default: enabled)",
            },
            "ortho_reg_coeff": {
                "type": float,
                "help": "Basis-orthogonality regularizer weight on W_down_basis (default: 1e-3)",
            },
        },
        dense_decode=True,
        continue_from_pilot=Chameleon38TrainConfig.continue_from_pilot,
    )
    if cfg.resume_from is None and cfg.kernels.overrides:
        cfg = replace(cfg, kernels=chameleon38_custom_kernels())
    return cfg


def run_training(cfg: Chameleon38TrainConfig):
    return run_mantis50_training(cfg, Chameleon38Transformer)


if __name__ == "__main__":
    run_training(parse_args())
