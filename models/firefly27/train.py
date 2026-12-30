"""Run the Firefly-27M 100M pilot, extend it to 1B, or train a fresh 1B/2B model."""

from __future__ import annotations

from dataclasses import replace

from models.firefly27.config import Firefly27ModelConfig, Firefly27TrainConfig
from models.firefly27.model import Firefly27Transformer
from models.mantis50.cli import parse_pretrain_args
from models.mantis50.training import run_training as run_mantis50_training
from shared.kernels.registry import KernelConfig


def firefly27_custom_kernels() -> KernelConfig:
    """Blackwell sm_120 custom ops for Firefly-27M (Kuramoto/NoPE/mHC/SwiGLU + donor Trapdoor24 ops)."""
    ops = (
        "firefly_kuramoto_step",
        "firefly_unitary_rot_add",
        "firefly_qnorm_rope_phase",
        "firefly_theta_sin_mean",
        "firefly_rms_free",
        "firefly_mhc_prep",
        "firefly_lane_combine_rmsnorm",
        "firefly_swiglu",
        "trapdoor_sinkhorn",
        "trapdoor_mhc_scatter_combine",
        "trapdoor_mhc_mix_writeback",
        "trapdoor_moe_decode",
    )
    return KernelConfig(overrides={op: "custom" for op in ops})


def parse_args(argv=None) -> Firefly27TrainConfig:
    cfg = parse_pretrain_args(
        argv,
        __doc__,
        Firefly27TrainConfig,
        Firefly27ModelConfig,
        model_options={
            "kuramoto_rank": {
                "type": int,
                "help": "Rank R of all-to-all Kuramoto oscillator coupling (default: 32)",
            },
            "d_ff_phase": {
                "type": int,
                "help": "Phase-Gated SwiGLU hidden width per lane (default: 1024)",
            },
        },
        dense_decode=False,
        continue_from_pilot=Firefly27TrainConfig.continue_from_pilot,
    )
    if cfg.resume_from is None and cfg.kernels.overrides:
        cfg = replace(cfg, kernels=firefly27_custom_kernels())
    return cfg


def run_training(cfg: Firefly27TrainConfig):
    return run_mantis50_training(cfg, Firefly27Transformer)


if __name__ == "__main__":
    run_training(parse_args())
