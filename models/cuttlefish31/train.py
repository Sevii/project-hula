"""Run the Cuttlefish-31M 100M pilot, extend it to 1B, or train a fresh 1B/2B model."""

from __future__ import annotations

import argparse
from dataclasses import replace

from models.cuttlefish31.config import Cuttlefish31ModelConfig, Cuttlefish31TrainConfig
from models.cuttlefish31.model import Cuttlefish31Transformer
from models.mantis50.cli import parse_pretrain_args
from models.mantis50.training import run_training as run_mantis50_training
from shared.kernels.registry import KernelConfig


def cuttlefish31_custom_kernels() -> KernelConfig:
    """Blackwell sm_120 custom ops for Cuttlefish-31M (damped Householder/lane ops/SwiGLU + donor Trapdoor24 ops)."""
    ops = (
        "cuttlefish_householder_step",
        "cuttlefish_lane_pool",
        "cuttlefish_lane_scatter_add",
        "cuttlefish_comp_rms_cat",
        "cuttlefish_rms_free",
        "cuttlefish_swiglu",
        "trapdoor_sinkhorn",
        "trapdoor_mhc_scatter_combine",
        "trapdoor_mhc_mix_writeback",
        "trapdoor_moe_decode",
    )
    return KernelConfig(overrides={op: "custom" for op in ops})


def parse_args(argv=None) -> Cuttlefish31TrainConfig:
    cfg = parse_pretrain_args(
        argv,
        __doc__,
        Cuttlefish31TrainConfig,
        Cuttlefish31ModelConfig,
        model_options={
            "n_op_groups": {
                "type": int,
                "help": "Number of fast-weight operator matrix groups (default: 4)",
            },
            "op_dim": {
                "type": int,
                "help": "Side length of each square fast-weight operator matrix (default: 64)",
            },
            "op_rank": {
                "type": int,
                "help": "Number of two-sided damped Householder updates per cycle (default: 2)",
            },
            "d_ff_op": {
                "type": int,
                "help": "Post-Operator SwiGLU hidden width (default: 2048)",
            },
            "checkpoint_gear_b": {
                "action": argparse.BooleanOptionalAction,
                "help": "Checkpoint Gear B fast-weight operator graph every cycle (default: True)",
            },
        },
        dense_decode=False,
        continue_from_pilot=Cuttlefish31TrainConfig.continue_from_pilot,
    )
    if cfg.resume_from is None and cfg.kernels.overrides:
        cfg = replace(cfg, kernels=cuttlefish31_custom_kernels())
    return cfg


def run_training(cfg: Cuttlefish31TrainConfig):
    return run_mantis50_training(cfg, Cuttlefish31Transformer)


if __name__ == "__main__":
    run_training(parse_args())
