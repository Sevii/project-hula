"""Run the Weaver-29M 100M pilot, extend it to 1B, or train a fresh 1B/2B model."""

from __future__ import annotations

import argparse
from dataclasses import replace

from models.mantis50.cli import parse_pretrain_args
from models.mantis50.training import run_training as run_mantis50_training
from models.weaver29.config import Weaver29ModelConfig, Weaver29TrainConfig
from models.weaver29.model import Weaver29Transformer
from shared.kernels.registry import KernelConfig


def weaver29_custom_kernels() -> KernelConfig:
    """Blackwell sm_120 custom ops reused by Weaver-29M (Trapdoor24 mHC + Micro-MoE decode)."""
    ops = (
        "trapdoor_sinkhorn",
        "trapdoor_mhc_scatter_combine",
        "trapdoor_mhc_mix_writeback",
        "trapdoor_moe_decode",
    )
    return KernelConfig(overrides={op: "custom" for op in ops})


def parse_args(argv=None) -> Weaver29TrainConfig:
    cfg = parse_pretrain_args(
        argv,
        __doc__,
        Weaver29TrainConfig,
        Weaver29ModelConfig,
        model_options={
            "n_fsq_groups": {
                "type": int,
                "help": "Number of discrete 4-level FSQ opcode groups per cycle (default: 8)",
            },
            "d_ff_sym": {
                "type": int,
                "help": "Symbolic-continuous SwiGLU width in Gear B (default: 1920)",
            },
            "use_ctc_bridge": {
                "action": argparse.BooleanOptionalAction,
                "help": "Attach Stage-2 X-Ray CTC alignment bridge W_ctc_bridge (default: False in pretraining)",
            },
        },
        dense_decode=False,
        continue_from_pilot=Weaver29TrainConfig.continue_from_pilot,
    )
    if cfg.resume_from is None and cfg.kernels.overrides:
        cfg = replace(cfg, kernels=weaver29_custom_kernels())
    return cfg


def run_training(cfg: Weaver29TrainConfig):
    return run_mantis50_training(cfg, Weaver29Transformer)


if __name__ == "__main__":
    run_training(parse_args())
