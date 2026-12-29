"""Run the Scorpion-32M 100M pilot, extend it to 1B, or train a fresh 1B/2B model."""

from __future__ import annotations

from dataclasses import replace

from models.mantis50.cli import parse_pretrain_args
from models.mantis50.training import run_training as run_mantis50_training
from models.scorpion32.config import Scorpion32ModelConfig, Scorpion32TrainConfig
from models.scorpion32.model import Scorpion32Transformer
from shared.kernels.registry import KernelConfig


def scorpion32_custom_kernels() -> KernelConfig:
    """Blackwell sm_120 custom ops reused by Scorpion-32M (Trapdoor24 mHC + Thesis Micro-MoE decode)."""
    ops = (
        "trapdoor_sinkhorn",
        "trapdoor_mhc_scatter_combine",
        "trapdoor_mhc_mix_writeback",
        "trapdoor_moe_decode",
    )
    return KernelConfig(overrides={op: "custom" for op in ops})


def parse_args(argv=None) -> Scorpion32TrainConfig:
    cfg = parse_pretrain_args(
        argv,
        __doc__,
        Scorpion32TrainConfig,
        Scorpion32ModelConfig,
        model_options={
            "conflict_loss_coeff": {
                "type": float,
                "help": "Conflict-detection BCE weight on role==2 answer tokens (default: 0.05)",
            },
            "edit_span_loss_coeff": {
                "type": float,
                "help": "Answer-only Skeptic edit-span attention loss weight on twin domains (default: 0.05)",
            },
        },
        dense_decode=False,
        continue_from_pilot=Scorpion32TrainConfig.continue_from_pilot,
    )
    if cfg.resume_from is None and cfg.kernels.overrides:
        cfg = replace(cfg, kernels=scorpion32_custom_kernels())
    return cfg


def run_training(cfg: Scorpion32TrainConfig):
    return run_mantis50_training(cfg, Scorpion32Transformer)


if __name__ == "__main__":
    run_training(parse_args())
