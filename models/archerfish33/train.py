"""Run the Archerfish-33M 100M pilot, extend it to 1B, or train a fresh 1B/2B model."""

from __future__ import annotations

from dataclasses import replace

from models.archerfish33.config import Archerfish33ModelConfig, Archerfish33TrainConfig
from models.archerfish33.model import Archerfish33Transformer
from models.mantis50.cli import parse_pretrain_args
from models.mantis50.training import run_training as run_mantis50_training
from shared.kernels.registry import KernelConfig


def archerfish33_custom_kernels() -> KernelConfig:
    """Blackwell sm_120 custom op reused by Archerfish-33M (fused `M <= 8` Micro-MoE decode for B=1 P=8!)."""
    return KernelConfig(overrides={"trapdoor_moe_decode": "custom"})


def parse_args(argv=None) -> Archerfish33TrainConfig:
    cfg = parse_pretrain_args(
        argv,
        __doc__,
        Archerfish33TrainConfig,
        Archerfish33ModelConfig,
        model_options={
            "n_particles": {
                "type": int,
                "help": "Number of competing SMC particles P per token (default: 8)",
            },
            "tau_resample": {
                "type": float,
                "help": "Sequential soft-masking resampling temperature during training (default: 0.75)",
            },
            "wta_loss_coeff": {
                "type": float,
                "help": "Winner-Take-All Diversity Loss weight (default: 0.05)",
            },
            "wta_max_tokens": {
                "type": int,
                "help": "Maximum active tokens scored by 8x WTA diversity loss per microbatch (default: 2048)",
            },
        },
        dense_decode=False,
        continue_from_pilot=Archerfish33TrainConfig.continue_from_pilot,
    )
    if cfg.resume_from is None and cfg.kernels.overrides:
        cfg = replace(cfg, kernels=archerfish33_custom_kernels())
    return cfg


def run_training(cfg: Archerfish33TrainConfig):
    return run_mantis50_training(cfg, Archerfish33Transformer)


if __name__ == "__main__":
    run_training(parse_args())
