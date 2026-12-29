"""Run the Kestrel-50M 100M pilot, extend it to 1B, or train a fresh 2B model."""

from __future__ import annotations

import argparse
from dataclasses import replace

from models.kestrel50.config import Kestrel50ModelConfig, Kestrel50TrainConfig
from models.kestrel50.model import Kestrel50Transformer
from models.mantis50.cli import parse_pretrain_args
from models.mantis50.training import run_training as run_mantis50_training
from shared.kernels.registry import KernelConfig


def kestrel50_custom_kernels() -> KernelConfig:
    """Blackwell sm_120 custom ops used by Kestrel-50M (both gears share `kestrel_film_swiglu`)."""
    ops = (
        "trapdoor_sinkhorn",
        "trapdoor_mhc_scatter_combine",
        "trapdoor_mhc_mix_writeback",
        "mantis_compare_prep",
        "mantis_compare_writeback",
        "kestrel_film_swiglu",
    )
    return KernelConfig(overrides={op: "custom" for op in ops})


def parse_args(argv=None) -> Kestrel50TrainConfig:
    cfg = parse_pretrain_args(
        argv,
        __doc__,
        Kestrel50TrainConfig,
        Kestrel50ModelConfig,
        model_options={
            "mid_refresh": {
                "action": argparse.BooleanOptionalAction,
                "help": "Refresh both specialist banks once mid-loop at cycle = (C // 2) + 1",
            },
            "decouple_film": {
                "action": argparse.BooleanOptionalAction,
                "help": "Decouple gate-basis and up-basis FiLM mixtures (default: enabled)",
            },
        },
        dense_decode=False,
        continue_from_pilot=Kestrel50TrainConfig.continue_from_pilot,
    )
    if cfg.resume_from is None and cfg.kernels.overrides:
        cfg = replace(cfg, kernels=kestrel50_custom_kernels())
    return cfg


def run_training(cfg: Kestrel50TrainConfig):
    return run_mantis50_training(cfg, Kestrel50Transformer)


if __name__ == "__main__":
    run_training(parse_args())
