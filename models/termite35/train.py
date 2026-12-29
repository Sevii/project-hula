"""Run the Termite-35M 100M pilot, extend it to 1B, or train a fresh 1B/2B model."""

from __future__ import annotations

from dataclasses import replace

from models.mantis50.cli import parse_pretrain_args
from models.mantis50.training import run_training as run_mantis50_training
from models.termite35.config import Termite35ModelConfig, Termite35TrainConfig
from models.termite35.model import Termite35Transformer
from shared.kernels.registry import KernelConfig


def termite35_custom_kernels() -> KernelConfig:
    """Blackwell (sm_120) fused CUDA kernels for Termite-35M torus wave and 16-cell SwiGLU specialists."""
    return KernelConfig(
        overrides={
            "termite_torus_wave": "custom",
            "termite_cell_ffn": "custom",
        }
    )


def parse_args(argv=None) -> Termite35TrainConfig:
    cfg = parse_pretrain_args(
        argv,
        __doc__,
        Termite35TrainConfig,
        Termite35ModelConfig,
        model_options={
            "d_cell": {
                "type": int,
                "help": "Per-cell hidden dimension on the 4x4 torus (default: 128)",
            },
            "comm_rank": {
                "type": int,
                "help": "Rank per torus direction N/S/E/W (default: 32; 4*comm_rank == d_cell)",
            },
            "d_ff_cell": {
                "type": int,
                "help": "SwiGLU hidden width per cell-pinned specialist (default: 1152)",
            },
            "torus_layout": {
                "choices": ("half_rows", "deep_interior"),
                "help": "Sensory/dark torus cell layout: half_rows (baseline, 1-hop) or deep_interior (2-hop)",
            },
        },
        dense_decode=False,
        continue_from_pilot=Termite35TrainConfig.continue_from_pilot,
    )
    if cfg.resume_from is None and cfg.kernels.overrides:
        cfg = replace(cfg, kernels=termite35_custom_kernels())
    return cfg


def run_training(cfg: Termite35TrainConfig):
    return run_mantis50_training(cfg, Termite35Transformer)


if __name__ == "__main__":
    run_training(parse_args())
