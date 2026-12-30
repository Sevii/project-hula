"""Run the Portia-28M 100M pilot, extend it to 1B, or train a fresh 1B/2B model."""

from __future__ import annotations

from dataclasses import replace

from models.mantis50.cli import parse_pretrain_args
from models.mantis50.training import run_training as run_mantis50_training
from models.portia28.config import Portia28ModelConfig, Portia28TrainConfig
from models.portia28.model import Portia28Transformer
from shared.kernels.registry import KernelConfig


def portia28_custom_kernels() -> KernelConfig:
    """Blackwell sm_120 custom ops for Portia-28M (Trapdoor24 mHC/MoE + Portia W=8 Future-Canvas Gear)."""
    ops = (
        "trapdoor_sinkhorn",
        "trapdoor_mhc_scatter_combine",
        "trapdoor_mhc_mix_writeback",
        "trapdoor_moe_decode",
        "portia_canvas_attn",
        "portia_canvas_norm_diff_cat",
        "portia_lane_pool",
        "portia_mhc_read_norm",
        "portia_q_norm_rope",
        "portia_lane_broadcast_add",
        "portia_swiglu",
    )
    return KernelConfig(overrides={op: "custom" for op in ops})


def parse_args(argv=None) -> Portia28TrainConfig:
    cfg = parse_pretrain_args(
        argv,
        __doc__,
        Portia28TrainConfig,
        Portia28ModelConfig,
        model_options={
            "canvas_width": {
                "type": int,
                "help": "Number of bidirectional future-canvas slots W per block (default: 8)",
            },
            "accept_loss_coeff": {
                "type": float,
                "help": "BCE supervision weight on the calibrated Block Acceptance Gate (default: 0.05)",
            },
        },
        dense_decode=False,
        continue_from_pilot=Portia28TrainConfig.continue_from_pilot,
    )
    if cfg.resume_from is None and cfg.kernels.overrides:
        cfg = replace(cfg, kernels=portia28_custom_kernels())
    return cfg


def run_training(cfg: Portia28TrainConfig):
    return run_mantis50_training(cfg, Portia28Transformer)


if __name__ == "__main__":
    run_training(parse_args())
