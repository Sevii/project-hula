"""Run the PistolShrimp-26M 100M pilot, extend it to 1B, or train a fresh 1B/2B model."""

from __future__ import annotations

from dataclasses import replace

from models.mantis50.cli import parse_pretrain_args
from models.mantis50.training import run_training as run_mantis50_training
from models.pistolshrimp26.config import PistolShrimp26ModelConfig, PistolShrimp26TrainConfig
from models.pistolshrimp26.model import PistolShrimp26Transformer
from shared.kernels.registry import KernelConfig


def pistolshrimp26_custom_kernels() -> KernelConfig:
    """Blackwell sm_120 custom ops for PistolShrimp-26M (32-Piston Loop + Small-Batch MoE + Stage-3 World Cross-Attn)."""
    ops = (
        "trapdoor_moe_decode",
        "pistol_rms_pair_cat",
        "pistol_sigmoid_blend",
        "pistol_piston_self_attn",
        "pistol_q_norm_xattn",
        "pistol_world_cross_attn",
        "pistol_swiglu",
        "pistol_small_moe",
    )
    return KernelConfig(overrides={op: "custom" for op in ops})


def parse_args(argv=None) -> PistolShrimp26TrainConfig:
    cfg = parse_pretrain_args(
        argv,
        __doc__,
        PistolShrimp26TrainConfig,
        PistolShrimp26ModelConfig,
        model_options={
            "n_pistons": {
                "type": int,
                "help": "Number of World Pistons compressed at prefill (default: 32)",
            },
            "chunk_size": {
                "type": int,
                "help": "Plain-stream causal piston fold chunk size in tokens (default: 256)",
            },
            "local_window": {
                "type": int,
                "help": "Stage-3 local sliding causal self-attention window in tokens (default: 128)",
            },
            "stage1_aux_loss_coeff": {
                "type": float,
                "help": "Zero-extra-param Stage-1 auxiliary LM cross-entropy weight (default: 0.10)",
            },
        },
        dense_decode=False,
        continue_from_pilot=PistolShrimp26TrainConfig.continue_from_pilot,
    )
    if cfg.resume_from is None and cfg.kernels.overrides:
        cfg = replace(cfg, kernels=pistolshrimp26_custom_kernels())
    return cfg


def run_training(cfg: PistolShrimp26TrainConfig):
    return run_mantis50_training(cfg, PistolShrimp26Transformer)


if __name__ == "__main__":
    run_training(parse_args())
