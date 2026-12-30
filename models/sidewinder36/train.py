"""Run the Sidewinder-36M 100M pilot, extend it to 1B, or train a fresh 1B/2B model."""

from __future__ import annotations

from dataclasses import replace

from models.mantis50.cli import parse_pretrain_args
from models.mantis50.training import run_training as run_mantis50_training
from models.sidewinder36.config import Sidewinder36ModelConfig, Sidewinder36TrainConfig
from models.sidewinder36.model import Sidewinder36Transformer
from shared.kernels.registry import KernelConfig


def sidewinder36_custom_kernels() -> KernelConfig:
    """Blackwell sm_120 custom ops for Sidewinder-36M (training + M<=4 diagonal wavefront decode)."""
    ops = (
        "trapdoor_moe_decode",
        "sidewinder_rmsnorm",
        "sidewinder_swiglu",
        "sidewinder_swiglu_interleaved",
        "sidewinder_qk_norm_rope",
        "sidewinder_stage_rms_pair_cat",
        "sidewinder_sigmoid_blend",
        "sidewinder_mlp_norm_delta_cat",
        "sidewinder_moe_permute",
        "sidewinder_moe_unpermute_add",
        "sidewinder_dual_ce_kl_loss",
        "sidewinder_wavefront_sync_anchor_decode",
        "sidewinder_wavefront_attn_decode",
        "sidewinder_wavefront_moe_decode",
        "sidewinder_lm_head_argmax_decode",
        "sidewinder_dense_swiglu_decode",
    )
    return KernelConfig(overrides={op: "custom" for op in ops})


def parse_args(argv=None) -> Sidewinder36TrainConfig:
    cfg = parse_pretrain_args(
        argv,
        __doc__,
        Sidewinder36TrainConfig,
        Sidewinder36ModelConfig,
        model_options={
            "loss_w_stage4": {
                "type": float,
                "help": "Primary Stage-4 CE weight (default: 0.75)",
            },
            "loss_w_stage1": {
                "type": float,
                "help": "Auxiliary Stage-1 draft CE weight (default: 0.15)",
            },
            "loss_w_kl": {
                "type": float,
                "help": "Detached forward-KL distillation weight from Stage-4 to Stage-1 (default: 0.10)",
            },
            "kl_temp": {
                "type": float,
                "help": "Temperature T for T^2 * KL(p4.detach() || p1) distillation (default: 2.0)",
            },
        },
        dense_decode=False,
        continue_from_pilot=Sidewinder36TrainConfig.continue_from_pilot,
    )
    if cfg.resume_from is None and cfg.kernels.overrides:
        cfg = replace(cfg, kernels=sidewinder36_custom_kernels())
    return cfg


def run_training(cfg: Sidewinder36TrainConfig):
    return run_mantis50_training(cfg, Sidewinder36Transformer)


if __name__ == "__main__":
    run_training(parse_args())
