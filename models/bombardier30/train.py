"""Run the Bombardier-30M 100M pilot, extend it to 1B, or train a fresh 1B/2B model."""

from __future__ import annotations

from dataclasses import replace

from models.bombardier30.config import Bombardier30ModelConfig, Bombardier30TrainConfig
from models.bombardier30.model import Bombardier30Transformer
from models.mantis50.cli import parse_pretrain_args
from models.mantis50.training import run_training as run_mantis50_training
from shared.kernels.registry import KernelConfig


def bombardier30_custom_kernels() -> KernelConfig:
    """Blackwell sm_120 custom ops for Bombardier-30M's Trapdoor-24M proposal generator & Energy-Gradient loop."""
    ops = (
        "trapdoor_sinkhorn",
        "trapdoor_mhc_scatter_combine",
        "trapdoor_mhc_mix_writeback",
        "trapdoor_moe_decode",
        "bombardier_critic_block_sigmas",
        "bombardier_critic_q_norm_rope",
        "bombardier_critic_cross_attn",
        "bombardier_critic_swiglu_scaled",
        "bombardier_precond_gate",
        "bombardier_tangent_sphere_step",
        "bombardier_lane_pool",
        "bombardier_anchor_exit_norm",
        "bombardier_critic_energy_grad_decode",
        "bombardier_riemannian_step_decode",
    )
    return KernelConfig(overrides={op: "custom" for op in ops})


def parse_args(argv=None) -> Bombardier30TrainConfig:
    cfg = parse_pretrain_args(
        argv,
        __doc__,
        Bombardier30TrainConfig,
        Bombardier30ModelConfig,
        model_options={
            "n_sup_train": {
                "type": int,
                "help": "Max active positions per row running inner energy-gradient descent in training (default: 512)",
            },
            "create_graph_steps": {
                "type": int,
                "help": "Number of final inner gradient steps keeping create_graph=True (default: 2)",
            },
            "contrast_loss_coeff": {
                "type": float,
                "help": "Contrastive basin-shaping loss weight (default: 0.20)",
            },
            "monotone_loss_coeff": {
                "type": float,
                "help": "Strict monotone energy descent loss weight (default: 0.05)",
            },
        },
        dense_decode=False,
        continue_from_pilot=Bombardier30TrainConfig.continue_from_pilot,
    )
    if cfg.resume_from is None and cfg.kernels.overrides:
        cfg = replace(cfg, kernels=bombardier30_custom_kernels())
    return cfg


def run_training(cfg: Bombardier30TrainConfig):
    return run_mantis50_training(cfg, Bombardier30Transformer)


if __name__ == "__main__":
    run_training(parse_args())
