"""Run the Nautilus-24M 100M pilot, extend it to 1B, or train a fresh 1B/2B model."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace

from models.mantis50.cli import parse_pretrain_args
from models.mantis50.training import run_training as run_mantis50_training
from models.nautilus24.config import Nautilus24ModelConfig, Nautilus24TrainConfig
from models.nautilus24.model import Nautilus24Transformer
from shared.kernels.registry import KernelConfig


def nautilus24_custom_kernels() -> KernelConfig:
    """Blackwell sm_120 custom ops for Nautilus-24M (dual-stack pushdown, d_expert=240 MoE decode, Q-RoPE, anchor)."""
    ops = (
        "nautilus_stack_read_top",
        "nautilus_stack_update",
        "nautilus_moe_decode",
        "nautilus_qnorm_partial_rope_pack",
        "nautilus_dual_rms_cat",
        "nautilus_convex_anchor_blend",
        "nautilus_rms_free",
    )
    return KernelConfig(overrides={op: "custom" for op in ops})


def parse_args(argv=None) -> Nautilus24TrainConfig:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    resume_cd_override: bool | None = None
    if "--resume-from" in raw_argv and (
        "--no-cooldown-ste-ops" in raw_argv or "--cooldown-ste-ops" in raw_argv
    ):
        filtered: list[str] = []
        for tok in raw_argv:
            if tok == "--no-cooldown-ste-ops":
                resume_cd_override = False
            elif tok == "--cooldown-ste-ops":
                resume_cd_override = True
            else:
                filtered.append(tok)
        raw_argv = filtered

    cfg = parse_pretrain_args(
        raw_argv,
        __doc__,
        Nautilus24TrainConfig,
        Nautilus24ModelConfig,
        model_options={
            "stack_depth": {
                "type": int,
                "help": "Number of chambers D per stack (default: 12)",
            },
            "op_tau_start": {
                "type": float,
                "help": "Initial pushdown op temperature at step 0 (default: 1.0)",
            },
            "op_tau_end": {
                "type": float,
                "help": "Final pushdown op temperature at stable_end_tokens (default: 0.25)",
            },
            "ste_ops": {
                "action": argparse.BooleanOptionalAction,
                "help": "Use Straight-Through discrete one-hot pushdown ops throughout training (default: False)",
            },
            "cooldown_ste_ops": {
                "action": argparse.BooleanOptionalAction,
                "help": "Opt-in Straight-Through discrete one-hot pushdown ops during cooldown (default: False)",
            },
        },
        dense_decode=False,
        continue_from_pilot=Nautilus24TrainConfig.continue_from_pilot,
    )
    if resume_cd_override is not None:
        cfg = Nautilus24TrainConfig.resume(
            cfg.resume_from, cfg.run_name, cooldown_ste_ops=resume_cd_override
        )
    if cfg.resume_from is None and cfg.kernels.overrides:
        cfg = replace(cfg, kernels=nautilus24_custom_kernels())
    return cfg


def run_training(cfg: Nautilus24TrainConfig):
    return run_mantis50_training(cfg, Nautilus24Transformer)


if __name__ == "__main__":
    run_training(parse_args())
