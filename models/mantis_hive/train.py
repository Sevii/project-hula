"""Pretrain Mantis-Hive on the audited 100M pilot or fresh 2B schedule."""

import argparse

from models.mantis50.data import HORIZONS
from models.mantis50.training import run_training as run_mantis50_training
from models.mantis_hive.config import (
    MEMORY_MODES,
    MantisHiveModelConfig,
    MantisHiveTrainConfig,
)
from models.mantis_hive.model import MantisHiveTransformer
from shared.kernels.registry import KernelConfig


def custom_kernels():
    ops = (
        "trapdoor_sinkhorn",
        "trapdoor_mhc_scatter_combine",
        "trapdoor_mhc_mix_writeback",
        "trapdoor_moe_decode",
        "mantis_compare_prep",
        "mantis_compare_writeback",
        "mantis_compare_decode",
    )
    return KernelConfig(overrides={op: "custom" for op in ops})


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-name", required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--stage", choices=HORIZONS)
    source.add_argument("--resume-from", help="Trusted raw training checkpoint")
    p.add_argument("--micro-batch-size", type=int, choices=(2, 4))
    p.add_argument(
        "--memory-mode",
        choices=MEMORY_MODES,
        help="Default Hive or a separately trained memory control",
    )
    p.add_argument("--kernels", choices=("torch", "custom"))
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction)
    p.add_argument("--data-dir")
    args = p.parse_args(argv)
    if args.resume_from:
        if any(
            value is not None
            for key, value in vars(args).items()
            if key not in ("resume_from", "run_name")
        ):
            p.error("Resume inherits stage, model, kernels and data settings")
        return MantisHiveTrainConfig.resume(args.resume_from, args.run_name)
    return MantisHiveTrainConfig(
        run_name=args.run_name,
        stage=args.stage,
        model=MantisHiveModelConfig(
            grad_checkpoint_burrow=bool(args.grad_ckpt),
            memory_mode=args.memory_mode or "hive",
        ),
        micro_batch_size=args.micro_batch_size or 4,
        ckpt_every=250 if args.stage == "pilot" else 2000,
        kernels=KernelConfig() if args.kernels == "torch" else custom_kernels(),
        **({"data_dir": args.data_dir} if args.data_dir else {}),
    )


def run_training(cfg: MantisHiveTrainConfig):
    return run_mantis50_training(cfg, MantisHiveTransformer)


if __name__ == "__main__":
    run_training(parse_args())
