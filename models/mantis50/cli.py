"""Common pretraining CLI and kernel defaults for the 50M Mantis family."""

import argparse

from models.mantis50.data import HORIZONS
from shared.kernels.registry import KernelConfig


def custom_kernels(*, dense_decode=True):
    ops = (
        "trapdoor_sinkhorn",
        "trapdoor_mhc_scatter_combine",
        "trapdoor_mhc_mix_writeback",
        "trapdoor_moe_decode",
        "mantis_compare_prep",
        "mantis_compare_writeback",
    )
    if dense_decode:
        ops += ("mantis_compare_decode",)
    return KernelConfig(overrides={op: "custom" for op in ops})


def parse_pretrain_args(
    argv,
    description,
    train_config,
    model_config,
    *,
    model_options=None,
    dense_decode=True,
    continue_from_pilot=None,
):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--run-name", required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--stage", choices=HORIZONS)
    source.add_argument("--resume-from", help="Trusted raw training checkpoint")
    if continue_from_pilot is not None:
        source.add_argument(
            "--continue-from-pilot", help="Extend a completed raw 100M pilot to 1B total"
        )
    p.add_argument("--micro-batch-size", type=int, choices=(2, 4))
    for key, options in (model_options or {}).items():
        p.add_argument("--" + key.replace("_", "-"), default=None, **options)
    p.add_argument("--kernels", choices=("torch", "custom"))
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction)
    p.add_argument("--data-dir")
    args = p.parse_args(argv)
    if args.stage is None:
        if any(
            value is not None
            for key, value in vars(args).items()
            if key not in ("resume_from", "continue_from_pilot", "run_name")
        ):
            p.error("Resume inherits stage, model, kernels and data settings")
        if args.resume_from is not None:
            return train_config.resume(args.resume_from, args.run_name)
        return continue_from_pilot(args.continue_from_pilot, args.run_name)
    return train_config(
        run_name=args.run_name,
        stage=args.stage,
        model=model_config(
            grad_checkpoint_burrow=bool(args.grad_ckpt),
            **{
                key: vars(args)[key]
                for key in model_options or ()
                if vars(args)[key] is not None
            },
        ),
        micro_batch_size=args.micro_batch_size or 4,
        ckpt_every=250 if args.stage == "pilot" else 2000,
        kernels=KernelConfig()
        if args.kernels == "torch"
        else custom_kernels(dense_decode=dense_decode),
        **({"data_dir": args.data_dir} if args.data_dir else {}),
    )
