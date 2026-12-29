"""Common pretraining CLI and kernel defaults for the 50M Mantis family."""

import argparse

from models.mantis50.data import HORIZONS
from models.mantis50.nextgen_data import NEXTGEN_RECIPE, NEXTGEN_ROOT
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
        source.add_argument(
            "--continue-from-pre-growth",
            help="Branch a 1B or 2B continuation from a pilot's ckpt_pre_growth.pt",
        )
        if hasattr(train_config, "continue_from_1b_stable"):
            source.add_argument(
                "--continue-from-1b-stable",
                help="Branch a 2B continuation from a fresh 1B run's 800M ckpt_stable.pt",
            )
    p.add_argument(
        "--target-stage",
        choices=("continue_1b", "full"),
        default=None,
        help="Target horizon when using --continue-from-pre-growth",
    )
    p.add_argument("--micro-batch-size", type=int, choices=(1, 2, 4))
    for key, options in (model_options or {}).items():
        p.add_argument("--" + key.replace("_", "-"), default=None, **options)
    p.add_argument("--kernels", choices=("torch", "custom"))
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction)
    p.add_argument("--ckpt-c12-only", action=argparse.BooleanOptionalAction)
    p.add_argument("--retry-nonfinite", action=argparse.BooleanOptionalAction)
    p.add_argument("--pretrain-v2", action="store_true", help="Enable pretrain_v2 schedule, balancer, EMA and 16GB safety defaults")
    p.add_argument("--depth-schedule-mode", choices=("ordered", "shuffled", "progressive"))
    p.add_argument("--load-balance-warmup-eta", type=float)
    p.add_argument("--zero-center-balance-bias", action=argparse.BooleanOptionalAction)
    p.add_argument("--horizon-scaled-ema", action=argparse.BooleanOptionalAction)
    p.add_argument("--save-pre-growth-ckpt", action=argparse.BooleanOptionalAction)
    p.add_argument("--mask-all-eos-transitions", action=argparse.BooleanOptionalAction)
    p.add_argument("--data-recipe", choices=("mantis50_v1", NEXTGEN_RECIPE), default=None)
    p.add_argument("--data-dir")
    args = p.parse_args(argv)
    if args.stage is None:
        allowed = (
            "resume_from",
            "continue_from_pilot",
            "continue_from_pre_growth",
            "continue_from_1b_stable",
            "target_stage",
            "run_name",
        )
        if any(
            value not in (None, False)
            for key, value in vars(args).items()
            if key not in allowed
        ):
            p.error("Resume inherits stage, model, kernels and data settings")
        if args.resume_from is not None:
            return train_config.resume(args.resume_from, args.run_name)
        if getattr(args, "continue_from_1b_stable", None) is not None:
            return train_config.continue_from_1b_stable(
                args.continue_from_1b_stable, args.run_name
            )
        if getattr(args, "continue_from_pre_growth", None) is not None:
            return train_config.continue_from_pre_growth(
                args.continue_from_pre_growth,
                args.run_name,
                target_stage=args.target_stage or "continue_1b",
            )
        return continue_from_pilot(args.continue_from_pilot, args.run_name)

    v2 = bool(args.pretrain_v2)
    extra = {}
    if v2 or args.depth_schedule_mode is not None:
        extra["depth_schedule_mode"] = args.depth_schedule_mode or "progressive"
    if v2 or args.load_balance_warmup_eta is not None:
        extra["load_balance_warmup_eta"] = (
            5e-3 if args.load_balance_warmup_eta is None else args.load_balance_warmup_eta
        )
    if v2 or args.zero_center_balance_bias is not None:
        extra["zero_center_balance_bias"] = (
            True if args.zero_center_balance_bias is None else bool(args.zero_center_balance_bias)
        )
    if v2 or args.horizon_scaled_ema is not None:
        extra["horizon_scaled_ema"] = (
            True if args.horizon_scaled_ema is None else bool(args.horizon_scaled_ema)
        )
    if v2 or args.ckpt_c12_only is not None:
        extra["ckpt_c12_only"] = (
            True if args.ckpt_c12_only is None else bool(args.ckpt_c12_only)
        )
    if v2 or args.save_pre_growth_ckpt is not None:
        extra["save_pre_growth_ckpt"] = (
            True if args.save_pre_growth_ckpt is None else bool(args.save_pre_growth_ckpt)
        )
    if v2 or args.mask_all_eos_transitions is not None:
        extra["mask_all_eos_transitions"] = (
            True if args.mask_all_eos_transitions is None else bool(args.mask_all_eos_transitions)
        )
    if v2 or args.retry_nonfinite is not None:
        extra["retry_nonfinite"] = (
            True if args.retry_nonfinite is None else bool(args.retry_nonfinite)
        )

    if args.data_recipe is not None:
        extra["data_recipe"] = args.data_recipe
        if args.data_recipe == NEXTGEN_RECIPE:
            if args.data_dir is None:
                extra["data_dir"] = NEXTGEN_ROOT
            if args.mask_all_eos_transitions is None:
                extra["mask_all_eos_transitions"] = True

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
        ckpt_every=250 if args.stage == "pilot" else (1000 if args.stage == "1b" else 2000),
        kernels=KernelConfig()
        if args.kernels == "torch"
        else custom_kernels(dense_decode=dense_decode),
        **({"data_dir": args.data_dir} if args.data_dir else {}),
        **extra,
    )
