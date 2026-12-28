"""Run a bounded 93-step warmup audit on Raptor under pretrain_v2 balancing and verify no collapse."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from models.kestrel25.data import training_loader
from models.mantis50.data import check_manifest, next_batch
from models.mantis50.training import build_optimizer, train_step
from models.mantis_raptor.model import MantisRaptorTransformer
from models.mantis_raptor.train import parse_args
from models.mantis_turbo.train import _build_role_weights


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=93)
    parser.add_argument("--max-rel-load-after-30", type=float, default=4.0)
    parser.add_argument("--pretrain-v2", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Warmup check requires CUDA BF16")

    cli_args = ["--stage", "pilot", "--run-name", "raptor_v2_warmup_check"]
    if args.pretrain_v2:
        cli_args.append("--pretrain-v2")
    cfg = parse_args(cli_args)
    check_manifest(cfg)

    torch.manual_seed(cfg.seed)
    loader = training_loader(cfg, _build_role_weights(cfg))
    schedule = cfg.build_depth_schedule()
    model = MantisRaptorTransformer(cfg.model, cfg.kernels).cuda()
    opt = build_optimizer(cfg, model)

    seen = 0
    steps = []
    for step in range(1, args.steps + 1):
        batch = next_batch(cfg, loader, seen, "cuda")
        cycles = schedule.next_depth()
        metrics = train_step(cfg, model, opt, batch, seen, cycles, retry_nonfinite=cfg.retry_nonfinite)
        steps.append({"step": step, "start_position": seen, **metrics})
        seen += cfg.current_batch_tokens(seen)

    post30 = [s for s in steps if s["step"] > 30]
    max_dead_a = max((s["a_inactive_experts"] for s in post30), default=0)
    max_dead_b = max((s["b_inactive_experts"] for s in post30), default=0)
    max_rel = max((s["rel_load_max"] for s in post30), default=0.0)
    passed = (
        max_dead_a == 0
        and max_dead_b == 0
        and max_rel < args.max_rel_load_after_30
    )

    report = {
        "arch": model.ARCH,
        "pretrain_v2": bool(args.pretrain_v2),
        "load_balance_warmup_eta": cfg.load_balance_warmup_eta,
        "zero_center_balance_bias": cfg.zero_center_balance_bias,
        "steps_run": len(steps),
        "post30_max_inactive_a": max_dead_a,
        "post30_max_inactive_b": max_dead_b,
        "post30_max_rel_load_max": max_rel,
        "passed": passed,
        "steps": steps,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "steps"}, indent=2, sort_keys=True
        ),
        flush=True,
    )
    if not passed:
        raise SystemExit(
            f"Warmup balance gate failed: dead=({max_dead_a},{max_dead_b}), rel_load_max={max_rel:.2f}"
        )


if __name__ == "__main__":
    main()
