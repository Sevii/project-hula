"""Measure router concentration through the first peak-rate update, discarding weights."""

import argparse
import json
from pathlib import Path

import torch

from models.mantis50.data import MANIFEST_SHA256, next_batch, open_training_stream
from models.mantis50.training import build_optimizer, train_step
from models.mantis_prime.model import MantisPrimeTransformer
from models.mantis_prime.train import parse_args


def check_warmup(cfg):
    loader = open_training_stream(cfg)
    schedule = cfg.build_depth_schedule()
    torch.manual_seed(cfg.seed)
    model = MantisPrimeTransformer(cfg.model, cfg.kernels).to(cfg.device)
    opt = build_optimizer(cfg, model)
    steps = []
    seen = 0
    for step in range(1, 101):
        batch = next_batch(cfg, loader, seen, cfg.device)
        stats = train_step(cfg, model, opt, batch, seen, schedule.next_depth())
        steps.append({"step": step, "start_position": seen, **stats})
        if step <= 4 or step % 10 == 0 or seen >= cfg.warmup_tokens:
            print(steps[-1], flush=True)
        if seen >= cfg.warmup_tokens:
            return steps
        seen += cfg.current_batch_tokens(seen)
    raise RuntimeError("Warmup exceeds the 100-update check limit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    if output.exists():
        raise FileExistsError(output)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Warmup check requires CUDA BF16")
    cfg = parse_args(["--stage", "pilot", "--run-name", "warmup_check"])
    report = {
        "arch": cfg.model.arch,
        "recipe": cfg.recipe,
        "seed": cfg.seed,
        "manifest_sha256": MANIFEST_SHA256,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "warmup_tokens": cfg.warmup_tokens,
        "micro_batch_size": cfg.micro_batch_size,
        "top_k": cfg.model.top_k,
        "steps": check_warmup(cfg),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
