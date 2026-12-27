"""Bounded BF16 readiness checks. Discard all weights and write only measurements."""

import argparse
import gc
import json
import time
from dataclasses import replace
from pathlib import Path

import torch

from models.kestrel25.data import budget_plan, training_loader, validation_data
from models.mantis50.data import MANIFEST_SHA256, check_manifest, next_batch
from models.mantis50.training import build_optimizer, train_step
from models.mantis_hive.config import MANTIS_HIVE_EXACT_PARAMS
from models.mantis_hive.model import MantisHiveTransformer
from models.mantis_hive.train import parse_args
from models.mantis_turbo.train import _build_role_weights
from shared.optim import ModelEMA, evaluate_val_losses


def timestamp():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def isolation(model):
    """Changing the first document or the future must leave the middle untouched."""
    ids = torch.randint(2, 8192, (3, 256), device="cuda")
    ids[0, 95] = 1
    ids[1, 64:] = ids[0, 64:]
    ids[2, :192] = ids[0, :192]
    for flex in (False, True):
        snapshots = []
        handle = model.base.snapshot_latch.register_forward_hook(
            lambda m, args, out, saved=snapshots: saved.append(out)
        )
        try:
            logits = model(ids, cycles=6, use_flex_mask=flex)[0]
        finally:
            handle.remove()
        for value in (logits, *(t.transpose(1, 2) for t in snapshots[0])):
            torch.testing.assert_close(value[0, 96:], value[1, 96:], rtol=0, atol=0)
            torch.testing.assert_close(value[0, :192], value[2, :192], rtol=0, atol=0)
    unmasked = model(ids, cycles=6, intra_doc_mask=False)[0]
    if torch.equal(unmasked[0, 96:], unmasked[1, 96:]):
        raise RuntimeError("Negative control failed to detect document leakage")


@torch.no_grad()
def decode(model, length):
    ids = torch.randint(2, 8192, (1, length), device="cuda")
    cache = model.make_cache()
    start = timestamp()
    model(ids[:, :-1], cycles=model.prefix_cycles, cache=cache, prefix_only=True)
    pref = timestamp()
    logits = model(ids[:, -1:], cache=cache)[0]
    token = logits[:, -1].argmax(-1, keepdim=True)
    first = timestamp()
    for _ in range(127):
        token = model(token, cache=cache)[0][:, -1].argmax(-1, keepdim=True)
    end = timestamp()
    if cache.seq_len != length + 127:
        raise RuntimeError("Incorrect cache length")
    full = model(ids, intra_doc_mask=False)[0][:, -1:]
    delta = (logits.float() - full.float()).abs()
    if not torch.isfinite(delta).all():
        raise RuntimeError("Nonfinite decode")
    return {
        "prompt": length,
        "prefix_ms": (pref - start) * 1e3,
        "first_token_ms": (first - start) * 1e3,
        "decode_tok_s": 127 / (end - first),
        "cached_full_mae": delta.mean().item(),
        "cached_full_max": delta.max().item(),
        "cache_bytes": cache.persistent_bytes(),
    }


def exercise(cfg, check_decode):
    torch.manual_seed(cfg.seed)
    loader = training_loader(cfg, _build_role_weights(cfg))
    model = MantisHiveTransformer(cfg.model, cfg.kernels).cuda()
    if model.count_parameters() != MANTIS_HIVE_EXACT_PARAMS:
        raise RuntimeError("Wrong model size")
    opt = build_optimizer(cfg, model)
    # Include EMA and optimizer buffers in the peak. Use a complete 32k-position
    # update at each depth, with fresh rows and a nonzero post-warmup learning rate.
    ema = ModelEMA(model, decay=cfg.ema_decay)
    report = {
        "micro_batch_size": cfg.micro_batch_size,
        "checkpoint": cfg.model.grad_checkpoint_burrow,
        "steps": [],
    }
    for i, cycles in enumerate((6, 6, 9, 12)):
        batch = next_batch(cfg, loader, i * cfg.initial_batch_tokens, "cuda")
        torch.cuda.reset_peak_memory_stats()
        start = timestamp()
        metrics = train_step(cfg, model, opt, batch, cfg.warmup_tokens, cycles, ema)
        elapsed = timestamp() - start
        metrics.update(
            warmup=i == 0,
            positions_s=cfg.initial_batch_tokens / elapsed,
            allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        )
        latch = model.base.snapshot_latch
        for weight in (latch.wk.weight, latch.wv.weight):
            if not weight.grad.norm().item() > 0:
                raise RuntimeError("Missing snapshot gradient")
        report["steps"].append(metrics)
        print(f"B{cfg.micro_batch_size} C{cycles} {metrics}", flush=True)
    val_weights, _, batches = validation_data(cfg, "cuda")
    report["validation"] = evaluate_val_losses(
        model,
        {d: v[:1] for d, v in batches.items()},
        val_weights,
        True,
        "cuda",
        forward_kwargs={"cycles": 9, "use_flex_mask": False},
    )
    model.eval()
    if check_decode:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            isolation(model)
            decode(model, 64)
            report["decode"] = [decode(model, n) for n in (512, 1920)]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Preflight requires CUDA BF16")
    cfg = parse_args(["--stage", "pilot", "--run-name", "preflight"])
    check_manifest(cfg)
    result = {
        "attention": "compiled FlexAttention",
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "manifest_sha256": MANIFEST_SHA256,
        "parameters": MANTIS_HIVE_EXACT_PARAMS,
        "recipe": cfg.recipe,
        "trials": [],
    }
    for stage in ("pilot", "full"):
        recipe = replace(cfg, stage=stage)
        plan = budget_plan(recipe)
        result[stage] = {
            "updates": len(recipe.build_depth_schedule()),
            "slots": sum(v["rows"] for v in plan.values()) * recipe.seq_len,
        }
    print(result, flush=True)
    passed = False
    for b, checkpoint in ((4, True), (2, True), (4, False), (2, False)):
        gc.collect()
        torch.cuda.empty_cache()
        try:
            settings = replace(
                cfg,
                micro_batch_size=b,
                model=replace(cfg.model, grad_checkpoint_burrow=checkpoint),
            )
            trial = exercise(settings, not passed)
            passed = True
        except torch.cuda.OutOfMemoryError:
            trial = {
                "micro_batch_size": b,
                "checkpoint": checkpoint,
                "error": "out of memory",
            }
        result["trials"].append(trial)
        print(
            f"B{b} checkpoint={checkpoint}: {trial.get('error', 'passed')}", flush=True
        )
    if not passed:
        raise RuntimeError("Neither microbatch fits")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as file:
        file.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
