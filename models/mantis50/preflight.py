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
from models.mantis_turbo.train import _build_role_weights
from shared.optim import ModelEMA, evaluate_val_losses

# Absolute logit errors for the BF16 first-token comparison. The fused v1
# checks across all three models measured at most 0.015625 max and 0.00257 MAE.
MAX_DECODE_ERROR = 0.03125
MAX_DECODE_MAE = 0.008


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
        # Check intermediate memory as well as the final logits on both architectures.
        latch = getattr(model.base, "snapshot_latch", model.base.latch)
        handle = latch.register_forward_hook(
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
    if logits.shape != full.shape:
        raise RuntimeError("Cached and full logit shapes differ")
    delta = (logits.float() - full.float()).abs()
    if not torch.isfinite(delta).all():
        raise RuntimeError("Nonfinite decode")
    mae, maximum = delta.mean().item(), delta.max().item()
    if mae > MAX_DECODE_MAE or maximum > MAX_DECODE_ERROR:
        raise RuntimeError(
            f"Cached/full mismatch at prompt length {length}: "
            f"MAE {mae:.6g} (limit {MAX_DECODE_MAE}), "
            f"max {maximum:.6g} (limit {MAX_DECODE_ERROR})"
        )
    return {
        "prompt": length,
        "prefix_ms": (pref - start) * 1e3,
        "first_token_ms": (first - start) * 1e3,
        "decode_tok_s": 127 / (end - first),
        "cached_full_mae": mae,
        "cached_full_max": maximum,
        "cache_bytes": cache.persistent_bytes(),
    }


def exercise(cfg, check_decode, model_cls, parameters, check_gradients, measure):
    torch.manual_seed(cfg.seed)
    loader = training_loader(cfg, _build_role_weights(cfg))
    model = model_cls(cfg.model, cfg.kernels).cuda()
    if model.count_parameters() != parameters:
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
        check_gradients(model)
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
            if measure is not None:
                ids, _, valid = next(iter(batches.values()))[0]
                report.update(measure(model, ids, valid))
            decode(model, 64)
            report["decode"] = [decode(model, n) for n in (512, 1920)]
    return report


def profile_trials(cfg, model_cls, parameters, check_gradients, measure):
    trials = []
    target = (cfg.micro_batch_size, cfg.model.grad_checkpoint_burrow)
    target_passed = False
    for b, checkpoint in ((4, True), (2, True), (4, False), (2, False)):
        selected = (b, checkpoint) == target
        gc.collect()
        torch.cuda.empty_cache()
        try:
            settings = replace(
                cfg,
                micro_batch_size=b,
                model=replace(cfg.model, grad_checkpoint_burrow=checkpoint),
            )
            trial = exercise(
                settings, selected, model_cls, parameters, check_gradients, measure
            )
            if selected:
                target_passed = True
        except torch.cuda.OutOfMemoryError:
            trial = {
                "micro_batch_size": b,
                "checkpoint": checkpoint,
                "error": "out of memory",
            }
        trial["selected"] = selected
        trials.append(trial)
        print(
            f"B{b} checkpoint={checkpoint}: {trial.get('error', 'passed')}", flush=True
        )
    if not target_passed:
        raise RuntimeError(
            f"Required pilot configuration did not fit: microbatch {target[0]}, "
            f"activation checkpointing={target[1]}"
        )
    return trials


def run_preflight(
    parse_args,
    model_cls,
    parameters,
    check_gradients,
    *,
    check_kernels=None,
    measure=None,
    controls=None,
):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Preflight requires CUDA BF16")
    cfg = parse_args(["--stage", "pilot", "--run-name", "preflight"])
    check_manifest(cfg)
    result = {
        "arch": model_cls.ARCH,
        "attention": "compiled FlexAttention",
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "manifest_sha256": MANIFEST_SHA256,
        "parameters": parameters,
        "recipe": cfg.recipe,
    }
    for stage in ("pilot", "full"):
        recipe = replace(cfg, stage=stage)
        plan = budget_plan(recipe)
        result[stage] = {
            "updates": len(recipe.build_depth_schedule()),
            "slots": sum(v["rows"] for v in plan.values()) * recipe.seq_len,
        }
    if check_kernels is not None:
        torch.manual_seed(cfg.seed)
        result["kernel_parity"] = check_kernels(cfg)
    print(result, flush=True)
    for key, options in (("trials", {}), *(controls or {}).items()):
        print(f"Testing {key}", flush=True)
        variant = replace(cfg, model=replace(cfg.model, **options))
        result[key] = profile_trials(
            variant, model_cls, parameters, check_gradients, measure
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as file:
        file.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
