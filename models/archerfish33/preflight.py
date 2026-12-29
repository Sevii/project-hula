"""Bounded Archerfish-33M GPU preflight: P=8 SMC gradients, <=12 GiB VRAM (mb=1+ckpt), isolation & R=0 prefill."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from models.archerfish33.config import ARCHERFISH33_EXACT_PARAMS
from models.archerfish33.model import Archerfish33Transformer
from models.archerfish33.train import parse_args
from models.kestrel25.data import budget_plan, training_loader, validation_data
from models.mantis50.data import MANIFEST_SHA256, V3_ROOT, check_manifest, next_batch
from models.mantis50.nextgen_data import build_role_weights_for_cfg as _build_role_weights
from models.mantis50.preflight import MAX_DECODE_ERROR, MAX_DECODE_MAE, timestamp
from models.mantis50.training import build_optimizer, train_step
from shared.optim import ModelEMA, evaluate_val_losses

# Exact training flags used by queues/archerfish33_pilot_100m.yaml (minus --stage/--run-name).
PILOT_TRAIN_ARGS = (
    "--pretrain-v2",
    "--micro-batch-size",
    "2",
    "--grad-ckpt",
    "--no-ckpt-c12-only",
    "--kernels",
    "custom",
)
PREFLIGHT_MAX_DEPTH_UPDATES = 20
PREFLIGHT_MAX_DEPTH_CYCLES = 8
PREFLIGHT_MAX_RESERVED_GIB = 12.0


def check_gradients(model: Archerfish33Transformer) -> None:
    """Confirm Seeder, 48-expert Particle Core, Fitness Scorer, Fork Generator, and Repulsion have finite non-zero grads."""
    for name, p in (
        ("p_offsets", model.p_offsets),
        ("w_seed_gain.weight", model.w_seed_gain.weight),
        ("burrow_wq.weight", model.burrow_wq.weight),
        ("burrow_wo.weight", model.burrow_wo.weight),
        ("particle_moe.router.weight", model.particle_moe.router.weight),
        ("particle_moe.shared_w_down.weight", model.particle_moe.shared_w_down.weight),
        ("particle_moe.w_down", model.particle_moe.w_down),
        ("particle_anchor.w_up.weight", model.particle_anchor.w_up.weight),
        ("fitness.w_q_fit.weight", model.fitness.w_q_fit.weight),
        ("fitness.w_fit1.weight", model.fitness.w_fit1.weight),
        ("fitness.w_fit2.weight", model.fitness.w_fit2.weight),
        ("fitness.w_fit2.bias", model.fitness.w_fit2.bias),
        ("tournament.w_qk_repel.weight", model.tournament.w_qk_repel.weight),
        ("tournament.w_v_repel.weight", model.tournament.w_v_repel.weight),
        ("tournament.w_fork1.weight", model.tournament.w_fork1.weight),
        ("tournament.w_fork2.weight", model.tournament.w_fork2.weight),
        ("tournament.exit_norm.weight", model.tournament.exit_norm.weight),
    ):
        if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.norm().item() > 0:
            raise RuntimeError(f"Missing or nonfinite gradient in Archerfish-33M parameter {name}")


@torch.no_grad()
def check_isolation(model: Archerfish33Transformer) -> None:
    """Changing the first document or the future must leave the middle document bit-exact."""
    ids = torch.randint(2, model.cfg.vocab_size, (3, 128), device="cuda")
    ids[0, 47] = model.cfg.eos_id
    ids[1, 32:] = ids[0, 32:]
    ids[2, :96] = ids[0, :96]
    for flex in (False, True):
        logits = model(ids, cycles=model.cfg.default_eval_cycles, use_flex_mask=flex)[0]
        torch.testing.assert_close(logits[0, 48:], logits[1, 48:], rtol=0, atol=0)
        torch.testing.assert_close(logits[0, :96], logits[2, :96], rtol=0, atol=0)
    unmasked = model(ids, cycles=model.cfg.default_eval_cycles, intra_doc_mask=False)[0]
    if torch.equal(unmasked[0, 48:], unmasked[1, 48:]):
        raise RuntimeError("Negative control failed to detect document leakage")


@torch.no_grad()
def check_decode(model: Archerfish33Transformer, length: int) -> dict:
    """Verify exact R=0 prefill (`12.00 MiB` KV cache) + hard SMC tournament cached decode parity."""
    ids = torch.randint(2, model.cfg.vocab_size, (1, length), device="cuda")
    cache = model.make_cache()
    start = timestamp()
    model(ids[:, :-1], cycles=0, cache=cache, prefix_only=True)
    pref = timestamp()
    logits = model(ids[:, -1:], cycles=model.cfg.default_eval_cycles, cache=cache)[0]
    first = timestamp()
    token = logits[:, -1].argmax(-1, keepdim=True)
    for _ in range(63):
        token = model(token, cycles=model.cfg.default_eval_cycles, cache=cache)[0][:, -1].argmax(-1, keepdim=True)
    end = timestamp()
    if cache.seq_len != length + 63:
        raise RuntimeError(f"Incorrect cache length: {cache.seq_len} != {length + 63}")

    full = model(ids, cycles=model.cfg.default_eval_cycles, intra_doc_mask=False)[0][:, -1:]
    delta = (logits.float() - full.float()).abs()
    if not torch.isfinite(delta).all():
        raise RuntimeError("Nonfinite decode logits")
    mae, maximum = delta.mean().item(), delta.max().item()
    if mae > MAX_DECODE_MAE or maximum > MAX_DECODE_ERROR:
        raise RuntimeError(f"Cached/full mismatch at prompt length {length}: MAE={mae:.6g}, max={maximum:.6g}")

    return {
        "prompt": length,
        "prefix_ms": (pref - start) * 1e3,
        "first_token_ms": (first - start) * 1e3,
        "decode_tok_s": 63.0 / max(1e-6, end - first),
        "cached_full_mae": mae,
        "cached_full_max": maximum,
        "cache_bytes": cache.persistent_bytes(),
    }


def check_kernels(cfg) -> dict:
    """Verify BF16 stability, custom vs torch backend parity, and SMC kill-switches on CUDA."""
    torch.manual_seed(cfg.seed)
    model = Archerfish33Transformer(cfg.model, cfg.kernels).cuda().eval()
    ids = torch.randint(2, cfg.model.vocab_size, (1, 32), device="cuda")
    r_eval = cfg.model.default_eval_cycles

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        base = model(ids, cycles=r_eval, intra_doc_mask=False)[0]
        no_prune = model(ids, cycles=r_eval, intra_doc_mask=False, smc_mode="no_prune_uniform")[0]
        single_p = model(ids, cycles=r_eval, intra_doc_mask=False, smc_mode="single_particle")[0]

    for name, out in (("normal", base), ("no_prune_uniform", no_prune), ("single_particle", single_p)):
        if not torch.isfinite(out).all():
            raise RuntimeError(f"Nonfinite BF16 output in Archerfish-33M mode {name}")
    if torch.equal(base, no_prune) or torch.equal(base, single_p):
        raise RuntimeError("Archerfish-33M SMC kill-switches had no effect")

    ref_model = Archerfish33Transformer(cfg.model).cuda().eval()
    ref_model.load_state_dict(model.state_dict())
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ref_out = ref_model(ids, cycles=r_eval, intra_doc_mask=False)[0]
    backend_err = (base.float() - ref_out.float()).abs().max().item()
    if backend_err > 5e-2:
        raise RuntimeError(f"Torch vs custom backend BF16 mismatch: max_err={backend_err}")

    return {
        "custom_vs_torch_bf16_max_err": backend_err,
        "no_prune_uniform_max_diff": (base.float() - no_prune.float()).abs().max().item(),
        "single_particle_max_diff": (base.float() - single_p.float()).abs().max().item(),
        "kill_switches_active": True,
    }


def exercise(cfg, *, check_decode_flag: bool) -> dict:
    torch.manual_seed(cfg.seed)
    loader = training_loader(cfg, _build_role_weights(cfg))
    model = Archerfish33Transformer(cfg.model, cfg.kernels).cuda()
    if model.count_parameters() != ARCHERFISH33_EXACT_PARAMS:
        raise RuntimeError(f"Wrong model size: {model.count_parameters()} != {ARCHERFISH33_EXACT_PARAMS}")
    opt = build_optimizer(cfg, model)
    ema = ModelEMA(model, decay=cfg.ema_decay)
    shallow, mid, deep = cfg.depth_triple
    report: dict = {
        "micro_batch_size": cfg.micro_batch_size,
        "checkpoint": cfg.model.grad_checkpoint_burrow,
        "depth_triple": [shallow, mid, deep],
        "steps": [],
    }
    for i, cycles in enumerate((shallow, shallow, mid, deep)):
        seen = i * cfg.initial_batch_tokens
        batch = next_batch(cfg, loader, seen, "cuda")
        step_tokens = cfg.current_batch_tokens(seen)
        torch.cuda.reset_peak_memory_stats()
        start = timestamp()
        metrics = train_step(cfg, model, opt, batch, cfg.warmup_tokens, cycles, ema)
        elapsed = timestamp() - start
        metrics.update(
            warmup=i == 0,
            batch_tokens=step_tokens,
            positions_s=step_tokens / elapsed,
            allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        )
        check_gradients(model)
        report["steps"].append(metrics)
        print(f"B{cfg.micro_batch_size} R{cycles} {metrics}", flush=True)

    sustained_steps = []
    base_seen = cfg.batch_ramp_tokens
    for j in range(PREFLIGHT_MAX_DEPTH_UPDATES):
        seen = base_seen + j * cfg.batch_tokens
        batch = next_batch(cfg, loader, seen, "cuda")
        step_tokens = cfg.current_batch_tokens(seen)
        torch.cuda.reset_peak_memory_stats()
        start = timestamp()
        metrics = train_step(
            cfg, model, opt, batch, max(cfg.warmup_tokens, seen), PREFLIGHT_MAX_DEPTH_CYCLES, ema
        )
        elapsed = timestamp() - start
        metrics.update(
            step=j,
            batch_tokens=step_tokens,
            positions_s=step_tokens / elapsed,
            allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        )
        check_gradients(model)
        sustained_steps.append(metrics)

    report["max_depth_gate"] = {
        "updates": PREFLIGHT_MAX_DEPTH_UPDATES,
        "cycles": PREFLIGHT_MAX_DEPTH_CYCLES,
        "batch_tokens": cfg.batch_tokens,
        "peak_allocated_mib": max(s["allocated_mib"] for s in sustained_steps),
        "peak_reserved_mib": max(s["reserved_mib"] for s in sustained_steps),
        "mean_positions_s": sum(s["positions_s"] for s in sustained_steps) / len(sustained_steps),
        "max_grad_norm": max(s["grad_norm"] for s in sustained_steps),
    }
    limit_mib = PREFLIGHT_MAX_RESERVED_GIB * 1024.0
    observed_mib = max([s["reserved_mib"] for s in report["steps"]] + [report["max_depth_gate"]["peak_reserved_mib"]])
    report["reserved_ceiling_mib"] = limit_mib
    report["peak_reserved_mib"] = observed_mib
    if observed_mib > limit_mib:
        raise RuntimeError(
            f"Peak reserved VRAM {observed_mib:.1f} MiB exceeds {PREFLIGHT_MAX_RESERVED_GIB:.2f} GiB ceiling"
        )

    val_weights, _, batches = validation_data(cfg, "cuda")
    report["validation"] = evaluate_val_losses(
        model,
        {d: v[:1] for d, v in batches.items()},
        val_weights,
        True,
        "cuda",
        forward_kwargs={"cycles": mid, "use_flex_mask": False},
    )
    model.eval()
    if check_decode_flag:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            check_isolation(model)
            ids, _, valid = next(iter(batches.values()))[0]
            report["routing"] = model.routing_diagnostics(ids[:, :256], valid[:, :256])
            check_decode(model, 64)
            report["decode"] = [check_decode(model, n) for n in (512, 1920)]
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=V3_ROOT)
    parser.add_argument("--data-recipe", default="v3_1b")
    parser.add_argument("--output", "--out", dest="output", default=None)
    args = parser.parse_args()

    cfg = parse_args(
        [
            "--stage",
            "pilot",
            "--run-name",
            "archerfish33_preflight",
            "--data-dir",
            args.data_dir,
            "--data-recipe",
            args.data_recipe,
            *PILOT_TRAIN_ARGS,
        ]
    )
    check_manifest(cfg)
    t0 = time.perf_counter()
    report = {
        "arch": cfg.model.arch,
        "param_count": ARCHERFISH33_EXACT_PARAMS,
        "data_recipe": cfg.data_recipe,
        "manifest_sha256": MANIFEST_SHA256 if cfg.data_recipe == "v3_1b" else "custom",
        "budget": budget_plan(cfg),
        "kernels": check_kernels(cfg),
        "preflight": exercise(cfg, check_decode_flag=True),
        "elapsed_s": time.perf_counter() - t0,
    }
    gc.collect()
    torch.cuda.empty_cache()
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["preflight"]["max_depth_gate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
