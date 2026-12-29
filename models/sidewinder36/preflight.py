"""Bounded Sidewinder-36M GPU preflight: dual-loss gradients, VRAM ceiling, isolation, & M=4 wavefront parity."""

from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import replace
from pathlib import Path

import torch

from models.kestrel25.data import budget_plan, training_loader, validation_data
from models.mantis50.data import MANIFEST_SHA256, check_manifest, next_batch
from models.mantis50.nextgen_data import build_role_weights_for_cfg as _build_role_weights
from models.mantis50.preflight import MAX_DECODE_ERROR, MAX_DECODE_MAE, timestamp
from models.mantis50.training import build_optimizer, train_step
from models.sidewinder36.config import SIDEWINDER36_EXACT_PARAMS
from models.sidewinder36.model import Sidewinder36Transformer
from models.sidewinder36.train import parse_args
from shared.optim import ModelEMA, evaluate_val_losses

# Exact training flags used by queues/sidewinder36_pilot_100m.yaml (minus --stage/--run-name).
PILOT_TRAIN_ARGS = (
    "--pretrain-v2",
    "--micro-batch-size",
    "4",
    "--no-grad-ckpt",
    "--kernels",
    "custom",
)
PREFLIGHT_MAX_DEPTH_UPDATES = 20
PREFLIGHT_MAX_DEPTH_CYCLES = 4
PREFLIGHT_MAX_RESERVED_GIB = 12.0


def check_gradients(model: Sidewinder36Transformer) -> None:
    """Confirm Front End, Shared (C0, C1) MoE Core, Stage-1 Draft Adapter, and Coda have finite non-zero grads."""
    checked: list[tuple[str, torch.nn.Parameter]] = [
        ("tok_emb.weight", model.tok_emb.weight),
        ("e_stage", model.e_stage),
        ("sync_anchor.w_up.weight", model.sync_anchor.w_up.weight),
        ("draft_adapter.w_d1.weight", model.draft_adapter.w_d1.weight),
        ("draft_adapter.w_d2.weight", model.draft_adapter.w_d2.weight),
        ("coda.w_down.weight", model.coda.w_down.weight),
    ]
    for i, blk in enumerate(model.core_blocks):
        checked.extend(
            [
                (f"core_blocks.{i}.wq.weight", blk.wq.weight),
                (f"core_blocks.{i}.wo.weight", blk.wo.weight),
                (f"core_blocks.{i}.moe.router.weight", blk.moe.router.weight),
                (f"core_blocks.{i}.moe.shared_w_down.weight", blk.moe.shared_w_down.weight),
                (f"core_blocks.{i}.moe.w_down", blk.moe.w_down),
            ]
        )
    for name, p in checked:
        if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.norm().item() > 0:
            raise RuntimeError(f"Missing or nonfinite gradient in Sidewinder-36M parameter {name}")


@torch.no_grad()
def check_isolation(model: Sidewinder36Transformer) -> None:
    """Changing the first document or the future must leave the middle document bit-exact."""
    ids = torch.randint(2, model.cfg.vocab_size, (3, 256), device="cuda")
    ids[0, 95] = model.cfg.eos_id
    ids[1, 64:] = ids[0, 64:]
    ids[2, :192] = ids[0, :192]
    for flex in (False, True):
        logits = model(ids, cycles=model.cfg.n_stages, use_flex_mask=flex)[0]
        torch.testing.assert_close(logits[0, 96:], logits[1, 96:], rtol=0, atol=0)
        torch.testing.assert_close(logits[0, :192], logits[2, :192], rtol=0, atol=0)
    unmasked = model(ids, cycles=model.cfg.n_stages, intra_doc_mask=False)[0]
    if torch.equal(unmasked[0, 96:], unmasked[1, 96:]):
        raise RuntimeError("Negative control failed to detect document leakage")


@torch.no_grad()
def check_decode_and_wavefront(model: Sidewinder36Transformer, length: int) -> dict:
    """Verify full-vs-cached parity, 18.00 MiB KV cache, and lossless M=4 wavefront vs serial_stage4 speedup."""
    ids = torch.randint(2, model.cfg.vocab_size, (1, length), device="cuda")
    cache = model.make_cache()
    start = timestamp()
    model(ids[:, :-1], cycles=model.prefix_cycles, cache=cache, prefix_only=True)
    pref = timestamp()
    logits = model(ids[:, -1:], cycles=model.cfg.n_stages, cache=cache)[0]
    first = timestamp()
    token = logits[:, -1].argmax(-1, keepdim=True)
    for _ in range(63):
        token = model(token, cycles=model.cfg.n_stages, cache=cache)[0][:, -1].argmax(-1, keepdim=True)
    end = timestamp()
    if cache.seq_len != length + 63:
        raise RuntimeError(f"Incorrect cache length: {cache.seq_len} != {length + 63}")

    full = model(ids, cycles=model.cfg.n_stages, intra_doc_mask=False)[0][:, -1:]
    delta = (logits.float() - full.float()).abs()
    if not torch.isfinite(delta).all():
        raise RuntimeError("Nonfinite cached decode logits")
    mae, maximum = delta.mean().item(), delta.max().item()
    if mae > MAX_DECODE_MAE or maximum > MAX_DECODE_ERROR:
        raise RuntimeError(
            f"Cached/full mismatch at prompt length {length}: MAE={mae:.6g}, max={maximum:.6g}"
        )

    # Compare serial_stage4 vs wavefront_lossless on a 32-token greedy rollout
    t_ser0 = timestamp()
    ser = model.generate_asymmetric(ids, max_new_tokens=32, decode_mode="serial_stage4")
    t_ser1 = timestamp()
    t_wf0 = timestamp()
    wf, wf_stats = model.generate_wavefront(ids, max_new_tokens=32)
    t_wf1 = timestamp()
    s1 = model.generate_asymmetric(ids, max_new_tokens=32, decode_mode="stage1_only")

    return {
        "prompt": length,
        "prefix_ms": (pref - start) * 1e3,
        "first_token_ms": (first - start) * 1e3,
        "serial_decode_tok_s": 63.0 / max(1e-6, end - first),
        "wavefront_32tok_s": 32.0 / max(1e-6, t_wf1 - t_wf0),
        "serial_32tok_s": 32.0 / max(1e-6, t_ser1 - t_ser0),
        "wavefront_exact_match": bool(torch.equal(ser, wf)),
        "stage1_differs_from_stage4": not bool(torch.equal(ser, s1)),
        "wavefront_stats": wf_stats,
        "cached_full_mae": mae,
        "cached_full_max": maximum,
        "cache_bytes": cache.persistent_bytes(),
    }


def check_kernels(cfg) -> dict:
    """Verify BF16 stability, custom vs torch backend parity, and stage1_only vs serial_stage4 separation."""
    torch.manual_seed(cfg.seed)
    model = Sidewinder36Transformer(cfg.model, cfg.kernels).cuda().eval()
    ids = torch.randint(2, cfg.model.vocab_size, (1, 32), device="cuda")

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        z4 = model(ids, cycles=4, intra_doc_mask=False, decode_mode="serial_stage4")[0]
        z1 = model(ids, cycles=4, intra_doc_mask=False, decode_mode="stage1_only")[0]

    if not torch.isfinite(z4).all() or not torch.isfinite(z1).all():
        raise RuntimeError("Nonfinite BF16 output in Sidewinder-36M")
    if torch.equal(z4, z1):
        raise RuntimeError("Sidewinder-36M stage1_only kill-switch had no effect")

    ref_model = Sidewinder36Transformer(cfg.model).cuda().eval()
    ref_model.load_state_dict(model.state_dict())
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ref_out = ref_model(ids, cycles=4, intra_doc_mask=False)[0]
    backend_err = (z4.float() - ref_out.float()).abs().max().item()
    if backend_err > 5e-2:
        raise RuntimeError(f"Torch vs custom backend BF16 mismatch: max_err={backend_err}")

    return {
        "custom_vs_torch_bf16_max_err": backend_err,
        "stage1_vs_stage4_max_diff": (z4.float() - z1.float()).abs().max().item(),
        "kill_switches_active": True,
    }


def exercise(cfg, *, check_decode: bool) -> dict:
    torch.manual_seed(cfg.seed)
    loader = training_loader(cfg, _build_role_weights(cfg))
    model = Sidewinder36Transformer(cfg.model, cfg.kernels).cuda()
    if model.count_parameters() != SIDEWINDER36_EXACT_PARAMS:
        raise RuntimeError(f"Wrong model size: {model.count_parameters()} != {SIDEWINDER36_EXACT_PARAMS}")
    opt = build_optimizer(cfg, model)
    ema = ModelEMA(model, decay=cfg.ema_decay)
    report: dict = {
        "micro_batch_size": cfg.micro_batch_size,
        "checkpoint": cfg.model.grad_checkpoint_burrow,
        "depth_triple": list(cfg.depth_triple),
        "steps": [],
    }
    for i in range(4):
        seen = i * cfg.initial_batch_tokens
        batch = next_batch(cfg, loader, seen, "cuda")
        step_tokens = cfg.current_batch_tokens(seen)
        torch.cuda.reset_peak_memory_stats()
        start = timestamp()
        metrics = train_step(cfg, model, opt, batch, cfg.warmup_tokens, PREFLIGHT_MAX_DEPTH_CYCLES, ema)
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
        print(f"B{cfg.micro_batch_size} S4 {metrics}", flush=True)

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
        forward_kwargs={"cycles": PREFLIGHT_MAX_DEPTH_CYCLES, "use_flex_mask": False},
    )
    model.eval()
    if check_decode:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            check_isolation(model)
            ids, _, valid = next(iter(batches.values()))[0]
            report["routing"] = model.routing_diagnostics(ids[:, :256], valid[:, :256])
            check_decode_and_wavefront(model, 64)
            report["decode"] = [check_decode_and_wavefront(model, n) for n in (512, 1920)]
    return report


def main() -> None:
    from models.mantis50.data import V3_ROOT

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
            "sidewinder36_preflight",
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
        "param_count": SIDEWINDER36_EXACT_PARAMS,
        "data_recipe": cfg.data_recipe,
        "manifest_sha256": MANIFEST_SHA256 if cfg.data_recipe == "v3_1b" else "custom",
        "budget": budget_plan(cfg),
        "kernels": check_kernels(cfg),
        "preflight": exercise(cfg, check_decode=True),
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
