"""Bounded PistolShrimp-26M GPU preflight: 32-piston prefill, <=12 GiB VRAM, isolation & 0-loop decode."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from models.kestrel25.data import budget_plan, training_loader, validation_data
from models.mantis50.data import check_manifest, next_batch
from models.mantis50.nextgen_data import build_role_weights_for_cfg as _build_role_weights
from models.mantis50.preflight import MAX_DECODE_ERROR, MAX_DECODE_MAE, timestamp
from models.mantis50.training import build_optimizer, train_step
from models.pistolshrimp26.config import PISTOLSHRIMP26_EXACT_PARAMS
from models.pistolshrimp26.model import PistolShrimp26Transformer
from models.pistolshrimp26.train import parse_args
from shared.kernels.registry import get_op
from shared.optim import ModelEMA, evaluate_val_losses

# Exact training flags used by queues/pistolshrimp26_pilot_100m.yaml (minus --stage/--run-name).
PILOT_TRAIN_ARGS = (
    "--pretrain-v2",
    "--micro-batch-size",
    "4",
    "--no-grad-ckpt",
    "--kernels",
    "custom",
)
PREFLIGHT_MAX_DEPTH_UPDATES = 20
PREFLIGHT_MAX_DEPTH_CYCLES = 16
PREFLIGHT_MAX_RESERVED_GIB = 12.0


def check_gradients(model: PistolShrimp26Transformer) -> None:
    """Confirm Stage-1 Encoder, Compressor, Stage-2 PistonLoopCore, and Stage-3 Decoder have finite non-zero grads."""
    pc = model.piston_core
    dec = model.decoder
    checked: list[tuple[str, torch.nn.Parameter]] = [
        ("tok_emb.weight", model.tok_emb.weight),
        ("encoder_blocks.0.wq.weight", model.encoder_blocks[0].wq.weight),
        ("encoder_blocks.3.w_down.weight", model.encoder_blocks[-1].w_down.weight),
        ("latch.wk.weight", model.latch.wk.weight),
        ("latch.wv.weight", model.latch.wv.weight),
        ("p_seed", model.p_seed),
        ("piston_init.wq.weight", model.piston_init.wq.weight),
        ("piston_init.wo.weight", model.piston_init.wo.weight),
        ("piston_core.self_wq.weight", pc.self_wq.weight),
        ("piston_core.self_wo.weight", pc.self_wo.weight),
        ("piston_core.verify_xattn.wq.weight", pc.verify_xattn.wq.weight),
        ("piston_core.moe.router.weight", pc.moe.router.weight),
        ("piston_core.moe.shared_w_down.weight", pc.moe.shared_w_down.weight),
        ("piston_core.moe.w_down", pc.moe.w_down),
        ("piston_core.sync_anchor.w_up.weight", pc.sync_anchor.w_up.weight),
        ("decoder.local_wo.weight", dec.local_wo.weight),
        ("decoder.world_wq.weight", dec.world_wq.weight),
        ("decoder.world_wo.weight", dec.world_wo.weight),
        ("decoder.w_down.weight", dec.w_down.weight),
    ]
    for name, p in checked:
        if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.norm().item() > 0:
            raise RuntimeError(f"Missing or nonfinite gradient in PistolShrimp-26M parameter {name}")


@torch.no_grad()
def check_isolation(model: PistolShrimp26Transformer) -> None:
    """Changing the first document or future tokens must leave the middle document isolated."""
    ids = torch.randint(2, model.cfg.vocab_size, (3, 640), device="cuda")
    ids[0, 127] = model.cfg.eos_id
    ids[1, 127:] = ids[0, 127:]
    ids[2, :512] = ids[0, :512]
    for flex in (False, True):
        logits = model(ids, cycles=model.cfg.default_eval_cycles, use_flex_mask=flex)[0]
        torch.testing.assert_close(logits[0, 128:], logits[1, 128:], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(logits[0, :512], logits[2, :512], rtol=1e-4, atol=1e-4)
    unmasked = model(ids, cycles=model.cfg.default_eval_cycles, intra_doc_mask=False)[0]
    if torch.equal(unmasked[0, 128:], unmasked[1, 128:]):
        raise RuntimeError("Negative control failed to detect document leakage")


@torch.no_grad()
def check_inverted_decode(model: PistolShrimp26Transformer, length: int) -> dict:
    """Verify 1-shot 32-piston prefill, <=0.53 MiB live cache, 0-loop Stage-3 speed, and exact full-sequence parity."""
    ids = torch.randint(2, model.cfg.vocab_size, (1, length), device="cuda")
    cache = model.make_cache(batch_size=1, device=ids.device)

    start = timestamp()
    logits_pre = model(ids, cycles=model.cfg.default_eval_cycles, cache=cache, intra_doc_mask=False)[0]
    pref = timestamp()
    first_tok = logits_pre[:, -1].argmax(dim=-1, keepdim=True)
    generated = [first_tok]
    tok = first_tok
    for _ in range(127):
        step_logits = model(tok, cycles=0, cache=cache, intra_doc_mask=False)[0]
        tok = step_logits[:, -1].argmax(dim=-1, keepdim=True)
        generated.append(tok)
    end = timestamp()

    cache_bytes = cache.persistent_bytes()
    if cache_bytes > int(0.53 * 1024 * 1024):
        raise RuntimeError(f"Persistent live cache {cache_bytes} exceeds 0.53 MiB budget")

    # Compare cached first-token logits against full-sequence eval with prompt_end = length - 1
    full_last = model(
        ids, cycles=model.cfg.default_eval_cycles, prompt_end=length - 1, intra_doc_mask=False
    )[0][:, -1:]
    delta = (logits_pre[:, -1:].float() - full_last.float()).abs()
    if not torch.isfinite(delta).all():
        raise RuntimeError("Nonfinite inverted decode logits")
    mae, maximum = delta.mean().item(), delta.max().item()
    if mae > MAX_DECODE_MAE or maximum > MAX_DECODE_ERROR:
        raise RuntimeError(f"Cached/full mismatch at prompt length {length}: MAE={mae:.6g}, max={maximum:.6g}")

    return {
        "prompt": length,
        "prefill_ms": (pref - start) * 1e3,
        "decode_tok_s": 127.0 / max(1e-6, end - pref),
        "cached_full_mae": mae,
        "cached_full_max": maximum,
        "cache_bytes": cache_bytes,
        "cache_mib": cache_bytes / (1024.0 * 1024.0),
    }


def check_kernels(cfg) -> dict:
    """Verify BF16 stability, custom vs torch backend parity, and zero_loops / mask_pistons kill-switches."""
    torch.manual_seed(cfg.seed)
    model = PistolShrimp26Transformer(cfg.model, cfg.kernels).cuda().eval()
    ids = torch.randint(2, cfg.model.vocab_size, (1, 64), device="cuda")
    r_eval = cfg.model.default_eval_cycles

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        base = model(ids, cycles=r_eval, intra_doc_mask=False)[0][:, -1:]
        zero_l = model(ids, cycles=r_eval, intra_doc_mask=False, piston_mode="zero_loops")[0][:, -1:]
        masked = model(ids, cycles=r_eval, intra_doc_mask=False, piston_mode="mask_pistons")[0][:, -1:]

    for name, out in (("normal", base), ("zero_loops", zero_l), ("mask_pistons", masked)):
        if not torch.isfinite(out).all():
            raise RuntimeError(f"Nonfinite BF16 output in PistolShrimp-26M mode {name}")
    if torch.equal(base, zero_l) or torch.equal(base, masked):
        raise RuntimeError("PistolShrimp-26M piston kill-switches had no effect")

    ref_model = PistolShrimp26Transformer(cfg.model).cuda().eval()
    ref_model.load_state_dict(model.state_dict())

    # 1. Strict FP32 end-to-end parity (free routing)
    with torch.no_grad():
        fp32_cus = model(ids, cycles=r_eval, intra_doc_mask=False)[0][:, -1:]
        fp32_ref = ref_model(ids, cycles=r_eval, intra_doc_mask=False)[0][:, -1:]
    fp32_err = (fp32_cus.float() - fp32_ref.float()).abs().max().item()
    if fp32_err > 1e-4:
        raise RuntimeError(f"Torch vs custom backend FP32 mismatch: max_err={fp32_err}")

    # 2. BF16 parity (matched top-2 MoE routing + free-routing mean error)
    ref_routes: list[torch.Tensor] = []
    orig_ref_route = ref_model.piston_core.moe.route
    orig_cus_route = model.piston_core.moe.route

    def _cap_route(*a, **kw):
        idx, w = orig_ref_route(*a, **kw)
        ref_routes.append(idx.clone())
        return idx, w

    ref_model.piston_core.moe.route = _cap_route
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ref_out = ref_model(ids, cycles=r_eval, intra_doc_mask=False)[0][:, -1:]
    finally:
        ref_model.piston_core.moe.route = orig_ref_route

    step_i = [0]

    def _replay_route(feat, frozen_idx=None):
        i = step_i[0]
        step_i[0] += 1
        logits = model.piston_core.moe.router(feat).float()
        idx = ref_routes[i]
        return idx, torch.softmax(logits.gather(-1, idx), dim=-1)

    model.piston_core.moe.route = _replay_route
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            matched_out = model(ids, cycles=r_eval, intra_doc_mask=False)[0][:, -1:]
    finally:
        model.piston_core.moe.route = orig_cus_route

    backend_err = (matched_out.float() - ref_out.float()).abs().max().item()
    free_mean_err = (base.float() - ref_out.float()).abs().mean().item()
    if backend_err > 5e-2 or free_mean_err > 1e-2:
        raise RuntimeError(
            f"Torch vs custom backend BF16 mismatch: matched_max_err={backend_err}, free_mean_err={free_mean_err}"
        )

    moe_backend = cfg.kernels.backend_for("trapdoor_moe_decode")
    moe_decode_active = bool(cfg.model.n_pistons <= 8 and moe_backend != "torch")
    moe_decode_err: float | None = None
    if moe_backend != "torch":
        # trapdoor_moe_decode dispatches only when rows <= 8; exercise its eligible shape directly too
        moe = model.piston_core.moe
        m_test = min(8, cfg.model.n_pistons)
        z_probe = torch.randn(m_test, cfg.model.d_model, device="cuda", dtype=torch.bfloat16)
        idx_probe = torch.randint(0, cfg.model.n_routed_experts, (m_test, cfg.model.top_k), device="cuda")
        w_probe = torch.softmax(torch.randn(m_test, cfg.model.top_k, device="cuda", dtype=torch.float32), dim=-1)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            custom_fn = get_op("trapdoor_moe_decode", moe_backend)
            ref_fn = get_op("trapdoor_moe_decode", "torch")
            y_cust = custom_fn(
                z_probe, idx_probe, w_probe,
                moe.shared_w_gate.weight, moe.shared_w_up.weight, moe.shared_w_down.weight,
                moe.w_gate, moe.w_up, moe.w_down,
            )
            y_ref = ref_fn(
                z_probe, idx_probe, w_probe,
                moe.shared_w_gate.weight, moe.shared_w_up.weight, moe.shared_w_down.weight,
                moe.w_gate, moe.w_up, moe.w_down,
            )
        moe_decode_err = (y_cust.float() - y_ref.float()).abs().max().item()
        if moe_decode_err > 5e-2:
            raise RuntimeError(f"Custom trapdoor_moe_decode mismatch at M={m_test}: max_err={moe_decode_err}")

    return {
        "custom_vs_torch_fp32_max_err": fp32_err,
        "custom_vs_torch_bf16_max_err": backend_err,
        "custom_vs_torch_bf16_free_mean_err": free_mean_err,
        "custom_moe_decode_active_at_n_pistons": moe_decode_active,
        "custom_moe_decode_eligible_shape_max_err": moe_decode_err,
        "zero_loops_max_diff": (base.float() - zero_l.float()).abs().max().item(),
        "mask_pistons_max_diff": (base.float() - masked.float()).abs().max().item(),
        "kill_switches_active": True,
    }


def exercise(cfg, *, check_decode: bool) -> dict:
    torch.manual_seed(cfg.seed)
    loader = training_loader(cfg, _build_role_weights(cfg))
    model = PistolShrimp26Transformer(cfg.model, cfg.kernels).cuda()
    if model.count_parameters() != PISTOLSHRIMP26_EXACT_PARAMS:
        raise RuntimeError(f"Wrong model size: {model.count_parameters()} != {PISTOLSHRIMP26_EXACT_PARAMS}")
    opt = build_optimizer(cfg, model)
    ema = ModelEMA(model, decay=cfg.ema_decay)
    shallow, mid, deep = cfg.depth_triple
    ckpt_c12_only = bool(getattr(cfg, "ckpt_c12_only", False))
    report: dict = {
        "micro_batch_size": cfg.micro_batch_size,
        "checkpoint": cfg.model.grad_checkpoint_burrow,
        "ckpt_c12_only": ckpt_c12_only,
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
            effective_checkpoint=bool(cfg.model.grad_checkpoint_burrow or (ckpt_c12_only and cycles >= deep)),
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
            effective_checkpoint=bool(
                cfg.model.grad_checkpoint_burrow or (ckpt_c12_only and PREFLIGHT_MAX_DEPTH_CYCLES >= deep)
            ),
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
    if check_decode:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            check_isolation(model)
            val_batch0 = next(iter(batches.values()))[0]
            ids, _, valid = val_batch0
            roles0 = getattr(val_batch0, "roles", None)
            report["routing"] = model.routing_diagnostics(
                ids[:, :512], valid[:, :512], aux_roles=roles0[:, :512] if roles0 is not None else None
            )
            check_inverted_decode(model, 64)
            report["decode"] = [check_inverted_decode(model, n) for n in (512, 1920)]
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--data-recipe", default="mantis50_v1")
    parser.add_argument("--output", "--out", dest="output", default=None)
    args = parser.parse_args()

    cli_args = [
        "--stage",
        "pilot",
        "--run-name",
        "pistolshrimp26_preflight",
        "--data-recipe",
        args.data_recipe,
        *PILOT_TRAIN_ARGS,
    ]
    if args.data_dir is not None:
        cli_args.extend(["--data-dir", args.data_dir])

    cfg = parse_args(cli_args)
    manifest_sha = check_manifest(cfg)
    t0 = time.perf_counter()
    report = {
        "arch": cfg.model.arch,
        "param_count": PISTOLSHRIMP26_EXACT_PARAMS,
        "data_recipe": cfg.data_recipe,
        "manifest_sha256": manifest_sha,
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
