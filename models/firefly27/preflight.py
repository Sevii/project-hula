"""Bounded Firefly-27M GPU preflight: Kuramoto stability, kill-switches, VRAM, isolation & cached decode."""

from __future__ import annotations

import torch

from models.firefly27.config import FIREFLY27_EXACT_PARAMS
from models.firefly27.model import Firefly27Transformer
from models.firefly27.train import parse_args
from models.mantis50.preflight import run_preflight

# Exact training flags used by queues/firefly27_pilot_100m.yaml (minus --stage/--run-name).
PILOT_TRAIN_ARGS = (
    "--data-recipe",
    "nextgen_1b_v1",
    "--pretrain-v2",
    "--micro-batch-size",
    "2",
    "--no-grad-ckpt",
    "--kernels",
    "custom",
)
PREFLIGHT_MAX_DEPTH_UPDATES = 20
PREFLIGHT_MAX_DEPTH_CYCLES = 12
PREFLIGHT_MAX_RESERVED_GIB = 12.0


def check_gradients(model: Firefly27Transformer) -> None:
    """Confirm every Kuramoto Phase-Synchronized Oscillator parameter receives finite non-zero gradients."""
    kr = model.kuramoto
    for name, p in (
        ("w_theta0", kr.w_theta0.weight),
        ("w_k_phase", kr.w_k_phase.weight),
        ("w_q_phase", kr.w_q_phase.weight),
        ("w_omega", kr.w_omega.weight),
        ("b_omega", kr.b_omega),
        ("a_osc", kr.a_osc),
        ("b_osc", kr.b_osc),
        ("g_lane", kr.g_lane),
        ("w_gate", kr.w_gate.weight),
        ("w_up", kr.w_up.weight),
        ("w_down", kr.w_down.weight),
    ):
        if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.norm().item() > 0:
            raise RuntimeError(f"Missing or nonfinite gradient in Firefly-27M parameter {name}")


def check_kernels(cfg) -> dict:
    """Verify BF16 stability, custom vs torch backend parity, and all three phase kill-switches on CUDA."""
    torch.manual_seed(cfg.seed)
    model = Firefly27Transformer(cfg.model, cfg.kernels).cuda().eval()
    ids = torch.randint(2, cfg.model.vocab_size, (1, 32), device="cuda")
    cycles = cfg.model.default_eval_cycles

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        base = model(ids, cycles=cycles, intra_doc_mask=False)[0]
        zero_p = model(ids, cycles=cycles, intra_doc_mask=False, phase_mode="zero_nope_phase")[0]
        uncoup = model(ids, cycles=cycles, intra_doc_mask=False, phase_mode="uncoupled")[0]
        scramb = model(ids, cycles=cycles, intra_doc_mask=False, phase_mode="scramble_theta")[0]

    for name, out in (
        ("normal", base),
        ("zero_nope_phase", zero_p),
        ("uncoupled", uncoup),
        ("scramble_theta", scramb),
    ):
        if not torch.isfinite(out).all():
            raise RuntimeError(f"Nonfinite BF16 output in Firefly-27M mode {name}")
    if torch.equal(base, zero_p) or torch.equal(base, uncoup) or torch.equal(base, scramb):
        raise RuntimeError("Firefly-27M phase kill-switches had no effect")

    ref_model = Firefly27Transformer(cfg.model).cuda().eval()
    ref_model.load_state_dict(model.state_dict())

    # 1. Strict FP32 end-to-end parity (free routing) catches any numerical/autograd kernel bugs.
    with torch.no_grad():
        fp32_cus = model(ids, cycles=cycles, intra_doc_mask=False)[0]
        fp32_ref = ref_model(ids, cycles=cycles, intra_doc_mask=False)[0]
    fp32_err = (fp32_cus.float() - fp32_ref.float()).abs().max().item()
    if fp32_err > 1e-4:
        raise RuntimeError(f"Torch vs custom backend FP32 mismatch: max_err={fp32_err}")

    # 2. BF16 parity: hold discrete top-2 MoE routing identical to isolate numerical accuracy from
    #    1-ULP boundary ties at random init, and also verify free-routing mean logit error.
    ref_routes: list[torch.Tensor] = []
    orig_ref_route = ref_model.base.burrow_core.moe.route
    orig_cus_route = model.base.burrow_core.moe.route

    def _capture_route(*a, **kw):
        idx, w = orig_ref_route(*a, **kw)
        ref_routes.append(idx.clone())
        return idx, w

    ref_model.base.burrow_core.moe.route = _capture_route
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ref_out = ref_model(ids, cycles=cycles, intra_doc_mask=False)[0]
    finally:
        ref_model.base.burrow_core.moe.route = orig_ref_route

    step_idx = [0]

    def _replay_route(feat, frozen_idx=None):
        i = step_idx[0]
        step_idx[0] += 1
        logits = model.base.burrow_core.moe.router(feat).float()
        idx = ref_routes[i]
        return idx, torch.softmax(logits.gather(-1, idx), dim=-1)

    model.base.burrow_core.moe.route = _replay_route
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            matched_out = model(ids, cycles=cycles, intra_doc_mask=False)[0]
    finally:
        model.base.burrow_core.moe.route = orig_cus_route

    backend_err = (matched_out.float() - ref_out.float()).abs().max().item()
    free_mean_err = (base.float() - ref_out.float()).abs().mean().item()
    if backend_err > 5e-2 or free_mean_err > 1e-2:
        raise RuntimeError(
            f"Torch vs custom backend BF16 mismatch: matched_max_err={backend_err}, free_mean_err={free_mean_err}"
        )

    return {
        "custom_vs_torch_fp32_max_err": fp32_err,
        "custom_vs_torch_bf16_max_err": backend_err,
        "custom_vs_torch_bf16_free_mean_err": free_mean_err,
        "zero_nope_phase_max_diff": (base.float() - zero_p.float()).abs().max().item(),
        "uncoupled_max_diff": (base.float() - uncoup.float()).abs().max().item(),
        "scramble_theta_max_diff": (base.float() - scramb.float()).abs().max().item(),
        "kill_switches_active": True,
    }


@torch.no_grad()
def measure(model: Firefly27Transformer, ids: torch.Tensor, valid: torch.Tensor) -> dict:
    """Measure per-cycle Kuramoto Gear B timing and order-parameter telemetry."""
    events = []
    orig_gear_b = model._gear_b_step

    def wrapped_gear_b(*args, **kwargs):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        out = orig_gear_b(*args, **kwargs)
        stop.record()
        events.append((start, stop))
        return out

    model._gear_b_step = wrapped_gear_b
    try:
        for _ in range(3):
            model.forward_hidden(ids, cycles=model.cfg.default_eval_cycles, use_flex_mask=False)
        torch.cuda.synchronize()
    finally:
        model._gear_b_step = orig_gear_b

    return {
        "kuramoto_ms_per_cycle": sum(a.elapsed_time(b) for a, b in events) / max(1, len(events)),
        "timing_positions": ids.numel(),
        "routing": model.routing_diagnostics(ids, valid),
    }


def main() -> None:
    run_preflight(
        parse_args,
        Firefly27Transformer,
        FIREFLY27_EXACT_PARAMS,
        check_gradients,
        check_kernels=check_kernels,
        measure=measure,
        train_args=PILOT_TRAIN_ARGS,
        max_depth_updates=PREFLIGHT_MAX_DEPTH_UPDATES,
        max_depth_cycles=PREFLIGHT_MAX_DEPTH_CYCLES,
        max_reserved_gib=PREFLIGHT_MAX_RESERVED_GIB,
    )


if __name__ == "__main__":
    main()
