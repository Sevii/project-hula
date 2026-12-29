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
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ref_out = ref_model(ids, cycles=cycles, intra_doc_mask=False)[0]
    backend_err = (base.float() - ref_out.float()).abs().max().item()
    if backend_err > 5e-2:
        raise RuntimeError(f"Torch vs custom backend BF16 mismatch: max_err={backend_err}")

    return {
        "custom_vs_torch_bf16_max_err": backend_err,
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
