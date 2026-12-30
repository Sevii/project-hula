"""Bounded Cuttlefish-31M GPU preflight: Householder contraction, kill-switches, VRAM, isolation & cached decode."""

from __future__ import annotations

import torch

from models.cuttlefish31.config import CUTTLEFISH31_EXACT_PARAMS
from models.cuttlefish31.model import Cuttlefish31Transformer
from models.cuttlefish31.train import parse_args
from models.mantis50.preflight import run_preflight

# Exact training flags used by queues/cuttlefish31_pilot_100m.yaml (minus --stage/--run-name).
PILOT_TRAIN_ARGS = (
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
PREFLIGHT_MAX_SPEC_NORM = 1.0 + 1e-4


def check_spectral_norm(spec_norm: float, *, context: str, limit: float = PREFLIGHT_MAX_SPEC_NORM) -> None:
    """Enforce Cuttlefish-31M's strict Householder contraction invariant (`||M||_op <= 1`)."""
    if not (spec_norm <= limit):
        raise RuntimeError(
            f"Cuttlefish-31M spectral norm exceeded tolerance during {context}: "
            f"op_spec_norm_max={spec_norm:.6f} > {limit:.6f}"
        )


def check_gradients(model: Cuttlefish31Transformer) -> None:
    """Confirm every Fast-Weight Operator parameter receives finite non-zero gradients."""
    fo = model.fast_op
    for name, p in (
        ("op_in_norm", fo.op_in_norm.weight),
        ("w_sub_in", fo.w_sub_in.weight),
        ("w_sub_out", fo.w_sub_out.weight),
        ("w_comp_down", fo.w_comp_down.weight),
        ("w_comp_up.weight", fo.w_comp_up.weight),
        ("w_comp_up.bias", fo.w_comp_up.bias),
        ("w_gate", fo.w_gate.weight),
        ("w_up", fo.w_up.weight),
        ("w_down", fo.w_down.weight),
        ("w_lane_write.weight", fo.w_lane_write.weight),
        ("w_lane_write.bias", fo.w_lane_write.bias),
    ):
        if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.norm().item() > 0:
            raise RuntimeError(f"Missing or nonfinite gradient in Cuttlefish-31M parameter {name}")


def check_kernels(cfg) -> dict:
    """Verify BF16 stability, custom vs torch backend parity, and all three operator kill-switches on CUDA."""
    torch.manual_seed(cfg.seed)
    model = Cuttlefish31Transformer(cfg.model, cfg.kernels).cuda().eval()
    ids = torch.randint(2, cfg.model.vocab_size, (1, 32), device="cuda")
    cycles = cfg.model.default_eval_cycles

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        base, _, base_diag = model(ids, cycles=cycles, intra_doc_mask=False, return_diagnostics=True)
        _, _, deep_diag = model(
            ids, cycles=cfg.model.max_train_cycles, intra_doc_mask=False, return_diagnostics=True
        )
        diag_m = model(ids, cycles=cycles, intra_doc_mask=False, op_mode="diagonal")[0]
        frz = model(ids, cycles=cycles, intra_doc_mask=False, op_mode="freeze_c1")[0]
        nosq = model(ids, cycles=cycles, intra_doc_mask=False, op_mode="no_square")[0]

    assert base_diag is not None and deep_diag is not None
    check_spectral_norm(float(base_diag["op_spec_norm_max"]), context=f"check_kernels(C={cycles})")
    check_spectral_norm(
        float(deep_diag["op_spec_norm_max"]),
        context=f"check_kernels(C={cfg.model.max_train_cycles})",
    )

    for name, out in (("normal", base), ("diagonal", diag_m), ("freeze_c1", frz), ("no_square", nosq)):
        if not torch.isfinite(out).all():
            raise RuntimeError(f"Nonfinite BF16 output in Cuttlefish-31M mode {name}")
    if torch.equal(base, diag_m) or torch.equal(base, frz) or torch.equal(base, nosq):
        raise RuntimeError("Cuttlefish-31M fast-operator kill-switches had no effect")

    ref_model = Cuttlefish31Transformer(cfg.model).cuda().eval()
    ref_model.load_state_dict(model.state_dict())

    # 1. Strict FP32 end-to-end parity (free routing)
    with torch.no_grad():
        fp32_cus = model(ids, cycles=cycles, intra_doc_mask=False)[0]
        fp32_ref = ref_model(ids, cycles=cycles, intra_doc_mask=False)[0]
    fp32_err = (fp32_cus.float() - fp32_ref.float()).abs().max().item()
    if fp32_err > 1e-4:
        raise RuntimeError(f"Torch vs custom backend FP32 mismatch: max_err={fp32_err}")

    # 2. BF16 parity (identical top-2 MoE routing + free-routing mean error)
    ref_routes: list[torch.Tensor] = []
    orig_ref_route = ref_model.base.burrow_core.moe.route
    orig_cus_route = model.base.burrow_core.moe.route

    def _cap_route(*a, **kw):
        idx, w = orig_ref_route(*a, **kw)
        ref_routes.append(idx.clone())
        return idx, w

    ref_model.base.burrow_core.moe.route = _cap_route
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ref_out = ref_model(ids, cycles=cycles, intra_doc_mask=False)[0]
    finally:
        ref_model.base.burrow_core.moe.route = orig_ref_route

    step_i = [0]

    def _replay_route(feat, frozen_idx=None):
        i = step_i[0]
        step_i[0] += 1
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
        "op_spec_norm_max": float(base_diag["op_spec_norm_max"]),
        "op_spec_norm_max_deep": float(deep_diag["op_spec_norm_max"]),
        "diagonal_max_diff": (base.float() - diag_m.float()).abs().max().item(),
        "freeze_c1_max_diff": (base.float() - frz.float()).abs().max().item(),
        "no_square_max_diff": (base.float() - nosq.float()).abs().max().item(),
        "kill_switches_active": True,
    }


@torch.no_grad()
def measure(model: Cuttlefish31Transformer, ids: torch.Tensor, valid: torch.Tensor) -> dict:
    """Measure per-cycle Gear B fast-operator timing and operator contraction telemetry."""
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

    routing = model.routing_diagnostics(ids, valid)
    check_spectral_norm(float(routing["op_spec_norm_max"]), context="measure(eval)")
    return {
        "fast_op_ms_per_cycle": sum(a.elapsed_time(b) for a, b in events) / max(1, len(events)),
        "timing_positions": ids.numel(),
        "routing": routing,
    }


def main() -> None:
    run_preflight(
        parse_args,
        Cuttlefish31Transformer,
        CUTTLEFISH31_EXACT_PARAMS,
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
