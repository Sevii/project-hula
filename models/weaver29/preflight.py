"""Bounded Weaver-29M GPU preflight: FSQ STE stability, kill-switches, VRAM, isolation & cached decode."""

from __future__ import annotations

import torch

from models.mantis50.preflight import run_preflight
from models.weaver29.config import WEAVER29_EXACT_PARAMS
from models.weaver29.model import Weaver29Transformer
from models.weaver29.train import parse_args

# Exact training flags used by queues/weaver29_pilot_100m.yaml (minus --stage/--run-name).
PILOT_TRAIN_ARGS = (
    "--pretrain-v2",
    "--micro-batch-size",
    "4",
    "--no-grad-ckpt",
    "--kernels",
    "custom",
)
PREFLIGHT_MAX_DEPTH_UPDATES = 20
PREFLIGHT_MAX_DEPTH_CYCLES = 12
PREFLIGHT_MAX_RESERVED_GIB = 12.0


def check_gradients(model: Weaver29Transformer) -> None:
    """Confirm every FSQ Opcode Tape Gear parameter receives finite non-zero gradients."""
    fg = model.fsq_gear
    for name, p in (
        ("w_to_fsq", fg.w_to_fsq.weight),
        ("fsq_scale", fg.fsq_scale),
        ("fsq_shift", fg.fsq_shift),
        ("w_from_fsq", fg.w_from_fsq.weight),
        ("e_step", fg.e_step),
        ("tape_norm", fg.tape_norm.weight),
        ("w_q_t", fg.w_q_t.weight),
        ("w_k_t", fg.w_k_t.weight),
        ("w_v_t", fg.w_v_t.weight),
        ("w_o_t", fg.w_o_t.weight),
        ("w_gate", fg.w_gate.weight),
        ("w_up", fg.w_up.weight),
        ("w_down", fg.w_down.weight),
        ("w_write.weight", fg.w_write.weight),
        ("w_write.bias", fg.w_write.bias),
    ):
        if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.norm().item() > 0:
            raise RuntimeError(f"Missing or nonfinite gradient in Weaver-29M parameter {name}")
    e_row_norms = fg.e_step.grad.abs().sum(dim=-1)
    if not bool((e_row_norms > 0).all().item()):
        dead = (e_row_norms == 0).nonzero(as_tuple=False).flatten().tolist()
        raise RuntimeError(f"Dead zero-gradient step-basis rows {dead} in Weaver-29M e_step")


def check_kernels(cfg) -> dict:
    """Verify BF16 stability, custom vs torch backend parity, and FSQ kill-switches on CUDA."""
    torch.manual_seed(cfg.seed)
    model = Weaver29Transformer(cfg.model, cfg.kernels).cuda().eval()
    ids = torch.randint(2, cfg.model.vocab_size, (1, 32), device="cuda")

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        base = model(ids, cycles=9, intra_doc_mask=False)[0]
        cont = model(ids, cycles=9, intra_doc_mask=False, fsq_mode="continuous_bypass")[0]
        corr = model(ids, cycles=9, intra_doc_mask=False, fsq_mode="corrupt_tape_step", corrupt_step=2)[0]

    for name, out in (("fsq", base), ("continuous_bypass", cont), ("corrupt_tape_step", corr)):
        if not torch.isfinite(out).all():
            raise RuntimeError(f"Nonfinite BF16 output in Weaver-29M mode {name}")
    if torch.equal(base, cont) or torch.equal(base, corr):
        raise RuntimeError("Weaver-29M FSQ kill-switches had no effect")

    ref_model = Weaver29Transformer(cfg.model).cuda().eval()
    ref_model.load_state_dict(model.state_dict())

    # 1. Strict FP32 end-to-end parity (free routing, discrete FSQ)
    with torch.no_grad():
        fp32_cus = model(ids, cycles=9, intra_doc_mask=False)[0]
        fp32_ref = ref_model(ids, cycles=9, intra_doc_mask=False)[0]
    fp32_err = (fp32_cus.float() - fp32_ref.float()).abs().max().item()
    if fp32_err > 1e-4:
        raise RuntimeError(f"Torch vs custom backend FP32 mismatch: max_err={fp32_err}")

    # 2. BF16 parity (matched top-2 MoE routing + free-routing mean error)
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
            ref_out = ref_model(ids, cycles=9, intra_doc_mask=False)[0]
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
            matched_out = model(ids, cycles=9, intra_doc_mask=False)[0]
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
        "continuous_bypass_max_diff": (base.float() - cont.float()).abs().max().item(),
        "corrupt_step_max_diff": (base.float() - corr.float()).abs().max().item(),
        "kill_switches_active": True,
    }


@torch.no_grad()
def measure(model: Weaver29Transformer, ids: torch.Tensor, valid: torch.Tensor) -> dict:
    """Measure full per-cycle Gear B timing (pool, FSQ emit, K/V proj, tape stack, read & update) and opcode richness."""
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
            model.forward_hidden(ids, cycles=9, use_flex_mask=False)
        torch.cuda.synchronize()
    finally:
        model._gear_b_step = orig_gear_b

    return {
        "fsq_gear_ms_per_cycle": sum(a.elapsed_time(b) for a, b in events) / max(1, len(events)),
        "timing_positions": ids.numel(),
        "routing": model.routing_diagnostics(ids, valid),
    }


def main() -> None:
    run_preflight(
        parse_args,
        Weaver29Transformer,
        WEAVER29_EXACT_PARAMS,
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
