"""Bounded Portia-28M GPU preflight: W=8 canvas stability, kill-switches, VRAM, isolation & cached decode."""

from __future__ import annotations

import torch

from models.mantis50.preflight import run_preflight
from models.portia28.config import PORTIA28_EXACT_PARAMS
from models.portia28.model import Portia28Transformer
from models.portia28.train import parse_args

# Exact training flags used by queues/portia28_pilot_100m.yaml (minus --stage/--run-name).
PILOT_TRAIN_ARGS = (
    "--pretrain-v2",
    "--micro-batch-size",
    "4",
    "--no-grad-ckpt",
    "--kernels",
    "custom",
)
PREFLIGHT_MAX_DEPTH_UPDATES = 20
PREFLIGHT_MAX_DEPTH_CYCLES = 8
PREFLIGHT_MAX_RESERVED_GIB = 12.0


def check_gradients(model: Portia28Transformer) -> None:
    """Confirm every Bidirectional Future-Canvas parameter receives finite non-zero gradients."""
    cv = model.canvas
    for name, p in (
        ("canvas.e_horizon", cv.e_horizon),
        ("canvas.w_canvas_init", cv.w_canvas_init.weight),
        ("canvas.canvas_attn_norm", cv.canvas_attn_norm.weight),
        ("canvas.w_q", cv.w_q.weight),
        ("canvas.w_k", cv.w_k.weight),
        ("canvas.w_v", cv.w_v.weight),
        ("canvas.w_o", cv.w_o.weight),
        ("canvas.q_norm", cv.q_norm.weight),
        ("canvas.k_norm", cv.k_norm.weight),
        ("canvas.b_rel", cv.b_rel),
        ("canvas.canvas_ffn_norm", cv.canvas_ffn_norm.weight),
        ("canvas.w_gate", cv.w_gate.weight),
        ("canvas.w_up", cv.w_up.weight),
        ("canvas.w_down", cv.w_down.weight),
        ("canvas.w_accept.weight", cv.w_accept.weight),
        ("canvas.w_accept.bias", cv.w_accept.bias),
    ):
        if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.norm().item() > 0:
            raise RuntimeError(f"Missing or nonfinite gradient in Portia-28M parameter {name}")


def check_kernels(cfg) -> dict:
    """Verify BF16 stability, custom vs torch backend parity, and future-canvas kill-switches on CUDA."""
    torch.manual_seed(cfg.seed)
    model = Portia28Transformer(cfg.model, cfg.kernels).cuda().eval()
    ids = torch.randint(2, cfg.model.vocab_size, (1, 32), device="cuda")
    cycles = cfg.model.default_eval_cycles

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        base = model(ids, cycles=cycles, intra_doc_mask=False)[0]
        causal = model(ids, cycles=cycles, intra_doc_mask=False, canvas_mode="causal")[0]
        diag_iso = model(ids, cycles=cycles, intra_doc_mask=False, canvas_mode="diagonal_isolated")[0]
        blk_c, _ = model.forward_canvas_block(ids, cycles=cycles, canvas_mode="causal", intra_doc_mask=False)
        blk_d, _ = model.forward_canvas_block(ids, cycles=cycles, canvas_mode="diagonal_isolated", intra_doc_mask=False)

    for name, out in (("normal", base), ("causal", causal), ("diagonal_isolated", diag_iso)):
        if not torch.isfinite(out).all():
            raise RuntimeError(f"Nonfinite BF16 output in Portia-28M mode {name}")
    if torch.equal(base, causal) or torch.equal(base, diag_iso) or torch.equal(blk_c, blk_d):
        raise RuntimeError("Portia-28M canvas kill-switches had no effect")

    ref_model = Portia28Transformer(cfg.model).cuda().eval()
    ref_model.load_state_dict(model.state_dict())

    # 1. Strict FP32 end-to-end parity (free routing)
    with torch.no_grad():
        fp32_cus = model(ids, cycles=cycles, intra_doc_mask=False)[0]
        fp32_ref = ref_model(ids, cycles=cycles, intra_doc_mask=False)[0]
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
        "causal_w0_max_diff": (base.float() - causal.float()).abs().max().item(),
        "diagonal_isolated_w0_max_diff": (base.float() - diag_iso.float()).abs().max().item(),
        "causal_vs_isolated_block_max_diff": (blk_c.float() - blk_d.float()).abs().max().item(),
        "kill_switches_active": True,
    }


@torch.no_grad()
def measure(model: Portia28Transformer, ids: torch.Tensor, valid: torch.Tensor) -> dict:
    """Measure per-cycle Gear B canvas-sync timing and acceptance-gate telemetry."""
    events = []
    orig_sync = model.canvas.sync_block

    def wrapped_sync(*args, **kwargs):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        out = orig_sync(*args, **kwargs)
        stop.record()
        events.append((start, stop))
        return out

    model.canvas.sync_block = wrapped_sync
    try:
        probe_ids = ids[:, :256]
        for _ in range(3):
            model.forward_hidden(probe_ids, cycles=model.cfg.default_eval_cycles, use_flex_mask=False)
        torch.cuda.synchronize()
    finally:
        model.canvas.sync_block = orig_sync

    return {
        "canvas_sync_ms_per_cycle": sum(a.elapsed_time(b) for a, b in events) / max(1, len(events)),
        "timing_positions": probe_ids.numel(),
        "routing": model.routing_diagnostics(ids[:, :256], valid[:, :256]),
    }


def main() -> None:
    run_preflight(
        parse_args,
        Portia28Transformer,
        PORTIA28_EXACT_PARAMS,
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
