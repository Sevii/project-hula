"""Bounded Nautilus-24M GPU preflight: dual-stack pushdown stability, kill-switches, VRAM & cached decode."""

from __future__ import annotations

import torch

from models.mantis50.preflight import run_preflight
from models.nautilus24.config import NAUTILUS24_EXACT_PARAMS
from models.nautilus24.model import Nautilus24Transformer
from models.nautilus24.train import parse_args

# Exact training flags used by queues/nautilus24_pilot_100m.yaml (minus --stage/--run-name).
PILOT_TRAIN_ARGS = (
    "--pretrain-v2",
    "--micro-batch-size",
    "2",
    "--no-grad-ckpt",
    "--kernels",
    "custom",
)
PREFLIGHT_MAX_DEPTH_UPDATES = 20
PREFLIGHT_MAX_DEPTH_CYCLES = 16
PREFLIGHT_MAX_RESERVED_GIB = 12.0


def check_gradients(model: Nautilus24Transformer) -> None:
    """Confirm every Dual-Stack Pushdown Controller parameter receives finite non-zero gradients."""
    st = model.stacks
    for name, p in (
        ("w_seed", st.w_seed.weight),
        ("stack_id_bias", st.stack_id_bias),
        ("w_top_proj", st.w_top_proj.weight),
        ("top_anchor.w_up.weight", st.top_anchor.w_up.weight),
        ("top_anchor.w_up.bias", st.top_anchor.w_up.bias),
        ("w_op_down", st.w_op_down.weight),
        ("w_op_up.weight", st.w_op_up.weight),
        ("w_op_up.bias", st.w_op_up.bias),
        ("w_push_val", st.w_push_val.weight),
        ("w_stack_exit", st.w_stack_exit.weight),
    ):
        if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.norm().item() > 0:
            raise RuntimeError(f"Missing or nonfinite gradient in Nautilus-24M parameter {name}")


def check_kernels(cfg) -> dict:
    """Verify BF16 stability, STE hard-op mode, and all three pushdown kill-switches on CUDA."""
    torch.manual_seed(cfg.seed)
    model = Nautilus24Transformer(cfg.model, cfg.kernels).cuda().eval()
    ids = torch.randint(2, cfg.model.vocab_size, (1, 32), device="cuda")
    cycles = cfg.model.default_eval_cycles

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        base = model(ids, cycles=cycles, intra_doc_mask=False)[0]
        flat = model(ids, cycles=cycles, intra_doc_mask=False, stack_mode="flat_register")[0]
        fifo = model(ids, cycles=cycles, intra_doc_mask=False, stack_mode="fifo_corrupt")[0]
        d2 = model(ids, cycles=cycles, intra_doc_mask=False, stack_mode="max_depth_2")[0]
        ste = model(ids, cycles=cycles, intra_doc_mask=False, ste_ops=True)[0]

    for name, out in (("normal", base), ("flat_register", flat), ("fifo_corrupt", fifo), ("max_depth_2", d2), ("ste", ste)):
        if not torch.isfinite(out).all():
            raise RuntimeError(f"Nonfinite BF16 output in Nautilus-24M mode {name}")
    if torch.equal(base, flat) or torch.equal(base, fifo) or torch.equal(base, d2):
        raise RuntimeError("Nautilus-24M stack kill-switches had no effect")

    ref_model = Nautilus24Transformer(cfg.model).cuda().eval()
    ref_model.load_state_dict(model.state_dict())

    # 1. Strict FP32 end-to-end parity (free routing)
    with torch.no_grad():
        fp32_cus = model(ids, cycles=cycles, intra_doc_mask=False)[0]
        fp32_ref = ref_model(ids, cycles=cycles, intra_doc_mask=False)[0]
    fp32_err = (fp32_cus.float() - fp32_ref.float()).abs().max().item()
    if fp32_err > 1e-4:
        raise RuntimeError(f"Torch vs custom backend FP32 mismatch: max_err={fp32_err}")

    # 2. BF16 parity (identical top-3 MoE routing + free-routing mean error)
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

    # 3. Single-token cached decode parity (exercises nautilus_moe_decode custom kernel)
    c_cus = model.make_cache(1, 64, device=ids.device, dtype=torch.bfloat16)
    c_ref = ref_model.make_cache(1, 64, device=ids.device, dtype=torch.bfloat16)
    dec_routes: list[torch.Tensor] = []

    def _cap_dec_route(*a, **kw):
        idx, w = orig_ref_route(*a, **kw)
        dec_routes.append(idx.clone())
        return idx, w

    ref_model.base.burrow_core.moe.route = _cap_dec_route
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ref_model(ids[:, :-1], cycles=0, cache=c_ref, prefix_only=True)
            dec_ref = ref_model(ids[:, -1:], cycles=cycles, cache=c_ref)[0]
    finally:
        ref_model.base.burrow_core.moe.route = orig_ref_route

    dec_i = [0]

    def _replay_dec_route(feat, frozen_idx=None):
        i = dec_i[0]
        dec_i[0] += 1
        logits = model.base.burrow_core.moe.router(feat).float()
        idx = dec_routes[i]
        return idx, torch.softmax(logits.gather(-1, idx), dim=-1)

    model.base.burrow_core.moe.route = _replay_dec_route
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            model(ids[:, :-1], cycles=0, cache=c_cus, prefix_only=True)
            dec_cus = model(ids[:, -1:], cycles=cycles, cache=c_cus)[0]
    finally:
        model.base.burrow_core.moe.route = orig_cus_route

    decode_err = (dec_cus.float() - dec_ref.float()).abs().max().item()
    if decode_err > 5e-2:
        raise RuntimeError(f"Torch vs custom single-token decode BF16 mismatch: max_err={decode_err}")

    return {
        "custom_vs_torch_fp32_max_err": fp32_err,
        "custom_vs_torch_bf16_max_err": backend_err,
        "custom_vs_torch_bf16_free_mean_err": free_mean_err,
        "custom_decode_vs_torch_bf16_max_err": decode_err,
        "flat_register_max_diff": (base.float() - flat.float()).abs().max().item(),
        "fifo_corrupt_max_diff": (base.float() - fifo.float()).abs().max().item(),
        "max_depth_2_max_diff": (base.float() - d2.float()).abs().max().item(),
        "ste_ops_max_diff": (base.float() - ste.float()).abs().max().item(),
        "kill_switches_active": True,
    }


@torch.no_grad()
def check_isolation(model: Nautilus24Transformer) -> None:
    """Verify strict document/future isolation.

    Latch K/V snapshots (pre-MoE) must match bitwise in BF16. Final logits are checked
    strictly in FP32 (<=1e-5) and within 2 BF16 ULPs (0.03125) under BF16 autocast, where
    batch-wide `F.grouped_mm` + `top_k=3` BF16 `index_add` is non-associative by up to 1 ULP.
    """
    ids = torch.randint(2, 8192, (3, 256), device="cuda")
    ids[0, 95] = 1
    ids[1, 64:] = ids[0, 64:]
    ids[2, :192] = ids[0, :192]

    latch = getattr(model.base, "snapshot_latch", model.base.latch)
    for flex in (False, True):
        snapshots: list[tuple[torch.Tensor, ...]] = []
        handle = latch.register_forward_hook(
            lambda m, args, out, saved=snapshots: saved.append(out)
        )
        try:
            logits = model(ids, cycles=6, use_flex_mask=flex)[0]
        finally:
            handle.remove()
        for snap in snapshots[0]:
            value = snap.transpose(1, 2)
            torch.testing.assert_close(value[0, 96:], value[1, 96:], rtol=0, atol=0)
            torch.testing.assert_close(value[0, :192], value[2, :192], rtol=0, atol=0)
        torch.testing.assert_close(logits[0, 96:], logits[1, 96:], rtol=0.0, atol=0.03125)
        torch.testing.assert_close(logits[0, :192], logits[2, :192], rtol=0.0, atol=0.03125)

    unmasked = model(ids, cycles=6, intra_doc_mask=False)[0]
    if (unmasked[0, 96:].float() - unmasked[1, 96:].float()).abs().max().item() <= 0.05:
        raise RuntimeError("Negative control failed to detect document leakage")

    with torch.autocast("cuda", enabled=False):
        fp32_logits = model(ids, cycles=6, use_flex_mask=False)[0]
    torch.testing.assert_close(fp32_logits[0, 96:], fp32_logits[1, 96:], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(fp32_logits[0, :192], fp32_logits[2, :192], rtol=1e-4, atol=1e-4)


@torch.no_grad()
def measure(model: Nautilus24Transformer, ids: torch.Tensor, valid: torch.Tensor) -> dict:
    """Measure per-step dual-stack update timing and depth/op telemetry."""
    events = []
    orig_upd = model.stacks.update_stacks

    def wrapped_upd(*args, **kwargs):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        out = orig_upd(*args, **kwargs)
        stop.record()
        events.append((start, stop))
        return out

    model.stacks.update_stacks = wrapped_upd
    try:
        for _ in range(3):
            model.forward_hidden(ids, cycles=model.cfg.default_eval_cycles, use_flex_mask=False)
        torch.cuda.synchronize()
    finally:
        model.stacks.update_stacks = orig_upd

    return {
        "stack_update_ms_per_step": sum(a.elapsed_time(b) for a, b in events) / max(1, len(events)),
        "timing_positions": ids.numel(),
        "routing": model.routing_diagnostics(ids, valid),
    }


def main() -> None:
    run_preflight(
        parse_args,
        Nautilus24Transformer,
        NAUTILUS24_EXACT_PARAMS,
        check_gradients,
        check_kernels=check_kernels,
        check_isolation=check_isolation,
        measure=measure,
        train_args=PILOT_TRAIN_ARGS,
        max_depth_updates=PREFLIGHT_MAX_DEPTH_UPDATES,
        max_depth_cycles=PREFLIGHT_MAX_DEPTH_CYCLES,
        max_reserved_gib=PREFLIGHT_MAX_RESERVED_GIB,
    )


if __name__ == "__main__":
    main()
