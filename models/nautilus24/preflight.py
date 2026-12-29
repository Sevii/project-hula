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
    "torch",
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

    return {
        "flat_register_max_diff": (base.float() - flat.float()).abs().max().item(),
        "fifo_corrupt_max_diff": (base.float() - fifo.float()).abs().max().item(),
        "max_depth_2_max_diff": (base.float() - d2.float()).abs().max().item(),
        "ste_ops_max_diff": (base.float() - ste.float()).abs().max().item(),
        "kill_switches_active": True,
    }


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
        measure=measure,
        train_args=PILOT_TRAIN_ARGS,
        max_depth_updates=PREFLIGHT_MAX_DEPTH_UPDATES,
        max_depth_cycles=PREFLIGHT_MAX_DEPTH_CYCLES,
        max_reserved_gib=PREFLIGHT_MAX_RESERVED_GIB,
    )


if __name__ == "__main__":
    main()
