"""Bounded Chameleon-38M GPU preflight: kernel parity, pre-materialized decode, VRAM & isolation."""

from __future__ import annotations

import torch

from models.chameleon38.config import CHAMELEON38_EXACT_PARAMS
from models.chameleon38.model import Chameleon38Transformer
from models.chameleon38.train import parse_args
from models.mantis50.preflight import run_preflight

# Exact training flags used by queues/chameleon38_pilot_100m.yaml (minus --stage/--run-name).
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


def check_gradients(model: Chameleon38Transformer) -> None:
    """Confirm every Chebyshev basis tensor, spectral mixer, and Gear B weight receives non-zero gradient."""
    cb = model.cheb_burrow
    for name, p in (
        ("w_q_basis", cb.w_q_basis),
        ("w_o_basis", cb.w_o_basis),
        ("w_gate_basis", cb.w_gate_basis),
        ("w_up_basis", cb.w_up_basis),
        ("w_down_basis", cb.w_down_basis),
        ("a_cheb", cb.a_cheb),
        ("g_cheb", cb.g_cheb),
        ("compare.qk", model.compare.qk.weight),
        ("compare.gate", model.compare.gate.weight),
        ("compare.up", model.compare.up.weight),
        ("compare.down", model.compare.down.weight),
    ):
        if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.norm().item() > 0:
            raise RuntimeError(f"Missing or nonfinite gradient in Chameleon-38M parameter {name}")


def check_kernels(cfg) -> dict:
    """Verify dynamic vs. pre-materialized BF16 parity and custom mHC/CompareLanes parity."""
    torch.manual_seed(cfg.seed)
    model = Chameleon38Transformer(cfg.model, cfg.kernels).cuda().eval()
    ids = torch.randint(2, cfg.model.vocab_size, (1, 32), device="cuda")

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        dyn_logits = model(ids, cycles=9, intra_doc_mask=False, use_materialized=False)[0]
        mat_logits = model(ids, cycles=9, intra_doc_mask=False, use_materialized=True)[0]
        mid_logits = model(ids, cycles=9, intra_doc_mask=False, cheb_mode="freeze_tau_mid")[0]
        rev_logits = model(ids, cycles=9, intra_doc_mask=False, cheb_mode="reverse_tau")[0]

    # Verify inference_mode checkpoint loading & materialization parity (matches shared evaluation runner)
    with torch.inference_mode():
        inf_model = Chameleon38Transformer(cfg.model, cfg.kernels).cuda().eval()
        inf_model.load_state_dict(model.state_dict())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            inf_mat_logits = inf_model(ids, cycles=9, intra_doc_mask=False, use_materialized=True)[0]

    mat_err = (dyn_logits.float() - mat_logits.float()).abs().max().item()
    inf_mat_err = (dyn_logits.float() - inf_mat_logits.float()).abs().max().item()
    if mat_err > 1e-2 or inf_mat_err > 1e-2:
        raise RuntimeError(
            f"Dynamic vs pre-materialized BF16 mismatch: max_err={mat_err}, inf_err={inf_mat_err}"
        )
    if torch.equal(dyn_logits, mid_logits) or torch.equal(dyn_logits, rev_logits):
        raise RuntimeError("Chebyshev depth kill-switches did not change logits")

    # Verify custom vs torch backend parity on forward logits
    model_torch = Chameleon38Transformer(cfg.model).cuda().eval()
    model_torch.load_state_dict(model.state_dict())
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ref_logits = model_torch(ids, cycles=9, intra_doc_mask=False, use_materialized=False)[0]
    backend_err = (dyn_logits.float() - ref_logits.float()).abs().max().item()
    if backend_err > 5e-2:
        raise RuntimeError(f"Torch vs custom backend BF16 mismatch: max_err={backend_err}")

    return {
        "mat_vs_dyn_bf16_max_err": mat_err,
        "inference_mode_mat_bf16_max_err": inf_mat_err,
        "custom_vs_torch_bf16_max_err": backend_err,
        "kill_switches_active": True,
    }


@torch.no_grad()
def measure(model: Chameleon38Transformer, ids: torch.Tensor, valid: torch.Tensor) -> dict:
    """Measure Chebyshev spectral diversity and basis synthesis overhead vs full 9-layer forward."""
    synth_events: list[tuple[torch.cuda.Event, torch.cuda.Event, int]] = []
    orig_synth = model.cheb_burrow.synthesize_layer
    orig_synth_all = model.cheb_burrow.synthesize_all

    def wrapped_synth(*args, **kwargs):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        out = orig_synth(*args, **kwargs)
        stop.record()
        synth_events.append((start, stop, 1))
        return out

    def wrapped_synth_all(*args, **kwargs):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        out = orig_synth_all(*args, **kwargs)
        stop.record()
        n_layers = int(args[0].shape[0]) if args else 9
        synth_events.append((start, stop, max(1, n_layers)))
        return out

    model.cheb_burrow.synthesize_layer = wrapped_synth
    model.cheb_burrow.synthesize_all = wrapped_synth_all
    try:
        for _ in range(3):
            model.forward_hidden(ids, cycles=9, use_flex_mask=False, use_materialized=False)
        torch.cuda.synchronize()
    finally:
        model.cheb_burrow.synthesize_layer = orig_synth
        model.cheb_burrow.synthesize_all = orig_synth_all

    total_layers = sum(n for _, _, n in synth_events)
    synth_ms_per_layer = sum(a.elapsed_time(b) for a, b, _ in synth_events) / max(1, total_layers)
    return {
        "synth_ms_per_layer": synth_ms_per_layer,
        "timing_positions": ids.numel(),
        "routing": model.routing_diagnostics(ids, valid),
    }


def main() -> None:
    run_preflight(
        parse_args,
        Chameleon38Transformer,
        CHAMELEON38_EXACT_PARAMS,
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
