"""Bounded Termite-35M GPU preflight: torus wave isolation, dark-cell shielding, VRAM & cached decode."""

from __future__ import annotations

import torch

from models.mantis50.preflight import run_preflight
from models.termite35.config import TERMITE35_EXACT_PARAMS
from models.termite35.model import Termite35Transformer
from models.termite35.train import parse_args, termite35_custom_kernels
from shared.kernels.registry import KernelConfig

# Exact training flags used by queues/termite35_pilot_100m.yaml (minus --stage/--run-name).
PILOT_TRAIN_ARGS = (
    "--pretrain-v2",
    "--micro-batch-size",
    "2",
    "--no-grad-ckpt",
    "--kernels",
    "custom",
)
PREFLIGHT_MAX_DEPTH_UPDATES = 20
PREFLIGHT_MAX_DEPTH_CYCLES = 10
PREFLIGHT_MAX_RESERVED_GIB = 12.0


def check_gradients(model: Termite35Transformer) -> None:
    """Confirm every Torus Cellular Automaton parameter (and every per-cell slice) receives finite non-zero gradients."""
    tr = model.torus
    per_cell_params = {
        "e_cell",
        "w_q_sense",
        "w_o_sense",
        "w_send",
        "w_recv",
        "g_self",
        "g_seed",
        "cell_norm1",
        "cell_norm2",
        "even_w_gate",
        "even_w_up",
        "even_w_down",
        "odd_w_gate",
        "odd_w_up",
        "odd_w_down",
        "w_cell",
    }
    for name, p in (
        ("w_scatter", tr.w_scatter.weight),
        ("e_cell", tr.e_cell),
        ("w_q_sense", tr.w_q_sense),
        ("w_o_sense", tr.w_o_sense),
        ("q_sense_norm", tr.q_sense_norm.weight),
        ("w_send", tr.w_send),
        ("w_recv", tr.w_recv),
        ("g_self", tr.g_self),
        ("g_seed", tr.g_seed),
        ("cell_norm1", tr.cell_norm1),
        ("cell_norm2", tr.cell_norm2),
        ("even_w_gate", tr.even_w_gate),
        ("even_w_up", tr.even_w_up),
        ("even_w_down", tr.even_w_down),
        ("odd_w_gate", tr.odd_w_gate),
        ("odd_w_up", tr.odd_w_up),
        ("odd_w_down", tr.odd_w_down),
        ("w_gather", tr.w_gather.weight),
        ("w_cell", tr.w_cell),
    ):
        if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.norm().item() > 0:
            raise RuntimeError(f"Missing or nonfinite gradient in Termite-35M parameter {name}")
        if name in per_cell_params:
            row_norms = p.grad.reshape(p.shape[0], -1).abs().sum(dim=-1)
            if not bool((row_norms > 0).all().item()):
                dead = (row_norms == 0).nonzero(as_tuple=False).flatten().tolist()
                raise RuntimeError(f"Dead zero-gradient cell rows {dead} in Termite-35M parameter {name}")


def check_kernels(cfg) -> dict:
    """Verify BF16 custom-vs-torch parity and all three causal torus kill-switches on CUDA."""
    torch.manual_seed(cfg.seed)
    model = Termite35Transformer(cfg.model, cfg.kernels).cuda().eval()
    ref_model = Termite35Transformer(cfg.model, KernelConfig(default="torch")).cuda().eval()
    ref_model.load_state_dict(model.state_dict(), strict=True)
    ids = torch.randint(2, cfg.model.vocab_size, (1, 32), device="cuda")
    cycles = cfg.model.default_eval_cycles

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        base = model(ids, cycles=cycles, intra_doc_mask=False)[0]
        ref_out = ref_model(ids, cycles=cycles, intra_doc_mask=False)[0]
        sever = model(ids, cycles=cycles, intra_doc_mask=False, torus_mode="sever_channels")[0]
        mean_f = model(ids, cycles=cycles, intra_doc_mask=False, torus_mode="mean_field_collapse")[0]
        no_dark = model(ids, cycles=cycles, intra_doc_mask=False, torus_mode="zero_dark_cells")[0]

    for name, out in (("base", base), ("sever", sever), ("mean_field", mean_f), ("zero_dark", no_dark)):
        if not torch.isfinite(out).all():
            raise RuntimeError(f"Nonfinite BF16 output in Termite-35M mode {name}")
    if torch.equal(base, sever) or torch.equal(base, mean_f) or torch.equal(base, no_dark):
        raise RuntimeError("Termite-35M torus kill-switches had no effect")

    custom_max_diff = (base.float() - ref_out.float()).abs().max().item()
    return {
        "custom_vs_torch_max_diff": custom_max_diff,
        "sever_max_diff": (base.float() - sever.float()).abs().max().item(),
        "mean_field_max_diff": (base.float() - mean_f.float()).abs().max().item(),
        "zero_dark_max_diff": (base.float() - no_dark.float()).abs().max().item(),
        "kill_switches_active": True,
    }


@torch.no_grad()
def measure(model: Termite35Transformer, ids: torch.Tensor, valid: torch.Tensor) -> dict:
    """Measure per-tick torus step time and spatial dark/sensory cell telemetry."""
    events = []
    orig_step = model.torus.step

    def wrapped_step(*args, **kwargs):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        out = orig_step(*args, **kwargs)
        stop.record()
        events.append((start, stop))
        return out

    model.torus.step = wrapped_step
    try:
        for _ in range(3):
            model.forward_hidden(ids, cycles=model.cfg.default_eval_cycles, use_flex_mask=False)
        torch.cuda.synchronize()
    finally:
        model.torus.step = orig_step

    return {
        "torus_ms_per_tick": sum(a.elapsed_time(b) for a, b in events) / max(1, len(events)),
        "timing_positions": ids.numel(),
        "routing": model.routing_diagnostics(ids, valid),
    }


def main() -> None:
    run_preflight(
        parse_args,
        Termite35Transformer,
        TERMITE35_EXACT_PARAMS,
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
