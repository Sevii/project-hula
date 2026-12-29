"""Bounded Weaver-29M GPU preflight: FSQ STE stability, kill-switches, VRAM, isolation & cached decode."""

from __future__ import annotations

import torch

from models.mantis50.preflight import run_preflight
from models.weaver29.config import WEAVER29_EXACT_PARAMS
from models.weaver29.model import Weaver29Transformer
from models.weaver29.train import parse_args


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
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ref_out = ref_model(ids, cycles=9, intra_doc_mask=False)[0]
    backend_err = (base.float() - ref_out.float()).abs().max().item()
    if backend_err > 5e-2:
        raise RuntimeError(f"Torch vs custom backend BF16 mismatch: max_err={backend_err}")

    return {
        "custom_vs_torch_bf16_max_err": backend_err,
        "continuous_bypass_max_diff": (base.float() - cont.float()).abs().max().item(),
        "corrupt_step_max_diff": (base.float() - corr.float()).abs().max().item(),
        "kill_switches_active": True,
    }


@torch.no_grad()
def measure(model: Weaver29Transformer, ids: torch.Tensor, valid: torch.Tensor) -> dict:
    """Measure per-cycle FSQ tape emission/read timing and discrete opcode richness."""
    events = []
    orig_read = model.fsq_gear.read_and_update

    def wrapped_read(*args, **kwargs):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        out = orig_read(*args, **kwargs)
        stop.record()
        events.append((start, stop))
        return out

    model.fsq_gear.read_and_update = wrapped_read
    try:
        for _ in range(3):
            model.forward_hidden(ids, cycles=9, use_flex_mask=False)
        torch.cuda.synchronize()
    finally:
        model.fsq_gear.read_and_update = orig_read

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
    )


if __name__ == "__main__":
    main()
