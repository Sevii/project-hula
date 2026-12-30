"""Bounded Scorpion-32M GPU preflight: Thesis/Skeptic stability, conflict supervision, kill-switches, VRAM & decode."""

from __future__ import annotations

import torch

from models.mantis50.preflight import run_preflight
from models.scorpion32.config import SCORPION32_EXACT_PARAMS
from models.scorpion32.model import Scorpion32Transformer
from models.scorpion32.train import parse_args

# Exact training flags used by queues/scorpion32_pilot_100m.yaml (minus --stage/--run-name).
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


def check_gradients(model: Scorpion32Transformer) -> None:
    """Confirm every Skeptic Branch and Referee Gate parameter (including W_conf) receives finite non-zero gradients."""
    sk = model.skeptic
    rf = model.referee
    for name, p in (
        ("skeptic.attn_norm", sk.attn_norm.weight),
        ("skeptic.wq", sk.wq.weight),
        ("skeptic.wo", sk.wo.weight),
        ("skeptic.q_norm", sk.q_norm.weight),
        ("skeptic.mlp_norm", sk.mlp_norm.weight),
        ("skeptic.moe.router", sk.moe.router.weight),
        ("skeptic.moe.w_gate", sk.moe.w_gate),
        ("skeptic.moe.w_up", sk.moe.w_up),
        ("skeptic.moe.w_down", sk.moe.w_down),
        ("referee.w_ref_down", rf.w_ref_down.weight),
        ("referee.w_ref_up.weight", rf.w_ref_up.weight),
        ("referee.w_ref_up.bias", rf.w_ref_up.bias),
        ("referee.w_conf.weight", rf.w_conf.weight),
        ("referee.w_conf.bias", rf.w_conf.bias),
    ):
        if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.norm().item() > 0:
            raise RuntimeError(f"Missing or nonfinite gradient in Scorpion-32M parameter {name}")


def check_kernels(cfg) -> dict:
    """Verify BF16 stability, custom vs torch backend parity, and all three skeptic kill-switches on CUDA."""
    torch.manual_seed(cfg.seed)
    model = Scorpion32Transformer(cfg.model, cfg.kernels).cuda().eval()
    ids = torch.randint(2, cfg.model.vocab_size, (1, 32), device="cuda")
    cycles = cfg.model.default_eval_cycles

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        base = model(ids, cycles=cycles, intra_doc_mask=False)[0]
        off = model(ids, cycles=cycles, intra_doc_mask=False, skeptic_mode="off")[0]
        echo = model(ids, cycles=cycles, intra_doc_mask=False, skeptic_mode="echo_chamber")[0]
        veto = model(ids, cycles=cycles, intra_doc_mask=False, skeptic_mode="always_veto")[0]

    for name, out in (("normal", base), ("off", off), ("echo_chamber", echo), ("always_veto", veto)):
        if not torch.isfinite(out).all():
            raise RuntimeError(f"Nonfinite BF16 output in Scorpion-32M mode {name}")
    if torch.equal(base, off) or torch.equal(base, echo) or torch.equal(base, veto):
        raise RuntimeError("Scorpion-32M skeptic kill-switches had no effect")

    ref_model = Scorpion32Transformer(cfg.model).cuda().eval()
    ref_model.load_state_dict(model.state_dict())
    # 1. Strict FP32 parity across all custom ops (9 full adversarial cycles)
    with torch.no_grad():
        f32_cus = model(ids, cycles=cycles, intra_doc_mask=False)[0]
        f32_ref = ref_model(ids, cycles=cycles, intra_doc_mask=False)[0]
    fp32_err = (f32_cus - f32_ref).abs().max().item()
    if fp32_err > 1e-4:
        raise RuntimeError(f"Torch vs custom backend FP32 mismatch: max_err={fp32_err}")

    # 2. Free-routing BF16 parity (mean & p99 guard against single-token MoE/top-1 BF16 tie-flips)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ref_out = ref_model(ids, cycles=cycles, intra_doc_mask=False)[0]
    bf16_diff = (base.float() - ref_out.float()).abs()
    backend_mean_err = bf16_diff.mean().item()
    backend_p99_err = bf16_diff.quantile(0.99).item()
    if backend_mean_err > 2e-2 or backend_p99_err > 5e-2:
        raise RuntimeError(
            f"Torch vs custom backend BF16 mismatch: mean_err={backend_mean_err}, p99_err={backend_p99_err}"
        )

    # 3. B=1 cached decode BF16 parity (exercises 1-wave belief_probe, skeptic_moe, referee decode kernels)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        c_cus = model.make_cache(batch_size=1, max_seq_len=64, dtype=torch.bfloat16, device="cuda")
        c_ref = ref_model.make_cache(batch_size=1, max_seq_len=64, dtype=torch.bfloat16, device="cuda")
        model(ids[:, :-1], cycles=0, cache=c_cus, prefix_only=True, intra_doc_mask=False)
        ref_model(ids[:, :-1], cycles=0, cache=c_ref, prefix_only=True, intra_doc_mask=False)
        d_cus = model(ids[:, -1:], cycles=cycles, cache=c_cus, intra_doc_mask=False)[0]
        d_ref = ref_model(ids[:, -1:], cycles=cycles, cache=c_ref, intra_doc_mask=False)[0]
    decode_err = (d_cus.float() - d_ref.float()).abs().max().item()
    if not torch.isfinite(d_cus).all() or decode_err > 5e-2:
        raise RuntimeError(f"Torch vs custom B=1 decode BF16 mismatch: max_err={decode_err}")

    return {
        "custom_vs_torch_fp32_max_err": fp32_err,
        "custom_vs_torch_bf16_mean_err": backend_mean_err,
        "custom_vs_torch_bf16_p99_err": backend_p99_err,
        "custom_vs_torch_decode_bf16_max_err": decode_err,
        "off_max_diff": (base.float() - off.float()).abs().max().item(),
        "echo_chamber_max_diff": (base.float() - echo.float()).abs().max().item(),
        "always_veto_max_diff": (base.float() - veto.float()).abs().max().item(),
        "kill_switches_active": True,
    }


@torch.no_grad()
def measure(model: Scorpion32Transformer, ids: torch.Tensor, valid: torch.Tensor) -> dict:
    """Measure per-cycle adversarial step timing and Thesis/Skeptic reconciliation telemetry."""
    events = []
    orig_step = model._adversarial_step

    def wrapped_step(*args, **kwargs):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        out = orig_step(*args, **kwargs)
        stop.record()
        events.append((start, stop))
        return out

    model._adversarial_step = wrapped_step
    try:
        for _ in range(3):
            model.forward_hidden(ids, cycles=model.cfg.default_eval_cycles, use_flex_mask=False)
        torch.cuda.synchronize()
    finally:
        model._adversarial_step = orig_step

    return {
        "adversarial_ms_per_cycle": sum(a.elapsed_time(b) for a, b in events) / max(1, len(events)),
        "timing_positions": ids.numel(),
        "routing": model.routing_diagnostics(ids, valid),
    }


def main() -> None:
    run_preflight(
        parse_args,
        Scorpion32Transformer,
        SCORPION32_EXACT_PARAMS,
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
