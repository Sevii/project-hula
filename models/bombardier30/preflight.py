"""Bounded Bombardier-30M GPU preflight: double-backward safety, <=12 GiB VRAM, kill-switches & R=0 prefill."""

from __future__ import annotations

import torch

from models.bombardier30.config import BOMBARDIER30_EXACT_PARAMS
from models.bombardier30.model import Bombardier30Transformer
from models.bombardier30.train import parse_args
from models.mantis50.preflight import run_preflight

# Exact training flags used by queues/bombardier30_pilot_100m.yaml (minus --stage/--run-name).
PILOT_TRAIN_ARGS = (
    "--pretrain-v2",
    "--micro-batch-size",
    "2",
    "--no-grad-ckpt",
    "--kernels",
    "custom",
)
PREFLIGHT_MAX_DEPTH_UPDATES = 20
PREFLIGHT_MAX_DEPTH_CYCLES = 8
PREFLIGHT_MAX_RESERVED_GIB = 12.0


def check_gradients(model: Bombardier30Transformer) -> None:
    """Confirm EnergyCritic, Quadratic Energy Head, Preconditioner, Tangent & Post-Anchor have finite non-zero grads."""
    checked: list[tuple[str, torch.nn.Parameter]] = [
        ("critic.w_energy.weight", model.critic.w_energy.weight),
        ("precond.w_p1.weight", model.precond.w_p1.weight),
        ("precond.w_p2.weight", model.precond.w_p2.weight),
        ("precond.w_p2.bias", model.precond.w_p2.bias),
        ("precond.log_eta", model.precond.log_eta),
        ("precond.w_tangent.weight", model.precond.w_tangent.weight),
        ("post_anchor.w_up.weight", model.post_anchor.w_up.weight),
    ]
    for i, blk in enumerate(model.critic.blocks):
        checked.extend(
            [
                (f"critic.blocks.{i}.wq.weight", blk.wq.weight),
                (f"critic.blocks.{i}.wo.weight", blk.wo.weight),
                (f"critic.blocks.{i}.w_gate.weight", blk.w_gate.weight),
                (f"critic.blocks.{i}.w_up.weight", blk.w_up.weight),
                (f"critic.blocks.{i}.w_down.weight", blk.w_down.weight),
            ]
        )
    for name, p in checked:
        if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.norm().item() > 0:
            raise RuntimeError(f"Missing or nonfinite gradient in Bombardier-30M parameter {name}")


def check_kernels(cfg) -> dict:
    """Verify BF16 stability, custom vs torch backend parity, and flip_sign / random_direction kill-switches."""
    torch.manual_seed(cfg.seed)
    model = Bombardier30Transformer(cfg.model, cfg.kernels).cuda().eval()
    ids = torch.randint(2, cfg.model.vocab_size, (1, 32), device="cuda")
    r_eval = cfg.model.default_eval_cycles

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        base = model(ids, cycles=r_eval, intra_doc_mask=False)[0]
        flipped = model(ids, cycles=r_eval, intra_doc_mask=False, grad_mode="flip_sign")[0]
        rand_dir = model(ids, cycles=r_eval, intra_doc_mask=False, grad_mode="random_direction")[0]

    for name, out in (("normal", base), ("flip_sign", flipped), ("random_direction", rand_dir)):
        if not torch.isfinite(out).all():
            raise RuntimeError(f"Nonfinite BF16 output in Bombardier-30M mode {name}")
    if torch.equal(base, flipped) or torch.equal(base, rand_dir):
        raise RuntimeError("Bombardier-30M energy-gradient kill-switches had no effect")

    ref_model = Bombardier30Transformer(cfg.model).cuda().eval()
    ref_model.load_state_dict(model.state_dict())
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ref_out = ref_model(ids, cycles=r_eval, intra_doc_mask=False)[0]
    backend_err = (base.float() - ref_out.float()).abs().max().item()
    if backend_err > 5e-2:
        raise RuntimeError(f"Torch vs custom backend BF16 mismatch: max_err={backend_err}")

    return {
        "custom_vs_torch_bf16_max_err": backend_err,
        "flip_sign_max_diff": (base.float() - flipped.float()).abs().max().item(),
        "random_direction_max_diff": (base.float() - rand_dir.float()).abs().max().item(),
        "kill_switches_active": True,
    }


@torch.no_grad()
def measure(model: Bombardier30Transformer, ids: torch.Tensor, valid: torch.Tensor) -> dict:
    """Measure per-step energy-gradient descent telemetry and Best-of-4 restart energy selection."""
    probe = ids[:, :64]
    diag = model.routing_diagnostics(probe, valid[:, :64])
    _, e_k = model.predict_best_of_k(probe, k_restarts=4, cycles=model.cfg.default_eval_cycles)
    return {
        "routing": diag,
        "best_of_4_min_energy": float(e_k.min(dim=-1).values.mean().item()),
        "best_of_4_mean_energy": float(e_k.mean().item()),
    }


def main() -> None:
    run_preflight(
        parse_args,
        Bombardier30Transformer,
        BOMBARDIER30_EXACT_PARAMS,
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
