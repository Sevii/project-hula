"""Diagnose Nautilus-24M 800M STE cooldown shock, kernel vs PyTorch backward parity, and inference STE/kill-switches."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any

import torch

from models import load_model_from_ckpt
from models.kestrel25.data import training_loader, validation_data
from models.kestrel25.recovery import load_checkpoint
from models.mantis50.data import next_batch
from models.mantis50.nextgen_data import build_role_weights_for_cfg
from models.mantis50.training import _gradients, build_optimizer
from models.nautilus24.config import Nautilus24TrainConfig
from models.nautilus24.model import Nautilus24Transformer
from models.nautilus24.train import nautilus24_custom_kernels
from shared.kernels.registry import KernelConfig
from shared.optim import evaluate_val_losses, restore_rng_state


def _top_param_grads(
    model: torch.nn.Module, k: int = 12, *, unclip_scale: float = 1.0
) -> list[dict[str, Any]]:
    rows = []
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        gf = p.grad.detach().float()
        norm = float(gf.norm().item())
        max_abs = float(gf.abs().max().item())
        rows.append(
            {
                "name": name,
                "norm": norm * unclip_scale,
                "clipped_norm": norm,
                "max_abs": max_abs * unclip_scale,
                "finite": bool(torch.isfinite(gf).all()),
            }
        )
    rows.sort(key=lambda r: (not r["finite"], r["norm"]), reverse=True)
    return rows[:k]


@torch.no_grad()
def _eval_checkpoint_modes(
    ckpt_path: Path,
    cfg: Nautilus24TrainConfig,
    val_batches: dict[str, Any],
    val_weights: dict[str, float],
    device: torch.device,
) -> dict[str, Any]:
    del cfg
    model, state = load_model_from_ckpt(ckpt_path, device, kernel_backend="custom")
    assert isinstance(model, Nautilus24Transformer)
    model.eval()
    orig_ste = bool(model.stacks.ste_ops)
    orig_tau = float(model.stacks.op_tau.item())
    del state

    out: dict[str, Any] = {
        "ckpt": str(ckpt_path),
        "saved_op_tau": orig_tau,
        "saved_ste_ops": orig_ste,
        "modes": {},
    }
    for ste_flag in (False, True):
        key = "ste_true" if ste_flag else "ste_false"
        bucket: dict[str, Any] = {"cycles": {}, "interventions": {}, "routing": {}}
        for cyc in (0, 8, 12, 16, 20):
            v = evaluate_val_losses(
                model,
                val_batches,
                val_weights,
                True,
                device.type,
                forward_kwargs={"cycles": cyc, "use_flex_mask": False, "ste_ops": ste_flag},
            )
            bucket["cycles"][str(cyc)] = v
        for mode in ("normal", "flat_register", "fifo_corrupt", "max_depth_2"):
            v = evaluate_val_losses(
                model,
                val_batches,
                val_weights,
                True,
                device.type,
                forward_kwargs={
                    "cycles": 12,
                    "use_flex_mask": False,
                    "stack_mode": mode,
                    "ste_ops": ste_flag,
                },
            )
            bucket["interventions"][mode] = v
        # Routing telemetry on key domains at C=12
        for dom in ("prose_dclm", "lua_exec", "prontoqa", "reading_twins"):
            if dom not in val_batches:
                continue
            bx = val_batches[dom][0][0]
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                _, _, diag = model.forward_hidden(
                    bx,
                    cycles=12,
                    return_diagnostics=True,
                    ste_ops=ste_flag,
                    use_flex_mask=False,
                )
            bucket["routing"][dom] = diag
        out["modes"][key] = bucket
    del model
    torch.cuda.empty_cache()
    return out


def _replay_cooldown_steps(
    stable_ckpt: Path,
    cfg: Nautilus24TrainConfig,
    device: torch.device,
    *,
    ste_ops: bool,
    use_custom_kernels: bool,
    n_steps: int = 6,
) -> list[dict[str, Any]]:
    state = load_checkpoint(stable_ckpt, arch="nautilus24")
    kernels = nautilus24_custom_kernels() if use_custom_kernels else KernelConfig()
    model = Nautilus24Transformer(cfg.model, kernels).to(device)
    opt = build_optimizer(cfg, model)
    loader = training_loader(cfg, build_role_weights_for_cfg(cfg))
    schedule = cfg.build_depth_schedule()
    flags, _ = cfg.restore_checkpoint(state, model, opt, loader, schedule, device)
    seen = int(state["tokens_seen"])
    step_idx = int(state["step"])
    if "rng_state" in state and state["rng_state"] is not None:
        restore_rng_state(state["rng_state"])
    del state, flags

    records: list[dict[str, Any]] = []
    for _ in range(n_steps):
        step_idx += 1
        batch = next_batch(cfg, loader, seen, device)
        cycles = schedule.next_depth()
        adam_lr, muon_lr = cfg.learning_rates(seen)
        opt.set_lrs(adam_lr=adam_lr, muon_lr=muon_lr)
        model.train()
        model.on_train_step_start(
            seen=seen,
            total_tokens=cfg.total_tokens,
            stable_end_tokens=cfg.stable_end_tokens,
        )
        # Override STE setting for controlled A/B replay
        model.set_ste_ops(ste_ops)
        ckpt_min_cycles = cfg.depth_triple[2] if hasattr(cfg, "depth_triple") else 12
        if getattr(cfg, "ckpt_c12_only", False):
            model.cfg.grad_checkpoint_burrow = cycles >= ckpt_min_cycles

        error = None
        w_loss = t_loss = grad_norm = float("nan")
        top_grads: list[dict[str, Any]] = []
        try:
            w_loss, t_loss, grad_norm = _gradients(cfg, model, opt, batch, cycles)
            unclip = max(1.0, grad_norm / float(cfg.grad_clip)) if math.isfinite(grad_norm) else 1.0
            top_grads = _top_param_grads(model, k=10, unclip_scale=unclip)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            top_grads = _top_param_grads(model, k=10)

        load_stats = {}
        if error is None and math.isfinite(grad_norm):
            opt.step()
        if hasattr(model, "update_load_balance_biases"):
            eta = cfg.balance_eta(seen)
            if getattr(cfg, "zero_center_balance_bias", False):
                load_stats = model.update_load_balance_biases(eta, zero_center=True)
            else:
                load_stats = model.update_load_balance_biases(eta)

        seen += cfg.current_batch_tokens(seen)
        rec = {
            "step": step_idx,
            "tokens_seen": seen,
            "cycles": cycles,
            "ste_ops": ste_ops,
            "custom_kernels": use_custom_kernels,
            "grad_ckpt": bool(model.cfg.grad_checkpoint_burrow),
            "op_tau": float(model.stacks.op_tau.item()),
            "lr": adam_lr,
            "loss_weighted": w_loss,
            "train_loss": t_loss,
            "grad_norm": grad_norm,
            "error": error,
            "load_stats": load_stats,
            "top_grads": top_grads,
        }
        records.append(rec)
        print(
            f"[replay ste={ste_ops} custom={use_custom_kernels}] step={step_idx} C={cycles:2d} "
            f"wloss={w_loss:.4f} tloss={t_loss:.4f} grad={grad_norm:.4f} "
            f"load_min={load_stats.get('load_min', -1):.5f} top1={top_grads[0]['name'] if top_grads else '-'}:"
            f"{top_grads[0]['norm'] if top_grads else 0:.3f}",
            flush=True,
        )
        if error is not None:
            break

    del model, opt, loader
    torch.cuda.empty_cache()
    return records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--replay-steps", type=int, default=6)
    args = p.parse_args()

    device = torch.device("cuda")
    stable_ckpt = args.run_dir / "ckpt_stable.pt"
    final_ema_ckpt = args.run_dir / "ckpt_final_ema.pt"

    cfg = Nautilus24TrainConfig.resume(str(stable_ckpt), "diag_tmp")
    val_weights, _, val_batches = validation_data(cfg, device)

    report: dict[str, Any] = {
        "run_dir": str(args.run_dir),
        "inference_ablation": {},
        "cooldown_replay": {},
    }

    print("=== PART 1: INFERENCE STE + KILL-SWITCH ABLATION ===", flush=True)
    for label, path in (("stable_800m", stable_ckpt), ("final_ema_1b", final_ema_ckpt)):
        res = _eval_checkpoint_modes(path, copy.deepcopy(cfg), val_batches, val_weights, device)
        report["inference_ablation"][label] = res
        for mk in ("ste_false", "ste_true"):
            b = res["modes"][mk]
            c0 = b["cycles"]["0"]["val_loss"]
            c8 = b["cycles"]["8"]["val_loss"]
            c12 = b["cycles"]["12"]["val_loss"]
            c16 = b["cycles"]["16"]["val_loss"]
            c20 = b["cycles"]["20"]["val_loss"]
            fl = b["interventions"]["flat_register"]["val_loss"]
            fi = b["interventions"]["fifo_corrupt"]["val_loss"]
            d2 = b["interventions"]["max_depth_2"]["val_loss"]
            print(
                f"[{label} {mk}] C0={c0:.4f} C8={c8:.4f} C12={c12:.4f} C16={c16:.4f} C20={c20:.4f} | "
                f"kill_deltas(C12): flat={fl-c12:+.4f} fifo={fi-c12:+.4f} maxD2={d2-c12:+.4f}",
                flush=True,
            )

    print("\n=== PART 2: EXACT COOLDOWN REPLAY FROM CKPT_STABLE (steps 16787..) ===", flush=True)
    report["cooldown_replay"]["ste_true_custom"] = _replay_cooldown_steps(
        stable_ckpt, copy.deepcopy(cfg), device, ste_ops=True, use_custom_kernels=True, n_steps=args.replay_steps
    )
    report["cooldown_replay"]["ste_true_torch"] = _replay_cooldown_steps(
        stable_ckpt, copy.deepcopy(cfg), device, ste_ops=True, use_custom_kernels=False, n_steps=args.replay_steps
    )
    report["cooldown_replay"]["ste_false_custom"] = _replay_cooldown_steps(
        stable_ckpt, copy.deepcopy(cfg), device, ste_ops=False, use_custom_kernels=True, n_steps=args.replay_steps
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(args.out)
    print(f"Saved diagnostic report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
