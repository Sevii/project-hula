"""Offline oracle audit, Stage 1/2 controller fitting, and threshold sweep for Raptor-Adaptive."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from models.mantis_raptor_adaptive.config import CONTROLLER_TYPES
from models.mantis_raptor_adaptive.model import (
    MantisRaptorAdaptiveTransformer,
    load_from_raptor_donor,
)


def backbone_digest(model: MantisRaptorAdaptiveTransformer) -> str:
    """SHA-256 digest of all non-controller parameters and load-balance buffers."""
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if name.startswith("controller."):
            continue
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def extract_cycle6_features_and_exits(
    model: MantisRaptorAdaptiveTransformer,
    input_ids: torch.Tensor,
    *,
    use_flex_mask: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute detached cycle-6 features alongside `logits_6` and `logits_9` on identical prefixes."""
    was_training = model.training
    model.eval()
    try:
        h6, _, diag = model.forward_hidden(
            input_ids,
            adaptive_mode="force_shallow",
            return_diagnostics=True,
            use_flex_mask=use_flex_mask,
        )
        assert h6 is not None and diag is not None
        logits_6 = F.linear(h6, model.tok_emb.weight).float()

        h9, _, _ = model.forward_hidden(
            input_ids,
            adaptive_mode="force_deep",
            use_flex_mask=use_flex_mask,
        )
        assert h9 is not None
        logits_9 = F.linear(h9, model.tok_emb.weight).float()
        return diag["features"].detach().float(), logits_6, logits_9
    finally:
        model.train(was_training)


def oracle_audit(
    logits_6: torch.Tensor,
    logits_9: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    c6_tok_s: float = 165.0,
    c9_tok_s: float = 123.0,
) -> dict[str, float]:
    """Measure exact C=6 vs C=9 token agreement, win/loss counts, and serial latency headroom."""
    pred6 = logits_6.argmax(dim=-1)
    pred9 = logits_9.argmax(dim=-1)
    valid = torch.ones_like(targets, dtype=torch.bool) if mask is None else mask.bool()
    n = int(valid.sum().item())
    if n == 0:
        return {
            "tokens": 0,
            "argmax_agreement": 1.0,
            "c6_acc": 0.0,
            "c9_acc": 0.0,
            "c6_only_wins": 0,
            "c9_only_wins": 0,
            "both_right": 0,
            "both_wrong": 0,
            "oracle_continue_rate": 0.0,
            "oracle_ms_per_token": 1000.0 / c6_tok_s,
            "fixed9_ms_per_token": 1000.0 / c9_tok_s,
            "oracle_speedup_pct": (1.0 - c9_tok_s / c6_tok_s) * 100.0,
        }
    p6, p9, y = pred6[valid], pred9[valid], targets[valid]
    r6 = p6 == y
    r9 = p9 == y
    agree = float((p6 == p9).float().mean().item())
    c9_only = int((~r6 & r9).sum().item())
    c6_only = int((r6 & ~r9).sum().item())
    both_right = int((r6 & r9).sum().item())
    both_wrong = int((~r6 & ~r9).sum().item())
    oracle_p = c9_only / n
    ms6 = 1000.0 / c6_tok_s
    ms9 = 1000.0 / c9_tok_s
    oracle_ms = (1.0 - oracle_p) * ms6 + oracle_p * ms9
    return {
        "tokens": n,
        "argmax_agreement": agree,
        "c6_acc": float(r6.float().mean().item()),
        "c9_acc": float(r9.float().mean().item()),
        "c6_only_wins": c6_only,
        "c9_only_wins": c9_only,
        "both_right": both_right,
        "both_wrong": both_wrong,
        "oracle_continue_rate": oracle_p,
        "oracle_ms_per_token": oracle_ms,
        "fixed9_ms_per_token": ms9,
        "oracle_speedup_pct": (1.0 - oracle_ms / ms9) * 100.0,
    }


def stage2_multitoken_labels(
    correct_6_t6: torch.Tensor,
    correct_9_t6: torch.Tensor,
    correct_6_t9: torch.Tensor | None = None,
    correct_9_t9: torch.Tensor | None = None,
) -> torch.Tensor:
    """Combine 6-cycle and optional 9-cycle tail counterfactuals into 3-class labels {0:-1, 1:0, 2:+1}."""
    g6 = correct_9_t6.long() - correct_6_t6.long()
    if correct_6_t9 is None or correct_9_t9 is None:
        return (g6 + 1).clamp(0, 2)
    g9 = correct_9_t9.long() - correct_6_t9.long()
    spoiled = (g6 < 0) | (g9 < 0)
    corrected = ((g6 > 0) | (g9 > 0)) & ~spoiled
    labels = torch.ones_like(g6)  # 1 = tie
    labels = torch.where(corrected, torch.full_like(labels, 2), labels)
    labels = torch.where(spoiled, torch.zeros_like(labels), labels)
    return labels


def mask_dynamical_features(features: torch.Tensor, *, n_dynamical: int = 5) -> torch.Tensor:
    """Zero out the final `n_dynamical` (`5 -> 6`) features for static-only ablations."""
    masked = features.detach().float().clone()
    masked[..., -n_dynamical:] = 0.0
    return masked


def fit_adaptive_controller(
    model: MantisRaptorAdaptiveTransformer,
    features: torch.Tensor,
    *,
    stage1_logprob_gain: torch.Tensor | None = None,
    stage2_class_labels: torch.Tensor | None = None,
    static_only: bool = False,
    tau_bin: float = 0.25,
    stage1_steps: int = 200,
    stage2_steps: int = 300,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
) -> dict[str, Any]:
    """Fit only `model.controller` on detached features while proving backbone immutability."""
    before_digest = backbone_digest(model)
    model.freeze_backbone()
    ctrl = model.controller
    ctrl.train()
    x = mask_dynamical_features(features) if static_only else features.detach().float()
    opt = torch.optim.AdamW(ctrl.parameters(), lr=lr, weight_decay=weight_decay)

    history: dict[str, Any] = {"backbone_digest_before": before_digest}

    if stage1_logprob_gain is not None and stage1_steps > 0:
        gain = stage1_logprob_gain.detach().float()
        s1_loss = 0.0
        for _ in range(stage1_steps):
            opt.zero_grad(set_to_none=True)
            out = ctrl(x)
            if ctrl.controller_type == "scalar":
                proxy = (gain / 2.0).clamp(-1.0, 1.0)
                loss = F.huber_loss(out.squeeze(-1), proxy)
            else:
                bins = torch.ones_like(gain, dtype=torch.long)
                bins = torch.where(gain > tau_bin, torch.full_like(bins, 2), bins)
                bins = torch.where(gain < -tau_bin, torch.zeros_like(bins), bins)
                loss = F.cross_entropy(out, bins)
            loss.backward()
            opt.step()
            s1_loss = float(loss.item())
        history["stage1_final_loss"] = s1_loss

    if stage2_class_labels is not None and stage2_steps > 0:
        y = stage2_class_labels.detach().long()
        counts = torch.bincount(y, minlength=3).float().clamp_min(1.0)
        class_weights = (counts.sum() / (3.0 * counts)).to(x.device)
        s2_loss = 0.0
        for _ in range(stage2_steps):
            opt.zero_grad(set_to_none=True)
            out = ctrl(x)
            if ctrl.controller_type == "scalar":
                target = (y.float() - 1.0)
                loss = F.mse_loss(out.squeeze(-1), target)
            else:
                loss = F.cross_entropy(out, y, weight=class_weights)
            loss.backward()
            opt.step()
            s2_loss = float(loss.item())
        history["stage2_final_loss"] = s2_loss

    ctrl.eval()
    after_digest = backbone_digest(model)
    if after_digest != before_digest:
        raise RuntimeError("Frozen backbone changed while fitting adaptive controller")
    history["backbone_digest_after"] = after_digest
    return history


@torch.no_grad()
def sweep_threshold_and_lambda(
    model: MantisRaptorAdaptiveTransformer,
    dev_features: torch.Tensor,
    dev_class_labels: torch.Tensor,
    *,
    static_only: bool = False,
    lambdas: tuple[float, ...] = (1.0, 1.5, 2.0),
    max_missed_correction_frac: float = 0.15,
) -> dict[str, float]:
    """Select the lowest continuation-rate `(threshold, risk_lambda)` meeting the correction floor."""
    ctrl = model.controller
    ctrl.eval()
    x_dev = mask_dynamical_features(dev_features) if static_only else dev_features.detach().float()
    logits = ctrl(x_dev)
    y = dev_class_labels.detach().long()
    is_corr = y == 2
    is_spoil = y == 0
    n_corr = max(1, int(is_corr.sum().item()))

    best: dict[str, float] | None = None
    lam_grid = (1.0,) if ctrl.controller_type == "scalar" else lambdas
    for lam in lam_grid:
        scores = ctrl.score_benefit(logits, risk_lambda=lam)
        quantiles = torch.linspace(0.0, 1.0, steps=41, device=scores.device)
        thresholds = torch.quantile(scores, quantiles).unique()
        for thr_t in thresholds:
            thr = float(thr_t.item())
            cont = scores > thr
            cont_rate = float(cont.float().mean().item())
            caught = int((cont & is_corr).sum().item())
            spoiled = int((cont & is_spoil).sum().item())
            missed_frac = 1.0 - caught / n_corr
            net_gain = float(caught - spoiled)
            cand = {
                "threshold": thr,
                "risk_lambda": float(lam),
                "continue_rate": cont_rate,
                "missed_correction_frac": missed_frac,
                "caught_corrections": float(caught),
                "spoiled_answers": float(spoiled),
                "net_gain": net_gain,
            }
            if missed_frac <= max_missed_correction_frac and (
                best is None
                or cand["continue_rate"] < best["continue_rate"]
                or (
                    cand["continue_rate"] == best["continue_rate"]
                    and cand["net_gain"] > best["net_gain"]
                )
            ):
                best = cand
    if best is None:
        best = {
            "threshold": -1e9,
            "risk_lambda": float(lam_grid[0]),
            "continue_rate": 1.0,
            "missed_correction_frac": 0.0,
            "caught_corrections": float(n_corr),
            "spoiled_answers": float(int(is_spoil.sum().item())),
            "net_gain": float(n_corr - int(is_spoil.sum().item())),
        }
    model.cfg.exit_threshold = best["threshold"]
    model.cfg.risk_lambda = best["risk_lambda"]
    return best


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor", type=Path, required=True, help="Frozen mantis_raptor EMA checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="Output adaptive checkpoint")
    parser.add_argument("--controller-type", choices=CONTROLLER_TYPES, default="mlp")
    parser.add_argument("--controller-hidden", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--audit-json", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    model, donor_ckpt = load_from_raptor_donor(
        args.donor,
        controller_type=args.controller_type,
        controller_hidden=args.controller_hidden,
        device=args.device,
    )
    from shared.provenance import CKPT_SCHEMA_VERSION, build_provenance

    digest = backbone_digest(model)
    payload: dict[str, Any] = {
        "ckpt_schema_version": CKPT_SCHEMA_VERSION,
        "arch": model.ARCH,
        "model_config": model.cfg.to_dict(),
        "model_state_dict": model.state_dict(),
        "donor_path": str(args.donor),
        "donor_arch": "mantis_raptor",
        "backbone_digest": digest,
        "step": int(donor_ckpt.get("step", 0)),
        "is_ema": bool(donor_ckpt.get("is_ema", False)),
        "provenance": build_provenance(
            arch=model.ARCH,
            stage="fork/raptor_adaptive",
            recipe=f"adaptive_{args.controller_type}",
            run_id=args.output.parent.name,
            parent_path=args.donor,
            parent_state=donor_ckpt,
        ),
    }
    for key in ("tokenizer_sha256", "manifest_sha256"):
        if key in donor_ckpt:
            payload[key] = donor_ckpt[key]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(args.output)
    report = {
        "output": str(args.output),
        "arch": model.ARCH,
        "controller_type": args.controller_type,
        "controller_params": model.cfg.controller_param_count(),
        "total_params": model.count_parameters(),
        "backbone_digest": digest,
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.audit_json is not None:
        args.audit_json.parent.mkdir(parents=True, exist_ok=True)
        args.audit_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered, flush=True)


if __name__ == "__main__":
    main()
