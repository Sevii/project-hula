"""Shared optimization schedules, validation loss evaluation, and atomic checkpointing."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch


def cosine_lr_at_step(
    step: int,
    warmup_steps: int,
    total_steps: int,
    peak_lr: float,
    min_lr_ratio: float = 0.10,
) -> float:
    """Linear warmup then cosine decay to peak_lr * min_lr_ratio."""
    min_lr = peak_lr * min_lr_ratio
    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (peak_lr - min_lr) * cosine


@torch.no_grad()
def evaluate_val_losses(
    model: torch.nn.Module,
    val_batches_by_domain: dict[str, list[tuple[torch.Tensor, torch.Tensor]]],
    weights: dict[str, float],
    use_bf16: bool,
    device_type: str,
    forward_kwargs: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Compute weighted overall + per-domain validation cross-entropy loss."""
    was_training = model.training
    model.eval()
    kwargs = forward_kwargs or {}
    per_domain: dict[str, float] = {}
    for dom, batches in val_batches_by_domain.items():
        losses = []
        for x, y in batches:
            with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_bf16):
                _, loss, _ = model(x, targets=y, **kwargs)
            assert loss is not None
            losses.append(float(loss.item()))
        per_domain[dom] = sum(losses) / max(1, len(losses))
    total_w = sum(weights[d] for d in per_domain)
    overall = sum(per_domain[d] * weights[d] for d in per_domain) / max(1e-8, total_w)
    if was_training:
        model.train()
    return {"val_loss": overall, **{f"val_loss_{d}": v for d, v in per_domain.items()}}


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    cfg: Any,
    step: int,
    tokens_seen: int,
    cumulative_flops: float,
    arch: str | None = None,
    posttrain_state: dict[str, Any] | None = None,
    extra_payload: dict[str, Any] | None = None,
) -> None:
    """Atomically save a checkpoint tagged with architecture name and optional post-training state."""
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    if isinstance(cfg, dict):
        model_cfg = dict(cfg["model"])
        train_cfg = dict(cfg["train"])
        cfg_arch = model_cfg.get("arch", "loop30")
    else:
        model_cfg = cfg.model.to_dict()
        train_cfg = cfg.to_dict()
        cfg_arch = getattr(cfg.model, "arch", "loop30")
    resolved_arch = arch or getattr(raw, "ARCH", cfg_arch)
    payload: dict[str, Any] = {
        "arch": resolved_arch,
        "model_state_dict": raw.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "model_config": model_cfg,
        "train_config": train_cfg,
        "step": step,
        "tokens_seen": tokens_seen,
        "cumulative_flops": cumulative_flops,
    }
    if posttrain_state is not None:
        payload["posttrain_state"] = posttrain_state
    if extra_payload:
        payload.update(extra_payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
