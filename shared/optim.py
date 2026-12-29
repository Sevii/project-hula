"""Shared optimization schedules (cosine, token-driven WSD), weighted CE + Z-loss, EMA,
validation loss evaluation, and atomic full-state checkpointing."""

from __future__ import annotations

import math
import random
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn.functional as F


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


def wsd_lr_at_tokens(
    tokens_seen: int,
    warmup_tokens: int,
    stable_end_tokens: int,
    total_tokens: int,
    peak_lr: float,
    min_lr_ratio: float = 0.01,
    decay_shape: str = "1-sqrt",
) -> float:
    """Token-driven Warmup-Stable-Decay LR schedule (invariant to mid-run batch-size warmup).

    - `tokens_seen < warmup_tokens`: linear ramp from `0` to `peak_lr` (step-1 safe via floor).
    - `warmup_tokens <= tokens_seen < stable_end_tokens`: constant `peak_lr`.
    - `stable_end_tokens <= tokens_seen < total_tokens`: decay down to `peak_lr * min_lr_ratio`.
    """
    if total_tokens <= 0:
        return peak_lr
    min_lr = peak_lr * min_lr_ratio
    t = max(0, int(tokens_seen))
    if warmup_tokens > 0 and t < warmup_tokens:
        return peak_lr * float(max(1, t)) / float(warmup_tokens)
    if t < stable_end_tokens:
        return peak_lr
    if t >= total_tokens or total_tokens <= stable_end_tokens:
        return min_lr
    progress = (t - stable_end_tokens) / float(total_tokens - stable_end_tokens)
    progress = min(1.0, max(0.0, progress))
    if decay_shape == "1-sqrt":
        mult = 1.0 - math.sqrt(progress)
    elif decay_shape == "linear":
        mult = 1.0 - progress
    elif decay_shape == "cosine":
        mult = 0.5 * (1.0 + math.cos(math.pi * progress))
    else:
        raise ValueError(f"Unsupported decay_shape={decay_shape!r}; expected '1-sqrt', 'linear', or 'cosine'")
    return min_lr + (peak_lr - min_lr) * mult


def weighted_cross_entropy_sum_and_z_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    token_weights: torch.Tensor | None = None,
    *,
    valid_mask: torch.Tensor | None = None,
    z_loss_coeff: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
    """Compute exact FP32 per-microbatch sums for global-step gradient accumulation.

    Returns `(weighted_ce_sum, unweighted_ce_sum_detached, valid_token_count, z_loss_sum)`.
    Callers divide `weighted_ce_sum / global_weight_sum` and `z_loss_sum / global_valid_tokens`
    so gradients are strictly invariant to how sequences are grouped into microbatches.
    """
    logits_f = logits.float()
    b, t, v = logits_f.shape
    flat_logits = logits_f.reshape(b * t, v)
    flat_targets = targets.reshape(b * t)

    if token_weights is None:
        flat_weights = torch.ones(b * t, dtype=torch.float32, device=logits.device)
    else:
        flat_weights = token_weights.reshape(b * t).float()

    if valid_mask is None:
        flat_valid = flat_weights > 0.0
    else:
        flat_valid = valid_mask.reshape(b * t).bool()
        flat_weights = torch.where(flat_valid, flat_weights, torch.zeros_like(flat_weights))

    # Replace masked targets safely with 0 before CE, then zero via flat_weights / flat_valid
    safe_targets = torch.where(flat_valid, flat_targets, torch.zeros_like(flat_targets))
    per_tok_ce = F.cross_entropy(flat_logits, safe_targets, reduction="none")

    weighted_ce_sum = (per_tok_ce * flat_weights).sum()
    valid_f = flat_valid.float()
    unweighted_ce_sum = (per_tok_ce.detach() * valid_f).sum()
    valid_count = int(flat_valid.sum().item())

    if z_loss_coeff > 0.0:
        lse = torch.logsumexp(flat_logits, dim=-1)
        z_loss_sum = (float(z_loss_coeff) * (lse * lse) * valid_f).sum()
    else:
        z_loss_sum = torch.zeros((), dtype=torch.float32, device=logits.device)

    return weighted_ce_sum, unweighted_ce_sum, valid_count, z_loss_sum


class ModelEMA:
    """Lightweight decay-tail Exponential Moving Average of model parameters."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.995) -> None:
        raw = model._orig_mod if hasattr(model, "_orig_mod") else model
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone().float() for k, v in raw.state_dict().items() if v.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        raw = model._orig_mod if hasattr(model, "_orig_mod") else model
        self.num_updates += 1
        # Bias-corrected warmup ramp on the first few EMA updates
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for k, v in raw.state_dict().items():
            if k in self.shadow:
                self.shadow[k].lerp_(v.detach().float(), 1.0 - d)

    @contextmanager
    def apply_to(self, model: torch.nn.Module) -> Iterator[None]:
        """Temporarily swap EMA weights into `model` for evaluation or checkpoint export."""
        raw = model._orig_mod if hasattr(model, "_orig_mod") else model
        backup: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, p in raw.named_parameters():
                if name in self.shadow:
                    backup[name] = p.detach().clone()
                    p.copy_(self.shadow[name].to(dtype=p.dtype, device=p.device))
            for name, buf in raw.named_buffers():
                if name in self.shadow:
                    backup[name] = buf.detach().clone()
                    buf.copy_(self.shadow[name].to(dtype=buf.dtype, device=buf.device))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, p in raw.named_parameters():
                    if name in backup:
                        p.copy_(backup[name])
                for name, buf in raw.named_buffers():
                    if name in backup:
                        buf.copy_(backup[name])

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": {k: v.cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict[str, Any], device: torch.device | str | None = None) -> None:
        self.decay = float(state["decay"])
        self.num_updates = int(state["num_updates"])
        self.shadow = {
            k: (v.to(device) if device is not None else v.clone()).float()
            for k, v in state["shadow"].items()
        }


def capture_rng_state(pass_rng: random.Random | None = None) -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU/CUDA, and optional loop-depth RNG state for exact resume."""
    state: dict[str, Any] = {
        "py_random": random.getstate(),
        "np_random": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    if pass_rng is not None:
        state["pass_rng"] = pass_rng.getstate()
    return state


def restore_rng_state(state: dict[str, Any], pass_rng: random.Random | None = None) -> None:
    """Restore RNG state captured by `capture_rng_state`."""
    if state.get("py_random") is not None:
        random.setstate(state["py_random"])
    if state.get("np_random") is not None:
        np.random.set_state(state["np_random"])
    if state.get("torch_cpu") is not None:
        torch.set_rng_state(state["torch_cpu"])
    if state.get("torch_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    if pass_rng is not None and state.get("pass_rng") is not None:
        pass_rng.setstate(state["pass_rng"])


@torch.no_grad()
def evaluate_val_losses(
    model: torch.nn.Module,
    val_batches_by_domain: dict[str, list[tuple[torch.Tensor, ...]]],
    weights: dict[str, float],
    use_bf16: bool,
    device_type: str,
    forward_kwargs: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Compute unweighted overall + per-domain validation cross-entropy loss.

    Accepts either legacy `(x, y)` tuples or masked `(x, y, valid_mask)` tuples (for binpack val
    shards where `<|pad|>` and `<|eos|> -> next_doc` transitions are excluded).
    """
    was_training = model.training
    model.eval()
    kwargs = forward_kwargs or {}
    pass_eval_roles = bool(getattr(model, "uses_eval_aux_roles", False))
    per_domain: dict[str, float] = {}
    for dom, batches in val_batches_by_domain.items():
        total_loss = 0.0
        total_tokens = 0
        legacy_losses: list[float] = []
        for batch in batches:
            if len(batch) >= 3:
                x, y, valid_mask = batch[0], batch[1], batch[2]
                batch_roles = batch[3] if len(batch) >= 4 else getattr(batch, "roles", None)
                call_kw = (
                    {**kwargs, "aux_roles": batch_roles}
                    if (pass_eval_roles and batch_roles is not None and "aux_roles" not in kwargs)
                    else kwargs
                )
                with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits, _, _ = model(x, targets=None, **call_kw)
                _, unwt_sum, valid_cnt, _ = weighted_cross_entropy_sum_and_z_loss(
                    logits, y, token_weights=None, valid_mask=valid_mask, z_loss_coeff=0.0
                )
                total_loss += float(unwt_sum.item())
                total_tokens += valid_cnt
            else:
                x, y = batch
                with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_bf16):
                    _, loss, _ = model(x, targets=y, **kwargs)
                assert loss is not None
                legacy_losses.append(float(loss.item()))
        if total_tokens > 0:
            per_domain[dom] = total_loss / float(total_tokens)
        else:
            per_domain[dom] = sum(legacy_losses) / max(1, len(legacy_losses))
    total_w = sum(weights[d] for d in per_domain)
    overall = sum(per_domain[d] * weights[d] for d in per_domain) / max(1e-8, total_w)
    if was_training:
        model.train()
    return {"val_loss": overall, **{f"val_loss_{d}": v for d, v in per_domain.items()}}


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | Any,
    cfg: Any,
    step: int,
    tokens_seen: int,
    cumulative_flops: float,
    arch: str | None = None,
    posttrain_state: dict[str, Any] | None = None,
    extra_payload: dict[str, Any] | None = None,
    loader_state: dict[str, Any] | None = None,
    rng_state: dict[str, Any] | None = None,
    ema_state: dict[str, Any] | None = None,
    curriculum_state: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
) -> None:
    """Atomically save a checkpoint tagged with architecture, schema version, and provenance."""
    from shared.provenance import CKPT_SCHEMA_VERSION, build_provenance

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
        "ckpt_schema_version": CKPT_SCHEMA_VERSION,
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
    if loader_state is not None:
        payload["loader_state"] = loader_state
    if rng_state is not None:
        payload["rng_state"] = rng_state
    if ema_state is not None:
        payload["ema_state"] = ema_state
    if curriculum_state is not None:
        payload["curriculum_state"] = curriculum_state
    if extra_payload:
        payload.update(extra_payload)
    if provenance is not None:
        payload["provenance"] = dict(provenance)
    elif "provenance" not in payload:
        tok_sha = payload.get("tokenizer_sha256") or train_cfg.get("tokenizer_sha256")
        tok_path = train_cfg.get("tokenizer_path")
        payload["provenance"] = build_provenance(
            arch=resolved_arch,
            stage=train_cfg.get("stage"),
            recipe=train_cfg.get("recipe"),
            run_id=train_cfg.get("run_name") or path.parent.name,
            tokenizer_path=tok_path,
            tokenizer_sha256=tok_sha,
        )
    if payload["provenance"].get("tokenizer_sha256") and "tokenizer_sha256" not in payload:
        payload["tokenizer_sha256"] = payload["provenance"]["tokenizer_sha256"]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
