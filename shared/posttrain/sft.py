"""Small, restartable SFT trainer for Project Hula checkpoints (Shrew16 and native models)."""

from __future__ import annotations

import hashlib
import json
import math
import random
import subprocess
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol

import torch
from tokenizers import Tokenizer

from models import detect_arch, load_model_from_ckpt
from shared.data import ROLE_ANSWER, ROLE_PROMPT
from shared.evaluation.runner import check_tokenizer
from shared.model_api import (
    RAPTOR_ARCHES,
    ZERO_PREFIX_MANTIS_ARCHES,
    evaluation_kwargs,
    final_hidden,
    supports_kwarg,
)
from shared.optim import cosine_lr_at_step, save_checkpoint
from shared.posttrain.contracts import prepare_run_dir, sha256_file
from shared.posttrain.datasets import (
    SFTDataset,
    make_step_batch,
    supervised_cross_entropy_sum,
)
from shared.posttrain.format import DEFAULT_MAX_TOKENS, RenderedConversation
from shared.telemetry import GpuMonitor, TelemetryLogger, compute_group_grad_norms

POSTTRAIN_FORMAT_VERSION = "hula-sft-v2"


@dataclass
class SFTConfig:
    """Configuration for a reproducible SFT run, dry run, or 16-row diagnostic."""

    parent_ckpt: Path
    tokenizer_path: Path
    data_root: Path
    run_dir: Path
    seed: int = 1729
    batch_size: int = 16
    microbatch_size: int = 4
    epochs: int = 1
    max_steps: int | None = None
    peak_lr: float = 1e-5
    min_lr_ratio: float = 0.1
    warmup_steps: int = 6
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    max_tokens: int = DEFAULT_MAX_TOKENS
    ce_chunk_tokens: int = 1024
    save_every: int = 25
    expert_probe_every: int = 25
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16: bool | None = None
    kernel_backend: str = "torch"
    dry_run: bool = False
    diagnostic_16: bool = False
    diagnostic_steps: int = 100
    diagnostic_min_drop: float = 0.20
    resume: Path | None = None
    eval_panel_hashes: dict[str, str] | None = None
    # Explicit list of all bundles, including v9 when adding extra training sets.
    custom_bundles: list[tuple[str, Path]] | None = None

    def to_serializable_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for key in ("parent_ckpt", "tokenizer_path", "data_root", "run_dir", "resume"):
            if d[key] is not None:
                d[key] = str(d[key])
        if d["custom_bundles"] is not None:
            d["custom_bundles"] = [(name, str(p)) for name, p in d["custom_bundles"]]
        return d


def _git_revision() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        return out or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _snapshot_load_balance_buffers(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: buf.detach().clone()
        for name, buf in model.named_buffers()
        if "load_balance_bias" in name or name == "balance_bias" or name.endswith(".balance_bias")
    }


def _assert_load_balance_unchanged(
    model: torch.nn.Module,
    snapshot: dict[str, torch.Tensor],
) -> None:
    for name, expected in snapshot.items():
        current = dict(model.named_buffers())[name]
        if not torch.equal(current, expected):
            raise RuntimeError(f"Load-balance buffer {name!r} changed unexpectedly during SFT")


def _train_forward_kwargs(model: torch.nn.Module) -> dict[str, Any]:
    """Canonical depth, final exit only, no cache, load tracking disabled during padded updates."""
    arch = getattr(model, "ARCH", None)
    if arch == "shrew16":
        passes = 1 if model.cfg.mode == "ctrl_dense_1pass" else 6
        return {
            "n_passes": passes,
            "kv_policy": "per_loop",
            "cache": None,
            "aux_mid_pass": None,
            "track_load_balance": False,
        }
    if arch == "trapdoor24":
        rb = 0 if model.cfg.mode == "ctrl_dense_1pass" else model.cfg.default_eval_burrow
        return {
            "r_burrow": rb,
            "cache": None,
            "track_load": False,
            "intra_doc_mask": False,
            "use_flex_mask": False,
        }
    if arch in ZERO_PREFIX_MANTIS_ARCHES:
        kw: dict[str, Any] = {
            "cycles": model.cfg.default_eval_cycles,
            "cache": None,
            "track_load": False,
            "intra_doc_mask": False,
            "use_flex_mask": False,
        }
        if arch == "portia28":
            kw["use_strided_canvas"] = False
        return kw
    return {}


def _microbatch_forward_kwargs(
    model: torch.nn.Module,
    base_kwargs: dict[str, Any],
    labels: torch.Tensor,
) -> dict[str, Any]:
    """Attach answer-role annotations for role-aware architectures during SFT updates."""
    kw = dict(base_kwargs)
    if supports_kwarg(model.forward_hidden, "aux_roles"):
        kw["aux_roles"] = torch.where(
            labels != -100,
            torch.full_like(labels, ROLE_ANSWER, dtype=torch.uint8),
            torch.full_like(labels, ROLE_PROMPT, dtype=torch.uint8),
        )
    return kw


def _capture_rng_state(device: torch.device) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state(device)
    return state


def _restore_rng_state(state: dict[str, Any], device: torch.device) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch_cpu"])
    if device.type == "cuda" and torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state(state["torch_cuda"], device)


def _build_epoch_order(n_examples: int, epochs: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    order: list[int] = []
    for _ in range(epochs):
        idx = list(range(n_examples))
        rng.shuffle(idx)
        order.extend(idx)
    return order


def _select_diagnostic_16(dataset: SFTDataset, seed: int) -> list[RenderedConversation]:
    """Select 16 varied training rows, always including P01 and GA-M07 when present."""
    chosen: list[RenderedConversation] = []
    seen: set[str] = set()
    for must_id in ("P01", "GA-M07"):
        if must_id in dataset.by_id:
            chosen.append(dataset.by_id[must_id])
            seen.add(must_id)

    rng = random.Random(seed)
    by_intent: dict[tuple[str, str], list[RenderedConversation]] = {}
    for ex in dataset.examples:
        if ex.id not in seen:
            by_intent.setdefault((ex.dataset, ex.primary_intent), []).append(ex)

    buckets = [by_intent[k] for k in sorted(by_intent.keys())]
    for b in buckets:
        rng.shuffle(b)

    idx = 0
    while len(chosen) < min(16, len(dataset)) and any(buckets):
        b = buckets[idx % len(buckets)]
        if b:
            ex = b.pop()
            if ex.id not in seen:
                chosen.append(ex)
                seen.add(ex.id)
        idx += 1
        if idx > 10_000:
            break
    return chosen


class _ProbePrompt(Protocol):
    @property
    def prompt_ids(self) -> list[int]: ...


@torch.no_grad()
def measure_expert_usage_unpadded(
    model: torch.nn.Module,
    probe_examples: Sequence[_ProbePrompt],
    device: torch.device,
    use_bf16: bool,
) -> dict[str, float]:
    """Measure MoE routing entropy/load on fixed unpadded prompts (batch_size=1, no padding)."""
    arch = getattr(model, "ARCH", None)
    if arch == "trapdoor24" or arch in ZERO_PREFIX_MANTIS_ARCHES:
        burrow_core = (
            getattr(model, "burrow_core", None)
            or getattr(getattr(model, "base", None), "burrow_core", None)
            or getattr(model, "torus", None)
        )
        if burrow_core is None:
            return {}
        was_training = model.training
        model.eval()
        eval_kw = evaluation_kwargs(model)
        model.reset_load_stats()
        switches: list[float] = []
        rel_deltas: list[float] = []
        lane_cos: list[float] = []
        lane_rms_max: list[float] = []
        for ex in probe_examples:
            x = torch.tensor([ex.prompt_ids], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, diag = final_hidden(
                    model,
                    x,
                    track_load=True,
                    return_diagnostics=True,
                    use_flex_mask=False,
                    **eval_kw,
                )
            if diag:
                if "burrow_mean_switch_rate" in diag:
                    switches.append(float(diag["burrow_mean_switch_rate"]))
                if "burrow_last_rel_delta" in diag:
                    rel_deltas.append(float(diag["burrow_last_rel_delta"]))
                if "lane_mean_offdiag_cos" in diag:
                    lane_cos.append(float(diag["lane_mean_offdiag_cos"]))
                if "lane_rms_max" in diag:
                    lane_rms_max.append(float(diag["lane_rms_max"]))
        lb_stats = model.update_load_balance_biases(eta=0.0)
        if was_training:
            model.train()
        out: dict[str, float] = {}
        if arch in RAPTOR_ARCHES or arch == "kestrel50":
            out.update({f"probe_{key}": float(value) for key, value in lb_stats.items() if key.startswith(("a_", "b_"))})
        if "load_entropy" in lb_stats:
            out["probe_expert_entropy_norm"] = float(lb_stats["load_entropy"])
        if "load_min" in lb_stats:
            out["probe_expert_load_min"] = float(lb_stats["load_min"])
        if "load_max" in lb_stats:
            out["probe_expert_load_max"] = float(lb_stats["load_max"])
        if switches:
            out["probe_expert_switch_rate"] = sum(switches) / len(switches)
        if rel_deltas:
            out["probe_burrow_last_rel_delta"] = sum(rel_deltas) / len(rel_deltas)
        if lane_cos:
            out["probe_lane_mean_offdiag_cos"] = sum(lane_cos) / len(lane_cos)
        if lane_rms_max:
            out["probe_lane_rms_max"] = max(lane_rms_max)
        return out

    if arch != "shrew16" or not getattr(model.cfg, "uses_moe", False):
        return {}
    was_training = model.training
    model.eval()
    eval_kw = evaluation_kwargs(model)
    entropies: list[float] = []
    mins: list[float] = []
    maxs: list[float] = []
    switches: list[float] = []
    for ex in probe_examples:
        x = torch.tensor([ex.prompt_ids], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            _, diag = final_hidden(
                model,
                x,
                track_load_balance=False,
                collect_diagnostics=True,
                **eval_kw,
            )
        if diag:
            if "expert_load_entropy_norm" in diag:
                entropies.append(float(diag["expert_load_entropy_norm"]))
            if "expert_load_min" in diag:
                mins.append(float(diag["expert_load_min"]))
            if "expert_load_max" in diag:
                maxs.append(float(diag["expert_load_max"]))
            if "expert_switch_rate" in diag:
                switches.append(float(diag["expert_switch_rate"]))
    if was_training:
        model.train()
    out: dict[str, float] = {}
    if entropies:
        out["probe_expert_entropy_norm"] = sum(entropies) / len(entropies)
    if mins:
        out["probe_expert_load_min"] = min(mins)
    if maxs:
        out["probe_expert_load_max"] = max(maxs)
    if switches:
        out["probe_expert_switch_rate"] = sum(switches) / len(switches)
    return out


def _make_optimizer(model: torch.nn.Module, cfg: SFTConfig) -> torch.optim.AdamW:
    if hasattr(model, "param_groups"):
        groups = model.param_groups(cfg.weight_decay)
    else:
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "weight_decay": cfg.weight_decay}]
    return torch.optim.AdamW(
        groups,
        lr=cfg.peak_lr,
        betas=(cfg.beta1, cfg.beta2),
    )


def _set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def _load_dataset(cfg: SFTConfig) -> SFTDataset:
    if cfg.custom_bundles is not None:
        return SFTDataset.from_bundles(
            cfg.custom_bundles,
            cfg.tokenizer_path,
            max_tokens=cfg.max_tokens,
        )
    return SFTDataset.from_v9_root(
        cfg.data_root,
        cfg.tokenizer_path,
        max_tokens=cfg.max_tokens,
    )


def _ordered_ids_digest(dataset: SFTDataset) -> str:
    return hashlib.sha256(json.dumps([x.id for x in dataset.examples]).encode()).hexdigest()


def _verify_resume_compatibility(
    resume_ckpt: dict[str, Any],
    *,
    parent_sha: str,
    tokenizer_sha: str,
    dataset: SFTDataset,
    cfg: SFTConfig,
    expected_total_steps: int,
    arch: str,
    model_cfg_dict: dict[str, Any],
) -> dict[str, Any]:
    pt = resume_ckpt.get("posttrain_state")
    if not isinstance(pt, dict) or pt.get("format_version") != POSTTRAIN_FORMAT_VERSION:
        raise ValueError("Resume checkpoint is missing compatible posttrain_state")
    checks = [
        ("parent_ckpt_sha256", pt.get("parent_ckpt_sha256"), parent_sha),
        ("tokenizer_sha256", pt.get("tokenizer_sha256"), tokenizer_sha),
        ("dataset_bundle_hashes", pt.get("dataset_bundle_hashes"), dataset.bundle_hashes),
        ("arch", detect_arch(resume_ckpt), arch),
        ("model_config", resume_ckpt.get("model_config"), model_cfg_dict),
        ("dataset_manifest_hashes", pt.get("dataset_manifest_hashes"), dataset.manifest_hashes),
        ("ordered_ids_sha256", pt.get("ordered_ids_sha256"), _ordered_ids_digest(dataset)),
        ("eval_panel_hashes", pt.get("eval_panel_hashes"), cfg.eval_panel_hashes or {}),
        ("total_steps", pt.get("total_steps"), expected_total_steps),
    ]
    for name in (
        "seed", "batch_size", "microbatch_size", "epochs", "peak_lr", "min_lr_ratio", "warmup_steps",
        "weight_decay", "beta1", "beta2", "grad_clip", "max_tokens", "ce_chunk_tokens", "kernel_backend",
    ):
        checks.append((name, pt.get("sft_config", {}).get(name), getattr(cfg, name)))
    checks.append(("effective_bf16", pt.get("effective_bf16"),
                   torch.device(cfg.device).type == "cuda" if cfg.use_bf16 is None else cfg.use_bf16))
    for field, found, expected in checks:
        if found != expected:
            raise ValueError(f"Incompatible resume checkpoint ({field}): found {found!r}, expected {expected!r}")
    order = _build_epoch_order(len(dataset), cfg.epochs, cfg.seed)
    step = pt["stage_step"]
    cursor = min(step * cfg.batch_size, len(order))
    if (not 0 < step < expected_total_steps or resume_ckpt["step"] != step or pt["cursor"] != cursor
            or pt["stage_examples_seen"] != cursor or pt["order"] != order
            or pt["seen_example_ids"] != [dataset.examples[i].id for i in order[:cursor]]):
        raise ValueError("Incompatible resume checkpoint (order or cursor)")
    return pt


def _step_once(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step_batch: Any,
    *,
    lr: float,
    grad_clip: float,
    ce_chunk_tokens: int,
    device: torch.device,
    use_bf16: bool,
    fwd_kwargs: dict[str, Any],
    lb_snapshot: dict[str, torch.Tensor],
) -> tuple[float, float, dict[str, float]]:
    """Run one accumulated optimizer update over step_batch.microbatches."""
    _set_optimizer_lr(optimizer, lr)
    optimizer.zero_grad(set_to_none=True)

    loss_val = 0.0
    total_valid = 0
    for mb in step_batch.microbatches:
        inp = mb.input_ids.to(device, non_blocking=(device.type == "cuda"))
        lbl = mb.labels.to(device, non_blocking=(device.type == "cuda"))
        mb_fwd_kwargs = _microbatch_forward_kwargs(model, fwd_kwargs, lbl)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            hidden, _ = final_hidden(model, inp, **mb_fwd_kwargs)
        loss_sum, valid_c = supervised_cross_entropy_sum(
            hidden, model.tok_emb.weight, lbl, chunk_tokens=ce_chunk_tokens
        )
        total_valid += valid_c
        scaled = loss_sum / float(step_batch.total_supervised_tokens)
        if not torch.isfinite(scaled):
            raise RuntimeError(f"Nonfinite microbatch SFT loss at step {step_batch.step_index}: {scaled.item()}")
        scaled.backward()
        loss_val += float(scaled.detach().item())

    if total_valid != step_batch.total_supervised_tokens:
        raise RuntimeError(
            f"Step {step_batch.step_index}: valid token mismatch {total_valid} != {step_batch.total_supervised_tokens}"
        )

    grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    grad_norm = float(grad_norm_t.item())
    if not math.isfinite(grad_norm):
        raise RuntimeError(f"Nonfinite grad_norm at step {step_batch.step_index}: {grad_norm}")
    group_norms = compute_group_grad_norms(model)

    optimizer.step()
    _assert_load_balance_unchanged(model, lb_snapshot)
    for name, p in model.named_parameters():
        if not torch.isfinite(p).all():
            raise RuntimeError(f"Nonfinite parameter {name!r} after optimizer step {step_batch.step_index}")
    return loss_val, grad_norm, group_norms


def run_sft(cfg: SFTConfig) -> dict[str, Any]:
    """Execute dry-run, 16-row diagnostic, or full restartable SFT training."""
    parent_path = cfg.parent_ckpt.resolve()
    run_dir = cfg.run_dir.resolve()
    if run_dir == parent_path.parent:
        raise ValueError("run_dir must be distinct from the parent checkpoint directory")

    if cfg.resume and (cfg.diagnostic_16 or cfg.dry_run):
        raise ValueError("Resume requires a training run")
    if min(cfg.batch_size, cfg.microbatch_size, cfg.epochs, cfg.diagnostic_steps) < 1 or (
        cfg.max_steps is not None and cfg.max_steps < 1
    ):
        raise ValueError("Batch sizes, epochs and steps must be positive")
    dataset = _load_dataset(cfg)
    tokenizer_sha = sha256_file(cfg.tokenizer_path)
    parent_sha = sha256_file(cfg.parent_ckpt)
    ds_summary = dataset.summary()

    if cfg.dry_run:
        # Check metadata without constructing the network or allocating its weights.
        metadata = torch.load(parent_path, map_location="meta", weights_only=False)
        model_cfg = SimpleNamespace(**metadata["model_config"])
        check_tokenizer(model_cfg, metadata, tokenizer_sha, Tokenizer.from_file(str(cfg.tokenizer_path)))
        if cfg.max_tokens > getattr(model_cfg, "max_seq_len", cfg.max_tokens):
            raise ValueError(f"max_tokens={cfg.max_tokens} exceeds model max_seq_len={model_cfg.max_seq_len}")
        plan_steps = math.ceil(len(dataset) * cfg.epochs / cfg.batch_size)
        if cfg.max_steps is not None:
            plan_steps = min(plan_steps, cfg.max_steps)
        return {
            "mode": "dry_run",
            "format_version": POSTTRAIN_FORMAT_VERSION,
            "ordered_ids_sha256": _ordered_ids_digest(dataset),
            "parent_ckpt": str(cfg.parent_ckpt),
            "parent_ckpt_sha256": parent_sha,
            "tokenizer_sha256": tokenizer_sha,
            "dataset": ds_summary,
            "planned_steps": plan_steps,
            "batch_size": cfg.batch_size,
            "microbatch_size": cfg.microbatch_size,
            "seed": cfg.seed,
        }

    device = torch.device(cfg.device)
    use_bf16 = (device.type == "cuda") if cfg.use_bf16 is None else bool(cfg.use_bf16)

    # Validate tokenizer vocab matches parent model
    tokenizer = Tokenizer.from_file(str(cfg.tokenizer_path))
    model, parent_ckpt = load_model_from_ckpt(
        cfg.parent_ckpt, device=device, kernel_backend=cfg.kernel_backend
    )
    check_tokenizer(model.cfg, parent_ckpt, tokenizer_sha, tokenizer)
    if cfg.max_tokens > model.cfg.max_seq_len:
        raise ValueError(f"max_tokens={cfg.max_tokens} exceeds model max_seq_len={model.cfg.max_seq_len}")

    arch = detect_arch(parent_ckpt)
    model_cfg_dict = dict(parent_ckpt["model_config"])
    parent_step = int(parent_ckpt.get("step", 0))
    parent_tokens_seen = int(parent_ckpt.get("tokens_seen", 0))
    parent_flops = float(parent_ckpt.get("cumulative_flops", 0.0))
    lb_snapshot = _snapshot_load_balance_buffers(model)
    fwd_kwargs = _train_forward_kwargs(model)
    code_rev = _git_revision()

    gpu_mon = GpuMonitor()

    # ------------------------------------------------------------------
    # Mode A: Fixed 16-row overfit diagnostic (discards weights)
    # ------------------------------------------------------------------
    if cfg.diagnostic_16:
        prepare_run_dir(run_dir)
        diag_examples = _select_diagnostic_16(dataset, cfg.seed)
        diag_order = list(range(len(diag_examples)))
        step_batch, _ = make_step_batch(
            diag_examples,
            diag_order,
            step_index=0,
            cursor=0,
            batch_size=len(diag_examples),
            microbatch_size=cfg.microbatch_size,
            pad_id=dataset.pad_id,
        )

        random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(cfg.seed)

        optimizer = _make_optimizer(model, cfg)
        model.train()
        logger = TelemetryLogger(
            run_dir,
            {
                "mode": "diagnostic_16",
                "sft_config": cfg.to_serializable_dict(),
                "parent_ckpt_sha256": parent_sha,
                "tokenizer_sha256": tokenizer_sha,
                "diagnostic_ids": [ex.id for ex in diag_examples],
                "code_revision": code_rev,
            },
        )
        losses: list[float] = []
        max_grad = 0.0
        t0 = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        try:
            for step in range(cfg.diagnostic_steps):
                lr = cosine_lr_at_step(
                    step,
                    warmup_steps=min(cfg.warmup_steps, cfg.diagnostic_steps),
                    total_steps=cfg.diagnostic_steps,
                    peak_lr=cfg.peak_lr,
                    min_lr_ratio=cfg.min_lr_ratio,
                )
                loss_val, grad_norm, g_norms = _step_once(
                    model,
                    optimizer,
                    step_batch,
                    lr=lr,
                    grad_clip=cfg.grad_clip,
                    ce_chunk_tokens=cfg.ce_chunk_tokens,
                    device=device,
                    use_bf16=use_bf16,
                    fwd_kwargs=fwd_kwargs,
                    lb_snapshot=lb_snapshot,
                )
                losses.append(loss_val)
                max_grad = max(max_grad, grad_norm)
                logger.log_step(
                    {
                        "step": step + 1,
                        "train_loss": loss_val,
                        "lr": lr,
                        "grad_norm": grad_norm,
                        "supervised_tokens": step_batch.total_supervised_tokens,
                        "padded_tokens": step_batch.total_padded_tokens,
                        **{f"grad_{k}": v for k, v in g_norms.items()},
                        **gpu_mon.sample(),
                    }
                )
        finally:
            logger.close()

        initial_loss = losses[0]
        final_loss = losses[-1]
        min_loss = min(losses)
        drop_frac = (initial_loss - final_loss) / max(1e-12, initial_loss)
        passed = drop_frac >= cfg.diagnostic_min_drop
        diag_summary = {
            "mode": "diagnostic_16",
            "passed": passed,
            "diagnostic_ids": [ex.id for ex in diag_examples],
            "steps": len(losses),
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "min_loss": min_loss,
            "drop_fraction": drop_frac,
            "required_drop_fraction": cfg.diagnostic_min_drop,
            "max_grad_norm": max_grad,
            "load_balance_unchanged": True,
            "weights_discarded": True,
            "elapsed_s": time.perf_counter() - t0,
            **gpu_mon.sample(),
        }
        (run_dir / "diagnostic_summary.json").write_text(
            json.dumps(diag_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return diag_summary

    # ------------------------------------------------------------------
    # Mode B: Full (and restartable) SFT run
    # ------------------------------------------------------------------
    full_order = _build_epoch_order(len(dataset), cfg.epochs, cfg.seed)
    natural_total_steps = math.ceil(len(full_order) / cfg.batch_size)
    total_steps = natural_total_steps if cfg.max_steps is None else min(natural_total_steps, cfg.max_steps)

    optimizer = _make_optimizer(model, cfg)

    # Fixed unpadded probe prompts (up to 8 varied items from dataset) for routing telemetry
    probe_examples = _select_diagnostic_16(dataset, cfg.seed)[:8]

    stage_step = 0
    cursor = 0
    order = full_order
    stage_examples_seen = 0
    stage_supervised_tokens = 0
    stage_padded_tokens = 0
    per_intent_counts: Counter[str] = Counter()
    per_dataset_counts: Counter[str] = Counter()
    seen_example_ids: list[str] = []

    resume_state = None
    if cfg.resume is not None:
        resumed_model, resume_ckpt = load_model_from_ckpt(cfg.resume, device=device)
        pt = _verify_resume_compatibility(
            resume_ckpt,
            parent_sha=parent_sha,
            tokenizer_sha=tokenizer_sha,
            dataset=dataset,
            cfg=cfg,
            expected_total_steps=total_steps,
            arch=arch,
            model_cfg_dict=model_cfg_dict,
        )
        model.load_state_dict(resumed_model.state_dict(), strict=True)
        del resumed_model
        lb_snapshot = _snapshot_load_balance_buffers(model)
        resume_state = pt
        saved_groups = resume_ckpt["optimizer_state_dict"]["param_groups"]
        initial_groups = optimizer.state_dict()["param_groups"]
        expected_lr = cosine_lr_at_step(
            pt["stage_step"] - 1, warmup_steps=cfg.warmup_steps, total_steps=total_steps,
            peak_lr=cfg.peak_lr, min_lr_ratio=cfg.min_lr_ratio,
        )
        for old, new in zip(saved_groups, initial_groups, strict=True):
            if old.get("lr") != expected_lr:
                raise ValueError("Incompatible resume checkpoint (optimizer lr)")
            for key in ("params", "weight_decay", "betas", "eps", "amsgrad", "maximize"):
                if old.get(key) != new.get(key):
                    raise ValueError(f"Incompatible resume checkpoint (optimizer {key})")
        optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
        stage_step = int(pt["stage_step"])
        cursor = int(pt["cursor"])
        order = list(pt["order"])
        stage_examples_seen = int(pt["stage_examples_seen"])
        stage_supervised_tokens = int(pt["stage_supervised_tokens"])
        stage_padded_tokens = int(pt["stage_padded_tokens"])
        per_intent_counts = Counter(pt["per_intent_counts"])
        per_dataset_counts = Counter(pt["per_dataset_counts"])
        seen_example_ids = list(pt.get("seen_example_ids", []))
        _restore_rng_state(pt["rng_state"], device)
    else:
        random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(cfg.seed)

    run_id = prepare_run_dir(run_dir, resume=resume_state)
    ordered_digest = _ordered_ids_digest(dataset)
    logger = TelemetryLogger(
        run_dir,
        {
            "mode": "sft",
            "run_id": run_id,
            "ordered_ids_sha256": ordered_digest,
            "format_version": POSTTRAIN_FORMAT_VERSION,
            "sft_config": cfg.to_serializable_dict(),
            "parent_ckpt_sha256": parent_sha,
            "tokenizer_sha256": tokenizer_sha,
            "dataset_summary": ds_summary,
            "eval_panel_hashes": cfg.eval_panel_hashes or {},
            "code_revision": code_rev,
            "total_steps": total_steps,
        },
    )

    def _build_posttrain_state(cur_step: int, cur_cursor: int) -> dict[str, Any]:
        return {
            "format_version": POSTTRAIN_FORMAT_VERSION,
            "run_id": run_id,
            "ordered_ids_sha256": ordered_digest,
            "effective_bf16": use_bf16,
            "parent_ckpt_path": str(cfg.parent_ckpt),
            "parent_ckpt_sha256": parent_sha,
            "parent_step": parent_step,
            "parent_tokens_seen": parent_tokens_seen,
            "parent_cumulative_flops": parent_flops,
            "tokenizer_sha256": tokenizer_sha,
            "dataset_bundle_hashes": dataset.bundle_hashes,
            "dataset_manifest_hashes": dataset.manifest_hashes,
            "eval_panel_hashes": cfg.eval_panel_hashes or {},
            "code_revision": code_rev,
            "sft_config": cfg.to_serializable_dict(),
            "stage_step": cur_step,
            "total_steps": total_steps,
            "cursor": cur_cursor,
            "order": order,
            "stage_examples_seen": stage_examples_seen,
            "stage_supervised_tokens": stage_supervised_tokens,
            "stage_padded_tokens": stage_padded_tokens,
            "per_intent_counts": dict(sorted(per_intent_counts.items())),
            "per_dataset_counts": dict(sorted(per_dataset_counts.items())),
            "seen_example_ids": seen_example_ids,
            "rng_state": _capture_rng_state(device),
        }

    def _save_at_boundary(path: Path, cur_step: int, cur_cursor: int) -> None:
        pt_state = _build_posttrain_state(cur_step, cur_cursor)
        train_cfg_payload = {
            "stage": "sft",
            "tokenizer_sha256": tokenizer_sha,
            "sft_config": cfg.to_serializable_dict(),
            "parent_ckpt_sha256": parent_sha,
        }
        save_checkpoint(
            path,
            model,
            optimizer,
            {"model": model_cfg_dict, "train": train_cfg_payload},
            step=cur_step,
            tokens_seen=parent_tokens_seen,
            cumulative_flops=parent_flops,
            arch=arch,
            posttrain_state=pt_state,
            extra_payload={"tokenizer_sha256": tokenizer_sha},
        )

    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_run_start = time.perf_counter()
    last_loss: float | None = None

    try:
        if stage_step == 0 and cfg.expert_probe_every > 0:
            probe0 = measure_expert_usage_unpadded(model, probe_examples, device, use_bf16)
            if probe0:
                logger.log_eval({"step": 0, **probe0})

        while stage_step < total_steps:
            t_step = time.perf_counter()
            step_batch, next_cursor = make_step_batch(
                dataset.examples,
                order,
                step_index=stage_step,
                cursor=cursor,
                batch_size=cfg.batch_size,
                microbatch_size=cfg.microbatch_size,
                pad_id=dataset.pad_id,
            )
            lr = cosine_lr_at_step(
                stage_step,
                warmup_steps=cfg.warmup_steps,
                total_steps=total_steps,
                peak_lr=cfg.peak_lr,
                min_lr_ratio=cfg.min_lr_ratio,
            )
            loss_val, grad_norm, g_norms = _step_once(
                model,
                optimizer,
                step_batch,
                lr=lr,
                grad_clip=cfg.grad_clip,
                ce_chunk_tokens=cfg.ce_chunk_tokens,
                device=device,
                use_bf16=use_bf16,
                fwd_kwargs=fwd_kwargs,
                lb_snapshot=lb_snapshot,
            )
            stage_step += 1
            cursor = next_cursor
            stage_examples_seen += len(step_batch.example_ids)
            stage_supervised_tokens += step_batch.total_supervised_tokens
            stage_padded_tokens += step_batch.total_padded_tokens
            per_intent_counts.update(step_batch.intent_counts)
            per_dataset_counts.update(step_batch.dataset_counts)
            seen_example_ids.extend(step_batch.example_ids)
            last_loss = loss_val

            step_dt = max(1e-6, time.perf_counter() - t_step)
            record: dict[str, Any] = {
                "step": stage_step,
                "train_loss": loss_val,
                "lr": lr,
                "grad_norm": grad_norm,
                "step_examples": len(step_batch.example_ids),
                "step_supervised_tokens": step_batch.total_supervised_tokens,
                "step_padded_tokens": step_batch.total_padded_tokens,
                "stage_examples_seen": stage_examples_seen,
                "stage_supervised_tokens": stage_supervised_tokens,
                "stage_padded_tokens": stage_padded_tokens,
                "sup_tok_per_sec": step_batch.total_supervised_tokens / step_dt,
                "step_s": step_dt,
                "per_intent_totals": dict(sorted(per_intent_counts.items())),
                **{f"grad_{k}": v for k, v in g_norms.items()},
                **gpu_mon.sample(),
            }
            logger.log_step(record)

            if cfg.expert_probe_every > 0 and (stage_step % cfg.expert_probe_every == 0 or stage_step == total_steps):
                probe = measure_expert_usage_unpadded(model, probe_examples, device, use_bf16)
                if probe:
                    logger.log_eval({"step": stage_step, **probe})

            if cfg.save_every > 0 and stage_step % cfg.save_every == 0 and stage_step < total_steps:
                _save_at_boundary(run_dir / f"ckpt_step_{stage_step:04d}.pt", stage_step, cursor)
                _save_at_boundary(run_dir / "ckpt_latest.pt", stage_step, cursor)

        final_ckpt_path = run_dir / "ckpt_final.pt"
        _save_at_boundary(final_ckpt_path, stage_step, cursor)
        _save_at_boundary(run_dir / "ckpt_latest.pt", stage_step, cursor)
    finally:
        logger.close()

    run_summary = {
        "mode": "sft",
        "format_version": POSTTRAIN_FORMAT_VERSION,
        "run_id": run_id,
        "ordered_ids_sha256": ordered_digest,
        "parent_ckpt": str(cfg.parent_ckpt),
        "parent_ckpt_sha256": parent_sha,
        "final_ckpt": str(run_dir / "ckpt_final.pt"),
        "final_ckpt_sha256": sha256_file(run_dir / "ckpt_final.pt"),
        "tokenizer_sha256": tokenizer_sha,
        "code_revision": code_rev,
        "stage_step": stage_step,
        "total_steps": total_steps,
        "stage_examples_seen": stage_examples_seen,
        "unique_examples_seen": len(set(seen_example_ids)),
        "stage_supervised_tokens": stage_supervised_tokens,
        "stage_padded_tokens": stage_padded_tokens,
        "per_dataset_counts": dict(sorted(per_dataset_counts.items())),
        "per_intent_counts": dict(sorted(per_intent_counts.items())),
        "final_loss": last_loss,
        "load_balance_unchanged": True,
        "elapsed_s": time.perf_counter() - t_run_start,
        **gpu_mon.sample(),
    }
    (run_dir / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return run_summary
