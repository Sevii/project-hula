"""Matched optimization, validation and recovery for the Mantis-50M experiments."""

import json
import math
import time
from contextlib import closing
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from models.kestrel25.data import (
    budget_plan,
    file_sha,
    training_loader,
    validation_data,
    validation_kind,
)
from models.kestrel25.recovery import (
    continue_logs,
    load_checkpoint,
    locked_run,
    restore,
)
from models.mantis50.data import (
    MANIFEST_SHA256,
    Mantis50DataConfig,
    check_manifest,
    next_batch,
)
from models.mantis50.model import Mantis50ModelConfig
from models.mantis_turbo.train import _build_role_weights
from shared.kernels.registry import KernelConfig
from shared.muon import MuonAdamW
from shared.optim import (
    ModelEMA,
    capture_rng_state,
    evaluate_val_losses,
    save_checkpoint,
    weighted_cross_entropy_sum_and_z_loss,
    wsd_lr_at_tokens,
)
from shared.telemetry import GpuMonitor, TelemetryLogger


@dataclass(frozen=True)
class Mantis50TrainConfig(Mantis50DataConfig):
    model: Mantis50ModelConfig = field(default_factory=Mantis50ModelConfig)
    kernels: KernelConfig = field(default_factory=KernelConfig)
    device: str = "cuda"
    runs_dir: str = "runs/mantis50"
    run_name: str | None = None
    resume_from: str | None = None
    peak_lr: float = 4e-4
    muon_lr: float = 0.003
    weight_decay: float = 0.1
    muon_weight_decay: float = 0.05
    core_lr_mult: float = 0.7
    load_balance_eta: float = 1e-3
    grad_clip: float = 1.0
    z_loss_coeff: float = 1e-4
    use_ema: bool = True
    ema_decay: float = 0.995
    log_every: int = 10

    def __post_init__(self):
        super().__post_init__()
        if self.model.max_seq_len < self.seq_len or not self.model.intra_doc_mask:
            raise ValueError(
                "Pretraining requires the full packed context and document masking"
            )
        if (self.model.vocab_size, self.model.eos_id) != (8192, 1):
            raise ValueError("Wrong pretraining tokenizer dimensions")
        if self.run_name is None:
            object.__setattr__(self, "run_name", f"{self.model.arch}_{self.stage}_v1")
        if (
            not self.run_name
            or Path(self.run_name).name != self.run_name
            or self.run_name == ".."
        ):
            raise ValueError("Choose a run name without path components")

    def to_dict(self):
        return dict(
            asdict(self),
            recipe=self.recipe,
            data_mix=self.data_mix,
            total_tokens=self.total_tokens,
            optimizer="muon",
            model=self.model.to_dict(),
        )

    def learning_rates(self, seen):
        scale = wsd_lr_at_tokens(
            seen, self.warmup_tokens, self.stable_end_tokens, self.total_tokens, 1.0
        )
        return self.peak_lr * scale, self.muon_lr * scale

    def balance_eta(self, seen):
        return self.load_balance_eta * max(
            0.0, min(1.0, 10 * (self.total_tokens - seen) / self.total_tokens)
        )


def build_optimizer(cfg, model):
    groups = model.param_groups(
        cfg.weight_decay,
        use_muon=True,
        muon_weight_decay=cfg.muon_weight_decay,
        core_lr_mult=cfg.core_lr_mult,
    )
    return MuonAdamW(
        groups,
        muon_lr=cfg.muon_lr,
        adam_lr=cfg.peak_lr,
        adam_betas=(0.9, 0.95),
        adam_weight_decay=cfg.weight_decay,
        muon_weight_decay=cfg.muon_weight_decay,
    )


def train_step(cfg, model, opt, batch, seen, cycles, ema=None):
    """One complete update. Both loss denominators span the entire global batch."""
    adam_lr, muon_lr = cfg.learning_rates(seen)
    opt.set_lrs(adam_lr=adam_lr, muon_lr=muon_lr)
    model.train()
    model.reset_load_stats()
    opt.zero_grad(set_to_none=True)
    weights, valid = batch.global_weight_sum, batch.global_valid_tokens
    if weights <= 0 or valid <= 0:
        raise ValueError("Empty pretraining batch")
    weighted_loss = loss = 0.0
    for mb in batch.microbatches:
        device = mb.input_ids.device.type
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits, _, _ = model(
                mb.input_ids,
                cycles=cycles,
                track_load=True,
                active_mask=mb.valid_mask & (mb.token_weights > 0),
            )
        ce, raw, _, z = weighted_cross_entropy_sum_and_z_loss(
            logits,
            mb.targets,
            mb.token_weights,
            valid_mask=mb.valid_mask,
            z_loss_coeff=cfg.z_loss_coeff,
        )
        (ce / weights + z / valid).backward()
        weighted_loss += ce.detach().item() / weights
        loss += raw.item() / valid
        del logits, ce, z

    grad_norm = float(
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg.grad_clip, error_if_nonfinite=True
        )
    )
    if not math.isfinite(weighted_loss):
        raise FloatingPointError(f"Nonfinite training loss at {seen} positions")
    opt.step()
    load = model.update_load_balance_biases(cfg.balance_eta(seen))
    if ema is not None:
        ema.update(model)
    return dict(
        train_loss=loss,
        loss_weighted=weighted_loss,
        grad_norm=grad_norm,
        lr=adam_lr,
        muon_lr=muon_lr,
        cycles=cycles,
        valid_tokens=valid,
        **load,
    )


def validate(model, validation, kind, device):
    weights, _, batches = validation
    if kind != "full":
        batches = {key: val[:2] for key, val in batches.items()}
    depths = {"quick": (9,), "growth": (6, 12), "full": (6, 9, 12)}[kind]
    result = {}
    for c in depths:
        metrics = evaluate_val_losses(
            model,
            batches,
            weights,
            device.type == "cuda",
            device.type,
            forward_kwargs={"cycles": c, "use_flex_mask": False},
        )
        if not all(map(math.isfinite, metrics.values())):
            raise FloatingPointError(f"Nonfinite validation loss at {c} cycles")
        if kind == "full":
            result.update({f"{key}_c{c}": value for key, value in metrics.items()})
            if c == 9:
                result.update(metrics)
        else:
            result[f"quick_loss_c{c}"] = metrics["val_loss"]
    return result


def run_training(cfg, model_cls):
    if cfg.model.arch != model_cls.ARCH:
        raise ValueError("Model config and training architecture disagree")
    with locked_run(cfg) as directory:
        return _train(cfg, model_cls, directory)


def _train(cfg, model_cls, directory):
    device = torch.device(cfg.device)
    if device.type == "cuda" and (
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("CUDA BF16 is required for the GPU recipe")
    check_manifest(cfg)
    identity = {
        "manifest_sha256": MANIFEST_SHA256,
        "tokenizer_sha256": file_sha(Path("data/lua_sft/tokenizer.json")),
    }
    state = (
        load_checkpoint(cfg.resume_from, arch=model_cls.ARCH)
        if cfg.resume_from
        else None
    )
    plan = budget_plan(cfg, state)
    loader = training_loader(cfg, _build_role_weights(cfg))
    schedule = cfg.build_depth_schedule()
    torch.manual_seed(cfg.seed)
    model = model_cls(cfg.model, cfg.kernels).to(device)
    if model.count_parameters() != cfg.model.expected_param_count():
        raise RuntimeError("Model size disagrees with the architecture")
    opt = build_optimizer(cfg, model)
    validation = validation_data(cfg, device)
    start = seen = 0
    flops = elapsed = 0.0
    ema = None
    last_metrics = None
    flags = {"full": False, "ramped": False, "cooldown": False}
    if state is not None:
        flags, ema = restore(
            cfg, state, MANIFEST_SHA256, model, opt, loader, schedule, device
        )
        start, seen, flops = (
            state["step"],
            state["tokens_seen"],
            state["cumulative_flops"],
        )
        elapsed = state["elapsed_s"]
        last_metrics = state.get("last_metrics")
        if start == len(schedule) and not last_metrics:
            raise ValueError("Final checkpoint missing step metrics")
        if Path(cfg.resume_from).resolve().parent == directory.resolve():
            continue_logs(directory, start, start == len(schedule), arch=model_cls.ARCH)
        del state

    monitor = GpuMonitor() if device.type == "cuda" else None
    started = time.perf_counter() - elapsed
    metadata = dict(
        **cfg.to_dict(),
        **identity,
        arch=model.ARCH,
        param_count=model.count_parameters(),
        row_budget=plan,
        resumed_at=start,
        updates=len(schedule),
    )
    print(
        f"{model.ARCH} {cfg.stage} | {model.count_parameters():,} parameters | {len(schedule)} updates | starting at {start}",
        flush=True,
    )

    def checkpoint(name, averaged=False):
        extra = dict(
            **identity,
            schedule_state=schedule.state_dict(),
            elapsed_s=time.perf_counter() - started,
            is_ema=averaged,
            last_metrics=last_metrics,
        )
        save_checkpoint(
            directory / name,
            model,
            opt,
            cfg,
            schedule.cursor,
            seen,
            flops,
            loader_state=loader.state_dict(),
            rng_state=capture_rng_state(),
            curriculum_state=flags.copy(),
            ema_state=ema.state_dict() if ema is not None and not averaged else None,
            extra_payload=extra,
        )

    def log_validation(log, kind, averaged=False):
        values = validate(model, validation, kind, device)
        log.log_eval(
            dict(
                step=schedule.cursor,
                tokens_seen=seen,
                validation=kind,
                is_ema=averaged,
                **values,
            )
        )
        label = "val_loss_c" if kind == "full" else "quick_loss_c"
        losses = " ".join(
            f"C{c}={values[label + str(c)]:.4f}"
            for c in (6, 9, 12)
            if label + str(c) in values
        )
        print(
            f"[{schedule.cursor}] {kind} validation (EMA={averaged}) | {losses}",
            flush=True,
        )
        return values

    with closing(TelemetryLogger(directory, metadata)) as log:
        for i in range(start, len(schedule)):
            if seen >= cfg.stable_end_tokens and not flags["cooldown"]:
                checkpoint("ckpt_stable.pt")
                if cfg.use_ema:
                    ema = ModelEMA(model, decay=cfg.ema_decay)
            flags = {
                "full": seen >= cfg.easy_split_end_tokens,
                "ramped": seen >= cfg.batch_ramp_tokens,
                "cooldown": seen >= cfg.stable_end_tokens,
            }
            tick = time.perf_counter()
            batch = next_batch(cfg, loader, seen, device)
            cycles = schedule.next_depth()
            metrics = train_step(cfg, model, opt, batch, seen, cycles, ema)
            size = cfg.current_batch_tokens(seen)
            flops_per_position = cfg.model.training_flops_per_token(cfg.seq_len, cycles)
            flops += size * flops_per_position
            seen += size
            step = i + 1
            kind = validation_kind(cfg, step, len(schedule), seen - size, seen)
            if step <= 10 or step % cfg.log_every == 0 or kind:
                rate = size / (time.perf_counter() - tick)
                last_metrics = dict(
                    step=step,
                    tokens_seen=seen,
                    tok_per_sec=rate,
                    tflops=rate * flops_per_position / 1e12,
                    batch_tokens=size,
                    cumulative_flops=flops,
                    **(monitor.sample() if monitor else {}),
                    **metrics,
                )
                if step < len(schedule):
                    log.log_step(last_metrics)
                print(
                    f"[{step}/{len(schedule)}] {seen:,} positions | C{cycles} | loss {metrics['loss_weighted']:.4f} | {rate:,.0f} pos/s"
                    f" | max expert {metrics['load_max']:.1%}",
                    flush=True,
                )
            if step < len(schedule):
                if kind:
                    log_validation(log, kind)
                if cfg.ckpt_every and step % cfg.ckpt_every == 0:
                    checkpoint(f"ckpt_step_{step}.pt")
        if loader.rows_used != {key: info["rows"] for key, info in plan.items()}:
            raise ValueError("Final row counts differ from the preflight plan")
        if not (directory / "ckpt_final.pt").exists():
            checkpoint("ckpt_final.pt")
        final = log_validation(log, "full")
        log.log_step({**last_metrics, **final})
        averaged = None
        if ema is not None:
            with ema.apply_to(model):
                averaged = log_validation(log, "full", averaged=True)
                checkpoint("ckpt_final_ema.pt", averaged=True)
    summary = dict(
        **metadata,
        tokens_seen=seen,
        cumulative_flops=flops,
        elapsed_s=time.perf_counter() - started,
        final_val=final,
        ema_final_val=averaged,
        rows_used=loader.rows_used,
    )
    tmp = directory / "summary.tmp"
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    tmp.replace(directory / "summary.json")
    return directory
