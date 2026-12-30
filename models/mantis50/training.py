"""Matched optimization, validation and recovery for the Mantis-50M experiments."""

import json
import math
import time
from contextlib import closing
from dataclasses import asdict, dataclass, field, fields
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
from models.mantis50.nextgen_data import build_role_weights_for_cfg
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
from shared.provenance import build_provenance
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
    load_balance_warmup_eta: float | None = None
    zero_center_balance_bias: bool = False
    grad_clip: float = 1.0
    z_loss_coeff: float = 1e-4
    use_ema: bool = True
    ema_decay: float = 0.995
    horizon_scaled_ema: bool = False
    ckpt_c12_only: bool = False
    save_pre_growth_ckpt: bool = False
    retry_nonfinite: bool = False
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

    @classmethod
    def _resume(cls, path, name, arch, model_config):
        state = load_checkpoint(path, arch=arch)
        saved = state["train_config"]
        kwargs = {
            f.name: saved[f.name]
            for f in fields(cls)
            if f.init and f.name in saved
        }
        kwargs["model"] = model_config(
            **{k: v for k, v in saved["model"].items() if k != "arch"}
        )
        kwargs["kernels"] = KernelConfig(**saved["kernels"])
        kwargs.update(run_name=name, resume_from=str(path))
        return cls(**kwargs)

    def restore_checkpoint(self, state, model, opt, loader, schedule, device):
        expected_manifest = check_manifest(self)
        return restore(
            self, state, expected_manifest, model, opt, loader, schedule, device
        )

    def learning_rates(self, seen):
        scale = wsd_lr_at_tokens(
            seen, self.warmup_tokens, self.stable_end_tokens, self.total_tokens, 1.0
        )
        return self.peak_lr * scale, self.muon_lr * scale

    def balance_eta(self, seen):
        tail_mult = max(
            0.0, min(1.0, 10 * (self.total_tokens - seen) / self.total_tokens)
        )
        if self.load_balance_warmup_eta is None:
            return self.load_balance_eta * tail_mult
        if seen < self.warmup_tokens:
            return float(self.load_balance_warmup_eta)
        anneal_end = max(self.warmup_tokens + 1, self.total_tokens // 10)
        if seen < anneal_end:
            frac = (seen - self.warmup_tokens) / float(anneal_end - self.warmup_tokens)
            return float(self.load_balance_warmup_eta) + frac * (
                self.load_balance_eta - float(self.load_balance_warmup_eta)
            )
        return self.load_balance_eta * tail_mult

    @property
    def depth_triple(self) -> tuple[int, int, int]:
        return tuple(getattr(self.model, "depth_triple", (6, 9, 12)))  # type: ignore[return-value]

    def effective_ema_decay(self, schedule) -> float:
        if not self.horizon_scaled_ema:
            return float(self.ema_decay)
        cooldown_updates = max(1, len(schedule) - int(schedule.cooldown_step))
        window = max(10.0, 0.12 * float(cooldown_updates))
        return min(0.999, max(0.95, 1.0 - 1.0 / window))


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


def _gradients(cfg, model, opt, batch, cycles, *, fp32=False, diagnose=False):
    """Accumulate one global batch without changing weights or optimizer state."""
    model.reset_load_stats()
    opt.zero_grad(set_to_none=True)
    weights, valid = batch.global_weight_sum, batch.global_valid_tokens
    if weights <= 0 or valid <= 0:
        raise ValueError("Empty pretraining batch")
    weighted_loss = loss = 0.0
    uses_mb_aux = bool(getattr(model, "uses_microbatch_aux", False))
    uses_aux_weights = bool(getattr(model, "uses_aux_token_weights", False))
    uses_global_aux_norm = bool(getattr(model, "uses_global_aux_weight_norm", False))
    uses_tok_mult = bool(getattr(model, "uses_token_weight_multipliers", False))
    primary_ce_w = float(getattr(model, "primary_ce_weight", 1.0))
    max_fb = getattr(model, "max_forward_batch_size", None)
    sub_slices: list[tuple[int, object, slice]] = []
    for index, mb in enumerate(batch.microbatches):
        bsz = int(mb.input_ids.shape[0])
        step = bsz if (max_fb is None or bsz <= int(max_fb)) else max(1, int(max_fb))
        for s0 in range(0, bsz, step):
            sub_slices.append((index, mb, slice(s0, min(bsz, s0 + step))))
    n_mbs = max(1, len(sub_slices))
    step_aux_kwargs: list[dict[str, object]] | None = None
    step_aux_pre_normalized = uses_global_aux_norm
    if uses_mb_aux and hasattr(model, "prepare_step_aux"):
        step_aux_kwargs = model.prepare_step_aux(sub_slices)
        step_aux_pre_normalized = True
    for slice_idx, (index, mb, sl) in enumerate(sub_slices):
        inp = mb.input_ids[sl]
        tgt = mb.targets[sl]
        tw = mb.token_weights[sl]
        vm = mb.valid_mask[sl]
        roles_sl = mb.roles[sl] if mb.roles is not None else None
        doms_sl = mb.domains[sl]
        device = inp.device.type
        extra_fwd: dict[str, object] = {}
        if uses_mb_aux:
            extra_fwd = {
                "aux_targets": tgt,
                "aux_roles": roles_sl,
                "aux_domains": doms_sl,
            }
            if uses_aux_weights:
                extra_fwd["aux_token_weights"] = tw
            if uses_global_aux_norm:
                extra_fwd["aux_weight_denom"] = float(weights)
            if step_aux_kwargs is not None:
                extra_fwd.update(step_aux_kwargs[slice_idx])
        with torch.autocast(
            device, dtype=torch.bfloat16, enabled=device == "cuda" and not fp32
        ):
            logits, _, _ = model(
                inp,
                cycles=cycles,
                use_flex_mask=not fp32,
                track_load=True,
                active_mask=vm & (tw > 0),
                **extra_fwd,
            )
        eff_tw = tw
        if uses_tok_mult:
            tok_mult = model.consume_token_weight_multipliers()
            if tok_mult is not None:
                tw_f = tw.float()
                vm_f = vm.float()
                base_sum = (tw_f * vm_f).sum()
                scaled_tw = tw_f * tok_mult.to(device=tw.device, dtype=torch.float32)
                scaled_sum = (scaled_tw * vm_f).sum()
                if float(scaled_sum.item()) > 0.0 and float(base_sum.item()) > 0.0:
                    eff_tw = scaled_tw * (base_sum / scaled_sum)
                else:
                    eff_tw = scaled_tw
        ce, raw, _, z = weighted_cross_entropy_sum_and_z_loss(
            logits,
            tgt,
            eff_tw,
            valid_mask=vm,
            z_loss_coeff=cfg.z_loss_coeff,
        )
        objective = primary_ce_w * (ce / weights) + z / valid
        if uses_mb_aux:
            mb_aux = model.consume_microbatch_aux_loss()
            if mb_aux is not None:
                objective = objective + (mb_aux if step_aux_pre_normalized else mb_aux / n_mbs)
        if diagnose:
            print(f"Diagnostic microbatch {index} | {doms_sl}", flush=True)
            with torch.autograd.set_detect_anomaly(True):
                objective.backward()
        else:
            objective.backward()
        weighted_loss += ce.detach().item() / weights
        loss += raw.item() / valid
        del logits, ce, z

    aux_loss_fn = getattr(model, "auxiliary_loss", None)
    if aux_loss_fn is not None:
        aux = aux_loss_fn()
        if aux is not None:
            if diagnose:
                with torch.autograd.set_detect_anomaly(True):
                    aux.backward()
            else:
                aux.backward()

    if not math.isfinite(weighted_loss) or not math.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    try:
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg.grad_clip, error_if_nonfinite=True
        )
    except RuntimeError as exc:
        if "non-finite" not in str(exc):
            raise
        bad = [
            name
            for name, p in model.named_parameters()
            if p.grad is not None and not torch.isfinite(p.grad).all()
        ]
        raise FloatingPointError(
            f"Nonfinite gradient norm, affected parameters: {bad}"
        ) from exc
    return weighted_loss, loss, float(grad_norm)


def train_step(
    cfg, model, opt, batch, seen, cycles, ema=None, *, retry_nonfinite=False
):
    """Advance the optimizer and routing statistics once per accepted batch."""
    adam_lr, muon_lr = cfg.learning_rates(seen)
    opt.set_lrs(adam_lr=adam_lr, muon_lr=muon_lr)
    model.train()
    if hasattr(model, "on_train_step_start"):
        model.on_train_step_start(
            seen=seen,
            total_tokens=cfg.total_tokens,
            stable_end_tokens=cfg.stable_end_tokens,
        )
    prev_ckpt_flag = getattr(model.cfg, "grad_checkpoint_burrow", False)
    ckpt_min_cycles = cfg.depth_triple[2] if hasattr(cfg, "depth_triple") else 12
    if getattr(cfg, "ckpt_c12_only", False):
        model.cfg.grad_checkpoint_burrow = cycles >= ckpt_min_cycles
    rng = capture_rng_state() if retry_nonfinite else None
    failure = None
    try:
        try:
            weighted_loss, loss, grad_norm = _gradients(cfg, model, opt, batch, cycles)
        except FloatingPointError as exc:
            if not retry_nonfinite:
                raise
            failure = str(exc)

        if failure is not None:
            # Leave the exception scope before replay so the failed graph is released.
            from shared.optim import restore_rng_state

            print(f"Rejected update after {seen:,} positions: {failure}", flush=True)
            restore_rng_state(rng)
            try:
                _gradients(cfg, model, opt, batch, cycles, diagnose=True)
            except (RuntimeError, FloatingPointError) as exc:
                if not isinstance(exc, FloatingPointError) and "returned nan" not in str(
                    exc
                ):
                    raise
                diagnostic = str(exc)
            else:
                diagnostic = "Nonfinite result did not repeat"
            print(f"Diagnostic replay: {diagnostic}. Retrying in FP32.", flush=True)
            restore_rng_state(rng)
            original = model.kernels
            try:
                model.kernels = KernelConfig()
                weighted_loss, loss, grad_norm = _gradients(
                    cfg, model, opt, batch, cycles, fp32=True
                )
            finally:
                model.kernels = original
            print(
                f"FP32 replay passed | loss {weighted_loss:.5f} | norm {grad_norm:.5f}",
                flush=True,
            )
    finally:
        if getattr(cfg, "ckpt_c12_only", False):
            model.cfg.grad_checkpoint_burrow = prev_ckpt_flag

    opt.step()
    eta = cfg.balance_eta(seen)
    if getattr(cfg, "zero_center_balance_bias", False):
        load = model.update_load_balance_biases(eta, zero_center=True)
    else:
        load = model.update_load_balance_biases(eta)
    if ema is not None:
        ema.update(model)
    return dict(
        train_loss=loss,
        loss_weighted=weighted_loss,
        grad_norm=grad_norm,
        lr=adam_lr,
        muon_lr=muon_lr,
        cycles=cycles,
        valid_tokens=batch.global_valid_tokens,
        **(
            {"fp32_retry": True, "diagnostic": diagnostic}
            if failure is not None
            else {}
        ),
        **load,
    )


def validate(model, validation, kind, device, *, depth_triple=None):
    weights, _, batches = validation
    if kind != "full":
        batches = {key: val[:2] for key, val in batches.items()}
    shallow, mid, deep = (
        tuple(depth_triple)
        if depth_triple is not None
        else tuple(getattr(model.cfg, "depth_triple", (6, 9, 12)))
    )
    depths = tuple(
        dict.fromkeys(
            {"quick": (mid,), "growth": (shallow, deep), "full": (shallow, mid, deep)}[kind]
        )
    )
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
            if c == mid:
                result.update(metrics)
        else:
            result[f"quick_loss_c{c}"] = metrics["val_loss"]
    if kind == "full" and hasattr(model, "routing_diagnostics"):
        # Probe the primary domain plus Lua and rule cohorts when present.
        primary = next(iter(batches))
        probe_domains = [primary]
        for extra in ("lua_exec", "prontoqa", "reading_twins"):
            if extra in batches and extra not in probe_domains:
                probe_domains.append(extra)
        was_training = model.training
        model.eval()
        try:
            by_domain = {}
            pass_eval_roles = bool(getattr(model, "uses_eval_aux_roles", False))
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                for domain in probe_domains:
                    batch0 = batches[domain][0]
                    ids, _, valid = batch0[0], batch0[1], batch0[2]
                    roles0 = batch0[3] if len(batch0) >= 4 else getattr(batch0, "roles", None)
                    diag_kw = {"aux_roles": roles0} if (pass_eval_roles and roles0 is not None) else {}
                    by_domain[domain] = {
                        "domain": domain,
                        **model.routing_diagnostics(ids, valid, **diag_kw),
                    }
            result["routing"] = by_domain[primary]
            if len(by_domain) > 1:
                result["routing_by_domain"] = by_domain
        finally:
            model.train(was_training)
    return result


def run_training(cfg, model_cls, *, retry_nonfinite=None, experiment=None, pause_after=None):
    if cfg.model.arch != model_cls.ARCH:
        raise ValueError("Model config and training architecture disagree")
    retry = (
        bool(getattr(cfg, "retry_nonfinite", False))
        if retry_nonfinite is None
        else bool(retry_nonfinite)
    )
    with locked_run(cfg) as directory:
        return _train(
            cfg, model_cls, directory, retry_nonfinite=retry,
            experiment=experiment, pause_after=pause_after,
        )


def _train(cfg, model_cls, directory, *, retry_nonfinite=False, experiment=None, pause_after=None):
    device = torch.device(cfg.device)
    if device.type == "cuda" and (
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("CUDA BF16 is required for the GPU recipe")
    manifest_sha = check_manifest(cfg)
    manifest_obj = json.loads((Path(cfg.data_dir) / "MANIFEST.json").read_text())
    identity = {
        "manifest_sha256": manifest_sha,
        "tokenizer_sha256": manifest_obj.get(
            "tokenizer_sha256", file_sha(Path("data/lua_sft/tokenizer.json"))
        ),
    }
    state = (
        load_checkpoint(cfg.resume_from, arch=model_cls.ARCH)
        if cfg.resume_from
        else None
    )
    plan = budget_plan(cfg, state)
    loader = training_loader(cfg, build_role_weights_for_cfg(cfg))
    schedule = cfg.build_depth_schedule()
    torch.manual_seed(cfg.seed)
    model = model_cls(cfg.model, cfg.kernels).to(device)
    if model.count_parameters() != cfg.model.expected_param_count():
        raise RuntimeError("Model size disagrees with the architecture")
    if experiment is not None and state is None:
        experiment.initialize(model)
    opt = build_optimizer(cfg, model)
    validation = validation_data(cfg, device)
    start = seen = 0
    flops = elapsed = 0.0
    ema = None
    last_metrics = None
    flags = {"full": False, "ramped": False, "cooldown": False}
    provenance = build_provenance(
        arch=model.ARCH,
        stage=cfg.stage,
        recipe=cfg.recipe,
        run_id=cfg.run_name,
        tokenizer_sha256=identity["tokenizer_sha256"],
        data_manifests={"pretrain": {"id": cfg.data_mix, "sha256": identity["manifest_sha256"]}},
        parent_path=cfg.resume_from if state is not None else None,
        parent_state=state,
    )
    if state is not None:
        flags, ema = cfg.restore_checkpoint(state, model, opt, loader, schedule, device)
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
    metadata = {
        **cfg.to_dict(),
        **identity,
        "arch": model.ARCH,
        "param_count": model.count_parameters(),
        "row_budget": plan,
        "resumed_at": start,
        "retry_nonfinite": retry_nonfinite,
        "updates": len(schedule),
        "provenance": provenance,
    }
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
            provenance=provenance,
        )

    def log_validation(log, kind, averaged=False):
        values = validate(model, validation, kind, device, depth_triple=cfg.depth_triple)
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
            for c in cfg.depth_triple
            if label + str(c) in values
        )
        print(
            f"[{schedule.cursor}] {kind} validation (EMA={averaged}) | {losses}",
            flush=True,
        )
        return values

    saved_pre_growth = start > getattr(schedule, "pre_growth_step", 1 << 30)
    with closing(TelemetryLogger(directory, metadata)) as log:
        if experiment is not None:
            experiment.measure(model, loader, schedule, start, seen)
        for i in range(start, len(schedule)):
            if (
                getattr(cfg, "save_pre_growth_ckpt", False)
                and i == getattr(schedule, "pre_growth_step", -1)
                and not saved_pre_growth
            ):
                checkpoint("ckpt_pre_growth.pt")
                saved_pre_growth = True
            if seen >= cfg.stable_end_tokens and not flags["cooldown"]:
                checkpoint("ckpt_stable.pt")
                if cfg.use_ema:
                    ema = ModelEMA(model, decay=cfg.effective_ema_decay(schedule))
            flags = {
                "full": seen >= cfg.easy_split_end_tokens,
                "ramped": seen >= cfg.batch_ramp_tokens,
                "cooldown": seen >= cfg.stable_end_tokens,
            }
            tick = time.perf_counter()
            batch = next_batch(cfg, loader, seen, device)
            cycles = schedule.next_depth()
            metrics = train_step(
                cfg,
                model,
                opt,
                batch,
                seen,
                cycles,
                ema,
                retry_nonfinite=retry_nonfinite,
            )
            size = cfg.current_batch_tokens(seen)
            flops_per_position = cfg.model.training_flops_per_token(cfg.seq_len, cycles)
            flops += size * flops_per_position
            seen += size
            step = i + 1
            kind = validation_kind(cfg, step, len(schedule), seen - size, seen)
            if (
                step <= 10
                or step % cfg.log_every == 0
                or kind
                or metrics.get("fp32_retry")
            ):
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
                expert_str = (
                    f" | max expert {metrics['load_max']:.1%}"
                    if "load_max" in metrics
                    else ""
                )
                print(
                    f"[{step}/{len(schedule)}] {seen:,} positions | C{cycles} | loss {metrics['loss_weighted']:.4f} | {rate:,.0f} pos/s{expert_str}",
                    flush=True,
                )
            if experiment is not None:
                experiment.measure(model, loader, schedule, step, seen)
            if step < len(schedule):
                if kind:
                    log_validation(log, kind)
                if step == pause_after or (cfg.ckpt_every and step % cfg.ckpt_every == 0):
                    checkpoint(f"ckpt_step_{step}.pt")
                if step == pause_after:
                    return directory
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
