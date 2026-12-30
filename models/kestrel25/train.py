"""Trainer for Kestrel-25M 100M pilot & 1B full runs (exact MultiDomainDataLoader + ordered WSD+EMA schedule)."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

from models.kestrel25.config import Kestrel25TrainConfig
from models.kestrel25.data import (
    EASY_DOMAINS,
    budget_plan,
    training_loader,
    validation_data,
    validation_kind,
    verify_manifest,
)
from models.kestrel25.model import Kestrel25Transformer
from models.kestrel25.recovery import (
    continue_logs,
    load_checkpoint,
    locked_run,
    restore,
)
from models.mantis_turbo.train import MANTIS_REASONING_DOMAINS, MANTIS_TRACE_DOMAINS
from shared.data import DEFAULT_UNIFORM_WEIGHTS, RoleWeights
from shared.kernels.registry import KernelConfig
from shared.muon import MuonAdamW
from shared.optim import (
    ModelEMA,
    capture_rng_state,
    evaluate_val_losses,
    save_checkpoint,
    weighted_cross_entropy_sum_and_z_loss,
)
from shared.telemetry import GpuMonitor, TelemetryLogger


def _build_role_weights(cfg: Kestrel25TrainConfig) -> dict[str, RoleWeights]:
    rw_reason = RoleWeights(cfg.reasoning_w_prompt, cfg.reasoning_w_answer, cfg.reasoning_w_eos)
    rw_trace = RoleWeights(cfg.trace_w_prompt, cfg.trace_w_answer, cfg.trace_w_eos)
    out: dict[str, RoleWeights] = {}
    for dom in cfg.domain_weights:
        if dom in MANTIS_REASONING_DOMAINS:
            out[dom] = rw_reason
        elif dom in MANTIS_TRACE_DOMAINS:
            out[dom] = rw_trace
        else:
            out[dom] = DEFAULT_UNIFORM_WEIGHTS
    return out


def _eval_exits(
    raw_model: Kestrel25Transformer,
    val_batches: dict[str, list[tuple[torch.Tensor, ...]]],
    mix: dict[str, float],
    use_bf16: bool,
    device_type: str,
    *,
    include_interventions: bool = True,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for rb in (8, 12, 16):
        v = evaluate_val_losses(
            raw_model,
            val_batches,
            mix,
            use_bf16,
            device_type,
            forward_kwargs={"r_burrow": rb, "use_flex_mask": False},
        )
        out[f"val_loss_rb{rb}"] = v["val_loss"]
        if rb == 12:
            out.update(v)
    v0 = evaluate_val_losses(
        raw_model, val_batches, mix, use_bf16, device_type, forward_kwargs={"r_burrow": 0, "use_flex_mask": False}
    )
    out["val_loss_rb0"] = v0["val_loss"]
    out["val_gain_rb8_to_rb16"] = out["val_loss_rb8"] - out["val_loss_rb16"]

    if include_interventions:
        for name, kw in (
            ("disable_conditioning", {"disable_conditioning": True}),
            ("freeze_p", {"freeze_p": True}),
            ("uniform_p", {"uniform_p": True}),
            ("collapse_lanes", {"collapse_lanes": True}),
        ):
            vi = evaluate_val_losses(
                raw_model,
                val_batches,
                mix,
                use_bf16,
                device_type,
                forward_kwargs={"r_burrow": 12, "use_flex_mask": False, **kw},
            )
            out[f"val_loss_rb12_{name}"] = vi["val_loss"]
            out[f"val_delta_rb12_{name}"] = vi["val_loss"] - out["val_loss_rb12"]
    return out


def build_optimizer(cfg: Kestrel25TrainConfig, raw_model: Kestrel25Transformer, device: torch.device):
    if cfg.optimizer == "muon":
        opt: torch.optim.Optimizer = MuonAdamW(
            raw_model.param_groups(
                cfg.weight_decay,
                use_muon=True,
                muon_weight_decay=cfg.muon_weight_decay,
                core_lr_mult=cfg.core_lr_mult,
            ),
            muon_lr=cfg.muon_lr,
            adam_lr=cfg.peak_lr,
            adam_betas=(cfg.beta1, cfg.beta2),
            adam_eps=cfg.adam_eps,
            adam_weight_decay=cfg.weight_decay,
            muon_weight_decay=cfg.muon_weight_decay,
        )
    else:
        opt = torch.optim.AdamW(
            raw_model.param_groups(cfg.weight_decay, use_muon=False, core_lr_mult=cfg.core_lr_mult),
            lr=cfg.peak_lr,
            betas=(cfg.beta1, cfg.beta2),
            eps=cfg.adam_eps,
            fused=(device.type == "cuda"),
        )
    return opt


def run_training(cfg: Kestrel25TrainConfig) -> Path:
    if cfg.init_from:
        raise ValueError("Weights-only initialization is unsupported. Use resume_from for a training checkpoint.")
    with locked_run(cfg) as run_dir:
        return _train(cfg, run_dir)


def _train(cfg: Kestrel25TrainConfig, run_dir: Path) -> Path:
    manifest_sha = verify_manifest(cfg)
    state = load_checkpoint(cfg.resume_from) if cfg.resume_from else None
    plan = budget_plan(cfg, state)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"

    raw_model = Kestrel25Transformer(cfg.model, cfg.kernels).to(device)
    n_params = raw_model.count_parameters()
    assert n_params == cfg.model.expected_param_count(), (
        f"Param mismatch: {n_params} != {cfg.model.expected_param_count()}"
    )
    pilot = None
    if cfg.spectral_init:
        from shared.spectral_graft.cohorts import measure_at
        from shared.spectral_graft.pilot import Pilot

        pilot = Pilot(cfg, raw_model, manifest_sha)
        if state is not None:
            pilot.training_s = state["pilot_training_s"]

    model: torch.nn.Module = (
        torch.compile(raw_model) if (cfg.compile_model and device.type == "cuda") else raw_model
    )

    opt = build_optimizer(cfg, raw_model, device)
    train_loader = training_loader(cfg, _build_role_weights(cfg))
    val_weights, _, val_batches = validation_data(cfg, device)
    depth_sched = cfg.build_depth_schedule()
    total_updates = len(depth_sched)
    start_step = tokens_seen = 0
    elapsed_before = cum_flops = 0.0
    flags = {"full": cfg.easy_split_end_tokens <= 0, "ramped": cfg.batch_ramp_tokens <= 0, "cooldown": False}
    ema: ModelEMA | None = None
    last_metrics = None
    if state is not None:
        flags, ema = restore(cfg, state, manifest_sha, raw_model, opt, train_loader, depth_sched, device)
        start_step = state["step"]
        tokens_seen = state["tokens_seen"]
        cum_flops = state["cumulative_flops"]
        elapsed_before = state.get("elapsed_s", 0.0)
        last_metrics = state.get("last_metrics")
        if start_step == total_updates and not last_metrics:
            raise ValueError("Final checkpoint missing step metrics")
        if cfg.resume_from and Path(cfg.resume_from).resolve().parent == run_dir.resolve():
            continue_logs(run_dir, start_step, start_step == total_updates)
        del state

    logger = TelemetryLogger(
        run_dir,
        {
            **cfg.to_dict(),
            "arch": raw_model.ARCH,
            "mode": cfg.model.mode,
            "param_count": n_params,
            "manifest_sha256": manifest_sha,
            "row_budget": plan,
            "resumed_at": start_step,
            "total_steps": total_updates,
            "resolved_kernels": cfg.kernels.resolved_map(
                (
                    "rmsnorm",
                    "swiglu",
                    "trapdoor_sinkhorn",
                    "trapdoor_mhc_scatter_combine",
                    "trapdoor_mhc_mix_writeback",
                    "kestrel_film_swiglu",
                )
            ),
        },
    )
    gpu_mon = GpuMonitor()

    print(
        f"[kestrel25.train] {cfg.run_name} | params={n_params:,} | total_tokens={cfg.total_tokens:,} "
        f"| updates={total_updates} | opt={cfg.optimizer} | mix={cfg.data_mix} | grad_ckpt={cfg.model.grad_checkpoint_burrow} "
        f"| film_swiglu={cfg.kernels.backend_for('kestrel_film_swiglu')} | device={device}",
        flush=True,
    )

    t_start = time.perf_counter() - elapsed_before

    def checkpoint(name, completed, metrics=None):
        if device.type == "cuda":
            torch.cuda.synchronize()
        save_checkpoint(
            run_dir / name,
            raw_model,
            opt,
            cfg,
            completed,
            tokens_seen,
            cum_flops,
            arch="kestrel25",
            loader_state=train_loader.state_dict(),
            rng_state=capture_rng_state(),
            ema_state=ema.state_dict() if ema is not None else None,
            curriculum_state=flags.copy(),
            extra_payload={
                "schedule_state": depth_sched.state_dict(),
                "elapsed_s": time.perf_counter() - t_start,
                "manifest_sha256": manifest_sha,
                "last_metrics": metrics,
                **({"pilot_training_s": pilot.training_s} if pilot else {}),
            },
        )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if pilot and not start_step:
        pilot.measure(raw_model, logger, train_loader, depth_sched, 0, 0, t_start)

    for step in range(start_step, total_updates):
        if not flags["cooldown"] and tokens_seen >= cfg.stable_end_tokens:
            checkpoint("ckpt_stable.pt", step)
        if (not flags["full"]) and tokens_seen >= cfg.easy_split_end_tokens:
            for dom in EASY_DOMAINS:
                if dom in train_loader.streams:
                    train_loader.switch_domain_split(dom, "train")
            flags["full"] = True
            print(f"[{tokens_seen / 1e6:.1f}M] Switched reasoning domains train_easy -> train", flush=True)

        if (not flags["ramped"]) and tokens_seen >= cfg.batch_ramp_tokens:
            train_loader.set_global_batch_seqs(cfg.batch_tokens // cfg.seq_len, clear_queue=True)
            flags["ramped"] = True
            print(f"[{tokens_seen / 1e6:.1f}M] Ramped batch_tokens -> {cfg.batch_tokens:,}", flush=True)

        if (not flags["cooldown"]) and tokens_seen >= cfg.stable_end_tokens:
            train_loader.set_domain_weights(cfg.cooldown_domain_weights, clear_queue=True)
            if cfg.use_ema and ema is None:
                ema = ModelEMA(raw_model, decay=cfg.ema_decay)
            flags["cooldown"] = True
            print(f"[{tokens_seen / 1e6:.1f}M] Saved ckpt_stable.pt & entered WSD cooldown + EMA", flush=True)

        r_burrow = depth_sched.next_depth()
        cur_batch_tokens = train_loader.global_batch_seqs * cfg.seq_len
        accum = train_loader.global_batch_seqs // cfg.micro_batch_size
        adam_lr, muon_lr = cfg.lr_at_tokens(tokens_seen)
        if isinstance(opt, MuonAdamW):
            opt.set_lrs(adam_lr=adam_lr, muon_lr=muon_lr)
        else:
            for pg in opt.param_groups:
                pg["lr"] = adam_lr * pg.get("lr_mult", 1.0)

        step_batch = train_loader.next_step_batch(grad_accum_steps=accum, device=device)
        raw_model.reset_load_stats()
        opt.zero_grad(set_to_none=True)

        g_w = max(float(step_batch.global_weight_sum), 1e-6)
        g_v = max(int(step_batch.global_valid_tokens), 1)
        step_loss = 0.0
        count = step + 1
        val_kind = validation_kind(cfg, count, total_updates, tokens_seen, tokens_seen + cur_batch_tokens)
        should_validate = val_kind is not None
        should_log = count % cfg.log_every == 0 or count == 1 or should_validate
        unweighted_loss = 0.0
        t0_step = time.perf_counter()

        for mb in step_batch.microbatches:
            active_mask = mb.token_weights > 0.0
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits, _, _ = model(
                    mb.input_ids, targets=None, r_burrow=r_burrow, track_load=True, active_mask=active_mask
                )
            ce_sum, unweighted_sum, _, z_sum = weighted_cross_entropy_sum_and_z_loss(
                logits, mb.targets, mb.token_weights, valid_mask=mb.valid_mask, z_loss_coeff=cfg.z_loss_coeff
            )
            loss_part = ce_sum / g_w + z_sum / g_v
            loss_part.backward()
            step_loss += float((ce_sum / g_w).detach().item())
            if should_log:
                unweighted_loss += unweighted_sum.item() / g_v
            del logits, ce_sum, z_sum, loss_part

        grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.grad_clip))
        if not (math.isfinite(grad_norm) and math.isfinite(step_loss)):
            raise RuntimeError(f"Non-finite step {step + 1}: loss={step_loss}, grad={grad_norm}")
        opt.step()
        lb_stats = raw_model.update_load_balance_biases(cfg.load_balance_eta_at_tokens(tokens_seen))
        if ema is not None:
            ema.update(raw_model)

        tokens_seen += cur_batch_tokens
        cum_flops += cur_batch_tokens * cfg.model.training_flops_per_token(cfg.seq_len, r_burrow=r_burrow)
        step_dt = max(time.perf_counter() - t0_step, 1e-6)
        if pilot:
            pilot.training_s += step_dt
        tok_s = cur_batch_tokens / step_dt
        if should_log:
            elapsed = time.perf_counter() - t_start
            rec: dict[str, Any] = {
                "step": count,
                "total_steps": total_updates,
                "tokens_seen": tokens_seen,
                "r_burrow": r_burrow,
                "loss": round(step_loss, 5),
                "train_loss": unweighted_loss,
                "loss_weighted": step_loss,
                "grad_norm": round(grad_norm, 4),
                "adam_lr": adam_lr,
                "muon_lr": muon_lr,
                "tok_s": round(tok_s, 1),
                "tok_per_sec": tok_s,
                "eta_sec": max(0, cfg.total_tokens - tokens_seen) * elapsed / tokens_seen,
                "cumulative_flops": cum_flops,
                "elapsed_s": round(elapsed, 2),
                "gain_shift_abs": round(float(raw_model.kestrel_ffn.gain_shift.detach().abs().mean().item()), 4),
                "gain_scale_abs": round(float(raw_model.kestrel_ffn.gain_scale.detach().abs().mean().item()), 4),
                **lb_stats,
            }
            rec.update(gpu_mon.sample())
            print(
                f"step {count:5d}/{total_updates} | tok={tokens_seen / 1e6:6.2f}M | R={r_burrow:2d} | "
                f"loss={step_loss:.4f} | grad={grad_norm:.2f} | {tok_s / 1e3:5.1f}k tok/s | "
                f"H={lb_stats['load_entropy']:.3f} | g_sh={rec['gain_shift_abs']:.3f} g_sc={rec['gain_scale_abs']:.3f}",
                flush=True,
            )

        if count == total_updates:
            # Allow retrying final evaluation without repeating training.
            last_metrics = rec
            break
        if pilot and measure_at(
            count, tokens_seen - cur_batch_tokens, tokens_seen, val_kind, total=pilot.measurement_budget
        ):
            pilot.measure(raw_model, logger, train_loader, depth_sched, count, tokens_seen, t_start)
        if val_kind == "full":
            val_res = _eval_exits(
                raw_model, val_batches, val_weights, use_bf16, device.type, include_interventions=False
            )
            logger.log_eval({"step": count, "tokens_seen": tokens_seen, "validation": "full", **val_res})
            rec.update(val_res)
            print(f"  [VAL step {count}] rb12={val_res['val_loss']:.4f}", flush=True)
        elif val_kind:
            # Keep quick checks out of the primary full-cohort loss series.
            subset = {name: batches[:2] for name, batches in val_batches.items()}
            quick = {}
            for depth in (8, 16) if val_kind == "growth" else (12,):
                result = evaluate_val_losses(
                    raw_model,
                    subset,
                    val_weights,
                    use_bf16,
                    device.type,
                    forward_kwargs={"r_burrow": depth, "use_flex_mask": False},
                )
                quick[f"quick_loss_rb{depth}"] = result["val_loss"]
            logger.log_eval({"step": count, "tokens_seen": tokens_seen, "validation": val_kind, **quick})
            rec.update(quick)

        if should_log:
            logger.log_step(rec)
        if cfg.ckpt_every > 0 and count % cfg.ckpt_every == 0:
            checkpoint(f"ckpt_step_{count}.pt", count)

    if plan and train_loader.rows_used != {k: v["rows"] for k, v in plan.items()}:
        raise ValueError("Final training rows differ from the preflight plan")
    if not (run_dir / "ckpt_final.pt").exists():
        checkpoint("ckpt_final.pt", total_updates, last_metrics)
    if pilot:
        pilot.measure(raw_model, logger, train_loader, depth_sched, total_updates, tokens_seen, t_start)
    final_val = _eval_exits(raw_model, val_batches, val_weights, use_bf16, device.type)
    logger.log_eval({"step": total_updates, "tokens_seen": tokens_seen, "validation": "full", **final_val})
    logger.log_step({**last_metrics, **final_val})

    ema_val = None
    if ema is not None:
        with ema.apply_to(raw_model):
            raw_model.eval()
            if pilot:
                pilot.measure(raw_model, logger, train_loader, depth_sched, total_updates, tokens_seen, t_start, ema=True)
            ema_val = _eval_exits(
                raw_model, val_batches, val_weights, use_bf16, device.type, include_interventions=True
            )
            save_checkpoint(
                run_dir / "ckpt_final_ema.pt",
                raw_model,
                opt,
                cfg,
                total_updates,
                tokens_seen,
                cum_flops,
                arch="kestrel25",
                extra_payload={"is_ema": True, "manifest_sha256": manifest_sha},
            )
            logger.log_eval({"step": total_updates, "tokens_seen": tokens_seen, "is_ema": True, **ema_val})
            print(
                f"  [EMA FINAL] rb0={ema_val['val_loss_rb0']:.4f} rb8={ema_val['val_loss_rb8']:.4f} "
                f"rb12={ema_val['val_loss_rb12']:.4f} rb16={ema_val['val_loss_rb16']:.4f} | "
                f"kill_cond={ema_val['val_delta_rb12_disable_conditioning']:+.4f} "
                f"freeze_p={ema_val['val_delta_rb12_freeze_p']:+.4f} "
                f"uniform_p={ema_val['val_delta_rb12_uniform_p']:+.4f} "
                f"collapse={ema_val['val_delta_rb12_collapse_lanes']:+.4f}",
                flush=True,
            )

    total_min = (time.perf_counter() - t_start) / 60.0
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    summary = {
        "run_name": cfg.run_name,
        "arch": "kestrel25",
        "params": n_params,
        "tokens_seen": tokens_seen,
        "updates": total_updates,
        "minutes": round(total_min, 2),
        "peak_alloc_gib": round(peak_gib, 2),
        "ema_final_val": ema_val,
        "manifest_sha256": manifest_sha,
        "rows_by_pool": train_loader.rows_used,
    }
    tmp = run_dir / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2) + "\n")
    tmp.replace(run_dir / "summary.json")
    logger.close()
    print(f"[kestrel25.train] DONE in {total_min:.2f} min (peak {peak_gib:.2f} GiB) -> {run_dir}", flush=True)
    return run_dir


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-name")
    p.add_argument("--spectral-init", help="Pinned Kestrel pilot patch and BPB cohort for a fresh run")
    p.add_argument("--resume-from", type=Path, help="Trusted raw checkpoint. Use a fresh --run-name to branch.")
    p.add_argument("--runs-dir")
    p.add_argument("--data-dir")
    p.add_argument("--pilot-scale", type=float)
    p.add_argument("--mix", choices=("v1", "v2_1b", "v3_1b"))
    p.add_argument("--optimizer", choices=("muon", "adamw"))
    p.add_argument("--kernels", choices=("torch", "custom"))
    p.add_argument("--micro-batch-size", type=int)
    p.add_argument("--n-experts", type=int)
    p.add_argument("--mid-refresh", action="store_true", default=None)
    p.add_argument("--grad-ckpt", action="store_true", default=None)
    p.add_argument("--no-compile", action="store_true", default=None)
    p.add_argument("--seed", type=int)
    args = p.parse_args()

    if args.resume_from:
        changed = [
            name
            for name, value in vars(args).items()
            if value is not None and name not in ("run_name", "runs_dir", "resume_from", "data_dir")
        ]
        if changed:
            p.error(f"Resume restores training settings. Remove extra overrides: {changed}")
        cfg = Kestrel25TrainConfig.from_checkpoint(load_checkpoint(args.resume_from))
        cfg.resume_from = str(args.resume_from)
        cfg.run_name = args.run_name or cfg.run_name
        cfg.runs_dir = args.runs_dir or cfg.runs_dir
        if args.data_dir and args.data_dir != cfg.data_dir:
            p.error("Resuming requires the original --data-dir")
        run_training(cfg)
        return

    scale = args.pilot_scale if args.pilot_scale is not None else 0.1
    mix = args.mix or "v3_1b"
    name = f"kestrel25_{round(scale * 1000)}M" if scale != 1.0 else "kestrel25_1B"
    if scale == 0.1:
        name = "pilot_" + name
    cfg = Kestrel25TrainConfig(
        run_name=args.run_name or f"{name}_{mix.split('_')[0]}",
        runs_dir=args.runs_dir or "runs/kestrel25",
        spectral_init=args.spectral_init,
        optimizer=args.optimizer or "muon",
        micro_batch_size=args.micro_batch_size if args.micro_batch_size is not None else 4,
        compile_model=not args.no_compile,
        seed=args.seed if args.seed is not None else 1729,
    )
    cfg.model.n_experts = args.n_experts if args.n_experts is not None else 32
    cfg.model.mid_refresh = bool(args.mid_refresh)
    cfg.model.grad_checkpoint_burrow = bool(args.grad_ckpt)
    cfg.apply_data_mix(mix)
    if args.data_dir:
        cfg.data_dir = args.data_dir
    if scale != 1.0:
        cfg.apply_pilot_scale(scale)
        cfg.log_every = 20
        if mix != "v3_1b":
            cfg.val_every = 250
        cfg.ckpt_every = 1000
    if args.kernels != "torch":
        cfg.kernels = KernelConfig(
            default="torch",
            overrides={
                "trapdoor_sinkhorn": "custom",
                "trapdoor_mhc_scatter_combine": "custom",
                "trapdoor_mhc_mix_writeback": "custom",
                "kestrel_film_swiglu": "custom",
            },
        )
    run_training(cfg)


if __name__ == "__main__":
    main()
