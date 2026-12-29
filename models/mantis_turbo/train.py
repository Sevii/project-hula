"""Unified Mantis-Turbo trainer supporting ordered/shuffled growth schedules, all pilot control arms
(`mantis_turbo`, `mantis_turbo_context_only`, `mantis_turbo_orig_exit`, `trapdoor24_paired`),
multi-exit milestone validation (pre-growth, pre-cooldown, final + EMA), Gear B diagnostics,
MuonAdamW / AdamW, and atomic deterministic resume.

Examples:
  # 100M ordered pilot (grow 6->12 at 65M, cooldown 6/9/12 at 80M)
  uv run python -m models.mantis_turbo.train --stage mantis_turbo --pilot-scale 0.1 --kernels custom

  # Shuffled-growth control arm
  uv run python -m models.mantis_turbo.train --stage mantis_turbo --pilot-scale 0.1 --schedule shuffled --kernels custom

  # Context-only comparison ablation (trained from scratch)
  uv run python -m models.mantis_turbo.train --stage mantis_turbo_context_only --pilot-scale 0.1 --kernels custom

  # Paired Trapdoor-24M control (8->16 growth, 8/12/16 cooldown, matched exit boundary)
  uv run python -m models.mantis_turbo.train --stage trapdoor24_paired --pilot-scale 0.1 --exit-normalize --exit-alpha 0.1 --kernels custom
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import torch
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeRemainingColumn

from models.mantis_turbo.config import MantisTurboTrainConfig
from models.mantis_turbo.model import MantisTurboTransformer
from models.trapdoor24.model import Trapdoor24Transformer
from models.trapdoor24.train import REASONING_DOMAINS, _resolve_val_weights
from shared.data import (
    DEFAULT_UNIFORM_WEIGHTS,
    ROLE_ANSWER,
    ROLE_EOS,
    MultiDomainDataLoader,
    RoleWeights,
)
from shared.muon import MuonAdamW
from shared.optim import (
    ModelEMA,
    capture_rng_state,
    evaluate_val_losses,
    restore_rng_state,
    save_checkpoint,
    weighted_cross_entropy_sum_and_z_loss,
)
from shared.telemetry import GpuMonitor, TelemetryLogger, compute_group_grad_norms


MANTIS_REASONING_DOMAINS = REASONING_DOMAINS | {"loop_fuel"}
MANTIS_TRACE_DOMAINS = {"openfrontier"}


def _build_role_weights(cfg: MantisTurboTrainConfig) -> dict[str, RoleWeights]:
    rw_reason = RoleWeights(
        w_prompt=cfg.reasoning_w_prompt,
        w_answer=cfg.reasoning_w_answer,
        w_eos=cfg.reasoning_w_eos,
    )
    rw_trace = RoleWeights(
        w_prompt=cfg.trace_w_prompt,
        w_answer=cfg.trace_w_answer,
        w_eos=cfg.trace_w_eos,
    )
    out: dict[str, RoleWeights] = {}
    for dom in cfg.domain_weights:
        if dom in MANTIS_REASONING_DOMAINS:
            out[dom] = rw_reason
        elif dom in MANTIS_TRACE_DOMAINS:
            out[dom] = rw_trace
        else:
            out[dom] = DEFAULT_UNIFORM_WEIGHTS
    return out


def _eval_all_exits(
    raw_model: MantisTurboTransformer | Trapdoor24Transformer,
    val_batches: dict[str, list[tuple[torch.Tensor, ...]]],
    mix: dict[str, float],
    use_bf16: bool,
    device_type: str,
    *,
    include_interventions: bool = True,
) -> dict[str, float]:
    """Evaluate validation loss at every trained exit (6/9/12 for Turbo, 8/12/16 for paired Trapdoor)."""
    if isinstance(raw_model, MantisTurboTransformer):
        exits = (6, 9, 12)
        primary = 6
        out: dict[str, float] = {}
        for c in exits:
            v = evaluate_val_losses(
                raw_model, val_batches, mix, use_bf16, device_type, forward_kwargs={"cycles": c, "use_flex_mask": False}
            )
            out[f"val_loss_c{c}"] = v["val_loss"]
            if c == primary:
                out.update(v)
        v0 = evaluate_val_losses(
            raw_model, val_batches, mix, use_bf16, device_type, forward_kwargs={"cycles": 0, "use_flex_mask": False}
        )
        out["val_loss_c0"] = v0["val_loss"]
        out["val_gain_c6_to_c12"] = out["val_loss_c6"] - out["val_loss_c12"]

        if include_interventions:
            modes: tuple[str, ...] = ("skip", "skip_last") if raw_model.compare.context_only else (
                "skip", "skip_last", "uniform", "flip_diff", "zero_diff"
            )
            for mode in modes:
                vm = evaluate_val_losses(
                    raw_model,
                    val_batches,
                    mix,
                    use_bf16,
                    device_type,
                    forward_kwargs={"cycles": primary, "gear": mode, "use_flex_mask": False},
                )
                out[f"val_loss_c6_{mode}"] = vm["val_loss"]
                out[f"val_delta_c6_{mode}"] = vm["val_loss"] - out["val_loss_c6"]
            vc = evaluate_val_losses(
                raw_model,
                val_batches,
                mix,
                use_bf16,
                device_type,
                forward_kwargs={"cycles": primary, "collapse_lanes": True, "use_flex_mask": False},
            )
            out["val_loss_c6_collapse_lanes"] = vc["val_loss"]
            out["val_delta_c6_collapse_lanes"] = vc["val_loss"] - out["val_loss_c6"]
        return out

    # Paired Trapdoor24 model (8 / 12 / 16 steps)
    exits_td = (8, 12, 16)
    primary_td = 12
    out = {}
    for rb in exits_td:
        v = evaluate_val_losses(
            raw_model, val_batches, mix, use_bf16, device_type, forward_kwargs={"r_burrow": rb, "use_flex_mask": False}
        )
        out[f"val_loss_rb{rb}"] = v["val_loss"]
        if rb == primary_td:
            out.update(v)
    v0 = evaluate_val_losses(
        raw_model, val_batches, mix, use_bf16, device_type, forward_kwargs={"r_burrow": 0, "use_flex_mask": False}
    )
    out["val_loss_rb0"] = v0["val_loss"]
    out["val_gain_rb8_to_rb16"] = out["val_loss_rb8"] - out["val_loss_rb16"]
    return out


def run_training(cfg: MantisTurboTrainConfig) -> Path:
    console = Console()
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    device = torch.device(cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")
    use_bf16 = device.type == "cuda"
    run_dir = Path(cfg.runs_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    data_root = Path(cfg.data_dir)
    present_weights = {d: w for d, w in cfg.domain_weights.items() if (data_root / d).exists() or (data_root / f"{d}_{cfg.seq_len}").exists()}
    if not present_weights:
        raise FileNotFoundError(f"No configured domains found under {data_root}")
    cfg.domain_weights = present_weights
    cfg.cooldown_domain_weights = {d: cfg.cooldown_domain_weights.get(d, w) for d, w in present_weights.items()}

    if cfg.paired_trapdoor:
        td_cfg = cfg.model.to_trapdoor_config()
        td_cfg.default_eval_burrow = 12
        td_cfg.exit_normalize = cfg.model.exit_normalize
        td_cfg.exit_sync_alpha = cfg.model.exit_sync_alpha
        td_cfg.grad_checkpoint_burrow = cfg.model.grad_checkpoint_burrow
        raw_model: MantisTurboTransformer | Trapdoor24Transformer = Trapdoor24Transformer(td_cfg, cfg.kernels).to(device)
        arch_name = "trapdoor24"
        expected_params = td_cfg.expected_param_count()
    else:
        raw_model = MantisTurboTransformer(cfg.model, cfg.kernels).to(device)
        arch_name = "mantis_turbo"
        expected_params = cfg.model.expected_param_count()

    n_params = raw_model.count_parameters()
    assert n_params == expected_params, f"Param count mismatch: {n_params:,} != {expected_params:,}"

    if cfg.init_from is not None:
        ckpt = torch.load(cfg.init_from, map_location="cpu", weights_only=False)
        if isinstance(raw_model, MantisTurboTransformer) and ckpt.get("arch") == "trapdoor24":
            raw_model.base.load_state_dict(ckpt["model_state_dict"], strict=True)
            console.print(f"[cyan]Warm-started Mantis-Turbo base from Trapdoor24 ckpt {cfg.init_from}[/cyan]")
        else:
            raw_model.load_state_dict(ckpt["model_state_dict"], strict=True)
            console.print(f"[cyan]Loaded weights from {cfg.init_from} ({n_params:,} params)[/cyan]")

    schedule = cfg.build_depth_schedule()
    role_weights = _build_role_weights(cfg)
    init_global_seqs = cfg.current_batch_tokens(0) // cfg.seq_len
    init_split = "train_easy" if cfg.easy_split_end_tokens > 0 else "train"
    resume_ckpt = (
        torch.load(cfg.resume_from, map_location="cpu", weights_only=False)
        if cfg.resume_from is not None
        else None
    )
    use_cumulative = True
    if resume_ckpt is not None and resume_ckpt.get("loader_state") is not None:
        use_cumulative = bool(resume_ckpt["loader_state"].get("cumulative", False))

    train_loader = MultiDomainDataLoader(
        data_root,
        seq_len=cfg.seq_len,
        micro_batch_size=cfg.micro_batch_size,
        global_batch_seqs=init_global_seqs,
        weights=cfg.domain_weights,
        seed=cfg.seed,
        split=init_split,
        role_weights=role_weights,
        mask_eos_transitions=cfg.mask_eos_transitions,
        prefer_binpack=True,
        cumulative=use_cumulative,
    )
    val_mix_src = {d: w for d, w in cfg.domain_weights.items() if w > 0.0}
    val_weights = _resolve_val_weights(data_root, val_mix_src, seq_len=cfg.seq_len, prefer_binpack=True)
    val_loader = MultiDomainDataLoader(
        data_root,
        seq_len=cfg.seq_len,
        micro_batch_size=cfg.micro_batch_size,
        global_batch_seqs=cfg.batch_tokens // cfg.seq_len,
        weights=val_weights,
        seed=cfg.seed + 99,
        split="val",
        mask_eos_transitions=cfg.mask_eos_transitions,
        prefer_binpack=True,
    )
    val_batches = {
        d: val_loader.domain_val_batches_masked(
            d, num_batches=cfg.val_batches, batch_size=cfg.micro_batch_size, device=device
        )
        for d in val_weights
    }

    if cfg.optimizer == "muon":
        optimizer: Any = MuonAdamW(
            raw_model.param_groups(
                cfg.weight_decay,
                use_muon=True,
                muon_weight_decay=cfg.muon_weight_decay,
                core_lr_mult=cfg.core_lr_mult,
            ),
            muon_lr=cfg.muon_lr,
            adam_lr=cfg.peak_lr,
            muon_weight_decay=cfg.muon_weight_decay,
            adam_betas=(cfg.beta1, cfg.beta2),
            adam_eps=cfg.adam_eps,
            adam_weight_decay=cfg.weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(
            raw_model.param_groups(cfg.weight_decay, use_muon=False),
            lr=cfg.peak_lr,
            betas=(cfg.beta1, cfg.beta2),
            eps=cfg.adam_eps,
            fused=(device.type == "cuda"),
        )

    ema: ModelEMA | None = None
    step = 0
    tokens_seen = 0
    cumulative_flops = 0.0
    curriculum_state = {
        "switched_to_full_split": init_split == "train",
        "ramped_batch_size": cfg.batch_ramp_tokens <= 0,
        "evaluated_pre_growth": False,
        "entered_cooldown": False,
        "saved_stable_ckpt": False,
    }

    if resume_ckpt is not None:
        ckpt = resume_ckpt
        raw_model.load_state_dict(ckpt["model_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        step = int(ckpt["step"])
        tokens_seen = int(ckpt["tokens_seen"])
        cumulative_flops = float(ckpt["cumulative_flops"])
        if ckpt.get("loader_state") is not None:
            train_loader.load_state_dict(ckpt["loader_state"])
        if ckpt.get("rng_state") is not None:
            restore_rng_state(ckpt["rng_state"], None)
        if ckpt.get("curriculum_state") is not None:
            curriculum_state.update(ckpt["curriculum_state"])
        if ckpt.get("schedule_state") is not None:
            schedule.load_state_dict(ckpt["schedule_state"])
        else:
            schedule.cursor = step
        if ckpt.get("ema_state") is not None:
            ema = ModelEMA(raw_model, decay=cfg.ema_decay)
            ema.load_state_dict(ckpt["ema_state"], device=device)
        console.print(f"[green]Resumed deterministically from {cfg.resume_from} @ step={step}, tokens={tokens_seen:,}[/green]")

    if cfg.compile_model and device.type == "cuda":
        torch._dynamo.config.cache_size_limit = 32
        console.print(f"[yellow]Compiling {arch_name} with torch.compile (cache_size_limit=32)...[/yellow]")
        compiled_model: Any = torch.compile(raw_model)
    else:
        compiled_model = raw_model

    gpu_mon = GpuMonitor()
    logger = TelemetryLogger(
        run_dir,
        config_dict={
            **cfg.to_dict(),
            "arch": arch_name,
            "param_count": n_params,
            "total_steps": len(schedule),
            "schedule_summary": {
                "mode": schedule.mode,
                "seed": schedule.seed,
                "growth_step": schedule.growth_step,
                "cooldown_step": schedule.cooldown_step,
                "deep_pre_cooldown_updates": schedule.deep_pre_cooldown_updates,
                "cooldown_counts": schedule.cooldown_counts,
            },
            "resolved_kernels": cfg.kernels.resolved_map((
                "rmsnorm", "swiglu", "rope", "cross_entropy",
                "trapdoor_sinkhorn", "trapdoor_mhc_scatter_combine",
                "trapdoor_mhc_mix_writeback", "trapdoor_moe_decode",
                "mantis_compare_prep", "mantis_compare_writeback",
                "mantis_compare_decode",
            )),
        },
    )

    console.print(
        f"[cyan]{arch_name} `{cfg.run_name}` | stage={cfg.stage} | params={n_params:,} | "
        f"opt={cfg.optimizer} | sched={cfg.schedule_mode} ({len(schedule)} steps, "
        f"growth@{schedule.growth_step}, cool@{schedule.cooldown_step}) | "
        f"exit=(norm={cfg.model.exit_normalize}, alpha={cfg.model.exit_sync_alpha}) | "
        f"ctx_only={cfg.model.compare_context_only} | total_tokens={cfg.total_tokens/1e6:.1f}M[/cyan]"
    )

    t_start = time.perf_counter()
    train_loss_ema: float | None = None
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TextColumn("{task.percentage:>5.1f}%"),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        ptask = progress.add_task(cfg.run_name, total=cfg.total_tokens, completed=tokens_seen)

        while tokens_seen < cfg.total_tokens:
            # 1. Curriculum & milestone transitions
            if not curriculum_state["switched_to_full_split"] and tokens_seen >= cfg.easy_split_end_tokens:
                for dom in ("prontoqa", "lua_exec", "lua_exec_pairs"):
                    if dom in train_loader.streams:
                        train_loader.switch_domain_split(dom, "train")
                curriculum_state["switched_to_full_split"] = True
                console.print(f"[magenta][{tokens_seen/1e6:.1f}M] Switched reasoning domains train_easy -> train[/magenta]")

            if not curriculum_state["ramped_batch_size"] and tokens_seen >= cfg.batch_ramp_tokens:
                new_seqs = cfg.batch_tokens // cfg.seq_len
                train_loader.set_global_batch_seqs(new_seqs, clear_queue=True)
                curriculum_state["ramped_batch_size"] = True
                console.print(f"[magenta][{tokens_seen/1e6:.1f}M] Batch-size warmup -> {cfg.batch_tokens:,} tok/step[/magenta]")

            # Pre-growth milestone validation (Pilot Step 3: record all exits right before growth)
            if not curriculum_state["evaluated_pre_growth"] and step >= schedule.growth_step:
                pre_val = _eval_all_exits(raw_model, val_batches, val_weights, use_bf16, device.type)
                logger.log_eval({
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "cumulative_flops": cumulative_flops,
                    "milestone": "pre_growth",
                    **pre_val,
                })
                save_checkpoint(
                    run_dir / "ckpt_pre_growth.pt",
                    raw_model,
                    optimizer,
                    cfg,
                    step,
                    tokens_seen,
                    cumulative_flops,
                    arch=arch_name,
                    loader_state=train_loader.state_dict(),
                    rng_state=capture_rng_state(None),
                    ema_state=(ema.state_dict() if ema is not None else None),
                    curriculum_state=dict(curriculum_state),
                    extra_payload={"schedule_state": schedule.state_dict()},
                )
                curriculum_state["evaluated_pre_growth"] = True
                console.print(f"[green][{tokens_seen/1e6:.1f}M] Pre-growth milestone eval & ckpt_pre_growth.pt | val={pre_val['val_loss']:.4f}[/green]")

            # Pre-cooldown milestone validation + reusable plateau checkpoint
            if not curriculum_state["entered_cooldown"] and tokens_seen >= cfg.stable_end_tokens:
                pre_cool_val = _eval_all_exits(raw_model, val_batches, val_weights, use_bf16, device.type)
                logger.log_eval({
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "cumulative_flops": cumulative_flops,
                    "milestone": "pre_cooldown",
                    **pre_cool_val,
                })
                if not curriculum_state["saved_stable_ckpt"]:
                    save_checkpoint(
                        run_dir / "ckpt_stable.pt",
                        raw_model,
                        optimizer,
                        cfg,
                        step,
                        tokens_seen,
                        cumulative_flops,
                        arch=arch_name,
                        loader_state=train_loader.state_dict(),
                        rng_state=capture_rng_state(None),
                        ema_state=(ema.state_dict() if ema is not None else None),
                        curriculum_state=dict(curriculum_state),
                        extra_payload={"schedule_state": schedule.state_dict()},
                    )
                    curriculum_state["saved_stable_ckpt"] = True
                train_loader.set_domain_weights(cfg.cooldown_domain_weights, clear_queue=True)
                if cfg.use_ema and ema is None:
                    ema = ModelEMA(raw_model, decay=cfg.ema_decay)
                curriculum_state["entered_cooldown"] = True
                console.print(f"[magenta][{tokens_seen/1e6:.1f}M] Entered WSD 20% cooldown + EMA | pre-cool val={pre_cool_val['val_loss']:.4f}[/magenta]")

            # 2. Update token-driven WSD LR
            adam_lr, muon_lr = cfg.lr_at_tokens(tokens_seen)
            if isinstance(optimizer, MuonAdamW):
                optimizer.set_lrs(adam_lr=adam_lr, muon_lr=muon_lr)
            else:
                for pg in optimizer.param_groups:
                    pg["lr"] = adam_lr

            # 3. Fetch step batch + scheduled exit depth
            cur_batch_tokens = train_loader.global_batch_seqs * cfg.seq_len
            accum_steps = train_loader.global_batch_seqs // cfg.micro_batch_size
            step_batch = train_loader.next_step_batch(grad_accum_steps=accum_steps, device=device)

            depth = schedule.next_depth()
            want_diag = (step % cfg.log_every == 0)

            t_step0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            raw_model.reset_load_stats()

            step_w_loss = 0.0
            step_unwt_ce = 0.0
            step_z_loss = 0.0
            last_diag: dict[str, Any] = {}

            for mb_idx, mb in enumerate(step_batch.microbatches):
                capture_diag = want_diag and (mb_idx == accum_steps - 1)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    if isinstance(raw_model, MantisTurboTransformer):
                        logits, _, diag = compiled_model(
                            mb.input_ids,
                            targets=None,
                            cycles=depth,
                            return_diagnostics=capture_diag,
                            track_load=True,
                        )
                    else:
                        logits, _, diag = compiled_model(
                            mb.input_ids,
                            targets=None,
                            r_burrow=depth,
                            return_diagnostics=capture_diag,
                            track_load=True,
                        )

                ce_sum, unwt_sum, valid_cnt, z_sum = weighted_cross_entropy_sum_and_z_loss(
                    logits,
                    mb.targets,
                    mb.token_weights,
                    valid_mask=mb.valid_mask,
                    z_loss_coeff=cfg.z_loss_coeff,
                )
                mb_loss = ce_sum / step_batch.global_weight_sum + z_sum / max(1, step_batch.global_valid_tokens)
                mb_loss.backward()

                step_w_loss += float((ce_sum.detach() / step_batch.global_weight_sum).item())
                step_unwt_ce += float(unwt_sum.item())
                step_z_loss += float((z_sum.detach() / max(1, step_batch.global_valid_tokens)).item())
                if capture_diag and diag is not None:
                    last_diag = {k: v for k, v in diag.items() if k != "early_logits"}

            grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.grad_clip).item())
            if not math.isfinite(grad_norm):
                raise RuntimeError(f"Nonfinite grad_norm={grad_norm} at step {step}")

            group_norms = (
                compute_group_grad_norms(
                    raw_model,
                    extra_rules={
                        "sync": ("sync_core", "sync_anchor"),
                        "burrow": ("burrow_core", "latch"),
                        "mhc": ("mhc", "p_lane", "w_ro", "b_ro"),
                        "compare_ctrl": ("compare.qk", "compare.read", "compare.write"),
                        "compare_ffn": ("compare.gate", "compare.up", "compare.down"),
                    },
                )
                if want_diag
                else {}
            )
            optimizer.step()

            lb_eta = cfg.load_balance_eta_at_tokens(tokens_seen)
            lb_stats = raw_model.update_load_balance_biases(lb_eta)
            if ema is not None:
                ema.update(raw_model)

            step += 1
            tokens_seen += cur_batch_tokens
            if isinstance(raw_model, MantisTurboTransformer):
                step_flops = cfg.model.training_flops_per_token(cfg.seq_len, cycles=depth) * cur_batch_tokens
            else:
                step_flops = raw_model.cfg.training_flops_per_token(cfg.seq_len, r_burrow=depth) * cur_batch_tokens
            cumulative_flops += step_flops
            dt_step = time.perf_counter() - t_step0
            progress.update(ptask, completed=min(tokens_seen, cfg.total_tokens))

            if want_diag or step % cfg.val_every == 0 or tokens_seen >= cfg.total_tokens:
                unwt_ce = step_unwt_ce / max(1, step_batch.global_valid_tokens)
                train_loss_ema = unwt_ce if train_loss_ema is None else (0.95 * train_loss_ema + 0.05 * unwt_ce)
                wall_sec = time.perf_counter() - t_start
                tok_rate = max(tokens_seen / max(wall_sec, 1e-6), 1.0)
                eta_sec = max(0.0, (cfg.total_tokens - tokens_seen) / tok_rate)
                tflops_val = step_flops / max(dt_step, 1e-6) / 1e12
                row: dict[str, Any] = {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "tokens": tokens_seen,
                    "cumulative_flops": cumulative_flops,
                    "flops": cumulative_flops,
                    "wall_sec": wall_sec,
                    "eta_sec": eta_sec,
                    "train_loss": unwt_ce,
                    "train_loss_ema": train_loss_ema,
                    "loss_weighted": step_w_loss,
                    "loss": unwt_ce,
                    "z_loss": step_z_loss,
                    "lr": adam_lr,
                    "muon_lr": muon_lr if cfg.optimizer == "muon" else 0.0,
                    "depth": depth,
                    "batch_tokens": cur_batch_tokens,
                    "grad_norm": grad_norm,
                    "tok_per_sec": cur_batch_tokens / max(dt_step, 1e-6),
                    "tflops": tflops_val,
                    "ans_weight_share": step_batch.role_weight_sums[ROLE_ANSWER] / step_batch.global_weight_sum,
                    "eos_weight_share": step_batch.role_weight_sums[ROLE_EOS] / step_batch.global_weight_sum,
                    **lb_stats,
                    **last_diag,
                    **{f"gnorm_{k}": v for k, v in group_norms.items()},
                    **gpu_mon.sample(),
                }
                if step % cfg.val_every == 0 or tokens_seen >= cfg.total_tokens:
                    is_final = tokens_seen >= cfg.total_tokens
                    val_res = _eval_all_exits(
                        raw_model, val_batches, val_weights, use_bf16, device.type, include_interventions=is_final
                    )
                    logger.log_eval({
                        "step": step,
                        "tokens_seen": tokens_seen,
                        "cumulative_flops": cumulative_flops,
                        "milestone": "final" if is_final else "periodic",
                        **val_res,
                    })
                    row.update(val_res)
                    if isinstance(raw_model, MantisTurboTransformer):
                        console.print(
                            f"[green]step={step} ({tokens_seen/1e6:.1f}M) | "
                            f"c6={val_res['val_loss_c6']:.4f} c9={val_res['val_loss_c9']:.4f} "
                            f"c12={val_res['val_loss_c12']:.4f} | gain6->12={val_res['val_gain_c6_to_c12']:+.4f}[/green]"
                        )
                    else:
                        console.print(
                            f"[green]step={step} ({tokens_seen/1e6:.1f}M) | "
                            f"rb8={val_res['val_loss_rb8']:.4f} rb12={val_res['val_loss_rb12']:.4f} "
                            f"rb16={val_res['val_loss_rb16']:.4f} | gain8->16={val_res['val_gain_rb8_to_rb16']:+.4f}[/green]"
                        )
                logger.log_step(row)

            if step % cfg.ckpt_every == 0:
                save_checkpoint(
                    run_dir / f"ckpt_step_{step}.pt",
                    raw_model,
                    optimizer,
                    cfg,
                    step,
                    tokens_seen,
                    cumulative_flops,
                    arch=arch_name,
                    loader_state=train_loader.state_dict(),
                    rng_state=capture_rng_state(None),
                    ema_state=(ema.state_dict() if ema is not None else None),
                    curriculum_state=dict(curriculum_state),
                    extra_payload={"schedule_state": schedule.state_dict()},
                )

    final_path = run_dir / "ckpt_final.pt"
    save_checkpoint(
        final_path,
        raw_model,
        optimizer,
        cfg,
        step,
        tokens_seen,
        cumulative_flops,
        arch=arch_name,
        loader_state=train_loader.state_dict(),
        rng_state=capture_rng_state(None),
        ema_state=(ema.state_dict() if ema is not None else None),
        curriculum_state=dict(curriculum_state),
        extra_payload={"schedule_state": schedule.state_dict()},
    )
    if ema is not None:
        with ema.apply_to(raw_model):
            ema_val = _eval_all_exits(raw_model, val_batches, val_weights, use_bf16, device.type, include_interventions=True)
            logger.log_eval({
                "step": step,
                "tokens_seen": tokens_seen,
                "cumulative_flops": cumulative_flops,
                "ema": True,
                "milestone": "final_ema",
                **ema_val,
            })
            save_checkpoint(
                run_dir / "ckpt_final_ema.pt",
                raw_model,
                optimizer,
                cfg,
                step,
                tokens_seen,
                cumulative_flops,
                arch=arch_name,
                extra_payload={"is_ema": True, "schedule_state": schedule.state_dict()},
            )
            console.print(f"[bold green]EMA final val={ema_val['val_loss']:.4f} saved -> ckpt_final_ema.pt[/bold green]")

    logger.close()
    wall_min = (time.perf_counter() - t_start) / 60.0
    console.print(f"[bold cyan]Done `{cfg.run_name}` in {wall_min:.1f} min -> {final_path}[/bold cyan]")
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        default="mantis_turbo",
        choices=["mantis_turbo", "mantis_turbo_context_only", "mantis_turbo_orig_exit", "trapdoor24_paired"],
    )
    parser.add_argument("--pilot-scale", type=float, default=1.0)
    parser.add_argument("--schedule", choices=["ordered", "shuffled"], default="ordered")
    parser.add_argument("--mix", choices=["v1", "v2_1b"], default="v1", help="Pretraining domain mix (v1=100M parity, v2_1b=upgraded 1B)")
    parser.add_argument("--schedule-seed", type=int, default=1729)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--runs-dir", type=str, default="runs/mantis_turbo")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--optimizer", choices=["adamw", "muon"], default="muon")
    parser.add_argument("--peak-lr", type=float, default=None)
    parser.add_argument("--muon-lr", type=float, default=None)
    parser.add_argument("--core-lr-mult", type=float, default=None)
    parser.add_argument("--context-only", action="store_true")
    parser.add_argument("--exit-normalize", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--exit-alpha", type=float, default=None)
    parser.add_argument("--no-intra-doc", action="store_true")
    parser.add_argument("--no-eos-mask", action="store_true")
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--kernels", choices=["torch", "custom"], default="custom")
    parser.add_argument("--grad-ckpt-compare", action="store_true")
    parser.add_argument("--grad-ckpt-burrow", action="store_true")
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--resume-from", type=str, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--val-every", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()

    cfg = MantisTurboTrainConfig.for_stage(args.stage, pilot_scale=args.pilot_scale)
    if args.mix != "v1":
        cfg.apply_data_mix(args.mix)
    cfg.runs_dir = args.runs_dir
    cfg.optimizer = args.optimizer
    cfg.schedule_mode = args.schedule
    cfg.schedule_seed = args.schedule_seed
    cfg.seed = args.seed
    if args.run_name:
        cfg.run_name = args.run_name
    elif args.schedule == "shuffled":
        cfg.run_name = f"{cfg.run_name}_shuffled"
    if args.data_dir:
        cfg.data_dir = args.data_dir
    if args.peak_lr is not None:
        cfg.peak_lr = args.peak_lr
    if args.muon_lr is not None:
        cfg.muon_lr = args.muon_lr
    if args.core_lr_mult is not None:
        cfg.core_lr_mult = args.core_lr_mult
    if args.context_only:
        cfg.model.compare_context_only = True
    if args.exit_normalize is not None:
        cfg.model.exit_normalize = args.exit_normalize
    if args.exit_alpha is not None:
        cfg.model.exit_sync_alpha = args.exit_alpha
    if args.no_intra_doc:
        cfg.model.intra_doc_mask = False
    if args.no_eos_mask:
        cfg.mask_eos_transitions = False
    if args.no_ema:
        cfg.use_ema = False
    if args.no_compile:
        cfg.compile_model = False
    if args.kernels == "custom":
        cfg.kernels.overrides.update({
            "trapdoor_sinkhorn": "custom",
            "trapdoor_mhc_scatter_combine": "custom",
            "trapdoor_mhc_mix_writeback": "custom",
            "trapdoor_moe_decode": "custom",
            "mantis_compare_prep": "custom",
            "mantis_compare_writeback": "custom",
            "mantis_compare_decode": "custom",
        })
    if args.grad_ckpt_compare:
        cfg.model.grad_checkpoint_compare = True
    if args.grad_ckpt_burrow:
        cfg.model.grad_checkpoint_burrow = True
    if args.micro_batch_size is not None:
        cfg.micro_batch_size = args.micro_batch_size
    if args.init_from:
        cfg.init_from = args.init_from
    if args.resume_from:
        cfg.resume_from = args.resume_from
    if args.log_every is not None:
        cfg.log_every = args.log_every
    if args.val_every is not None:
        cfg.val_every = args.val_every

    run_training(cfg)


if __name__ == "__main__":
    main()
