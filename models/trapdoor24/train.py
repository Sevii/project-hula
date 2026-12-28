"""Unified Trapdoor Spider (`trapdoor24`) trainer supporting WSD token schedules, batch-size warmup,
4-role global-step weighted CE + Z-loss, AdamW / MuonAdamW, decay-tail ModelEMA, atomic full-state
deterministic resume, and cumulative Pilots A-G.

Examples:
  # 10% pilot (100M tokens, ~10 min on RTX 5070 Ti; 10M burrow warmup so R_burrow=12/16 run 90%!)
  uv run python -m models.trapdoor24.train --stage trapdoor24 --pilot-scale 0.1

  # Cumulative signal pilots (A=stream baseline, B=binpack, C=+intra-doc, D=+4-role weight, E=+paired, F=+Muon)
  uv run python -m models.trapdoor24.train --stage trapdoor24 --pilot-scale 0.1 --optimizer muon --core-lr-mult 0.7

  # Full 1B Trapdoor Spider run (~1.5-1.85 hr on RTX 5070 Ti) + reusable ckpt_stable_800M.pt
  uv run python -m models.trapdoor24.train --stage trapdoor24
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeRemainingColumn

from models.trapdoor24.config import Trapdoor24TrainConfig
from models.trapdoor24.model import Trapdoor24Transformer
from shared.data import (
    DEFAULT_UNIFORM_WEIGHTS,
    ROLE_ANSWER,
    ROLE_EOS,
    ROLE_PROMPT,
    MultiDomainDataLoader,
    RoleWeights,
    resolve_domain_dir,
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

REASONING_DOMAINS = {"prontoqa", "lua_exec", "lua_exec_pairs", "synth"}


def _build_role_weights(cfg: Trapdoor24TrainConfig) -> dict[str, RoleWeights]:
    rw_reason = RoleWeights(
        w_prompt=cfg.reasoning_w_prompt,
        w_answer=cfg.reasoning_w_answer,
        w_eos=cfg.reasoning_w_eos,
    )
    out: dict[str, RoleWeights] = {}
    for dom in cfg.domain_weights:
        out[dom] = rw_reason if dom in REASONING_DOMAINS else DEFAULT_UNIFORM_WEIGHTS
    return out


def _resolve_val_weights(
    data_root: Path,
    weights: dict[str, float],
    seq_len: int = 2048,
    prefer_binpack: bool = True,
) -> dict[str, float]:
    """Filter val weights to domains with a `val/` split, folding `*_pairs` into its base domain."""
    val_w: dict[str, float] = {}
    for d, w in weights.items():
        dom_dir = resolve_domain_dir(data_root, d, seq_len, prefer_binpack=prefer_binpack)
        if (dom_dir / "val").exists():
            val_w[d] = val_w.get(d, 0.0) + float(w)
        elif d.endswith("_pairs"):
            base = d[:-6]
            base_dir = resolve_domain_dir(data_root, base, seq_len, prefer_binpack=prefer_binpack)
            if (base_dir / "val").exists():
                val_w[base] = val_w.get(base, 0.0) + float(w)
        elif dom_dir.exists() and not (dom_dir / "train").exists():
            val_w[d] = val_w.get(d, 0.0) + float(w)
    return val_w


def _eval_trapdoor_val(
    raw_model: Trapdoor24Transformer,
    val_batches: dict[str, list[tuple[torch.Tensor, ...]]],
    mix: dict[str, float],
    use_bf16: bool,
    device_type: str,
) -> dict[str, float]:
    """Unweighted validation loss at primary depth R_burrow=12, plus R_burrow=0/4 and kill-switches."""
    if raw_model.cfg.mode == "ctrl_dense_1pass":
        return evaluate_val_losses(
            raw_model, val_batches, mix, use_bf16, device_type, forward_kwargs={"use_flex_mask": False}
        )

    rb = raw_model.cfg.default_eval_burrow
    res = evaluate_val_losses(
        raw_model, val_batches, mix, use_bf16, device_type, forward_kwargs={"r_burrow": rb, "use_flex_mask": False}
    )
    v0 = evaluate_val_losses(
        raw_model, val_batches, mix, use_bf16, device_type, forward_kwargs={"r_burrow": 0, "use_flex_mask": False}
    )
    v4 = evaluate_val_losses(
        raw_model, val_batches, mix, use_bf16, device_type, forward_kwargs={"r_burrow": 4, "use_flex_mask": False}
    )
    res["val_loss_rb0"] = v0["val_loss"]
    res["val_loss_rb4"] = v4["val_loss"]
    res["val_burrow_gain_4_to_primary"] = v4["val_loss"] - res["val_loss"]

    if raw_model.cfg.uses_mhc:
        vc = evaluate_val_losses(
            raw_model,
            val_batches,
            mix,
            use_bf16,
            device_type,
            forward_kwargs={"r_burrow": rb, "collapse_lanes": True, "use_flex_mask": False},
        )
        res["val_loss_collapse_lanes"] = vc["val_loss"]
        res["val_collapse_lanes_delta"] = vc["val_loss"] - res["val_loss"]

    vf = evaluate_val_losses(
        raw_model,
        val_batches,
        mix,
        use_bf16,
        device_type,
        forward_kwargs={"r_burrow": rb, "freeze_burrow1_routing": True, "use_flex_mask": False},
    )
    res["val_loss_frozen_b1"] = vf["val_loss"]
    res["val_frozen_b1_delta"] = vf["val_loss"] - res["val_loss"]
    return res


def run_training(cfg: Trapdoor24TrainConfig) -> Path:
    console = Console()
    torch.manual_seed(cfg.seed)
    pass_rng = random.Random(cfg.seed + 2424)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    device = torch.device(cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")
    use_bf16 = device.type == "cuda"
    run_dir = Path(cfg.runs_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Filter configured domain weights to domains actually present in data_dir
    data_root = Path(cfg.data_dir)
    present_weights = {
        d: w
        for d, w in cfg.domain_weights.items()
        if resolve_domain_dir(data_root, d, cfg.seq_len, prefer_binpack=True).exists()
    }
    if not present_weights:
        raise FileNotFoundError(f"No configured domains found under {data_root}")
    cfg.domain_weights = present_weights
    cfg.cooldown_domain_weights = {
        d: cfg.cooldown_domain_weights.get(d, w) for d, w in present_weights.items()
    }

    raw_model = Trapdoor24Transformer(cfg.model, cfg.kernels).to(device)
    n_params = raw_model.count_parameters()
    expected_params = cfg.model.expected_param_count()
    assert n_params == expected_params, f"Param count mismatch: {n_params:,} != {expected_params:,}"

    if cfg.init_from is not None:
        ckpt = torch.load(cfg.init_from, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ckpt["model_state_dict"], strict=True)
        console.print(f"[cyan]Loaded weights from {cfg.init_from} ({n_params:,} params)[/cyan]")

    role_weights = _build_role_weights(cfg)
    init_global_seqs = cfg.current_batch_tokens(0) // cfg.seq_len
    init_split = "train_easy" if cfg.easy_split_end_tokens > 0 else "train"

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
    )
    val_weights = _resolve_val_weights(data_root, cfg.domain_weights, seq_len=cfg.seq_len, prefer_binpack=True)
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
        "entered_cooldown": False,
        "saved_stable_ckpt": False,
    }

    # Atomic deterministic resume (loader cursors + RNGs + curriculum + optimizer + EMA!)
    if cfg.resume_from is not None:
        ckpt = torch.load(cfg.resume_from, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ckpt["model_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        step = int(ckpt["step"])
        tokens_seen = int(ckpt["tokens_seen"])
        cumulative_flops = float(ckpt["cumulative_flops"])
        if ckpt.get("loader_state") is not None:
            train_loader.load_state_dict(ckpt["loader_state"])
        if ckpt.get("rng_state") is not None:
            restore_rng_state(ckpt["rng_state"], pass_rng)
        if ckpt.get("curriculum_state") is not None:
            curriculum_state.update(ckpt["curriculum_state"])
        if ckpt.get("ema_state") is not None:
            ema = ModelEMA(raw_model, decay=cfg.ema_decay)
            ema.load_state_dict(ckpt["ema_state"], device=device)
        console.print(f"[green]Resumed deterministically from {cfg.resume_from} @ step={step}, tokens={tokens_seen:,}[/green]")

    if cfg.compile_model and device.type == "cuda":
        torch._dynamo.config.cache_size_limit = 32
        console.print("[yellow]Compiling Trapdoor24 with torch.compile (cache_size_limit=32)...[/yellow]")
        compiled_model: Any = torch.compile(raw_model)
    else:
        compiled_model = raw_model

    # Compute exact expected total steps (accounting for 32k -> 65k batch-size warmup) for dashboard progress bar
    if cfg.batch_ramp_tokens > 0 and cfg.batch_ramp_tokens < cfg.total_tokens:
        est_total_steps = (
            math.ceil(cfg.batch_ramp_tokens / cfg.initial_batch_tokens)
            + math.ceil((cfg.total_tokens - cfg.batch_ramp_tokens) / cfg.batch_tokens)
        )
    else:
        est_total_steps = math.ceil(cfg.total_tokens / cfg.current_batch_tokens(0))

    gpu_mon = GpuMonitor()
    logger = TelemetryLogger(
        run_dir,
        config_dict={
            **cfg.to_dict(),
            "arch": "trapdoor24",
            "param_count": n_params,
            "total_steps": est_total_steps,
            "resolved_kernels": cfg.kernels.resolved_map(("rmsnorm", "swiglu", "rope", "cross_entropy")),
        },
    )

    console.print(
        f"[cyan]Trapdoor Spider `{cfg.run_name}` | mode={cfg.model.mode} | params={n_params:,} | "
        f"opt={cfg.optimizer} | K_lanes={cfg.model.k_lanes} | intra_doc={cfg.model.intra_doc_mask} | "
        f"w_ans={cfg.reasoning_w_answer} | total_tokens={cfg.total_tokens/1e6:.1f}M[/cyan]"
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
            # 1. Token-driven curriculum phase transitions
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

            if not curriculum_state["entered_cooldown"] and tokens_seen >= cfg.stable_end_tokens:
                if not curriculum_state["saved_stable_ckpt"]:
                    save_checkpoint(
                        run_dir / "ckpt_stable.pt",
                        raw_model,
                        optimizer,
                        cfg,
                        step,
                        tokens_seen,
                        cumulative_flops,
                        arch="trapdoor24",
                        loader_state=train_loader.state_dict(),
                        rng_state=capture_rng_state(pass_rng),
                        ema_state=(ema.state_dict() if ema is not None else None),
                        curriculum_state=dict(curriculum_state),
                    )
                    curriculum_state["saved_stable_ckpt"] = True
                    console.print(f"[green][{tokens_seen/1e6:.1f}M] Saved reusable pre-decay plateau ckpt_stable.pt[/green]")
                train_loader.set_domain_weights(cfg.cooldown_domain_weights, clear_queue=True)
                if cfg.use_ema and ema is None:
                    ema = ModelEMA(raw_model, decay=cfg.ema_decay)
                curriculum_state["entered_cooldown"] = True
                console.print(f"[magenta][{tokens_seen/1e6:.1f}M] Entered WSD 20% cooldown + EMA[/magenta]")

            # 2. Update token-driven WSD LR
            adam_lr, muon_lr = cfg.lr_at_tokens(tokens_seen)
            if isinstance(optimizer, MuonAdamW):
                optimizer.set_lrs(adam_lr=adam_lr, muon_lr=muon_lr)
            else:
                for pg in optimizer.param_groups:
                    pg["lr"] = adam_lr

            # 3. Fetch full global step batch (with global weight denominator + twin-adjacent pairs)
            cur_batch_tokens = train_loader.global_batch_seqs * cfg.seq_len
            accum_steps = train_loader.global_batch_seqs // cfg.micro_batch_size
            step_batch = train_loader.next_step_batch(grad_accum_steps=accum_steps, device=device)

            r_burrow = cfg.sample_r_burrow(tokens_seen, pass_rng)
            want_diag = (step % cfg.log_every == 0)
            want_early = (r_burrow >= 12) and (want_diag or cfg.difficulty_focus_alpha > 0.0)
            early_at = 4 if want_early else None

            t_step0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            raw_model.reset_load_stats()

            step_w_loss = 0.0
            step_unwt_ce = 0.0
            step_z_loss = 0.0
            step_ce4_sum = 0.0
            step_ce4_cnt = 0
            last_diag: dict[str, Any] = {}

            for mb_idx, mb in enumerate(step_batch.microbatches):
                capture_diag = want_diag and (mb_idx == accum_steps - 1)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits, _, diag = compiled_model(
                        mb.input_ids,
                        targets=None,
                        r_burrow=r_burrow,
                        return_diagnostics=capture_diag,
                        return_early_burrow_at=early_at,
                        track_load=True,
                    )

                eff_weights = mb.token_weights
                if diag is not None and "early_logits" in diag:
                    with torch.no_grad():
                        early_logits = diag["early_logits"].float()
                        safe_y = torch.where(mb.valid_mask, mb.targets, torch.zeros_like(mb.targets))
                        ce4_tok = F.cross_entropy(
                            early_logits.reshape(-1, early_logits.shape[-1]),
                            safe_y.reshape(-1),
                            reduction="none",
                        ).view_as(mb.targets)
                        step_ce4_sum += float((ce4_tok * mb.valid_mask.float()).sum().item())
                        step_ce4_cnt += int(mb.valid_mask.sum().item())
                        if cfg.difficulty_focus_alpha > 0.0:
                            is_ans = mb.roles == ROLE_ANSWER
                            focus = 1.0 + cfg.difficulty_focus_alpha * ce4_tok.clamp(0.0, 2.0)
                            eff_weights = torch.where(is_ans, eff_weights * focus, eff_weights)

                ce_sum, unwt_sum, valid_cnt, z_sum = weighted_cross_entropy_sum_and_z_loss(
                    logits,
                    mb.targets,
                    eff_weights,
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
            step_flops = cfg.model.training_flops_per_token(cfg.seq_len, r_burrow=r_burrow) * cur_batch_tokens
            cumulative_flops += step_flops
            dt_step = time.perf_counter() - t_step0
            progress.update(ptask, completed=min(tokens_seen, cfg.total_tokens))

            if want_diag or step % cfg.val_every == 0 or tokens_seen >= cfg.total_tokens:
                unwt_ce = step_unwt_ce / max(1, step_batch.global_valid_tokens)
                train_loss_ema = unwt_ce if train_loss_ema is None else (0.95 * train_loss_ema + 0.05 * unwt_ce)
                wall_sec = time.perf_counter() - t_start
                tok_rate = max(tokens_seen / max(wall_sec, 1e-6), 1.0)
                eta_sec = max(0.0, (cfg.total_tokens - tokens_seen) / tok_rate)
                ans_w_share = step_batch.role_weight_sums[ROLE_ANSWER] / step_batch.global_weight_sum
                eos_w_share = step_batch.role_weight_sums[ROLE_EOS] / step_batch.global_weight_sum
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
                    "r_burrow": r_burrow,
                    "batch_tokens": cur_batch_tokens,
                    "grad_norm": grad_norm,
                    "tok_per_sec": cur_batch_tokens / max(dt_step, 1e-6),
                    "tflops": tflops_val,
                    "tflops_per_sec": tflops_val,
                    "ans_weight_share": ans_w_share,
                    "eos_weight_share": eos_w_share,
                    **lb_stats,
                    **last_diag,
                    **{f"gnorm_{k}": v for k, v in group_norms.items()},
                    **gpu_mon.sample(),
                }
                if step_ce4_cnt > 0:
                    ce4 = step_ce4_sum / step_ce4_cnt
                    row["train_ce_b4"] = ce4
                    row["train_burrow_gain_4_to_final"] = ce4 - unwt_ce
                if step % cfg.val_every == 0 or tokens_seen >= cfg.total_tokens:
                    val_res = _eval_trapdoor_val(raw_model, val_batches, val_weights, use_bf16, device.type)
                    val_row = {
                        "step": step,
                        "tokens_seen": tokens_seen,
                        "cumulative_flops": cumulative_flops,
                        **val_res,
                    }
                    logger.log_eval(val_row)
                    row.update(val_res)
                    console.print(
                        f"[green]step={step} ({tokens_seen/1e6:.1f}M) | val={val_res['val_loss']:.4f} | "
                        f"rb0={val_res.get('val_loss_rb0', 0):.4f} rb4={val_res.get('val_loss_rb4', 0):.4f} "
                        f"gain={val_res.get('val_burrow_gain_4_to_primary', 0):+.4f} | "
                        f"collapse_Δ={val_res.get('val_collapse_lanes_delta', 0):+.4f}[/green]"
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
                    arch="trapdoor24",
                    loader_state=train_loader.state_dict(),
                    rng_state=capture_rng_state(pass_rng),
                    ema_state=(ema.state_dict() if ema is not None else None),
                    curriculum_state=dict(curriculum_state),
                )

    # Save final checkpoint (+ EMA weights if enabled)
    final_path = run_dir / "ckpt_final.pt"
    save_checkpoint(
        final_path,
        raw_model,
        optimizer,
        cfg,
        step,
        tokens_seen,
        cumulative_flops,
        arch="trapdoor24",
        loader_state=train_loader.state_dict(),
        rng_state=capture_rng_state(pass_rng),
        ema_state=(ema.state_dict() if ema is not None else None),
        curriculum_state=dict(curriculum_state),
    )
    if ema is not None:
        with ema.apply_to(raw_model):
            ema_val = _eval_trapdoor_val(raw_model, val_batches, val_weights, use_bf16, device.type)
            logger.log_eval({"step": step, "tokens_seen": tokens_seen, "cumulative_flops": cumulative_flops, "ema": True, **ema_val})
            save_checkpoint(
                run_dir / "ckpt_final_ema.pt",
                raw_model,
                optimizer,
                cfg,
                step,
                tokens_seen,
                cumulative_flops,
                arch="trapdoor24",
                extra_payload={"is_ema": True},
            )
            console.print(f"[bold green]EMA final val={ema_val['val_loss']:.4f} saved -> ckpt_final_ema.pt[/bold green]")

    logger.close()
    wall_min = (time.perf_counter() - t_start) / 60.0
    console.print(f"[bold cyan]Done `{cfg.run_name}` in {wall_min:.1f} min -> {final_path}[/bold cyan]")
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="trapdoor24", choices=["trapdoor24", "ctrl_single_lane", "ctrl_dense_1pass"])
    parser.add_argument("--pilot-scale", type=float, default=1.0)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--runs-dir", type=str, default="runs/trapdoor24")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--optimizer", choices=["adamw", "muon"], default="adamw")
    parser.add_argument("--peak-lr", type=float, default=None)
    parser.add_argument("--muon-lr", type=float, default=None)
    parser.add_argument("--core-lr-mult", type=float, default=1.0)
    parser.add_argument("--k-lanes", type=int, default=None)
    parser.add_argument("--w-prompt", type=float, default=None)
    parser.add_argument("--w-answer", type=float, default=None)
    parser.add_argument("--w-eos", type=float, default=None)
    parser.add_argument("--difficulty-focus-alpha", type=float, default=0.0)
    parser.add_argument("--no-intra-doc", action="store_true")
    parser.add_argument("--no-eos-mask", action="store_true")
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--kernels", choices=["torch", "custom"], default="torch")
    parser.add_argument("--grad-ckpt", action="store_true")
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--resume-from", type=str, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--val-every", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20261224)
    args = parser.parse_args()

    cfg = Trapdoor24TrainConfig.for_stage(args.stage, pilot_scale=args.pilot_scale)
    cfg.runs_dir = args.runs_dir
    cfg.optimizer = args.optimizer
    cfg.core_lr_mult = args.core_lr_mult
    cfg.difficulty_focus_alpha = args.difficulty_focus_alpha
    cfg.seed = args.seed
    if args.run_name:
        cfg.run_name = args.run_name
    if args.data_dir:
        cfg.data_dir = args.data_dir
    if args.peak_lr is not None:
        cfg.peak_lr = args.peak_lr
    if args.muon_lr is not None:
        cfg.muon_lr = args.muon_lr
    if args.k_lanes is not None:
        cfg.model.k_lanes = args.k_lanes
        if args.k_lanes == 1:
            cfg.model.mode = "ctrl_single_lane"
    if args.w_prompt is not None:
        cfg.reasoning_w_prompt = args.w_prompt
    if args.w_answer is not None:
        cfg.reasoning_w_answer = args.w_answer
    if args.w_eos is not None:
        cfg.reasoning_w_eos = args.w_eos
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
        })
    if args.grad_ckpt:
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
