"""Unified Shrew-16M (RouteLoop-16M) trainer and FLOP-matched dense controls.

Examples:
  # 10% pilot (~6 min on RTX 5070 Ti)
  uv run python -m models.shrew16.train --stage shrew16 --pilot-scale 0.1
  uv run python -m models.shrew16.train --stage ctrl_dense_loop --pilot-scale 0.1
  uv run python -m models.shrew16.train --stage ctrl_dense_1pass --pilot-scale 0.1

  # Full 1B Shrew-16M vs FLOP-matched dense controls
  uv run python -m models.shrew16.train --stage shrew16
  uv run python -m models.shrew16.train --stage ctrl_dense_loop
  uv run python -m models.shrew16.train --stage ctrl_dense_1pass
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Any

import torch
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeRemainingColumn,
)

from models.shrew16.config import Shrew16TrainConfig
from models.shrew16.model import Shrew16Transformer
from shared.data import MultiDomainDataLoader
from shared.kernels.registry import KernelConfig
from shared.optim import evaluate_val_losses, save_checkpoint
from shared.telemetry import GpuMonitor, TelemetryLogger, compute_group_grad_norms


def _eval_shrew_val(
    raw_model: Shrew16Transformer,
    val_batches: dict[str, list[tuple[torch.Tensor, torch.Tensor]]],
    mix: dict[str, float],
    use_bf16: bool,
    device_type: str,
) -> dict[str, float]:
    """Evaluate held-out loss at default depth (R=6 for looped modes), plus R=1 and frozen-L1-routing contrasts."""
    primary_p = raw_model.cfg.default_eval_passes
    primary = evaluate_val_losses(
        raw_model, val_batches, mix, use_bf16, device_type, forward_kwargs={"n_passes": primary_p}
    )
    if raw_model.cfg.mode != "ctrl_dense_1pass" and primary_p > 1:
        p1 = evaluate_val_losses(
            raw_model, val_batches, mix, use_bf16, device_type, forward_kwargs={"n_passes": 1}
        )
        primary["val_loss_p1"] = p1["val_loss"]
        primary["val_loss_p_minus_p1"] = primary["val_loss"] - p1["val_loss"]

        if raw_model.cfg.uses_moe:
            frozen = evaluate_val_losses(
                raw_model,
                val_batches,
                mix,
                use_bf16,
                device_type,
                forward_kwargs={"n_passes": primary_p, "freeze_loop1_routing": True},
            )
            primary["val_loss_frozen_l1"] = frozen["val_loss"]
            primary["val_loss_frozen_l1_delta"] = frozen["val_loss"] - primary["val_loss"]
    return primary


def run_training(cfg: Shrew16TrainConfig) -> Path:
    console = Console()
    torch.manual_seed(cfg.seed)
    pass_rng = random.Random(cfg.seed + 1616)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    device = torch.device(cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")
    use_bf16 = device.type == "cuda"
    run_dir = Path(cfg.runs_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    raw_model = Shrew16Transformer(cfg.model, cfg.kernels).to(device)
    n_params = raw_model.count_parameters()
    expected_params = cfg.model.expected_param_count()
    assert n_params == expected_params, f"Param count mismatch: {n_params} != {expected_params}"

    if cfg.init_from is not None:
        ckpt = torch.load(cfg.init_from, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ckpt["model_state_dict"], strict=True)
        console.print(f"[cyan]Loaded weights from {cfg.init_from} -> Shrew-16M mode={cfg.model.mode} ({n_params:,} params)[/cyan]")
    else:
        console.print(
            f"[cyan]Initialized fresh Shrew-16M mode={cfg.model.mode} "
            f"({n_params:,} params, B_micro={cfg.micro_batch_size}, accum={cfg.grad_accum_steps}, "
            f"T={cfg.seq_len}, kv_policy={cfg.model.kv_policy}, ckpt_loops={cfg.model.grad_checkpoint_loops})[/cyan]"
        )

    mix = cfg.domain_weights
    global_batch_seqs = cfg.batch_tokens // cfg.seq_len
    train_loader = MultiDomainDataLoader(
        cfg.data_dir,
        seq_len=cfg.seq_len,
        micro_batch_size=cfg.micro_batch_size,
        global_batch_seqs=global_batch_seqs,
        weights=mix,
        token_offset=cfg.data_token_offset,
        seed=cfg.seed,
        split="train",
    )
    val_loader = MultiDomainDataLoader(
        cfg.data_dir,
        seq_len=cfg.seq_len,
        micro_batch_size=cfg.micro_batch_size,
        global_batch_seqs=global_batch_seqs,
        weights=mix,
        token_offset=0,
        seed=cfg.seed + 99,
        split="val",
    )
    val_batches = {
        d: val_loader.domain_val_batches(d, num_batches=cfg.val_batches, batch_size=cfg.micro_batch_size, device=device)
        for d in mix
    }

    if cfg.compile_model and device.type == "cuda":
        # Cache all stochastic (n_passes, aux_mid_pass) static graphs (17 combinations) without fallback
        torch._dynamo.config.cache_size_limit = 32
        console.print("[yellow]Compiling Shrew-16M with torch.compile (cache_size_limit=32)...[/yellow]")
        compiled_model: Any = torch.compile(raw_model)
    else:
        compiled_model = raw_model

    optimizer = torch.optim.AdamW(
        raw_model.param_groups(cfg.weight_decay),
        lr=cfg.peak_lr,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.adam_eps,
        fused=(device.type == "cuda"),
    )

    mean_flops_per_token = cfg.model.training_flops_per_token(
        cfg.seq_len, include_dual_exit=(cfg.dual_exit_weight > 0.0)
    )
    gpu_mon = GpuMonitor()
    logger = TelemetryLogger(
        run_dir,
        config_dict={
            **cfg.to_dict(),
            "arch": "shrew16",
            "param_count": n_params,
            "flops_per_token": mean_flops_per_token,
            "resolved_kernels": cfg.kernels.resolved_map(("rmsnorm", "swiglu", "rope", "cross_entropy")),
            "total_steps": cfg.total_steps,
            "grad_accum_steps": cfg.grad_accum_steps,
        },
        enable_tensorboard=cfg.enable_tensorboard,
    )

    step0_val = _eval_shrew_val(raw_model, val_batches, mix, use_bf16, device.type)
    dom_str = ", ".join(f"{d}={step0_val[f'val_loss_{d}']:.4f}" for d in mix)
    console.print(f"[green]Step 0 val_loss={step0_val['val_loss']:.4f} ({dom_str})[/green]")
    logger.log_step(
        {
            "step": 0,
            "tokens_seen": 0,
            "cumulative_flops": 0.0,
            "wall_sec": 0.0,
            "lr": cfg.lr_at_step(0),
            **step0_val,
            **gpu_mon.sample(),
        }
    )

    t_start = time.perf_counter()
    tokens_seen = 0
    cumulative_flops = 0.0
    ema_raw = 0.0
    ema_beta = 0.90
    grad_rules = {"routers": ("router",), "anchor": ("anchor_gate",)}

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TextColumn("[cyan]{task.fields[info]}"),
        TimeRemainingColumn(),
        console=console,
    )

    with progress:
        task = progress.add_task(f"shrew16/{cfg.run_name}", total=cfg.total_steps, info="starting...")
        for step in range(1, cfg.total_steps + 1):
            step_t0 = time.perf_counter()
            lr = cfg.lr_at_step(step - 1)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            n_passes = cfg.passes_for_step(step - 1, pass_rng)
            mid_pass = cfg.mid_pass_for_step(n_passes, pass_rng)
            step_flops_per_tok = cfg.model.training_flops_per_token(
                cfg.seq_len, n_passes=float(n_passes), include_dual_exit=(mid_pass is not None)
            )

            optimizer.zero_grad(set_to_none=True)
            loss_accum = 0.0
            for _ in range(cfg.grad_accum_steps):
                x, y = train_loader.next_batch(device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    _, loss, _ = compiled_model(
                        x,
                        targets=y,
                        n_passes=n_passes,
                        aux_mid_pass=mid_pass,
                        aux_mid_weight=cfg.dual_exit_weight,
                        track_load_balance=cfg.model.uses_moe,
                    )
                assert loss is not None
                loss_accum += float(loss.item()) / cfg.grad_accum_steps
                (loss / cfg.grad_accum_steps).backward()

            grad_norms = (
                compute_group_grad_norms(raw_model, extra_rules=grad_rules)
                if (step % cfg.log_every == 0 or step == 1)
                else {}
            )
            global_grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.grad_clip).item())
            optimizer.step()

            lb_eta = cfg.load_balance_eta_at_step(step - 1)
            lb_stats = raw_model.update_load_balance_biases(lb_eta)

            step_dt = max(1e-6, time.perf_counter() - step_t0)
            tokens_seen += cfg.batch_tokens
            step_flops = step_flops_per_tok * cfg.batch_tokens
            cumulative_flops += step_flops
            ema_raw = ema_beta * ema_raw + (1.0 - ema_beta) * loss_accum
            loss_ema = ema_raw / (1.0 - ema_beta**step)

            tok_s = cfg.batch_tokens / step_dt
            tflops = (step_flops / step_dt) / 1e12
            wall_sec = time.perf_counter() - t_start
            eta_sec = (cfg.total_steps - step) * (wall_sec / step)

            row: dict[str, Any] = {
                "step": step,
                "n_passes": n_passes,
                "aux_mid_pass": 0 if mid_pass is None else mid_pass,
                "tokens_seen": tokens_seen,
                "cumulative_flops": cumulative_flops,
                "wall_sec": wall_sec,
                "eta_sec": eta_sec,
                "lr": lr,
                "train_loss": loss_accum,
                "train_loss_ema": loss_ema,
                "grad_norm": global_grad_norm,
                "tok_per_sec": tok_s,
                "tflops": tflops,
                **lb_stats,
            }
            if grad_norms:
                row.update(grad_norms)

            # Lightweight cross-loop routing + anchor diagnostics on log steps
            if (step % cfg.log_every == 0 or step == cfg.total_steps) and cfg.model.mode != "ctrl_dense_1pass":
                with torch.no_grad():
                    diag_x = val_batches["synth"][0][0] if "synth" in val_batches else next(iter(val_batches.values()))[0][0]
                    was_train = raw_model.training
                    raw_model.eval()
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        _, _, diag = raw_model.forward_hidden(
                            diag_x[:2], n_passes=cfg.model.default_eval_passes, collect_diagnostics=True
                        )
                    if was_train:
                        raw_model.train()
                if diag is not None:
                    for key in ("p_last_rel_delta", "p_last_cosine", "expert_switch_rate", "expert_switch_top1_rate"):
                        if key in diag:
                            row[key] = diag[key]
                    if diag.get("anchor_gamma_mean"):
                        row["anchor_gamma_mean"] = sum(diag["anchor_gamma_mean"]) / len(diag["anchor_gamma_mean"])

            if step % cfg.val_every == 0 or step == cfg.total_steps:
                val_res = _eval_shrew_val(raw_model, val_batches, mix, use_bf16, device.type)
                row.update(val_res)

            if step % cfg.log_every == 0 or step == 1 or step == cfg.total_steps or "val_loss" in row:
                row.update(gpu_mon.sample())
                logger.log_step(row)

            if step % cfg.ckpt_every == 0:
                save_checkpoint(
                    run_dir / f"ckpt_step{step:06d}.pt",
                    raw_model,
                    optimizer,
                    cfg,
                    step,
                    tokens_seen,
                    cumulative_flops,
                    arch="shrew16",
                )

            val_tag = f" val={row['val_loss']:.4f}" if "val_loss" in row else ""
            sw_tag = f" sw={row['expert_switch_rate']*100:.0f}%" if "expert_switch_rate" in row else ""
            progress.update(
                task,
                advance=1,
                info=f"R={n_passes} loss={loss_ema:.4f}{val_tag}{sw_tag} {tok_s/1000:.1f}k tok/s {tflops:.1f} TF/s",
            )

    final_ckpt = run_dir / "ckpt_final.pt"
    save_checkpoint(
        final_ckpt,
        raw_model,
        optimizer,
        cfg,
        cfg.total_steps,
        tokens_seen,
        cumulative_flops,
        arch="shrew16",
    )
    logger.close()
    console.print(
        f"[bold green]Finished Shrew-16M {cfg.run_name}: {tokens_seen:,} tokens, "
        f"{cumulative_flops/1e15:.2f} PF in {(time.perf_counter()-t_start)/60:.1f} min -> {final_ckpt}[/bold green]"
    )
    return final_ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Shrew-16M (RouteLoop-16M) or FLOP-matched dense controls")
    parser.add_argument("--stage", default="shrew16", choices=["shrew16", "ctrl_dense_loop", "ctrl_dense_1pass"])
    parser.add_argument("--pilot-scale", type=float, default=1.0)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--runs-dir", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--tokenizer-path", type=str, default=None)
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--total-tokens", type=int, default=None)
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--peak-lr", type=float, default=None)
    parser.add_argument("--dual-exit-weight", type=float, default=None)
    parser.add_argument("--load-balance-eta", type=float, default=None)
    parser.add_argument("--kv-policy", default=None, choices=["per_loop", "loop1_shared"])
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--val-every", type=int, default=None)
    parser.add_argument("--ckpt-every", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--kernel-backend", default="torch", choices=["ref", "torch", "custom"])
    args = parser.parse_args()

    cfg = Shrew16TrainConfig.for_stage(
        args.stage,
        pilot_scale=args.pilot_scale,
        run_name=args.run_name,
        runs_dir=args.runs_dir,
        data_dir=args.data_dir,
        tokenizer_path=args.tokenizer_path,
        init_from=args.init_from,
        total_tokens=args.total_tokens,
        micro_batch_size=args.micro_batch_size,
        seq_len=args.seq_len,
        peak_lr=args.peak_lr,
        dual_exit_weight=args.dual_exit_weight,
        load_balance_eta=args.load_balance_eta,
        log_every=args.log_every,
        val_every=args.val_every,
        ckpt_every=args.ckpt_every,
        seed=args.seed,
        device=args.device,
    )
    if args.seq_len is not None and args.seq_len > cfg.model.max_seq_len:
        cfg.model.max_seq_len = args.seq_len
    if args.kv_policy is not None:
        cfg.model.kv_policy = args.kv_policy
    if args.grad_checkpoint:
        cfg.model.grad_checkpoint_loops = True
    if args.no_compile:
        cfg.compile_model = False
    cfg.kernels = KernelConfig(default=args.kernel_backend)  # type: ignore[arg-type]

    run_training(cfg)


if __name__ == "__main__":
    main()
