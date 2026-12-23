"""Unified ProbeLoop-50M trainer (warm-start, paired probes, and all spec controls).

Examples:
  # 10% pilot (100M warm-start -> 20M ProbeLoop -> 20.15M FLOP-matched ordinary recurrence)
  uv run python -m models.probeloop50.train --stage warmstart --pilot-scale 0.1
  uv run python -m models.probeloop50.train --stage probe --pilot-scale 0.1 --init-from runs/probeloop50/pilot_warmstart_100M/ckpt_final.pt
  uv run python -m models.probeloop50.train --stage ctrl_recurrence --pilot-scale 0.1 --init-from runs/probeloop50/pilot_warmstart_100M/ckpt_final.pt

  # Full ProbeLoop-50M spec run (1B warm-start -> 200M ProbeLoop + controls)
  uv run python -m models.probeloop50.train --stage warmstart
  uv run python -m models.probeloop50.train --stage probe --init-from runs/probeloop50/stage1_warmstart/ckpt_final.pt
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Any

import torch
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeRemainingColumn

from models.probeloop50.config import KernelConfig, ProbeLoop50TrainConfig
from models.probeloop50.model import ProbeLoop50Transformer
from shared.data import MultiDomainDataLoader
from shared.optim import evaluate_val_losses, save_checkpoint
from shared.telemetry import GpuMonitor, TelemetryLogger, compute_group_grad_norms


def run_training(cfg: ProbeLoop50TrainConfig) -> Path:
    console = Console()
    torch.manual_seed(cfg.seed)
    round_rng = random.Random(cfg.seed + 2026)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
        # Input/output BF16 path uses TF32/BF16; paired core explicitly locks allow_tf32=False when strict_fp32_core=True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    device = torch.device(cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")
    use_bf16 = device.type == "cuda"
    run_dir = Path(cfg.runs_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    raw_model = ProbeLoop50Transformer(cfg.model, cfg.kernels).to(device)
    n_params = raw_model.count_parameters()
    expected_params = cfg.model.expected_param_count()
    assert n_params == expected_params, f"Param count mismatch: {n_params} != {expected_params}"

    if cfg.init_from is not None:
        ckpt = torch.load(cfg.init_from, map_location="cpu", weights_only=False)
        sd = ckpt["model_state_dict"]
        raw_model.load_from_warmstart_state(sd)
        console.print(
            f"[cyan]Loaded warm-start checkpoint {cfg.init_from} -> ProbeLoop-50M mode={cfg.model.mode} "
            f"({n_params:,} params, strict_fp32_core={cfg.model.strict_fp32_core})[/cyan]"
        )
    else:
        console.print(
            f"[cyan]Initialized fresh ProbeLoop-50M mode={cfg.model.mode} "
            f"({n_params:,} params, strict_fp32_core={cfg.model.strict_fp32_core})[/cyan]"
        )

    mix = {"prose": cfg.mix_prose, "code": cfg.mix_code, "synth": cfg.mix_synth}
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

    # Compile warmstart directly; for variable-round stages compile _eval_core to avoid outer-loop recompiles
    model: Any = raw_model
    if cfg.compile_model and device.type == "cuda":
        if cfg.model.mode == "warmstart":
            console.print("[yellow]Compiling ProbeLoop-50M warm-start model with torch.compile...[/yellow]")
            model = torch.compile(raw_model)
        else:
            console.print("[yellow]Compiling ProbeLoop-50M 4-block core (_eval_core) with torch.compile...[/yellow]")
            raw_model._eval_core = torch.compile(raw_model._eval_core)  # type: ignore[method-assign]

    param_groups = raw_model.param_groups(cfg.weight_decay)
    fused_ok = device.type == "cuda"
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=cfg.peak_lr,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.adam_eps,
        fused=fused_ok,
    )

    mean_flops_per_token = cfg.model.training_flops_per_token(cfg.seq_len)
    gpu_mon = GpuMonitor()
    logger = TelemetryLogger(
        run_dir,
        config_dict={
            **cfg.to_dict(),
            "arch": "probeloop50",
            "param_count": n_params,
            "flops_per_token": mean_flops_per_token,
            "resolved_kernels": cfg.kernels.resolved_map(
                ("rmsnorm", "swiglu", "rope", "rope_single", "cross_entropy", "probe_pre", "probe_post")
            ),
            "total_steps": cfg.total_steps,
            "grad_accum_steps": cfg.grad_accum_steps,
        },
        enable_tensorboard=cfg.enable_tensorboard,
    )

    step0_val = evaluate_val_losses(
        raw_model,
        val_batches,
        mix,
        use_bf16,
        device.type,
        forward_kwargs={"n_rounds": cfg.model.eval_rounds},
    )
    console.print(
        f"[green]Step 0 val_loss={step0_val['val_loss']:.4f} "
        f"(prose={step0_val['val_loss_prose']:.4f}, code={step0_val['val_loss_code']:.4f}, synth={step0_val['val_loss_synth']:.4f})[/green]"
    )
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
    valid_rounds = cfg.model.valid_train_rounds

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold magenta]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TextColumn("{task.fields[info]}"),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task(cfg.run_name, total=cfg.total_steps, info="warming up...")

        for step in range(1, cfg.total_steps + 1):
            step_t0 = time.perf_counter()
            lr = cfg.lr_at_step(step - 1)
            for pg in optimizer.param_groups:
                pg["lr"] = lr * pg.get("lr_mult", 1.0)

            # Spec: sample rounds uniformly per minibatch (e.g. R in {2,3,4} or K in {4,6,8})
            sampled_rounds = round_rng.choice(valid_rounds)

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            want_diag = (step == 1) or (step % cfg.log_every == 0) or (step == cfg.total_steps)
            diag_data: dict[str, Any] | None = None

            for micro in range(cfg.grad_accum_steps):
                x, y = train_loader.next_batch(device)
                collect_now = want_diag and (micro == cfg.grad_accum_steps - 1)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    if collect_now:
                        _, loss, diag_data = raw_model(x, targets=y, n_rounds=sampled_rounds, collect_diagnostics=True)
                    else:
                        _, loss, _ = model(x, targets=y, n_rounds=sampled_rounds)
                    assert loss is not None
                    scaled = loss / cfg.grad_accum_steps
                scaled.backward()
                accum_loss += float(loss.item()) / cfg.grad_accum_steps

            group_gn = compute_group_grad_norms(raw_model) if want_diag else {}
            grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.grad_clip).item())
            optimizer.step()

            if device.type == "cuda":
                torch.cuda.synchronize()
            step_dt = time.perf_counter() - step_t0
            tokens_seen += cfg.batch_tokens
            step_flops_per_tok = cfg.model.training_flops_per_token(cfg.seq_len, n_rounds=sampled_rounds)
            step_flops = cfg.batch_tokens * step_flops_per_tok
            cumulative_flops += step_flops
            tok_per_sec = cfg.batch_tokens / max(1e-6, step_dt)
            tflops = (step_flops / max(1e-6, step_dt)) / 1e12
            ema_raw = ema_beta * ema_raw + (1.0 - ema_beta) * accum_loss
            ema_loss = ema_raw / (1.0 - ema_beta**step)
            wall_sec = time.perf_counter() - t_start
            eta_sec = (cfg.total_steps - step) * (wall_sec / step)

            progress.update(
                task_id,
                advance=1,
                info=f"R={sampled_rounds} loss={accum_loss:.3f} lr={lr:.1e} {tok_per_sec/1e3:.1f}k tok/s {tflops:.1f} TF/s",
            )

            if want_diag:
                rec: dict[str, Any] = {
                    "step": step,
                    "n_rounds": sampled_rounds,
                    "tokens_seen": tokens_seen,
                    "cumulative_flops": cumulative_flops,
                    "wall_sec": wall_sec,
                    "eta_sec": eta_sec,
                    "step_ms": step_dt * 1000.0,
                    "train_loss": accum_loss,
                    "train_loss_ema": ema_loss,
                    "lr": lr,
                    "grad_norm": grad_norm,
                    "grad_groups": group_gn,
                    "tok_per_sec": tok_per_sec,
                    "tflops": tflops,
                    **gpu_mon.sample(),
                }
                if diag_data is not None:
                    rec["probe_rounds"] = diag_data["rounds"]
                    rec["resid_rms"] = diag_data["resid_rms"]

                if (step % cfg.val_every == 0) or (step == cfg.total_steps):
                    rec.update(
                        evaluate_val_losses(
                            raw_model,
                            val_batches,
                            mix,
                            use_bf16,
                            device.type,
                            forward_kwargs={"n_rounds": cfg.model.eval_rounds},
                        )
                    )

                logger.log_step(rec)

            if (cfg.ckpt_every > 0 and step % cfg.ckpt_every == 0) or (step == cfg.total_steps):
                ckpt_name = "ckpt_final.pt" if step == cfg.total_steps else f"ckpt_step_{step:06d}.pt"
                save_checkpoint(
                    run_dir / ckpt_name,
                    raw_model,
                    optimizer,
                    cfg,
                    step,
                    tokens_seen,
                    cumulative_flops,
                    arch="probeloop50",
                )

    logger.close()
    console.print(f"[bold green]Finished {cfg.run_name}! Final checkpoint: {run_dir / 'ckpt_final.pt'}[/bold green]")
    return run_dir / "ckpt_final.pt"


def parse_args() -> ProbeLoop50TrainConfig:
    p = argparse.ArgumentParser(description="ProbeLoop-50M Unified Trainer")
    p.add_argument(
        "--stage",
        default="warmstart",
        choices=["warmstart", "probe", "ctrl_recurrence", "ctrl_random_probe", "ctrl_mean_only"],
    )
    p.add_argument("--run-name", default=None)
    p.add_argument("--runs-dir", default="runs/probeloop50")
    p.add_argument("--data-dir", default="/home/nsledgianowski/Projects/trainingdata/probeloop50_shards")
    p.add_argument("--init-from", default=None)
    p.add_argument("--pilot-scale", type=float, default=1.0, help="0.1 runs a 100M/20M pilot")
    p.add_argument("--total-tokens", type=int, default=None)
    p.add_argument("--warmup-steps", type=int, default=None)
    p.add_argument("--micro-batch-size", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--no-grad-checkpoint", action="store_true")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--val-every", type=int, default=200)
    p.add_argument("--ckpt-every", type=int, default=1000)
    p.add_argument("--kernels", default="torch", choices=["ref", "torch", "custom"])
    p.add_argument("--tb", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    cfg = ProbeLoop50TrainConfig.for_stage(args.stage, init_from=args.init_from, pilot_scale=args.pilot_scale)
    if args.run_name is not None:
        cfg.run_name = args.run_name
    cfg.runs_dir = args.runs_dir
    cfg.data_dir = args.data_dir
    if args.total_tokens is not None:
        cfg.total_tokens = args.total_tokens
    if args.warmup_steps is not None:
        cfg.warmup_steps = args.warmup_steps
    if args.micro_batch_size is not None:
        cfg.micro_batch_size = args.micro_batch_size
    cfg.seq_len = args.seq_len
    cfg.compile_model = not args.no_compile
    if args.no_grad_checkpoint:
        cfg.model.grad_checkpoint_core = False
    cfg.log_every = args.log_every
    cfg.val_every = args.val_every
    cfg.ckpt_every = args.ckpt_every
    cfg.kernels = KernelConfig(default=args.kernels)
    cfg.enable_tensorboard = args.tb
    cfg.device = args.device
    return cfg


if __name__ == "__main__":
    run_training(parse_args())
