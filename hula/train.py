"""Unified Loop30 trainer (Stage 1 base, Stage 2A 2-pass conversion, Stage 2B/2C controls).

Examples:
  # 100M-token pilot (~8 min)
  uv run python -m hula.train --stage stage1 --pilot-scale 0.1
  uv run python -m hula.train --stage stage2a --pilot-scale 0.1 --init-from runs/pilot_stage1_100M/ckpt_final.pt
  uv run python -m hula.train --stage stage2b --pilot-scale 0.1 --init-from runs/pilot_stage1_100M/ckpt_final.pt

  # Full Loop30 spec run (1B base -> 200M 2-pass + 295.4M FLOP-matched control)
  uv run python -m hula.train --stage stage1
  uv run python -m hula.train --stage stage2a --init-from runs/stage1_base/ckpt_final.pt
  uv run python -m hula.train --stage stage2b --init-from runs/stage1_base/ckpt_final.pt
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

from hula.config import KernelConfig, Loop30ModelConfig, TrainConfig
from hula.data import MultiDomainDataLoader
from hula.model import Loop30Transformer
from hula.telemetry import GpuMonitor, TelemetryLogger, compute_group_grad_norms


@torch.no_grad()
def evaluate_val_losses(
    model: Loop30Transformer,
    val_batches_by_domain: dict[str, list[tuple[torch.Tensor, torch.Tensor]]],
    weights: dict[str, float],
    use_bf16: bool,
    device_type: str,
) -> dict[str, float]:
    model.eval()
    per_domain: dict[str, float] = {}
    for dom, batches in val_batches_by_domain.items():
        losses = []
        for x, y in batches:
            with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_bf16):
                _, loss, _ = model(x, targets=y)
            assert loss is not None
            losses.append(float(loss.item()))
        per_domain[dom] = sum(losses) / max(1, len(losses))
    total_w = sum(weights[d] for d in per_domain)
    overall = sum(per_domain[d] * weights[d] for d in per_domain) / max(1e-8, total_w)
    model.train()
    return {"val_loss": overall, **{f"val_loss_{d}": v for d, v in per_domain.items()}}


def save_checkpoint(
    path: Path,
    model: Loop30Transformer,
    optimizer: torch.optim.Optimizer,
    cfg: TrainConfig,
    step: int,
    tokens_seen: int,
    cumulative_flops: float,
) -> None:
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    payload = {
        "model_state_dict": raw.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "model_config": cfg.model.to_dict(),
        "train_config": cfg.to_dict(),
        "step": step,
        "tokens_seen": tokens_seen,
        "cumulative_flops": cumulative_flops,
    }
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def run_training(cfg: TrainConfig) -> Path:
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

    # Instantiate model & verify exact parameter budget
    raw_model = Loop30Transformer(cfg.model, cfg.kernels).to(device)
    n_params = raw_model.count_parameters()
    expected_params = cfg.model.expected_param_count()
    assert n_params == expected_params, f"Param count mismatch: {n_params} != {expected_params}"

    # Load Stage 1 foundation checkpoint if Stage 2A/2B/2C
    if cfg.init_from is not None:
        ckpt = torch.load(cfg.init_from, map_location="cpu", weights_only=False)
        sd = ckpt["model_state_dict"]
        if cfg.model.mode == "two_pass_gated":
            raw_model.load_from_one_pass_state(sd)
            console.print(f"[cyan]Converted Stage 1 checkpoint {cfg.init_from} -> 2-pass gated Loop30 ({n_params:,} params)[/cyan]")
        else:
            raw_model.load_state_dict(sd, strict=True)
            console.print(f"[cyan]Loaded Stage 1 checkpoint {cfg.init_from} -> 1-pass continuation ({n_params:,} params)[/cyan]")
    else:
        console.print(f"[cyan]Initialized fresh {cfg.model.mode} Loop30 ({n_params:,} params)[/cyan]")

    # Data loaders (stratified 60/30/10 train stream + fixed per-domain validation batches)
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
    # Fixed diagnostic batch (B=1, T=seq_len) for Astra's Pass-2 local attention mass probe
    diag_batch_x, _ = val_batches["prose"][0]
    diag_batch_x = diag_batch_x[:1]

    # Compile model if requested
    model: Any = raw_model
    if cfg.compile_model and device.type == "cuda":
        console.print("[yellow]Compiling model with torch.compile...[/yellow]")
        model = torch.compile(raw_model)

    # Fresh AdamW with exact decay/no_decay parameter groups (+ optional gate LR multipliers)
    param_groups = raw_model.param_groups(
        cfg.weight_decay,
        gate_lr_mult=cfg.gate_lr_mult,
        gate_bias_lr_mult=cfg.gate_bias_lr_mult,
    )
    fused_ok = device.type == "cuda"
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=cfg.peak_lr,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.adam_eps,
        fused=fused_ok,
    )

    flops_per_token = cfg.model.training_flops_per_token(cfg.seq_len)
    gpu_mon = GpuMonitor()
    logger = TelemetryLogger(
        run_dir,
        config_dict={
            **cfg.to_dict(),
            "param_count": n_params,
            "flops_per_token": flops_per_token,
            "resolved_kernels": cfg.kernels.resolved_map(),
            "total_steps": cfg.total_steps,
            "grad_accum_steps": cfg.grad_accum_steps,
        },
        enable_tensorboard=cfg.enable_tensorboard,
    )

    # Step-0 validation check (crucial for verifying Stage 2A near-identity gate init!)
    step0_val = evaluate_val_losses(raw_model, val_batches, mix, use_bf16, device.type)
    console.print(
        f"[green]Step 0 val_loss={step0_val['val_loss']:.4f} "
        f"(prose={step0_val['val_loss_prose']:.4f}, code={step0_val['val_loss_code']:.4f}, synth={step0_val['val_loss_synth']:.4f})[/green]"
    )
    step0_rec: dict[str, Any] = {
        "step": 0,
        "tokens_seen": 0,
        "cumulative_flops": 0.0,
        "wall_sec": 0.0,
        "lr": cfg.lr_at_step(0),
        **step0_val,
        **gpu_mon.sample(),
    }
    if cfg.model.mode == "two_pass_gated":
        step0_rec["local_attn_mass"] = raw_model.measure_pass2_local_attention_mass(diag_batch_x)
    logger.log_step(step0_rec)

    t_start = time.perf_counter()
    tokens_seen = 0
    cumulative_flops = 0.0
    ema_raw = 0.0
    ema_beta = 0.90

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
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

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            want_diag = (step == 1) or (step % cfg.log_every == 0) or (step == cfg.total_steps)
            diag_data: dict[str, Any] | None = None

            for micro in range(cfg.grad_accum_steps):
                x, y = train_loader.next_batch(device)
                collect_now = want_diag and (micro == cfg.grad_accum_steps - 1)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    # Run uncompiled raw_model only on the diagnostic micro-step to capture exact gate/update stats
                    if collect_now and cfg.model.mode == "two_pass_gated":
                        _, loss, diag_data = raw_model(x, targets=y, collect_diagnostics=True)
                    else:
                        _, loss, _ = model(x, targets=y)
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
            step_flops = cfg.batch_tokens * flops_per_token
            cumulative_flops += step_flops
            tok_per_sec = cfg.batch_tokens / max(1e-6, step_dt)
            tflops = (step_flops / max(1e-6, step_dt)) / 1e12
            # Bias-corrected EMA (behaves like rolling mean on early steps, never anchored to step 1)
            ema_raw = ema_beta * ema_raw + (1.0 - ema_beta) * accum_loss
            ema_loss = ema_raw / (1.0 - ema_beta**step)
            wall_sec = time.perf_counter() - t_start
            eta_sec = (cfg.total_steps - step) * (wall_sec / step)

            progress.update(
                task_id,
                advance=1,
                info=f"loss={accum_loss:.3f} lr={lr:.1e} {tok_per_sec/1e3:.1f}k tok/s {tflops:.1f} TF/s",
            )

            if want_diag:
                rec: dict[str, Any] = {
                    "step": step,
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
                    rec["gates"] = diag_data["gates"]
                    rec["resid_rms"] = diag_data["resid_rms"]

                if (step % cfg.val_every == 0) or (step == cfg.total_steps):
                    rec.update(evaluate_val_losses(raw_model, val_batches, mix, use_bf16, device.type))

                if cfg.model.mode == "two_pass_gated" and ((step % cfg.diag_every == 0) or (step == cfg.total_steps)):
                    rec["local_attn_mass"] = raw_model.measure_pass2_local_attention_mass(diag_batch_x)

                logger.log_step(rec)

            if (cfg.ckpt_every > 0 and step % cfg.ckpt_every == 0) or (step == cfg.total_steps):
                ckpt_name = "ckpt_final.pt" if step == cfg.total_steps else f"ckpt_step_{step:06d}.pt"
                save_checkpoint(run_dir / ckpt_name, raw_model, optimizer, cfg, step, tokens_seen, cumulative_flops)

    logger.close()
    console.print(f"[bold green]Finished {cfg.run_name}! Final checkpoint: {run_dir / 'ckpt_final.pt'}[/bold green]")
    return run_dir / "ckpt_final.pt"


def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser(description="Loop30 Unified Trainer")
    p.add_argument("--stage", default="stage1", choices=["stage1", "stage2a", "stage2b", "stage2c"])
    p.add_argument("--run-name", default=None)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--data-dir", default="/home/nsledgianowski/Projects/trainingdata/loop30_shards")
    p.add_argument("--init-from", default=None)
    p.add_argument("--pilot-scale", type=float, default=1.0, help="0.1 runs a 100M/20M pilot")
    p.add_argument("--total-tokens", type=int, default=None)
    p.add_argument("--warmup-steps", type=int, default=None)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--val-every", type=int, default=200)
    p.add_argument("--diag-every", type=int, default=100)
    p.add_argument("--ckpt-every", type=int, default=1000)
    p.add_argument("--kernels", default="torch", choices=["ref", "torch", "custom"])
    p.add_argument("--gate-lr-mult", type=float, default=1.0, help="LR multiplier for core gate weights")
    p.add_argument("--gate-bias-lr-mult", type=float, default=None, help="LR multiplier for scalar gate biases (defaults to --gate-lr-mult)")
    p.add_argument("--init-gate-bias-p2", type=float, default=None, help="Override Pass-2 gate init bias (e.g. -2.19722 for 0.10)")
    p.add_argument("--unshare-pass2-norms", action="store_true", help="v0.2 +4,096-param ablation: dedicated Pass-2 RMSNorm scales")
    p.add_argument("--use-local-kv-head-bias", action="store_true", help="v0.2 +32-param ablation")
    p.add_argument("--tb", action="store_true", help="Also write TensorBoard scalars")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    cfg = TrainConfig.for_stage(
        args.stage,
        init_from=args.init_from,
        pilot_scale=args.pilot_scale,
    )
    if args.run_name is not None:
        cfg.run_name = args.run_name
    cfg.runs_dir = args.runs_dir
    cfg.data_dir = args.data_dir
    if args.total_tokens is not None:
        cfg.total_tokens = args.total_tokens
    if args.warmup_steps is not None:
        cfg.warmup_steps = args.warmup_steps
    cfg.micro_batch_size = args.micro_batch_size
    cfg.seq_len = args.seq_len
    cfg.compile_model = not args.no_compile
    cfg.log_every = args.log_every
    cfg.val_every = args.val_every
    cfg.diag_every = args.diag_every
    cfg.ckpt_every = args.ckpt_every
    cfg.kernels = KernelConfig(default=args.kernels)
    cfg.gate_lr_mult = args.gate_lr_mult
    cfg.gate_bias_lr_mult = args.gate_bias_lr_mult
    if args.init_gate_bias_p2 is not None:
        cfg.model.init_gate_bias_p2 = args.init_gate_bias_p2
    cfg.model.unshare_pass2_norms = args.unshare_pass2_norms
    cfg.model.use_local_kv_head_bias = args.use_local_kv_head_bias
    cfg.enable_tensorboard = args.tb
    cfg.device = args.device
    return cfg


if __name__ == "__main__":
    run_training(parse_args())
