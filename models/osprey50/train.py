"""Production multi-length trainer for Osprey-50M (`pilot_8k`, `scratch_32k`, `adapt_32k`).

Supports:
  - Donor adaptation from raw 1B Mantis-Raptor EMA (`--donor-ckpt`) with donor SHA-256 provenance.
  - Exact per-example loss normalization across gradient accumulation (`work` 50/50 + `direct` 100%).
  - Supervised query compaction, tiled recurrent core + vocab CE, and front-end/cycle/tile checkpointing.
  - Independent tracking of scheduled positions, useful input tokens, and supervised tokens.
  - Short-context (2K) regression validation plus current-length validation at every length transition.
  - Bit-exact full-state checkpoint resume (model, MuonAdamW, EMA, depth schedule, loader, RNG).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import closing
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from models.kestrel25.recovery import continue_logs, load_checkpoint, locked_run
from models.osprey50.config import (
    CONTROL_TOKEN_IDS,
    OSPREY_ARCH,
    Osprey50ModelConfig,
    OspreyStageSpec,
)
from models.osprey50.data import OspreyMicrobatch, OspreyStageLoader, OspreyStepBatch, file_sha256
from models.osprey50.model import (
    Osprey50Transformer,
    load_raptor_donor,
    osprey50_custom_kernels,
)
from models.osprey50.schedule import (
    RECIPES,
    OspreyDepthSchedule,
    OspreyRecipeSpec,
    get_recipe,
)
from shared.kernels.registry import KernelConfig
from shared.muon import MuonAdamW
from shared.optim import ModelEMA, capture_rng_state, restore_rng_state, save_checkpoint
from shared.provenance import build_provenance
from shared.telemetry import GpuMonitor, TelemetryLogger


@dataclass(frozen=True)
class Osprey50TrainConfig:
    recipe: str = "pilot_8k"
    data_dir: str = "data/osprey50_pilot_8k"
    runs_dir: str = "runs/osprey50"
    run_name: str = "osprey50_pilot_8k_v1"
    donor_ckpt: str | None = None
    resume_from: str | None = None
    device: str = "cuda"
    seed: int = 1729
    model: Osprey50ModelConfig = field(default_factory=Osprey50ModelConfig)
    kernels: KernelConfig = field(default_factory=KernelConfig)
    compact_queries: bool = True
    query_tile_size: int | None = None
    override_grad_ckpt_frontend: bool | None = None
    override_grad_ckpt_burrow: bool | None = None
    override_grad_ckpt_tile: bool | None = None
    use_ema: bool = True
    retry_nonfinite: bool = True
    log_every: int = 10
    val_every: int = 250
    val_rows_per_pool: int = 8
    ckpt_every: int = 500
    max_steps: int | None = None
    custom_recipe: OspreyRecipeSpec | None = None

    def __post_init__(self) -> None:
        if self.custom_recipe is None and self.recipe not in RECIPES:
            raise ValueError(f"Unknown Osprey recipe {self.recipe!r}")
        if not self.run_name or Path(self.run_name).name != self.run_name or self.run_name == "..":
            raise ValueError("Choose a run_name without path components")
        if self.donor_ckpt and self.resume_from:
            raise ValueError("Pass either --donor-ckpt or --resume-from, not both")

    def resolved_recipe(self) -> OspreyRecipeSpec:
        return self.custom_recipe if self.custom_recipe is not None else get_recipe(self.recipe)

    def to_dict(self) -> dict[str, Any]:
        spec = self.resolved_recipe()
        data = {
            "recipe": self.recipe,
            "data_dir": self.data_dir,
            "runs_dir": self.runs_dir,
            "run_name": self.run_name,
            "donor_ckpt": self.donor_ckpt,
            "resume_from": self.resume_from,
            "device": self.device,
            "seed": self.seed,
            "model": self.model.to_dict(),
            "kernels": asdict(self.kernels),
            "compact_queries": self.compact_queries,
            "query_tile_size": self.query_tile_size,
            "override_grad_ckpt_frontend": self.override_grad_ckpt_frontend,
            "override_grad_ckpt_burrow": self.override_grad_ckpt_burrow,
            "override_grad_ckpt_tile": self.override_grad_ckpt_tile,
            "use_ema": self.use_ema,
            "retry_nonfinite": self.retry_nonfinite,
            "log_every": self.log_every,
            "val_every": self.val_every,
            "val_rows_per_pool": self.val_rows_per_pool,
            "ckpt_every": self.ckpt_every,
            "max_steps": self.max_steps,
            "schedule_audit": spec.to_audit_dict(),
            "control_tokens": CONTROL_TOKEN_IDS,
            "optimizer": "muon",
        }
        return data

    @classmethod
    def resume(cls, path: Path | str, run_name: str) -> Osprey50TrainConfig:
        state = load_checkpoint(path, arch=OSPREY_ARCH)
        saved = state["train_config"]
        mcfg_dict = {k: v for k, v in saved["model"].items() if k != "arch"}
        if "depth_triple" in mcfg_dict and isinstance(mcfg_dict["depth_triple"], list):
            mcfg_dict["depth_triple"] = tuple(mcfg_dict["depth_triple"])
        kcfg = KernelConfig(**saved["kernels"])
        return cls(
            recipe=saved["recipe"],
            data_dir=saved["data_dir"],
            runs_dir=saved["runs_dir"],
            run_name=run_name,
            donor_ckpt=None,
            resume_from=str(path),
            device=saved["device"],
            seed=int(saved["seed"]),
            model=Osprey50ModelConfig(**mcfg_dict),
            kernels=kcfg,
            compact_queries=bool(saved["compact_queries"]),
            query_tile_size=saved.get("query_tile_size"),
            override_grad_ckpt_frontend=saved.get("override_grad_ckpt_frontend"),
            override_grad_ckpt_burrow=saved.get("override_grad_ckpt_burrow"),
            override_grad_ckpt_tile=saved.get("override_grad_ckpt_tile"),
            use_ema=bool(saved.get("use_ema", True)),
            retry_nonfinite=bool(saved.get("retry_nonfinite", True)),
            log_every=int(saved.get("log_every", 10)),
            val_every=int(saved.get("val_every", 250)),
            val_rows_per_pool=int(saved.get("val_rows_per_pool", 8)),
            ckpt_every=int(saved.get("ckpt_every", 500)),
            max_steps=saved.get("max_steps"),
        )


def build_optimizer(recipe: OspreyRecipeSpec, model: Osprey50Transformer) -> MuonAdamW:
    groups = model.param_groups(
        recipe.weight_decay,
        use_muon=True,
        muon_weight_decay=recipe.muon_weight_decay,
        core_lr_mult=recipe.core_lr_mult,
    )
    return MuonAdamW(
        groups,
        muon_lr=recipe.muon_lr,
        adam_lr=recipe.peak_lr,
        adam_betas=(0.9, 0.95),
        adam_weight_decay=recipe.weight_decay,
        muon_weight_decay=recipe.muon_weight_decay,
    )


def _apply_stage_memory_settings(
    cfg: Osprey50TrainConfig,
    model: Osprey50Transformer,
    stage: OspreyStageSpec,
) -> int:
    model.cfg.grad_checkpoint_frontend = (
        stage.grad_checkpoint_frontend
        if cfg.override_grad_ckpt_frontend is None
        else bool(cfg.override_grad_ckpt_frontend)
    )
    model.cfg.grad_checkpoint_burrow = (
        stage.grad_checkpoint_burrow
        if cfg.override_grad_ckpt_burrow is None
        else bool(cfg.override_grad_ckpt_burrow)
    )
    model.cfg.grad_checkpoint_tile = (
        stage.grad_checkpoint_tile
        if cfg.override_grad_ckpt_tile is None
        else bool(cfg.override_grad_ckpt_tile)
    )
    return int(stage.query_tile_size if cfg.query_tile_size is None else cfg.query_tile_size)


def _accumulate_gradients(
    cfg: Osprey50TrainConfig,
    recipe: OspreyRecipeSpec,
    model: Osprey50Transformer,
    opt: MuonAdamW,
    batch: OspreyStepBatch,
    cycles: int,
    tile_size: int,
    *,
    fp32: bool = False,
) -> tuple[float, float, float]:
    """Exact global per-example loss normalization across accumulated microbatches."""
    model.reset_load_stats()
    opt.zero_grad(set_to_none=True)
    if batch.global_weight_sum <= 0.0 or batch.supervised_tokens <= 0:
        raise ValueError("Empty Osprey training step batch")

    weighted_loss = 0.0
    raw_loss = 0.0
    denom_w = float(batch.global_weight_sum)
    denom_tok = float(batch.supervised_tokens)

    for mb in batch.microbatches:
        dev_type = mb.input_ids.device.type
        with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=(dev_type == "cuda" and not fp32)):
            ce_w, ce_raw, _, z_sum = model.forward_tiled_loss(
                mb.input_ids,
                mb.targets,
                mb.token_weights,
                mb.valid_mask,
                cycles=cycles,
                doc_ids=mb.doc_ids,
                z_loss_coeff=recipe.z_loss_coeff,
                query_tile_size=tile_size,
                compact_queries=cfg.compact_queries,
                track_load=True,
                use_flex_mask=(not fp32),
            )
        objective = ce_w / denom_w + z_sum / denom_tok
        objective.backward()
        weighted_loss += float(ce_w.detach().item()) / denom_w
        raw_loss += float(ce_raw.detach().item()) / denom_tok
        del ce_w, ce_raw, z_sum, objective

    if not math.isfinite(weighted_loss) or not math.isfinite(raw_loss):
        raise FloatingPointError("Nonfinite Osprey training loss")
    try:
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), recipe.grad_clip, error_if_nonfinite=True
        )
    except RuntimeError as exc:
        if "non-finite" not in str(exc):
            raise
        raise FloatingPointError(f"Nonfinite Osprey gradient norm: {exc}") from exc
    return weighted_loss, raw_loss, float(grad_norm)


def train_step(
    cfg: Osprey50TrainConfig,
    recipe: OspreyRecipeSpec,
    model: Osprey50Transformer,
    opt: MuonAdamW,
    batch: OspreyStepBatch,
    stage: OspreyStageSpec,
    update_num: int,
    cycles: int,
    ema: ModelEMA | None = None,
) -> dict[str, Any]:
    """Execute one optimizer step with exactly one router load-balance update."""
    adam_lr, muon_lr = recipe.learning_rates_at_update(update_num)
    opt.set_lrs(adam_lr=adam_lr, muon_lr=muon_lr)
    model.train()
    tile_size = _apply_stage_memory_settings(cfg, model, stage)

    rng = capture_rng_state() if cfg.retry_nonfinite else None
    fp32_retried = False
    try:
        weighted_loss, raw_loss, grad_norm = _accumulate_gradients(
            cfg, recipe, model, opt, batch, cycles, tile_size, fp32=False
        )
    except FloatingPointError as exc:
        if not cfg.retry_nonfinite or rng is None:
            raise
        print(f"[step {update_num}] Rejected BF16 update ({exc}); retrying in FP32.", flush=True)
        restore_rng_state(rng)
        orig_kernels = model.kernels
        try:
            model.kernels = KernelConfig()
            weighted_loss, raw_loss, grad_norm = _accumulate_gradients(
                cfg, recipe, model, opt, batch, cycles, tile_size, fp32=True
            )
            fp32_retried = True
        finally:
            model.kernels = orig_kernels

    opt.step()
    eta = recipe.balance_eta_at_update(update_num)
    load_stats = model.update_load_balance_biases(eta, zero_center=recipe.zero_center_balance_bias)
    if ema is not None:
        ema.update(model)

    return {
        "stage": stage.name,
        "seq_len": batch.seq_len,
        "cycles": cycles,
        "train_loss": raw_loss,
        "loss_weighted": weighted_loss,
        "grad_norm": grad_norm,
        "lr": adam_lr,
        "muon_lr": muon_lr,
        "balance_eta": eta,
        "scheduled_positions": batch.scheduled_positions,
        "useful_input_tokens": batch.useful_input_tokens,
        "supervised_tokens": batch.supervised_tokens,
        "work_tokens": batch.work_tokens,
        "answer_tokens": batch.answer_tokens,
        "replay_tokens": batch.replay_tokens,
        "fp32_retry": fp32_retried,
        **load_stats,
    }


@torch.no_grad()
def validate_tier(
    model: Osprey50Transformer,
    val_batches: dict[str, list[OspreyMicrobatch]],
    *,
    cycles: int,
    device: torch.device,
    tile_size: int = 256,
    compact_queries: bool = True,
) -> dict[str, float]:
    """Compute unweighted per-pool validation CE (work, direct, replay) using tiled exact attention."""
    was_training = model.training
    model.eval()
    results: dict[str, float] = {}
    all_weighted = 0.0
    all_weight_sum = 0.0
    try:
        for pool_name, mbs in val_batches.items():
            ce_raw_sum = 0.0
            tok_sum = 0
            ce_w_sum = 0.0
            w_sum = 0.0
            for mb in mbs:
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    ce_w, ce_raw, cnt, _ = model.forward_tiled_loss(
                        mb.input_ids,
                        mb.targets,
                        mb.token_weights,
                        mb.valid_mask,
                        cycles=cycles,
                        doc_ids=mb.doc_ids,
                        z_loss_coeff=0.0,
                        query_tile_size=tile_size,
                        compact_queries=compact_queries,
                        track_load=False,
                        use_flex_mask=False,
                    )
                ce_raw_sum += float(ce_raw.item())
                tok_sum += int(cnt)
                ce_w_sum += float(ce_w.item())
                w_sum += float(mb.token_weights[mb.valid_mask].sum().item())
            if tok_sum > 0:
                results[f"val_loss_{pool_name}"] = ce_raw_sum / float(tok_sum)
            if w_sum > 0.0:
                results[f"val_weighted_{pool_name}"] = ce_w_sum / w_sum
                all_weighted += ce_w_sum
                all_weight_sum += w_sum
        if all_weight_sum > 0.0:
            results["val_loss"] = all_weighted / all_weight_sum
    finally:
        model.train(was_training)
    return results


def run_training(cfg: Osprey50TrainConfig) -> Path:
    recipe = cfg.resolved_recipe()
    device = torch.device(cfg.device)
    if device.type == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("CUDA BF16 is required for GPU training")

    with locked_run(cfg) as directory:
        data_dir = Path(cfg.data_dir)
        manifest_path = data_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Osprey dataset manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_sha = file_sha256(manifest_path)
        tokenizer_sha = manifest.get("tokenizer_sha256")

        loader = OspreyStageLoader(data_dir, lengths=recipe.lengths, seed=cfg.seed, split="train")
        val_loader = OspreyStageLoader(data_dir, lengths=recipe.lengths, seed=cfg.seed, split="val")
        val_cache = {
            length: val_loader.validation_batches(
                seq_len=length, max_rows_per_pool=cfg.val_rows_per_pool, device=device
            )
            for length in recipe.lengths
        }
        short_len = min(recipe.lengths)

        schedule = OspreyDepthSchedule(recipe, seed=cfg.seed)
        torch.manual_seed(cfg.seed)
        model = Osprey50Transformer(cfg.model, cfg.kernels).to(device)
        if model.count_parameters() != cfg.model.expected_param_count():
            raise RuntimeError("Osprey-50M parameter count mismatch")

        donor_info: dict[str, Any] | None = None
        parent_state = None
        parent_path: str | None = None

        if cfg.resume_from:
            state = load_checkpoint(cfg.resume_from, arch=OSPREY_ARCH)
            parent_state = state
            parent_path = cfg.resume_from
        else:
            state = None
            if cfg.donor_ckpt:
                donor_info = load_raptor_donor(model, cfg.donor_ckpt)
                parent_path = cfg.donor_ckpt
                parent_state = torch.load(Path(cfg.donor_ckpt), map_location="cpu", weights_only=False)
            elif recipe.requires_donor:
                raise ValueError(f"Recipe {recipe.name!r} requires --donor-ckpt (e.g., 1B Mantis-Raptor EMA)")

        opt = build_optimizer(recipe, model)
        ema: ModelEMA | None = None
        start_step = 0
        cum_scheduled = 0
        cum_useful = 0
        cum_supervised = 0
        cum_work = 0
        cum_answer = 0
        cum_replay = 0
        cum_flops = 0.0
        elapsed_prev = 0.0

        if state is not None:
            if state.get("manifest_sha256") != manifest_sha:
                raise ValueError("Dataset manifest SHA-256 changed since checkpoint")
            model.load_state_dict(state["model_state_dict"])
            opt.load_state_dict(state["optimizer_state_dict"])
            schedule.load_state_dict(state["schedule_state"])
            loader.load_state_dict(state["loader_state"])
            start_step = int(state["step"])
            cum_scheduled = int(state["tokens_seen"])
            cum_flops = float(state["cumulative_flops"])
            elapsed_prev = float(state.get("elapsed_s", 0.0))
            counters = state.get("osprey_counters", {})
            cum_useful = int(counters.get("useful_input_tokens", 0))
            cum_supervised = int(counters.get("supervised_tokens", 0))
            cum_work = int(counters.get("work_tokens", 0))
            cum_answer = int(counters.get("answer_tokens", 0))
            cum_replay = int(counters.get("replay_tokens", 0))
            donor_info = state.get("donor")
            if state.get("ema_state") is not None and cfg.use_ema:
                ema = ModelEMA(model, decay=recipe.ema_decay)
                ema.load_state_dict(state["ema_state"], device=device)
            restore_rng_state(state["rng_state"])
            if Path(cfg.resume_from).resolve().parent == directory.resolve():
                continue_logs(directory, start_step, start_step == len(schedule), arch=OSPREY_ARCH)
            del state

        provenance = build_provenance(
            arch=OSPREY_ARCH,
            stage=recipe.name,
            recipe=recipe.name,
            run_id=cfg.run_name,
            tokenizer_sha256=tokenizer_sha,
            data_manifests={"osprey": {"id": manifest.get("profile", recipe.name), "sha256": manifest_sha}},
            parent_path=parent_path,
            parent_state=parent_state,
        )
        if parent_state is not None:
            del parent_state

        total_steps = len(schedule) if cfg.max_steps is None else min(len(schedule), int(cfg.max_steps))
        stage_end_steps = {end: st for _, end, st in recipe.stage_boundaries()}
        monitor = GpuMonitor() if device.type == "cuda" else None
        started = time.perf_counter() - elapsed_prev

        metadata = {
            **cfg.to_dict(),
            "arch": OSPREY_ARCH,
            "param_count": model.count_parameters(),
            "manifest_sha256": manifest_sha,
            "tokenizer_sha256": tokenizer_sha,
            "donor": donor_info,
            "resumed_at": start_step,
            "total_steps": total_steps,
            "provenance": provenance,
        }
        print(
            f"osprey50 {recipe.name} | {model.count_parameters():,} params | "
            f"{total_steps} updates ({recipe.total_scheduled_positions:,} sched pos) | start={start_step}",
            flush=True,
        )

        def _save_ckpt(name: str, *, averaged: bool = False) -> None:
            extra = {
                "manifest_sha256": manifest_sha,
                "tokenizer_sha256": tokenizer_sha,
                "control_tokens": CONTROL_TOKEN_IDS,
                "donor": donor_info,
                "schedule_state": schedule.state_dict(),
                "elapsed_s": time.perf_counter() - started,
                "is_ema": averaged,
                "osprey_counters": {
                    "scheduled_positions": cum_scheduled,
                    "useful_input_tokens": cum_useful,
                    "supervised_tokens": cum_supervised,
                    "work_tokens": cum_work,
                    "answer_tokens": cum_answer,
                    "replay_tokens": cum_replay,
                },
            }
            save_checkpoint(
                directory / name,
                model,
                opt,
                cfg,
                schedule.cursor,
                cum_scheduled,
                cum_flops,
                arch=OSPREY_ARCH,
                loader_state=loader.state_dict(),
                rng_state=capture_rng_state(),
                ema_state=ema.state_dict() if ema is not None and not averaged else None,
                extra_payload=extra,
                provenance=provenance,
            )

        def _run_val(log: TelemetryLogger, seq_len: int, tag: str, *, averaged: bool = False) -> dict[str, Any]:
            tile_sz = int(cfg.query_tile_size or cfg.model.query_tile_size)
            eval_c = min(12, model.cfg.default_eval_cycles)
            cur_val = validate_tier(
                model,
                val_cache[seq_len],
                cycles=eval_c,
                device=device,
                tile_size=tile_sz,
                compact_queries=cfg.compact_queries,
            )
            payload: dict[str, Any] = {
                "step": schedule.cursor,
                "tokens_seen": cum_scheduled,
                "useful_input_tokens": cum_useful,
                "supervised_tokens": cum_supervised,
                "validation": tag,
                "seq_len": seq_len,
                "cycles": eval_c,
                "is_ema": averaged,
                **cur_val,
            }
            # Track short-context (2K) regression at every longer-length validation!
            if seq_len != short_len:
                short_val = validate_tier(
                    model,
                    val_cache[short_len],
                    cycles=eval_c,
                    device=device,
                    tile_size=tile_sz,
                    compact_queries=cfg.compact_queries,
                )
                payload.update({f"short_{short_len}_{k}": v for k, v in short_val.items()})
            log.log_eval(payload)
            print(
                f"[{schedule.cursor}] val({tag}, T={seq_len}, EMA={averaged}) | "
                f"loss={cur_val.get('val_loss', float('nan')):.4f}",
                flush=True,
            )
            return payload

        last_val: dict[str, Any] | None = None
        ema_val: dict[str, Any] | None = None
        with closing(TelemetryLogger(directory, metadata)) as log:
            for step_idx in range(start_step, total_steps):
                update_num = step_idx + 1
                stage, _ = recipe.stage_at_step(step_idx)

                # Start EMA at the onset of cooldown (right after hold_end_update).
                if cfg.use_ema and ema is None and update_num > recipe.hold_end_update:
                    _save_ckpt("ckpt_stable.pt")
                    ema = ModelEMA(model, decay=recipe.ema_decay)

                tick = time.perf_counter()
                batch = loader.next_step_batch(
                    seq_len=stage.seq_len,
                    micro_batch_size=stage.micro_batch_size,
                    grad_accum=stage.grad_accum,
                    mix_weights=stage.mix_weights,
                    device=device,
                )
                cycles = schedule.next_depth()
                step_metrics = train_step(cfg, recipe, model, opt, batch, stage, update_num, cycles, ema)

                cum_scheduled += batch.scheduled_positions
                cum_useful += batch.useful_input_tokens
                cum_supervised += batch.supervised_tokens
                cum_work += batch.work_tokens
                cum_answer += batch.answer_tokens
                cum_replay += batch.replay_tokens

                active_frac = batch.supervised_tokens / max(1, batch.scheduled_positions)
                flops_per_pos = cfg.model.training_flops_per_token(
                    stage.seq_len, cycles, active_query_frac=active_frac
                )
                cum_flops += batch.scheduled_positions * flops_per_pos
                dt = max(1e-6, time.perf_counter() - tick)

                is_stage_end = update_num in stage_end_steps
                if (
                    update_num <= 10
                    or update_num % cfg.log_every == 0
                    or is_stage_end
                    or update_num == total_steps
                ):
                    rate = batch.scheduled_positions / dt
                    log_row = {
                        "step": update_num,
                        "tokens_seen": cum_scheduled,
                        "cum_useful_tokens": cum_useful,
                        "cum_supervised_tokens": cum_supervised,
                        "cum_work_tokens": cum_work,
                        "cum_answer_tokens": cum_answer,
                        "cum_replay_tokens": cum_replay,
                        "tok_per_sec": rate,
                        "tflops": rate * flops_per_pos / 1e12,
                        "cumulative_flops": cum_flops,
                        **(monitor.sample() if monitor else {}),
                        **step_metrics,
                    }
                    log.log_step(log_row)
                    print(
                        f"[{update_num}/{total_steps}] {stage.name} T={stage.seq_len} C{cycles} | "
                        f"loss={step_metrics['loss_weighted']:.4f} | sup={batch.supervised_tokens:,} | "
                        f"{rate:,.0f} pos/s | max_exp={step_metrics.get('load_max', 0.0):.1%}",
                        flush=True,
                    )

                if is_stage_end and update_num < total_steps:
                    _run_val(log, stage.seq_len, f"stage_end_{stage.name}")
                    _save_ckpt(f"ckpt_stage_{stage.name}.pt")
                elif cfg.val_every and update_num % cfg.val_every == 0 and update_num < total_steps:
                    _run_val(log, stage.seq_len, "periodic")

                if cfg.ckpt_every and update_num % cfg.ckpt_every == 0 and update_num < total_steps:
                    _save_ckpt(f"ckpt_step_{update_num}.pt")

            final_len = recipe.stage_at_step(total_steps - 1)[0].seq_len
            _save_ckpt("ckpt_final.pt")
            last_val = _run_val(log, final_len, "final")
            if ema is not None:
                with ema.apply_to(model):
                    ema_val = _run_val(log, final_len, "final", averaged=True)
                    _save_ckpt("ckpt_final_ema.pt", averaged=True)

        summary = {
            **metadata,
            "steps_completed": schedule.cursor,
            "tokens_seen": cum_scheduled,
            "useful_input_tokens": cum_useful,
            "supervised_tokens": cum_supervised,
            "work_tokens": cum_work,
            "answer_tokens": cum_answer,
            "replay_tokens": cum_replay,
            "cumulative_flops": cum_flops,
            "elapsed_s": time.perf_counter() - started,
            "final_val": last_val,
            "ema_final_val": ema_val,
        }
        tmp = directory / "summary.tmp"
        tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(directory / "summary.json")
    return directory


def parse_args(argv: list[str] | None = None) -> Osprey50TrainConfig:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-name", required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--recipe", choices=sorted(RECIPES))
    source.add_argument("--resume-from", help="Resumable raw Osprey-50M checkpoint")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--runs-dir", default="runs/osprey50")
    p.add_argument("--donor-ckpt", default=None, help="Raw 1B Mantis-Raptor EMA checkpoint")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=1729)
    p.add_argument("--kernels", choices=("torch", "custom"), default="custom")
    p.add_argument("--compact-queries", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--query-tile-size", type=int, default=None)
    p.add_argument("--grad-ckpt-frontend", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--grad-ckpt-burrow", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--grad-ckpt-tile", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--retry-nonfinite", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--val-every", type=int, default=250)
    p.add_argument("--ckpt-every", type=int, default=500)
    p.add_argument("--max-steps", type=int, default=None)
    args = p.parse_args(argv)

    if args.resume_from is not None:
        return Osprey50TrainConfig.resume(args.resume_from, args.run_name)

    default_data = f"data/osprey50_{args.recipe}"
    return Osprey50TrainConfig(
        recipe=args.recipe,
        data_dir=args.data_dir or default_data,
        runs_dir=args.runs_dir,
        run_name=args.run_name,
        donor_ckpt=args.donor_ckpt,
        device=args.device,
        seed=args.seed,
        model=Osprey50ModelConfig(),
        kernels=KernelConfig() if args.kernels == "torch" else osprey50_custom_kernels(),
        compact_queries=bool(args.compact_queries),
        query_tile_size=args.query_tile_size,
        override_grad_ckpt_frontend=args.grad_ckpt_frontend,
        override_grad_ckpt_burrow=args.grad_ckpt_burrow,
        override_grad_ckpt_tile=args.grad_ckpt_tile,
        retry_nonfinite=bool(args.retry_nonfinite),
        val_every=args.val_every,
        ckpt_every=args.ckpt_every,
        max_steps=args.max_steps,
    )


def main(argv: list[str] | None = None) -> None:
    run_training(parse_args(argv))


if __name__ == "__main__":
    main()
