"""Runs, telemetry, evaluation, and Model X-Ray discovery APIs for the Dashboard."""

from __future__ import annotations

import json
import math
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

_SUMMARIES = ("run_summary.json", "diagnostic_summary.json", "probe_summary.json")
_CHECKPOINTS = ("ckpt_final.pt", "ckpt_final_ema.pt")
_RUN_FILES = ("config.json", "metrics.jsonl", "evals.jsonl", *_SUMMARIES, *_CHECKPOINTS)
_POST_METRICS = {
    "reward_mean",
    "pass_rate",
    "format_rate",
    "syntax_rate",
    "eos_rate",
    "mean_len",
    "mixed_groups",
    "mixed_pass_groups",
    "updated",
    "kl_k3",
    "grad_norm",
    "step_s",
    "gen_s",
    "grade_s",
    "sup_tok_per_sec",
    "stage_examples_seen",
    "stage_supervised_tokens",
}


def _read_object(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda _: None)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def read_jsonl(path: Path, max_points: int = 5000) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            try:
                row = json.loads(line, parse_constant=lambda _: None)
            except ValueError:
                continue  # A trainer can be midway through flushing the final row.
            if isinstance(row, dict):
                rows.append(row)
    if len(rows) > max_points:
        # Preserve sparse validation measurements as well as the latest point.
        stride = math.ceil(len(rows) / max_points)
        return [r for i, r in enumerate(rows) if i % stride == 0 or "val_loss" in r or i == len(rows) - 1]
    return rows


def _is_run_dir(d: Path) -> bool:
    return any((d / name).is_file() for name in _RUN_FILES)


def _iter_run_dirs(runs_dir: Path) -> list[tuple[str, Path]]:
    """Discover both flat runs/<run>/ and multi-model runs/<arch>/<run>/ directories."""
    found: list[tuple[str, Path]] = []
    for d in sorted(runs_dir.iterdir()):
        if not d.is_dir() or d.name in ("queue", "queue_logs"):
            continue
        if _is_run_dir(d):
            found.append((d.name, d))
        else:
            for sub in sorted(d.iterdir()):
                if sub.is_dir() and _is_run_dir(sub):
                    found.append((f"{d.name}/{sub.name}", sub))
    return found


def _method_from_label(value: str) -> str | None:
    tokens = set(re.split(r"[^a-z0-9]+", value.lower()))
    if "rloo" in tokens:  # e.g. rloo_lua_sft is RL, not SFT
        return "RLOO probe" if "probe" in tokens else "RLOO"
    if "diagnostic" in tokens or "diag16" in tokens:
        return "SFT diagnostic"
    if "loop_fuel" in value.lower():
        return "Loop Fuel"
    if "icot" in tokens:
        return "iCoT"
    for key in ("sft", "dpo", "rft", "cpt", "grpo", "ppo"):
        if key in tokens:
            return key.upper()
    return None


def _run_method(d: Path, cfg: dict, summary: dict, last: dict) -> str:
    mode = cfg.get("mode") or summary.get("mode") or ""
    if mode == "rloo_probe" or (d / "probe_summary.json").is_file():
        return "RLOO probe"
    if "rloo_config" in cfg or "reward_mean" in last:
        return "RLOO"
    if mode == "diagnostic_16" or (d / "diagnostic_summary.json").is_file():
        return "SFT diagnostic"
    if "sft_config" in cfg or "stage_supervised_tokens" in last:
        return "SFT"
    if cfg.get("loop_fuel_mode"):
        return "Loop Fuel"
    stage = cfg.get("stage") or d.name
    return _method_from_label(str(mode)) or _method_from_label(str(stage)) or "Pretraining"


def queue_run_info(meta: dict, command: str = "") -> tuple[str | None, str | None]:
    """Identify training producers even before config.json exists. Eval jobs can reuse run_dir."""
    args = meta.get("cmd") or command
    if isinstance(args, str):
        args = args.split()
    rd = meta.get("run_dir")
    if not rd:
        for i, arg in enumerate(args):
            if arg == "--run-dir" and i + 1 < len(args):
                rd = args[i + 1]
            elif arg.startswith("--run-dir="):
                rd = arg.split("=", 1)[1]
    run_id = str(rd).strip().rstrip("/").removeprefix("./").removeprefix("runs/") if rd else None
    if run_id and "/runs/" in run_id:
        run_id = run_id.rsplit("/runs/", 1)[1]
    method = None
    for i, arg in enumerate(args):
        if arg in {"shared.posttrain", "shared.posttrain.cli"} and i + 1 < len(args):
            method = _method_from_label(args[i + 1])
            if method == "SFT" and "--diagnostic-16" in args:
                method = "SFT diagnostic"
            if method == "RLOO" and "--probe-only" in args:
                method = "RLOO probe"
            break
        if arg.endswith("run_m5_alignment_sft.py"):
            method = "SFT"
            break
        if arg.endswith(".icot"):
            method = "Loop Fuel" if "--loop-fuel-jsonl" in args else "iCoT"
            break
        if arg.endswith(".train"):
            method = "Pretraining"
            break
    return run_id, method


def _load_queue_run_index(runs_dir: Path) -> dict[str, dict[str, Any]]:
    by_run: dict[str, dict[str, Any]] = {}
    for f in sorted((runs_dir / "queue" / "meta").glob("*.json")):
        m = _read_object(f)
        run_id, method = queue_run_info(m)
        if not run_id or (not method and run_id in by_run):
            continue
        by_run[run_id] = {k: m.get(k) for k in ("pueue_id", "name", "batch_id", "submitted_by", "git_rev", "status")}
        by_run[run_id]["method"] = method
    return by_run


def _read_summary(d: Path) -> dict[str, Any]:
    for name in _SUMMARIES:
        if data := _read_object(d / name):
            return data
    return {}


def _version(d: Path) -> str:
    parts = []
    for name in _RUN_FILES:
        try:
            stat = (d / name).stat()
            parts.append(f"{stat.st_mtime_ns}-{stat.st_size}")
        except FileNotFoundError:
            parts.append("")
    return ",".join(parts)


def _number(v: Any) -> bool:
    return type(v) in (int, float) and math.isfinite(v)


@lru_cache(maxsize=512)
def _summarize(d: Path, run_id: str, version: str) -> dict[str, Any]:
    """Cache just the compact, time-independent fields, never full training logs."""
    cfg = _read_object(d / "config.json")
    summary = _read_summary(d)
    metrics = read_jsonl(d / "metrics.jsonl")
    last = metrics[-1] if metrics else {}
    val_rows = [r for r in metrics if _number(r.get("val_loss"))]
    last_val = val_rows[-1] if val_rows else {}
    model = cfg.get("model") or {}
    method = _run_method(d, cfg, summary, last)
    mode = cfg.get("mode") or summary.get("mode") or model.get("mode") or cfg.get("stage", "one_pass")
    total = cfg.get("run_steps") or cfg.get("total_steps") or summary.get("total_steps") or summary.get("steps")
    if method == "SFT diagnostic":
        total = total or (cfg.get("sft_config") or {}).get("diagnostic_steps")
    elif method == "RLOO":
        total = total or (cfg.get("rloo_config") or {}).get("steps")
    if method == "RLOO probe":
        total = None  # Probe config includes the unused training step budget.
    total_steps = int(total or 0)
    last_step = int(last.get("step") or summary.get("stage_step") or summary.get("steps") or 0)
    checkpoint = any((d / name).is_file() and (d / name).stat().st_size for name in _CHECKPOINTS)
    complete = bool(summary or checkpoint or (total_steps and last_step >= total_steps))
    timestamps = [(d / name).stat().st_mtime for name in _RUN_FILES if (d / name).is_file()]
    last_ts = last.get("ts") or max(timestamps, default=d.stat().st_mtime)
    wall = last.get("wall_sec", summary.get("elapsed_s"))
    if wall is None and last.get("ts") and cfg.get("created_at"):
        wall = max(0, last_ts - cfg["created_at"])
    eta = last.get("eta_sec")
    if eta is None and total_steps > last_step and last.get("step_s"):
        eta = (total_steps - last_step) * last["step_s"]
    keys = {k for row in metrics for k, v in row.items() if _number(v)}
    available = sorted(
        k for k in keys if "loss" in k or "gain" in k or k.startswith(("val_", "train_")) or k in _POST_METRICS
    )
    return {
        "name": run_id,
        "arch": cfg.get("arch") or model.get("arch") or (run_id.split("/")[0] if "/" in run_id else "loop30"),
        "stage": cfg.get("stage") or cfg.get("mode") or summary.get("mode") or "custom",
        "mode": mode,
        "method": method,
        "phase": "pretrain" if method == "Pretraining" else "posttrain",
        "task": cfg.get("task") or summary.get("task"),
        "complete": complete,
        "outcome": "failed" if summary.get("passed") is False else summary.get("status"),
        "last_ts": last_ts,
        "eta_sec": eta if not complete else None,
        "param_count": cfg.get("param_count", 0),
        "total_steps": total_steps,
        "last_step": last_step,
        "tokens_seen": last.get(
            "tokens_seen", last.get("stage_supervised_tokens", summary.get("stage_supervised_tokens"))
        ),
        "wall_sec": wall,
        "last_loss": last.get(
            "train_loss_ema", last.get("train_loss", last.get("pg_loss", summary.get("final_loss")))
        ),
        "best_val": min((r["val_loss"] for r in val_rows), default=None),
        "last_val": last_val.get("val_loss"),
        **{f"last_val_{k}": last_val.get(f"val_loss_{k}") for k in ("prose", "code", "synth")},
        "tok_per_sec": last.get("tok_per_sec", last.get("sup_tok_per_sec")),
        "reward_mean": last.get("reward_mean", summary.get("sampled_reward_mean")),
        "pass_rate": last.get("pass_rate", summary.get("sampled_pass_rate")),
        **{
            k: last.get(k, summary.get(k))
            for k in (
                "stage_examples_seen",
                "kl_k3",
                "total_updates",
                "total_skipped",
                "pass_at_g_rate",
                "greedy_pass_rate",
                "drop_fraction",
                "lr",
                "tflops",
                "vram_peak_mib",
                "gpu_temp_c",
                "gpu_power_w",
                "gpu_util_pct",
            )
        },
        "gate_lr_mult": cfg.get("gate_lr_mult", 1.0),
        "gate_bias_lr_mult": cfg.get("gate_bias_lr_mult"),
        "created_at": cfg.get("created_at") or last_ts,
        "available_metrics": available,
        "version": version,
    }


def list_runs(runs_dir: Path) -> list[dict[str, Any]]:
    if not runs_dir.exists():
        return []
    now = time.time()
    queue_by_run = _load_queue_run_index(runs_dir)
    out = []
    for run_id, d in _iter_run_dirs(runs_dir):
        try:
            run = _summarize(d, run_id, _version(d)).copy()
        except FileNotFoundError:
            continue  # The run moved during discovery.
        age = max(0.0, now - run["last_ts"])
        if run.pop("complete"):
            status = "completed"
        elif age < (120 if run["last_step"] else 240):
            status = "active"
        else:
            status = "stopped"
        run.update(age_sec=age, status=status, queue_job=queue_by_run.get(run_id))
        out.append(run)
    out.sort(key=lambda r: (r["status"] != "active", -r["created_at"]))
    return out


def load_run_payload(runs_dir: Path, run_name: str) -> dict[str, Any] | None:
    root = runs_dir.resolve()
    d = (runs_dir / run_name).resolve()
    if root not in d.parents or not d.is_dir():
        return None
    return {
        "name": run_name,
        "config": _read_object(d / "config.json"),
        "metrics": read_jsonl(d / "metrics.jsonl"),
        "evals": read_jsonl(d / "evals.jsonl"),
        "summary": _read_summary(d),
    }


def list_inspections(runs_dir: Path) -> list[dict[str, Any]]:
    """Discover all X-Ray inspection reports (`inspect/<step>/<tier>/report.json`) under runs/."""
    if not runs_dir.exists():
        return []
    root = runs_dir.resolve()
    found: list[dict[str, Any]] = []
    for rp in sorted(root.rglob("inspect/*/*/report.json")):
        try:
            rel = str(rp.relative_to(root))
            data = json.loads(rp.read_text(encoding="utf-8"))
            meta = data.get("meta", {})
            du = data.get("dead_units", {}).get("totals", {})
            jac = data.get("jacobian", {})
            found.append(
                {
                    "id": rel,
                    "run": str(rp.parents[3].relative_to(root)),
                    "arch": meta.get("arch", "unknown"),
                    "mode": meta.get("mode", ""),
                    "step": meta.get("step", 0),
                    "tier": meta.get("tier", rp.parent.name),
                    "ts": meta.get("ts", rp.stat().st_mtime),
                    "dead_frac": du.get("mlp_dead_frac"),
                    "spectral_radius": jac.get("mean_spectral_radius"),
                }
            )
        except Exception:
            continue
    found.sort(key=lambda r: r["ts"], reverse=True)
    return found


def load_inspection_report(runs_dir: Path, report_id: str) -> dict[str, Any] | None:
    root = runs_dir.resolve()
    p = (runs_dir / report_id).resolve()
    if root not in p.parents or not p.is_file() or p.name != "report.json":
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
