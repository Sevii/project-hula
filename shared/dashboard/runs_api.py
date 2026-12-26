"""Runs, telemetry, evaluation, and Model X-Ray discovery APIs for the Dashboard."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

_NON_PLOT_SCALARS = {
    "ts",
    "step",
    "tokens_seen",
    "cumulative_flops",
    "wall_sec",
    "eta_sec",
    "lr",
    "tok_per_sec",
    "tflops",
    "vram_alloc_mib",
    "vram_peak_mib",
    "vram_total_mib",
    "gpu_util_pct",
    "gpu_temp_c",
    "gpu_power_w",
    "gpu_power_limit_w",
}


def read_jsonl(path: Path, max_points: int = 5000) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    if len(rows) > max_points:
        step = max(1, len(rows) // max_points)
        sampled = rows[::step]
        if sampled[-1] is not rows[-1]:
            sampled.append(rows[-1])
        return sampled
    return rows


def _is_run_dir(d: Path) -> bool:
    return (d / "config.json").exists() or (d / "metrics.jsonl").exists() or (d / "evals.jsonl").exists()


def _iter_run_dirs(runs_dir: Path) -> list[tuple[str, Path]]:
    """Discover both flat legacy runs/<run>/ and multi-model runs/<arch>/<run>/ directories."""
    if not runs_dir.exists():
        return []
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


def _load_queue_run_index(runs_dir: Path) -> dict[str, dict[str, Any]]:
    """Map normalized relative run_id (e.g. 'mantis_turbo/pilot') -> latest queue job summary."""
    meta_dir = runs_dir / "queue" / "meta"
    if not meta_dir.is_dir():
        return {}
    by_run: dict[str, dict[str, Any]] = {}
    for f in sorted(meta_dir.glob("*.json")):
        try:
            m = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        rd = m.get("run_dir")
        if not rd:
            continue
        norm = str(rd).strip().rstrip("/")
        if norm.startswith("runs/"):
            norm = norm[len("runs/") :]
        by_run[norm] = {
            "pueue_id": m.get("pueue_id"),
            "name": m.get("name"),
            "batch_id": m.get("batch_id"),
            "submitted_by": m.get("submitted_by"),
            "git_rev": m.get("git_rev"),
            "status": m.get("status"),
        }
    return by_run


def _discover_loss_metrics(metrics: list[dict[str, Any]]) -> list[str]:
    """Collect plottable loss/eval scalar keys actually present in a run's metrics.jsonl."""
    keys: set[str] = set()
    for row in metrics[-200:]:
        for k, v in row.items():
            if k in _NON_PLOT_SCALARS or not isinstance(v, (int, float)):
                continue
            if "loss" in k or "gain" in k or k.startswith("val_") or k.startswith("train_"):
                keys.add(k)
    return sorted(keys)


def list_runs(runs_dir: Path) -> list[dict[str, Any]]:
    if not runs_dir.exists():
        return []
    now = time.time()
    queue_by_run = _load_queue_run_index(runs_dir)
    out: list[dict[str, Any]] = []

    for run_id, d in _iter_run_dirs(runs_dir):
        cfg_p = d / "config.json"
        metrics_p = d / "metrics.jsonl"
        try:
            cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else {}
        except Exception:
            cfg = {}
        metrics = read_jsonl(metrics_p)
        last = metrics[-1] if metrics else {}
        val_rows = [r for r in metrics if "val_loss" in r]
        best_val = min((r["val_loss"] for r in val_rows), default=None)
        last_val_row = val_rows[-1] if val_rows else {}

        arch = (
            cfg.get("arch")
            or cfg.get("model", {}).get("arch")
            or (run_id.split("/")[0] if "/" in run_id else "loop30")
        )
        total_steps = int(cfg.get("total_steps", 0) or 0)
        last_step = int(last.get("step", 0) or 0)

        if last.get("ts") is not None:
            last_ts = float(last["ts"])
        elif metrics_p.exists():
            last_ts = metrics_p.stat().st_mtime
        elif cfg_p.exists():
            last_ts = cfg_p.stat().st_mtime
        else:
            last_ts = d.stat().st_mtime
        age_sec = max(0.0, now - last_ts)

        if total_steps > 0 and last_step >= total_steps:
            status = "completed"
        elif (last_step > 0 and age_sec < 120.0) or (last_step == 0 and age_sec < 240.0):
            status = "active"
        else:
            status = "stopped"

        out.append(
            {
                "name": run_id,
                "arch": arch,
                "stage": cfg.get("stage", "custom"),
                "mode": cfg.get("model", {}).get("mode", cfg.get("stage", "one_pass")),
                "status": status,
                "age_sec": age_sec,
                "last_ts": last_ts,
                "eta_sec": last.get("eta_sec"),
                "param_count": cfg.get("param_count", 0),
                "total_steps": total_steps,
                "last_step": last_step,
                "tokens_seen": last.get("tokens_seen", 0),
                "wall_sec": last.get("wall_sec", 0.0),
                "lr": last.get("lr"),
                "last_loss": last.get("train_loss_ema", last.get("train_loss", last.get("val_loss"))),
                "best_val": best_val,
                "last_val": last_val_row.get("val_loss"),
                "last_val_prose": last_val_row.get("val_loss_prose"),
                "last_val_code": last_val_row.get("val_loss_code"),
                "last_val_synth": last_val_row.get("val_loss_synth"),
                "tok_per_sec": last.get("tok_per_sec"),
                "tflops": last.get("tflops"),
                "vram_peak_mib": last.get("vram_peak_mib"),
                "gpu_temp_c": last.get("gpu_temp_c"),
                "gpu_power_w": last.get("gpu_power_w"),
                "gpu_util_pct": last.get("gpu_util_pct"),
                "gate_lr_mult": cfg.get("gate_lr_mult", 1.0),
                "gate_bias_lr_mult": cfg.get("gate_bias_lr_mult"),
                "created_at": cfg.get("created_at", d.stat().st_mtime),
                "available_metrics": _discover_loss_metrics(metrics),
                "queue_job": queue_by_run.get(run_id),
            }
        )
    out.sort(key=lambda r: (0 if r["status"] == "active" else 1, -float(r["created_at"] or 0)))
    return out


def load_run_payload(runs_dir: Path, run_name: str) -> dict[str, Any] | None:
    root = runs_dir.resolve()
    d = (runs_dir / run_name).resolve()
    if root not in d.parents or not d.exists() or not d.is_dir():
        return None
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8")) if (d / "config.json").exists() else {}
    metrics = read_jsonl(d / "metrics.jsonl")
    evals = read_jsonl(d / "evals.jsonl")
    return {"name": run_name, "config": cfg, "metrics": metrics, "evals": evals}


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
