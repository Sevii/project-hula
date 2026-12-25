"""Sequential, restartable GPU training queue for Project Hula on popos.

Prevents concurrent GPU jobs via a lockfile, skips jobs whose final artifacts
already exist (unless --force), tracks job dependencies so an independent branch
still runs if another fails, and writes per-job logs + a live JSON status ledger.

Examples:
  # Preview the full overnight queue (ProbeLoop-50M Stage 2B + Gecko-50M 1B + control)
  uv run python scripts/train_queue.py --preset overnight --dry-run

  # Run Gecko-50M 10% pilot first (~20 min)
  uv run python scripts/train_queue.py --preset gecko-pilot

  # Run full overnight queue in tmux (survives SSH disconnect)
  tmux new -d -s hula-queue 'cd ~/Projects/hula && uv run python scripts/train_queue.py --preset overnight'
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TD = Path.home() / "Projects" / "trainingdata"
DEFAULT_SHARDS = Path.home() / "Projects" / "hula_shards"


@dataclass
class QueueJob:
    name: str
    cmd: list[str]
    artifact: str
    est_min: float
    depends_on: list[str] = field(default_factory=list)
    requires_paths: list[str] = field(default_factory=list)
    description: str = ""


def _artifact_ready(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _resolve(path_str: str) -> Path:
    p = Path(path_str).expanduser()
    return p if p.is_absolute() else (ROOT / p)


def build_jobs(
    preset: str,
    *,
    td: Path,
    shards_dir: Path = DEFAULT_SHARDS,
    gecko_micro_batch: int,
    gecko_grad_checkpoint: bool,
    include_gecko_ctrl: bool,
) -> list[QueueJob]:
    """Build declarative job lists for supported presets."""
    py = sys.executable

    # --- ProbeLoop-50M remaining run (Stage 2B FLOP-matched ordinary recurrence) ---
    probe_warmstart = "runs/probeloop50/stage1_warmstart/ckpt_final.pt"
    probe_2b_ckpt = "runs/probeloop50/stage2b_ctrl_recurrence/ckpt_final.pt"
    probe_2b_eval_done = "runs/probeloop50/stage2b_ctrl_recurrence/evals.jsonl"
    shards_8k = str(shards_dir / "shards_8k")

    probe_jobs = [
        QueueJob(
            name="probe50_stage2b",
            cmd=[
                py,
                "-m",
                "models.probeloop50.train",
                "--stage",
                "ctrl_recurrence",
                "--init-from",
                probe_warmstart,
                "--data-dir",
                shards_8k,
            ],
            artifact=probe_2b_ckpt,
            est_min=255.0,
            requires_paths=[probe_warmstart, shards_8k],
            description="ProbeLoop-50M Stage 2B: FLOP-matched ordinary recurrence (+201.5M tok, R in {4,6,8})",
        ),
        QueueJob(
            name="probe50_stage2b_eval",
            cmd=[
                py,
                "-m",
                "models.probeloop50.eval",
                "--ckpt",
                probe_2b_ckpt,
                "--data-dir",
                shards_8k,
                "--synth-eval-dir",
                str(td / "probeloop50_synth" / "eval"),
                "--tokenizer",
                str(td / "loop30_tokenizer" / "tokenizer.json"),
                "--round-sweep",
                "1,2,4,6,8",
            ],
            artifact=probe_2b_eval_done,
            est_min=5.0,
            depends_on=["probe50_stage2b"],
            requires_paths=[
                shards_8k,
                str(td / "probeloop50_synth" / "eval"),
                str(td / "loop30_tokenizer" / "tokenizer.json"),
            ],
            description="Evaluate ProbeLoop-50M Stage 2B (val loss, synth EM, pointer grid, round sweep)",
        ),
    ]

    # --- Gecko-50M data prep (idempotent: skips if prontoqa val shard + tokenizer already exist) ---
    gecko_tok = str(td / "gecko50_tokenizer" / "tokenizer.json")
    gecko_shards = str(shards_dir / "shards_16k")
    gecko_ready_marker = str(shards_dir / "shards_16k" / "prontoqa" / "val" / "manifest.json")

    gecko_prep = QueueJob(
        name="gecko50_prepare_data",
        cmd=[
            py,
            "scripts/prepare_gecko50_data.py",
            "--trainingdata-dir",
            str(td),
            "--prontoqa-dir",
            "data/prontoqa/100k_v1/full",
        ],
        artifact=gecko_ready_marker,
        est_min=5.0,
        requires_paths=[
            "data/prontoqa/100k_v1/full/reason.jsonl",
            str(td / "english_prose" / "train"),
            str(td / "lua_corpus"),
        ],
        description="Train 16,384-vocab Gecko-50M tokenizer and pack 5-domain uint16 shards",
    )

    extra_gecko = ["--micro-batch-size", str(gecko_micro_batch)]
    if gecko_grad_checkpoint:
        extra_gecko.append("--grad-checkpoint")

    def _gecko_train_and_eval(stage: str, pilot_scale: float, est_min: float) -> list[QueueJob]:
        if stage == "gecko50":
            run_name = "gecko50_1B" if pilot_scale == 1.0 else f"pilot_gecko50_{round(pilot_scale * 1000)}M"
            passes = ["1", "2", "3"]
        else:
            run_name = "ctrl_nonlooped_1303M" if pilot_scale == 1.0 else f"pilot_ctrl_nonlooped_{round(pilot_scale * 1303)}M"
            passes = ["1"]

        ckpt = f"runs/gecko50/{run_name}/ckpt_final.pt"
        eval_out = f"runs/gecko50/{run_name}/eval_summary.json"
        train_name = f"gecko50_{run_name}"
        eval_name = f"{train_name}_eval"

        return [
            QueueJob(
                name=train_name,
                cmd=[
                    py,
                    "-m",
                    "models.gecko50.train",
                    "--stage",
                    stage,
                    "--pilot-scale",
                    str(pilot_scale),
                    "--run-name",
                    run_name,
                    "--data-dir",
                    gecko_shards,
                    "--tokenizer-path",
                    gecko_tok,
                    *extra_gecko,
                ],
                artifact=ckpt,
                est_min=est_min,
                depends_on=["gecko50_prepare_data"],
                description=f"Train Gecko-50M stage={stage} ({run_name})",
            ),
            QueueJob(
                name=eval_name,
                cmd=[
                    py,
                    "-m",
                    "models.gecko50.eval",
                    "--ckpt",
                    ckpt,
                    "--tokenizer",
                    gecko_tok,
                    "--data-dir",
                    gecko_shards,
                    "--prontoqa-dir",
                    "data/prontoqa/100k_v1/full",
                    "--synth-eval-dir",
                    str(td / "loop30_synth" / "eval"),
                    "--passes",
                    *passes,
                    "--out",
                    eval_out,
                ],
                artifact=eval_out,
                est_min=4.0,
                depends_on=[train_name],
                description=f"Evaluate {run_name} across passes={passes}, 5-domain val, PrOntoQA & synth",
            ),
        ]

    if preset == "gecko-pilot":
        jobs = [gecko_prep, *_gecko_train_and_eval("gecko50", 0.1, est_min=11.0)]
        if include_gecko_ctrl:
            jobs.extend(_gecko_train_and_eval("ctrl_nonlooped", 0.1, est_min=11.0))
        return jobs

    gecko_full = [gecko_prep, *_gecko_train_and_eval("gecko50", 1.0, est_min=105.0)]
    if include_gecko_ctrl:
        gecko_full.extend(_gecko_train_and_eval("ctrl_nonlooped", 1.0, est_min=105.0))

    if preset == "overnight":
        return [*probe_jobs, *gecko_full]
    if preset == "gecko-first":
        return [*gecko_full, *probe_jobs]
    if preset == "gecko-only":
        return gecko_full
    if preset == "probe50-only":
        return probe_jobs
    raise ValueError(f"Unknown preset: {preset!r}")


def _gpu_summary() -> str:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,temperature.gpu,utilization.gpu",
                "--format=csv,noheader",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out
    except (OSError, subprocess.SubprocessError):
        return "no-gpu"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sequential GPU training queue for Project Hula")
    parser.add_argument(
        "--preset",
        default="overnight",
        choices=["overnight", "gecko-first", "gecko-only", "probe50-only", "gecko-pilot"],
        help="Job ordering preset",
    )
    parser.add_argument("--trainingdata-dir", type=Path, default=DEFAULT_TD)
    parser.add_argument("--shards-dir", type=Path, default=DEFAULT_SHARDS)
    parser.add_argument("--gecko-micro-batch", type=int, default=8)
    parser.add_argument("--gecko-grad-checkpoint", action="store_true")
    parser.add_argument("--no-gecko-ctrl", action="store_true", help="Omit FLOP-matched Gecko ctrl_nonlooped run")
    parser.add_argument("--only", type=str, default="", help="Comma-separated subset of job names to run")
    parser.add_argument("--skip", type=str, default="", help="Comma-separated job names to skip")
    parser.add_argument("--force", action="store_true", help="Run jobs even if expected output artifact already exists")
    parser.add_argument("--dry-run", action="store_true", help="Validate plan and prerequisites without running")
    parser.add_argument("--stop-on-error", action="store_true", help="Abort entire queue on first failure")
    args = parser.parse_args(argv)

    jobs = build_jobs(
        args.preset,
        td=args.trainingdata_dir,
        shards_dir=args.shards_dir,
        gecko_micro_batch=args.gecko_micro_batch,
        gecko_grad_checkpoint=args.gecko_grad_checkpoint,
        include_gecko_ctrl=not args.no_gecko_ctrl,
    )

    if args.only:
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        jobs = [j for j in jobs if j.name in wanted]
    if args.skip:
        skipped = {x.strip() for x in args.skip.split(",") if x.strip()}
        jobs = [j for j in jobs if j.name not in skipped]

    if not jobs:
        print("No jobs selected.")
        return 1

    print(f"=== Hula Training Queue (preset={args.preset}, gpu={_gpu_summary()}) ===")
    total_est = 0.0
    missing_prereqs: list[str] = []
    for idx, j in enumerate(jobs, 1):
        art = _resolve(j.artifact)
        already_done = _artifact_ready(art) and not args.force
        action = "SKIP (artifact exists)" if already_done else f"RUN (~{j.est_min:.0f} min)"
        if not already_done:
            total_est += j.est_min
            for req in j.requires_paths:
                if not _resolve(req).exists():
                    missing_prereqs.append(f"{j.name}: missing {req}")
        deps = f" [after {', '.join(j.depends_on)}]" if j.depends_on else ""
        print(f"  {idx}. {j.name:28s} {action:24s}{deps}")
        print(f"     {j.description}")
        print(f"     artifact: {j.artifact}")
        if args.dry_run:
            print(f"     cmd: {' '.join(j.cmd)}")

    print(f"\nEstimated active GPU/CPU runtime: ~{total_est / 60.0:.2f} hours ({total_est:.0f} min)")
    if missing_prereqs:
        print("\n[WARNING] Missing prerequisites:")
        for m in missing_prereqs:
            print(f"  - {m}")

    if args.dry_run:
        return 1 if missing_prereqs else 0

    if missing_prereqs:
        print("Aborting due to missing prerequisites.", file=sys.stderr)
        return 1

    lock_path = ROOT / "runs" / ".gpu_queue.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_fh = lock_path.open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"ERROR: Another training queue holds {lock_path}. Refusing concurrent GPU launch.", file=sys.stderr)
        return 2
    lock_fh.write(f"pid={os.getpid()} started={datetime.now().isoformat()}\n")
    lock_fh.flush()

    qid = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{args.preset}"
    log_dir = ROOT / "runs" / "queue_logs" / qid
    log_dir.mkdir(parents=True, exist_ok=True)
    status_path = log_dir / "status.json"

    ledger: dict[str, Any] = {
        "queue_id": qid,
        "preset": args.preset,
        "started_at": datetime.now().isoformat(),
        "gpu": _gpu_summary(),
        "jobs": [
            {"name": j.name, "status": "pending", "artifact": j.artifact, "depends_on": j.depends_on}
            for j in jobs
        ],
    }

    def _flush_status() -> None:
        status_path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")

    _flush_status()
    failed: set[str] = set()

    try:
        for idx, j in enumerate(jobs):
            entry = ledger["jobs"][idx]
            art = _resolve(j.artifact)

            blocked_by = [d for d in j.depends_on if d in failed]
            if blocked_by:
                entry["status"] = "skipped_dependency_failed"
                entry["blocked_by"] = blocked_by
                failed.add(j.name)
                print(f"\n[{idx + 1}/{len(jobs)}] SKIP {j.name} (dependency failed: {blocked_by})", flush=True)
                _flush_status()
                continue

            if _artifact_ready(art) and not args.force:
                entry["status"] = "skipped_exists"
                print(f"\n[{idx + 1}/{len(jobs)}] SKIP {j.name} (artifact exists: {j.artifact})", flush=True)
                _flush_status()
                continue

            log_file = log_dir / f"{idx + 1:02d}_{j.name}.log"
            entry["status"] = "running"
            entry["started_at"] = datetime.now().isoformat()
            entry["log"] = str(log_file)
            entry["gpu_before"] = _gpu_summary()
            _flush_status()

            print(f"\n[{idx + 1}/{len(jobs)}] START {j.name} -> {log_file}", flush=True)
            t0 = time.perf_counter()
            job_env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUNBUFFERED": "1"}
            with log_file.open("w", encoding="utf-8") as fh:
                fh.write(f"# job: {j.name}\n# cmd: {' '.join(j.cmd)}\n# started: {entry['started_at']}\n\n")
                fh.flush()
                proc = subprocess.run(j.cmd, cwd=ROOT, env=job_env, stdout=fh, stderr=subprocess.STDOUT, check=False)

            elapsed_s = time.perf_counter() - t0
            entry["elapsed_s"] = round(elapsed_s, 1)
            entry["returncode"] = proc.returncode
            entry["finished_at"] = datetime.now().isoformat()
            entry["gpu_after"] = _gpu_summary()

            if proc.returncode == 0 and _artifact_ready(art):
                entry["status"] = "done"
                print(f"[{idx + 1}/{len(jobs)}] DONE {j.name} in {elapsed_s / 60.0:.1f} min", flush=True)
            else:
                entry["status"] = "failed"
                failed.add(j.name)
                print(
                    f"[{idx + 1}/{len(jobs)}] FAILED {j.name} (rc={proc.returncode}, artifact_exists={art.exists()}) "
                    f"after {elapsed_s / 60.0:.1f} min — see {log_file}",
                    flush=True,
                )
                _flush_status()
                if args.stop_on_error:
                    break
            _flush_status()
    finally:
        ledger["finished_at"] = datetime.now().isoformat()
        ledger["failed_jobs"] = sorted(failed)
        _flush_status()
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        lock_fh.close()

    print(f"\nQueue complete. Status ledger: {status_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
