"""Remote job wrapper executed by `pueue` on `popos`.

Handles:
  - Sleep inhibition (`systemd-inhibit --what=sleep`) so Pop!_OS never suspends mid-run
  - GPU lockfile guard (`runs/.gpu_queue.lock`) for `gpu` group jobs
  - Runtime artifact idempotency (skip if expected artifact already exists unless --force)
  - Post-run artifact verification (fail job if rc==0 but expected artifact is missing/empty)
  - Atomic metadata sidecar updates (`runs/queue/meta/<job_uid>.json`) for Dashboard & CLI
  - Clean signal forwarding (SIGTERM/SIGINT) to child process group
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from shared.provenance import append_registry_entry, git_info, sha256_file


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _artifact_ready(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _resolve_path(path_str: str, base_dir: Path) -> Path:
    p = Path(path_str).expanduser()
    return p if p.is_absolute() else (base_dir / p)


def _gpu_summary() -> str | None:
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
        return out or None
    except Exception:
        return None


def _build_exec_cmd(cmd: list[str], *, job_name: str, use_inhibit: bool = True) -> list[str]:
    resolved = list(cmd)
    if resolved and resolved[0] in ("python", "python3"):
        resolved[0] = sys.executable

    if use_inhibit and sys.platform == "linux" and shutil.which("systemd-inhibit"):
        return [
            "systemd-inhibit",
            "--what=sleep",
            "--who=hula-q",
            f"--why=Hula job {job_name}",
            "--",
            *resolved,
        ]
    return resolved


def run_job(meta_path: Path, *, force: bool = False, use_inhibit: bool = True) -> int:
    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    job_name = str(meta.get("name", meta_path.stem))
    group = str(meta.get("group", "gpu"))
    cwd = Path(meta.get("cwd") or os.getcwd()).expanduser().resolve()
    artifact_str = meta.get("artifact")
    artifact_path = _resolve_path(str(artifact_str), cwd) if artifact_str else None
    force_run = force or bool(meta.get("force", False))

    if artifact_path is not None and _artifact_ready(artifact_path) and not force_run:
        meta["status"] = "skipped_exists"
        meta["returncode"] = 0
        meta["started_at"] = _now_iso()
        meta["finished_at"] = meta["started_at"]
        meta["elapsed_s"] = 0.0
        _atomic_write_json(meta_path, meta)
        print(f"[hula-q] SKIP {job_name}: artifact already exists ({artifact_path})", flush=True)
        return 0

    lock_fh = None
    if group == "gpu":
        # Shared lock lives in `runs/` (symlinked to ~/Projects/hula/runs in snapshots).
        lock_path = cwd / "runs" / ".gpu_queue.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_fh = lock_path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"[hula-q] Waiting for GPU lock {lock_path}...", flush=True)
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        lock_fh.seek(0)
        lock_fh.truncate()
        lock_fh.write(f"pid={os.getpid()} job={job_name} started={_now_iso()}\n")
        lock_fh.flush()

    t0 = time.perf_counter()
    meta["status"] = "running"
    meta["pid"] = os.getpid()
    meta["started_at"] = _now_iso()
    meta["gpu_before"] = _gpu_summary()
    _atomic_write_json(meta_path, meta)

    exec_cmd = _build_exec_cmd(list(meta["cmd"]), job_name=job_name, use_inhibit=use_inhibit)
    path_parts = [str(Path(sys.executable).parent)]
    cuda_home = Path(os.environ.get("CUDA_HOME") or "/usr/local/cuda-13.2")
    if cuda_home.is_dir():
        path_parts.append(str(cuda_home / "bin"))
    if os.environ.get("PATH"):
        path_parts.append(os.environ["PATH"])
    job_env = {
        **os.environ,
        "PATH": os.pathsep.join(path_parts),
        **({"CUDA_HOME": str(cuda_home)} if cuda_home.is_dir() else {}),
        "PYTHONPATH": str(cwd),
        "PYTHONUNBUFFERED": "1",
        **({"HULA_QUEUE_BATCH_ID": str(meta["batch_id"])} if meta.get("batch_id") else {}),
        **({"HULA_QUEUE_JOB_UID": str(meta["job_uid"])} if meta.get("job_uid") else {}),
        **{str(k): str(v) for k, v in (meta.get("env") or {}).items()},
    }

    print(f"[hula-q] START {job_name} (group={group}, cwd={cwd})", flush=True)
    print(f"[hula-q] CMD: {' '.join(exec_cmd)}", flush=True)

    child: subprocess.Popen[Any] | None = None
    terminated_by_signal = False

    def _forward_signal(signum: int, _frame: Any) -> None:
        nonlocal terminated_by_signal
        terminated_by_signal = True
        if child is not None and child.poll() is None:
            try:
                os.killpg(child.pid, signum)
            except ProcessLookupError:
                pass

    prev_sigterm = signal.signal(signal.SIGTERM, _forward_signal)
    prev_sigint = signal.signal(signal.SIGINT, _forward_signal)

    rc = 1
    try:
        child = subprocess.Popen(
            exec_cmd,
            cwd=str(cwd),
            env=job_env,
            start_new_session=True,
        )
        rc = child.wait()
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)
        elapsed_s = round(time.perf_counter() - t0, 2)
        meta["elapsed_s"] = elapsed_s
        meta["finished_at"] = _now_iso()
        meta["gpu_after"] = _gpu_summary()
        meta["returncode"] = rc

        if terminated_by_signal:
            meta["status"] = "killed"
        elif rc == 0:
            if artifact_path is not None and not _artifact_ready(artifact_path):
                meta["status"] = "failed_missing_artifact"
                meta["returncode"] = 2
                rc = 2
                print(
                    f"[hula-q] FAILED {job_name}: command exited 0 but expected artifact is missing/empty: {artifact_path}",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                meta["status"] = "done"
                if artifact_path is not None:
                    try:
                        art_sha = sha256_file(artifact_path)
                        meta["artifact_sha256"] = art_sha
                        git = git_info(str(cwd))
                        append_registry_entry(
                            cwd / "runs" / "registry.jsonl",
                            {
                                "finished_at": meta["finished_at"],
                                "job_uid": meta.get("job_uid"),
                                "batch_id": meta.get("batch_id"),
                                "name": job_name,
                                "group": group,
                                "cwd": str(cwd),
                                "run_dir": meta.get("run_dir"),
                                "artifact": str(artifact_str),
                                "artifact_sha256": art_sha,
                                "elapsed_s": elapsed_s,
                                "git_sha": git["git_sha"],
                            },
                        )
                    except (OSError, ValueError, TypeError) as exc:
                        print(f"[hula-q] WARN registry update skipped for {job_name}: {exc}", file=sys.stderr, flush=True)
                print(f"[hula-q] DONE {job_name} in {elapsed_s / 60.0:.2f} min", flush=True)
        else:
            meta["status"] = "failed"
            print(f"[hula-q] FAILED {job_name} (rc={rc}) after {elapsed_s / 60.0:.2f} min", file=sys.stderr, flush=True)

        _atomic_write_json(meta_path, meta)
        if lock_fh is not None:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            finally:
                lock_fh.close()

    return rc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Project Hula pueue job runner wrapper")
    parser.add_argument("--meta", type=Path, required=True, help="Path to job metadata JSON sidecar")
    parser.add_argument("--force", action="store_true", help="Ignore existing artifact and re-run")
    parser.add_argument("--no-inhibit", action="store_true", help="Disable systemd-inhibit wrapper")
    args = parser.parse_args(argv)
    return run_job(args.meta, force=args.force, use_inhibit=not args.no_inhibit)


if __name__ == "__main__":
    raise SystemExit(main())
