"""Queue status, log retrieval, and safe control actions over local `pueue`."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable

from shared.dashboard.runs_api import list_runs, queue_run_info
from shared.queue.manifest import ALLOWED_GROUPS
from shared.queue.pueue_client import extract_pueue_log, normalize_pueue_payload

PueueRunner = Callable[[list[str]], tuple[int, str, str]]
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _default_pueue_runner(args: list[str]) -> tuple[int, str, str]:
    pueue_bin = shutil.which("pueue")
    if not pueue_bin:
        cand = Path.home() / ".local" / "bin" / "pueue"
        if cand.exists():
            pueue_bin = str(cand)
        else:
            cand_cargo = Path.home() / ".cargo" / "bin" / "pueue"
            pueue_bin = str(cand_cargo) if cand_cargo.exists() else "pueue"
    try:
        proc = subprocess.run([pueue_bin, *args], capture_output=True, text=True, timeout=5, check=False)
        return proc.returncode, proc.stdout, proc.stderr
    except FileNotFoundError:
        return 127, "", "pueue binary not found"
    except Exception as exc:
        return 1, "", str(exc)


def _load_meta_by_pueue_id(runs_dir: Path) -> dict[int, dict[str, Any]]:
    meta_dir = runs_dir / "queue" / "meta"
    if not meta_dir.is_dir():
        return {}
    out: dict[int, dict[str, Any]] = {}
    for f in sorted(meta_dir.glob("*.json")):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        pid = data.get("pueue_id")
        if pid is not None:
            out[int(pid)] = data
    return out


def get_queue_status(
    runs_dir: Path,
    *,
    pueue_runner: PueueRunner | None = None,
) -> dict[str, Any]:
    runner = pueue_runner or _default_pueue_runner
    rc, stdout, stderr = runner(["status", "--json"])
    if rc != 0:
        return {
            "available": False,
            "error": (stderr or stdout).strip() or "pueued is not running",
            "groups": {},
            "tasks": [],
            "summary": {
                "running": 0,
                "queued": 0,
                "stashed": 0,
                "failed": 0,
                "done": 0,
                "remaining_est_min": 0.0,
            },
        }

    try:
        raw = json.loads(stdout)
    except Exception as exc:
        return {
            "available": False,
            "error": f"Failed to parse pueue JSON: {exc}",
            "groups": {},
            "tasks": [],
            "summary": {"running": 0, "queued": 0, "stashed": 0, "failed": 0, "done": 0, "remaining_est_min": 0.0},
        }

    norm = normalize_pueue_payload(raw)
    meta_by_id = _load_meta_by_pueue_id(runs_dir)
    runs_by_id = {r["name"]: r for r in list_runs(runs_dir)}

    enriched: list[dict[str, Any]] = []
    counts = {"running": 0, "queued": 0, "stashed": 0, "paused": 0, "failed": 0, "done": 0}
    remaining_est_min = 0.0

    for t in norm["tasks"]:
        tid = t["id"]
        m = meta_by_id.get(tid, {})
        run_id, method = queue_run_info(m, t["command"])
        live_run = runs_by_id.get(run_id) if run_id else None
        # Evaluation jobs may point to the very same directory as the training job.
        if live_run and not method and live_run["queue_job"] and live_run["queue_job"]["method"]:
            live_run = None
        est_min = float(m.get("est_min") or 0.0)

        state = t["state"]
        if state == "done" and m.get("status") == "skipped_exists":
            state = "skipped_exists"
        elif state == "failed" and m.get("status") == "failed_missing_artifact":
            state = "failed_missing_artifact"

        if state == "running":
            counts["running"] += 1
            if live_run and live_run.get("eta_sec") is not None:
                remaining_est_min += float(live_run["eta_sec"]) / 60.0
            else:
                remaining_est_min += est_min
        elif state == "queued":
            counts["queued"] += 1
            remaining_est_min += est_min
        elif state == "stashed":
            counts["stashed"] += 1
        elif state == "paused":
            counts["paused"] += 1
        elif state in ("done", "skipped_exists"):
            counts["done"] += 1
        elif state in ("failed", "failed_missing_artifact", "killed", "dependency_failed"):
            counts["failed"] += 1

        enriched.append(
            {
                "id": tid,
                "name": m.get("name") or t.get("label") or f"task_{tid}",
                "description": m.get("description") or "",
                "batch_id": m.get("batch_id"),
                "group": t["group"],
                "state": state,
                "returncode": t["returncode"],
                "dependencies": t["dependencies"],
                "depends_on": m.get("depends_on") or [],
                "submitted_by": m.get("submitted_by") or "unknown",
                "submitted_at": m.get("submitted_at") or t.get("created_at"),
                "started_at": m.get("started_at") or t.get("start"),
                "finished_at": m.get("finished_at") or t.get("end"),
                "elapsed_s": m.get("elapsed_s"),
                "est_min": est_min,
                "run_id": run_id,
                "method": method,
                "artifact": m.get("artifact"),
                "git_rev": m.get("git_rev"),
                "sync_mode": m.get("sync_mode"),
                "command": " ".join(m["cmd"]) if isinstance(m.get("cmd"), list) else t["command"],
                "live_run": (
                    {
                        "name": live_run["name"],
                        "status": live_run["status"],
                        "last_step": live_run["last_step"],
                        "total_steps": live_run["total_steps"],
                        "last_loss": live_run["last_loss"],
                        "reward_mean": live_run["reward_mean"],
                        "pass_rate": live_run["pass_rate"],
                        "last_val": live_run["last_val"],
                        "tok_per_sec": live_run["tok_per_sec"],
                        "eta_sec": live_run["eta_sec"],
                    }
                    if live_run
                    else None
                ),
            }
        )

    # Newest/active first makes overnight inspection effortless.
    priority = {"running": 0, "paused": 1, "queued": 2, "stashed": 3, "failed": 4, "failed_missing_artifact": 4}
    enriched.sort(key=lambda x: (priority.get(x["state"], 5), -x["id"]))

    return {
        "available": True,
        "error": None,
        "groups": norm["groups"],
        "tasks": enriched,
        "summary": {
            **counts,
            "remaining_est_min": round(remaining_est_min, 1),
        },
    }


def get_queue_log(
    task_id: int,
    *,
    tail: int = 250,
    pueue_runner: PueueRunner | None = None,
) -> dict[str, Any]:
    if task_id < 0:
        return {"ok": False, "error": "Invalid task_id"}
    runner = pueue_runner or _default_pueue_runner
    rc, stdout, stderr = runner(["log", "--json", str(int(task_id))])
    if rc != 0:
        return {"ok": False, "pueue_id": task_id, "error": (stderr or stdout).strip() or "Failed to read log"}
    try:
        text = extract_pueue_log(stdout, int(task_id), tail=tail)
        clean_text = _ANSI_RE.sub("", text)
        return {"ok": True, "pueue_id": task_id, "tail": tail, "output": clean_text}
    except Exception as exc:
        return {"ok": False, "pueue_id": task_id, "error": str(exc)}


def perform_queue_action(
    action: str,
    payload: dict[str, Any],
    *,
    pueue_runner: PueueRunner | None = None,
) -> tuple[int, dict[str, Any]]:
    """Execute a whitelisted queue control action with strict input validation."""
    runner = pueue_runner or _default_pueue_runner

    if action in ("pause", "resume"):
        group = str(payload.get("group", "")).strip()
        if action == "resume" and payload.get("id") is not None:
            try:
                tid = int(payload["id"])
                if tid < 0:
                    raise ValueError
            except Exception:
                return 400, {"ok": False, "error": "Invalid integer task id"}
            rc, out, err = runner(["enqueue", str(tid)])
            return (200 if rc == 0 else 500), {
                "ok": rc == 0,
                "action": "enqueue",
                "id": tid,
                "message": (out or err).strip(),
            }
        if group not in (*ALLOWED_GROUPS, "all"):
            return 400, {"ok": False, "error": f"Invalid group {group!r}; expected gpu, cpu, or all"}
        cmd = [action if action == "pause" else "start"]
        if group == "all":
            cmd.append("--all")
        else:
            cmd.extend(["-g", group])
        rc, out, err = runner(cmd)
        return (200 if rc == 0 else 500), {
            "ok": rc == 0,
            "action": action,
            "group": group,
            "message": (out or err).strip(),
        }

    if action == "cancel":
        try:
            tid = int(payload["id"])
            if tid < 0:
                raise ValueError
        except Exception:
            return 400, {"ok": False, "error": "Missing or invalid integer task id"}
        state = str(payload.get("state", "")).lower()
        if state in ("running", "paused"):
            rc, out, err = runner(["kill", str(tid)])
            verb = "killed"
        else:
            rc, out, err = runner(["remove", str(tid)])
            verb = "removed"
            if rc != 0:
                rc, out, err = runner(["kill", str(tid)])
                verb = "killed"
        return (200 if rc == 0 else 500), {
            "ok": rc == 0,
            "action": verb,
            "id": tid,
            "message": (out or err).strip(),
        }

    if action == "restart":
        try:
            tid = int(payload["id"])
            if tid < 0:
                raise ValueError
        except Exception:
            return 400, {"ok": False, "error": "Missing or invalid integer task id"}
        rc, out, err = runner(["restart", "--in-place", str(tid)])
        return (200 if rc == 0 else 500), {
            "ok": rc == 0,
            "action": "restart",
            "id": tid,
            "message": (out or err).strip(),
        }

    if action == "clean":
        rc, out, err = runner(["clean"])
        return (200 if rc == 0 else 500), {
            "ok": rc == 0,
            "action": "clean",
            "message": (out or err).strip(),
        }

    return 404, {"ok": False, "error": f"Unknown queue action: {action}"}
