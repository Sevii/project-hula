"""Local and SSH bridge to `pueue` + remote preflight & metadata helpers."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

REMOTE_PATH_PREFIX = 'export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"'
_TASK_ID_RE = re.compile(r"(?:^|\bid\s+)(\d+)\b")


class PueueError(RuntimeError):
    """Raised when a local or remote pueue/SSH invocation fails."""


def normalize_pueue_status(raw_status: Any) -> dict[str, Any]:
    """Normalize pueue v3 and v4 task status variants into a stable dict.

    Returns:
        {
            "state": "queued" | "running" | "paused" | "stashed" | "locked"
                     | "done" | "failed" | "killed" | "dependency_failed" | "unknown",
            "returncode": int | None,
            "start": str | None,
            "end": str | None,
            "raw": raw_status,
        }
    """
    out: dict[str, Any] = {
        "state": "unknown",
        "returncode": None,
        "start": None,
        "end": None,
        "raw": raw_status,
    }

    if isinstance(raw_status, str):
        key = raw_status.lower()
        mapping = {
            "queued": "queued",
            "running": "running",
            "paused": "paused",
            "stashed": "stashed",
            "locked": "locked",
        }
        out["state"] = mapping.get(key, key)
        return out

    if not isinstance(raw_status, dict) or not raw_status:
        return out

    # pueue serializes enums as single-key dicts like {"Running": {...}} or {"Done": ...}
    variant, body = next(iter(raw_status.items()))
    vlow = variant.lower()

    if isinstance(body, dict):
        out["start"] = body.get("start")
        out["end"] = body.get("end")

    if vlow in ("queued", "running", "paused", "stashed", "locked"):
        out["state"] = vlow
        return out

    if vlow == "done":
        result = body.get("result") if isinstance(body, dict) and "result" in body else body
        if isinstance(result, str):
            rlow = result.lower()
            if rlow == "success":
                out["state"] = "done"
                out["returncode"] = 0
            elif rlow == "killed":
                out["state"] = "killed"
            elif rlow == "dependencyfailed":
                out["state"] = "dependency_failed"
            else:
                out["state"] = "failed"
        elif isinstance(result, dict):
            if "Failed" in result:
                out["state"] = "failed"
                out["returncode"] = int(result["Failed"])
            elif "FailedToSpawn" in result:
                out["state"] = "failed"
                out["error"] = str(result["FailedToSpawn"])
            elif "Success" in result:
                out["state"] = "done"
                out["returncode"] = 0
            else:
                out["state"] = "failed"
        return out

    return out


def normalize_pueue_payload(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize `pueue status --json` into stable groups + sorted task list."""
    groups_raw = raw.get("groups") or {}
    groups: dict[str, dict[str, Any]] = {}
    for gname, gdata in groups_raw.items():
        if isinstance(gdata, dict):
            groups[gname] = {
                "name": gname,
                "status": str(gdata.get("status", "Running")),
                "parallel_tasks": int(gdata.get("parallel_tasks", 1)),
            }

    tasks_raw = raw.get("tasks") or {}
    tasks: list[dict[str, Any]] = []
    for tid_str, tdata in tasks_raw.items():
        if not isinstance(tdata, dict):
            continue
        tid = int(tdata.get("id", tid_str))
        norm = normalize_pueue_status(tdata.get("status"))
        tasks.append(
            {
                "id": tid,
                "label": tdata.get("label") or "",
                "group": tdata.get("group") or "default",
                "command": tdata.get("original_command") or tdata.get("command") or "",
                "path": tdata.get("path") or "",
                "dependencies": [int(d) for d in (tdata.get("dependencies") or [])],
                "state": norm["state"],
                "returncode": norm["returncode"],
                "start": norm["start"] or tdata.get("start"),
                "end": norm["end"] or tdata.get("end"),
                "enqueued_at": tdata.get("enqueued_at"),
                "created_at": tdata.get("created_at"),
            }
        )
    tasks.sort(key=lambda t: t["id"])
    return {"groups": groups, "tasks": tasks}


def parse_pueue_task_id(stdout: str) -> int:
    """Parse task ID printed by `pueue add --print-task-id` (or fallback human output)."""
    text = stdout.strip()
    if text.isdigit():
        return int(text)
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.isdigit():
            return int(line)
        m = _TASK_ID_RE.search(line)
        if m:
            return int(m.group(1))
    raise PueueError(f"Could not parse pueue task ID from output: {stdout!r}")


def extract_pueue_log(raw_json: str, task_id: int, tail: int | None = None) -> str:
    """Extract stdout/stderr text from `pueue log --json <id>` output."""
    data = json.loads(raw_json)
    entry = None
    if isinstance(data, dict):
        entry = data.get(str(task_id)) or data.get(task_id)
        if entry is None and len(data) == 1:
            entry = next(iter(data.values()))
    text = ""
    if isinstance(entry, dict):
        text = str(entry.get("output") or "")
    elif isinstance(entry, str):
        text = entry
    if tail is not None and tail > 0:
        lines = text.splitlines()
        return "\n".join(lines[-tail:])
    return text


_PREFLIGHT_SCRIPT = r"""
import json, os, shutil, subprocess, sys
from pathlib import Path

req = json.loads(sys.stdin.read())
root = Path(req["remote_root"]).expanduser().resolve()

def resolve_path(p):
    pp = Path(p).expanduser()
    return pp if pp.is_absolute() else (root / pp)

missing_paths = []
for p in req.get("requires_paths", []):
    if not resolve_path(p).exists():
        missing_paths.append(p)

existing_artifacts = []
for p in req.get("artifacts", []):
    rp = resolve_path(p)
    if rp.is_file() and rp.stat().st_size > 0:
        existing_artifacts.append(p)

usage = shutil.disk_usage(root if root.exists() else Path.home())
free_gb = round(usage.free / (1024 ** 3), 2)
total_gb = round(usage.total / (1024 ** 3), 2)

def run_ok(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
        return r.returncode == 0, (r.stdout or r.stderr).strip()
    except Exception as exc:
        return False, str(exc)

pueue_ok, pueue_ver = run_ok(["pueue", "--version"])
pueued_ok, _ = run_ok(["pueue", "status", "--json"])
dash_svc_ok, dash_svc_out = run_ok(["systemctl", "--user", "is-active", "hula-dashboard.service"])
dash_port_ok = False
try:
    import socket
    with socket.create_connection(("127.0.0.1", int(req.get("dashboard_port", 8787))), timeout=1.0):
        dash_port_ok = True
except Exception:
    dash_port_ok = False

gpu_ok, gpu_out = run_ok([
    "nvidia-smi",
    "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit",
    "--format=csv,noheader,nounits",
])

venv_python = root / ".venv" / "bin" / "python"

# Also read all existing queue metadata sidecars
meta_dir = root / "runs" / "queue" / "meta"
metas = {}
if meta_dir.is_dir():
    for f in sorted(meta_dir.glob("*.json")):
        try:
            metas[f.stem] = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue

print(json.dumps({
    "remote_root": str(root),
    "remote_root_exists": root.is_dir(),
    "venv_python": str(venv_python),
    "venv_exists": venv_python.is_file(),
    "pueue_installed": pueue_ok,
    "pueue_version": pueue_ver if pueue_ok else None,
    "pueued_running": pueued_ok,
    "dashboard_service": dash_svc_out if dash_svc_ok else "inactive",
    "dashboard_listening": dash_port_ok,
    "disk_free_gb": free_gb,
    "disk_total_gb": total_gb,
    "gpu": gpu_out if gpu_ok else None,
    "missing_paths": missing_paths,
    "existing_artifacts": existing_artifacts,
    "metas": metas,
}))
"""


class PueueClient:
    """Thin client executing `pueue` and metadata operations locally or over SSH."""

    def __init__(
        self,
        *,
        host: str | None = "popos",
        local: bool = False,
        remote_root: str = "~/Projects/hula",
        dashboard_port: int = 8787,
    ) -> None:
        self.local = local or not host or host in ("local", "localhost")
        self.host = None if self.local else host
        self.remote_root = remote_root
        self.dashboard_port = dashboard_port

    def _run_shell(
        self,
        shell_cmd: str,
        *,
        stdin_text: str | None = None,
        timeout: int = 30,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        full_cmd = f"{REMOTE_PATH_PREFIX} && {shell_cmd}"
        if self.local:
            argv = ["bash", "-lc", full_cmd]
        else:
            assert self.host is not None
            argv = [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                self.host,
                full_cmd,
            ]
        proc = subprocess.run(
            argv,
            input=stdin_text,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if check and proc.returncode != 0:
            msg = (proc.stderr or proc.stdout).strip()
            raise PueueError(f"Command failed (rc={proc.returncode}): {msg}")
        return proc

    def status(self) -> dict[str, Any]:
        proc = self._run_shell("pueue status --json")
        return normalize_pueue_payload(json.loads(proc.stdout))

    def add(
        self,
        cmd_str: str,
        *,
        group: str,
        label: str,
        cwd: str,
        after_ids: list[int] | None = None,
        stashed: bool = False,
    ) -> int:
        parts = [
            "pueue",
            "add",
            "--print-task-id",
            "-g",
            shlex.quote(group),
            "-l",
            shlex.quote(label),
            "-w",
            shlex.quote(cwd),
        ]
        if stashed:
            parts.append("--stashed")
        if after_ids:
            parts.append("--after")
            parts.extend(str(int(i)) for i in after_ids)
        parts.append("--")
        parts.append(cmd_str)
        proc = self._run_shell(" ".join(parts))
        return parse_pueue_task_id(proc.stdout)

    def log(self, task_id: int, *, tail: int | None = 200) -> str:
        proc = self._run_shell(f"pueue log --json {int(task_id)}")
        return extract_pueue_log(proc.stdout, int(task_id), tail=tail)

    def follow_log(self, task_id: int) -> int:
        cmd = f"{REMOTE_PATH_PREFIX} && pueue follow {int(task_id)}"
        argv = ["bash", "-lc", cmd] if self.local else ["ssh", "-t", str(self.host), cmd]
        proc = subprocess.run(argv, check=False)
        return proc.returncode

    def pause_group(self, group: str) -> None:
        if group == "all":
            self._run_shell("pueue pause --all")
        else:
            self._run_shell(f"pueue pause -g {shlex.quote(group)}")

    def start_group(self, group: str) -> None:
        if group == "all":
            self._run_shell("pueue start --all")
        else:
            self._run_shell(f"pueue start -g {shlex.quote(group)}")

    def enqueue_task(self, task_id: int) -> None:
        self._run_shell(f"pueue enqueue {int(task_id)}")

    def enqueue_tasks(self, task_ids: list[int]) -> None:
        if not task_ids:
            return
        ids_str = " ".join(str(int(i)) for i in task_ids)
        self._run_shell(f"pueue enqueue {ids_str}")

    def cancel_task(self, task_id: int, *, state: str | None = None) -> str:
        """Kill a running/paused task or remove a queued/stashed/done task."""
        if state in ("running", "paused"):
            self._run_shell(f"pueue kill {int(task_id)}")
            return "killed"
        proc = self._run_shell(f"pueue remove {int(task_id)}", check=False)
        if proc.returncode == 0:
            return "removed"
        # Fallback to kill if state transitioned to running right before remove.
        self._run_shell(f"pueue kill {int(task_id)}")
        return "killed"

    def restart_task(self, task_id: int) -> None:
        self._run_shell(f"pueue restart --in-place {int(task_id)}")

    def clean(self) -> None:
        self._run_shell("pueue clean")

    def preflight(
        self,
        *,
        requires_paths: list[str] | None = None,
        artifacts: list[str] | None = None,
    ) -> dict[str, Any]:
        payload = json.dumps(
            {
                "remote_root": self.remote_root,
                "requires_paths": requires_paths or [],
                "artifacts": artifacts or [],
                "dashboard_port": self.dashboard_port,
            }
        )
        # Send script via python -c and JSON payload on stdin (zero quoting hazards).
        py_bin = sys.executable if self.local else "python3"
        proc = self._run_shell(
            f"{shlex.quote(py_bin)} -c {shlex.quote(_PREFLIGHT_SCRIPT)}",
            stdin_text=payload,
            timeout=20,
        )
        return json.loads(proc.stdout)

    def write_meta(self, job_uid: str, meta: dict[str, Any]) -> str:
        """Atomically write runs/queue/meta/<job_uid>.json on the target host."""
        rel_path = f"runs/queue/meta/{job_uid}.json"
        if self.local:
            root = Path(self.remote_root).expanduser().resolve()
            target = root / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, target)
            return str(target)

        writer = (
            "import os, sys; from pathlib import Path; "
            f"root = Path({self.remote_root!r}).expanduser().resolve(); "
            f"p = root / {rel_path!r}; "
            "p.parent.mkdir(parents=True, exist_ok=True); "
            "tmp = p.with_suffix('.json.tmp'); "
            "tmp.write_text(sys.stdin.read(), encoding='utf-8'); "
            "os.replace(tmp, p); "
            "print(str(p))"
        )
        proc = self._run_shell(
            f"python3 -c {shlex.quote(writer)}",
            stdin_text=json.dumps(meta, indent=2) + "\n",
            timeout=15,
        )
        return proc.stdout.strip()

    def fetch_live_run_summaries(self, run_dirs: list[str]) -> dict[str, dict[str, Any]]:
        """Read latest metrics line & total_steps for linked run_dirs on target host."""
        if not run_dirs:
            return {}
        script = r"""
import json, sys
from pathlib import Path

req = json.loads(sys.stdin.read())
root = Path(req["remote_root"]).expanduser().resolve()
out = {}
for rd in req["run_dirs"]:
    p = Path(rd).expanduser()
    d = p if p.is_absolute() else (root / p)
    if not d.is_dir():
        continue
    cfg = {}
    cfg_p = d / "config.json"
    if cfg_p.is_file():
        try:
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        except Exception:
            pass
    last = {}
    mp = d / "metrics.jsonl"
    if mp.is_file():
        try:
            with mp.open("rb") as fh:
                fh.seek(0, 2)
                size = fh.tell()
                fh.seek(max(0, size - 32768))
                lines = [ln for ln in fh.read().decode("utf-8", errors="ignore").splitlines() if ln.strip()]
                if lines:
                    last = json.loads(lines[-1])
        except Exception:
            pass
    out[rd] = {
        "total_steps": cfg.get("total_steps"),
        "step": last.get("step"),
        "tokens_seen": last.get("tokens_seen"),
        "train_loss": last.get("train_loss_ema", last.get("train_loss")),
        "val_loss": last.get("val_loss"),
        "tok_per_sec": last.get("tok_per_sec"),
        "eta_sec": last.get("eta_sec"),
        "vram_peak_mib": last.get("vram_peak_mib"),
    }
print(json.dumps(out))
"""
        py_bin = sys.executable if self.local else "python3"
        proc = self._run_shell(
            f"{shlex.quote(py_bin)} -c {shlex.quote(script)}",
            stdin_text=json.dumps({"remote_root": self.remote_root, "run_dirs": run_dirs}),
            timeout=15,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {}
        try:
            return json.loads(proc.stdout)
        except Exception:
            return {}
