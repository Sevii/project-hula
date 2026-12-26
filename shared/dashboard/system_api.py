"""Live host telemetry (GPU, CPU, RAM, NVMe disk, pueued health) for the Dashboard."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import time
from pathlib import Path
from typing import Any


def _sample_gpu() -> dict[str, Any] | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        if not out:
            return None
        first = out.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        if len(parts) < 7:
            return None

        def _f(val: str) -> float | None:
            try:
                return float(val)
            except Exception:
                return None

        return {
            "name": parts[0],
            "vram_used_mib": _f(parts[1]),
            "vram_total_mib": _f(parts[2]),
            "util_pct": _f(parts[3]),
            "temp_c": _f(parts[4]),
            "power_w": _f(parts[5]),
            "power_limit_w": _f(parts[6]),
        }
    except Exception:
        return None


def _sample_memory() -> dict[str, float | None]:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        vals: dict[str, float] = {}
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if ":" not in line:
                    continue
                k, rest = line.split(":", 1)
                toks = rest.strip().split()
                if toks and toks[0].isdigit():
                    vals[k] = float(toks[0]) / (1024.0 * 1024.0)  # kB -> GiB
            total = vals.get("MemTotal")
            avail = vals.get("MemAvailable", vals.get("MemFree"))
            if total is not None and avail is not None:
                return {
                    "used_gib": round(max(0.0, total - avail), 2),
                    "total_gib": round(total, 2),
                }
        except Exception:
            pass
    return {"used_gib": None, "total_gib": None}


def _sample_disk(runs_dir: Path) -> dict[str, float]:
    target = runs_dir if runs_dir.exists() else Path.home()
    usage = shutil.disk_usage(target)
    return {
        "free_gb": round(usage.free / (1024**3), 1),
        "total_gb": round(usage.total / (1024**3), 1),
        "used_pct": round(100.0 * usage.used / max(1, usage.total), 1),
    }


def _check_pueued() -> bool:
    pueue_bin = shutil.which("pueue") or str(Path.home() / ".local" / "bin" / "pueue")
    if not Path(pueue_bin).exists():
        return False
    try:
        r = subprocess.run([pueue_bin, "status", "--json"], capture_output=True, timeout=2, check=False)
        return r.returncode == 0
    except Exception:
        return False


def get_system_status(runs_dir: Path) -> dict[str, Any]:
    load1, load5, load15 = (0.0, 0.0, 0.0)
    try:
        load1, load5, load15 = os.getloadavg()
    except OSError:
        pass
    return {
        "ts": time.time(),
        "hostname": socket.gethostname(),
        "cpu_count": os.cpu_count() or 1,
        "load_avg": [round(load1, 2), round(load5, 2), round(load15, 2)],
        "memory": _sample_memory(),
        "disk": _sample_disk(runs_dir),
        "gpu": _sample_gpu(),
        "pueued_running": _check_pueued(),
    }
