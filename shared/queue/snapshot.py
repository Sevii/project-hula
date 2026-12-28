"""Fast hardlinked workspace snapshots on `popos` so live edits never disturb queued jobs."""

from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path
from typing import Any

RSYNC_EXCLUDES: tuple[str, ...] = (
    ".git/",
    ".venv/",
    "target/",
    "runs/",
    "data/",
    "output/",
    "outputs/",
    "uv.lock",
    "Cargo.lock",
    "__pycache__/",
    ".pytest_cache/",
    ".ruff_cache/",
    "secrets.env",
    ".env*",
    ".DS_Store",
    "data_build/out/",
    "data_build/out_lua/",
    "maze_loop_fuel/outputs/",
)


def git_revision_info(repo_root: Path) -> dict[str, Any]:
    """Capture current git short SHA, branch, and dirty flag for job provenance."""
    info: dict[str, Any] = {"git_rev": None, "git_branch": None, "git_dirty": None}
    try:
        rev = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=repo_root, text=True, stderr=subprocess.DEVNULL, timeout=5
        ).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root, text=True, stderr=subprocess.DEVNULL, timeout=5
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo_root, text=True, stderr=subprocess.DEVNULL, timeout=5
        ).strip()
        info["git_rev"] = rev
        info["git_branch"] = branch
        info["git_dirty"] = bool(status)
    except Exception:
        pass
    return info


def build_snapshot_rsync_cmd(
    local_root: Path,
    *,
    host: str | None,
    staging_dir: str,
    local: bool = False,
) -> list[str]:
    """Build the rsync command targeting `~/Projects/hula_snapshots/.latest/`."""
    cmd = ["rsync", "-a", "--delete"]
    for pat in RSYNC_EXCLUDES:
        cmd.extend(["--exclude", pat])
    src = str(local_root.resolve()) + "/"
    dst = f"{staging_dir}/" if local else f"{host}:{staging_dir}/"
    cmd.extend([src, dst])
    return cmd


def create_snapshot(
    local_root: Path,
    batch_id: str,
    *,
    host: str | None = "popos",
    remote_root: str = "~/Projects/hula",
    snapshots_root: str = "~/Projects/hula_snapshots",
    local: bool = False,
) -> dict[str, Any]:
    """Sync source code into `.latest/` and hardlink-clone an immutable batch snapshot.

    Heavy/persistent directories (`runs`, `data`, `.venv`, `target`, `secrets.env`)
    are symlinked to `remote_root` so checkpoints, telemetry, and the shared venv stay unified.
    """
    staging_dir = f"{snapshots_root.rstrip('/')}/.latest"
    snap_dir = f"{snapshots_root.rstrip('/')}/{batch_id}"

    # 1. Ensure staging parent exists on target
    prep_cmd = f"mkdir -p {staging_dir}"
    if local:
        subprocess.run(["bash", "-lc", prep_cmd], check=True)
    else:
        subprocess.run(["ssh", "-o", "BatchMode=yes", str(host), prep_cmd], check=True)

    # 2. Rsync workspace into .latest (never touches ~/Projects/hula live checkout!)
    rsync_cmd = build_snapshot_rsync_cmd(local_root, host=host, staging_dir=staging_dir, local=local)
    subprocess.run(rsync_cmd, check=True)

    # 3. Hardlink clone .latest -> <batch_id> and symlink shared dirs
    link_script = f"""
set -euo pipefail
SNAP_ROOT={snapshots_root}
REMOTE_ROOT={remote_root}
SNAP_DIR="$SNAP_ROOT/{batch_id}"
LATEST_DIR="$SNAP_ROOT/.latest"

rm -rf "$SNAP_DIR"
cp -al "$LATEST_DIR" "$SNAP_DIR"

for shared_item in runs data .venv target secrets.env; do
  if [ -e "$REMOTE_ROOT/$shared_item" ]; then
    rm -rf "$SNAP_DIR/$shared_item"
    ln -s "$REMOTE_ROOT/$shared_item" "$SNAP_DIR/$shared_item"
  fi
done

echo "$SNAP_DIR"
"""
    if local:
        out = subprocess.check_output(["bash", "-lc", link_script], text=True).strip()
    else:
        out = subprocess.check_output(
            ["ssh", "-o", "BatchMode=yes", str(host), "bash", "-s"],
            input=link_script,
            text=True,
        ).strip()

    prov = git_revision_info(local_root)
    return {
        "snapshot_dir": out or snap_dir,
        **prov,
    }


def sync_live(local_root: Path) -> None:
    """Invoke existing `scripts/sync_to_popos.sh` for explicit `--sync-live` runs."""
    script = local_root / "scripts" / "sync_to_popos.sh"
    if not script.is_file():
        raise FileNotFoundError(f"Sync script not found: {script}")
    subprocess.run(["bash", str(script)], cwd=local_root, check=True)


def gc_snapshots(
    *,
    host: str | None = "popos",
    snapshots_root: str = "~/Projects/hula_snapshots",
    active_paths: set[str],
    keep_days: int = 7,
    dry_run: bool = False,
    local: bool = False,
) -> dict[str, Any]:
    """Prune snapshots older than `keep_days` that are not referenced by any active task."""
    script = r"""
import json, shutil, sys, time
from pathlib import Path

req = json.loads(sys.stdin.read())
snap_root = Path(req["snapshots_root"]).expanduser().resolve()
active = {str(Path(p).expanduser().resolve()) for p in req["active_paths"] if p}
cutoff = time.time() - float(req["keep_days"]) * 86400.0
dry_run = bool(req["dry_run"])

removed = []
kept = []
if snap_root.is_dir():
    for d in sorted(snap_root.iterdir()):
        if not d.is_dir() or d.name.startswith("."):
            continue
        rpath = str(d.resolve())
        mtime = d.stat().st_mtime
        if rpath in active:
            kept.append({"path": rpath, "reason": "active_task"})
            continue
        if mtime >= cutoff:
            kept.append({"path": rpath, "reason": "recent"})
            continue
        if not dry_run:
            shutil.rmtree(d, ignore_errors=True)
        removed.append(rpath)

print(json.dumps({"removed": removed, "kept": kept, "dry_run": dry_run}))
"""
    payload = json.dumps(
        {
            "snapshots_root": snapshots_root,
            "active_paths": sorted(active_paths),
            "keep_days": keep_days,
            "dry_run": dry_run,
        }
    )
    if local:
        proc = subprocess.run(
            ["python3", "-c", script], input=payload, capture_output=True, text=True, check=True
        )
    else:
        proc = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", str(host), f"python3 -c {shlex.quote(script)}"],
            input=payload,
            capture_output=True,
            text=True,
            check=True,
        )
    return json.loads(proc.stdout)
