"""Agent- and human-friendly CLI for Project Hula's `pueue`-backed job queue (`hula-q`).

Examples:
  uv run hula-q doctor --json
  uv run hula-q status
  uv run hula-q submit queues/examples/smoke_test.yaml --dry-run --json
  uv run hula-q submit queues/examples/smoke_test.yaml --json
  uv run hula-q add --name quick_check --group cpu -- python -m pytest -q tests/test_queue.py
  uv run hula-q logs 12 --tail 100
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from shared.queue.manifest import (
    ALLOWED_GROUPS,
    BatchManifest,
    ManifestError,
    build_single_job_manifest,
    load_manifest,
    parse_external_dep,
)
from shared.queue.pueue_client import PueueClient, PueueError
from shared.queue.snapshot import create_snapshot, gc_snapshots, git_revision_info, sync_live

REPO_ROOT = Path(__file__).resolve().parents[2]
IN_FLIGHT_STATES = {"queued", "running", "paused", "stashed", "locked"}


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _emit(payload: Any, *, as_json: bool, text_fn=None) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
    elif text_fn is not None:
        text_fn(payload)
    else:
        print(json.dumps(payload, indent=2))


def _default_host() -> str:
    return os.environ.get("HULA_QUEUE_HOST", "popos")


def _default_submitted_by() -> str:
    return os.environ.get("HULA_SUBMITTED_BY", "human")


def _make_client(args: argparse.Namespace) -> PueueClient:
    local = bool(getattr(args, "local", False)) or os.environ.get("HULA_QUEUE_LOCAL") == "1"
    host = None if local else getattr(args, "host", _default_host())
    remote_root = getattr(args, "remote_root", os.environ.get("HULA_REMOTE_ROOT", "~/Projects/hula"))
    return PueueClient(host=host, local=local, remote_root=remote_root)


def _index_metas_by_pueue_id(metas: dict[str, dict[str, Any]]) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for m in metas.values():
        pid = m.get("pueue_id")
        if pid is not None:
            out[int(pid)] = m
    return out


def _resolve_task_ref(ref: str, tasks: list[dict[str, Any]], meta_by_id: dict[int, dict[str, Any]]) -> int:
    if ref.isdigit():
        return int(ref)
    # Match most recent task with matching label or metadata job name
    for t in reversed(tasks):
        m = meta_by_id.get(t["id"], {})
        if t.get("label") == ref or m.get("name") == ref:
            return int(t["id"])
    raise PueueError(f"No task found matching ID or name {ref!r}.")


def _check_duplicate_inflight_artifacts(
    manifest: BatchManifest,
    tasks: list[dict[str, Any]],
    meta_by_id: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    active_artifacts: dict[str, dict[str, Any]] = {}
    for t in tasks:
        if t["state"] not in IN_FLIGHT_STATES:
            continue
        m = meta_by_id.get(t["id"])
        if m and m.get("artifact"):
            active_artifacts[str(m["artifact"])] = {"pueue_id": t["id"], "name": m.get("name"), "state": t["state"]}
    conflicts = []
    for j in manifest.jobs:
        if j.artifact and j.artifact in active_artifacts:
            conflicts.append({"job": j.name, "artifact": j.artifact, "existing": active_artifacts[j.artifact]})
    return conflicts


def _submit_manifest(
    manifest: BatchManifest,
    client: PueueClient,
    *,
    dry_run: bool,
    force: bool,
    paused: bool,
    sync_mode: str,
    submitted_by: str,
    as_json: bool,
) -> int:
    all_requires = sorted({p for j in manifest.jobs for p in j.requires_paths})
    all_artifacts = sorted({j.artifact for j in manifest.jobs if j.artifact})

    pre = client.preflight(requires_paths=all_requires, artifacts=all_artifacts)
    errors: list[str] = []
    warnings: list[str] = []

    if not pre.get("pueued_running"):
        errors.append("pueued is not running on target host (run scripts/setup_popos_queue.sh).")
    if not pre.get("venv_exists"):
        errors.append(f"Python venv missing at {pre.get('venv_python')}.")
    if pre.get("disk_free_gb", 0.0) < manifest.min_free_disk_gb:
        errors.append(
            f"Free disk space {pre.get('disk_free_gb')} GB is below required {manifest.min_free_disk_gb} GB."
        )
    for mp in pre.get("missing_paths", []):
        errors.append(f"Missing required path on target: {mp}")

    existing_artifacts = set(pre.get("existing_artifacts", []))
    metas = pre.get("metas", {})
    meta_by_id = _index_metas_by_pueue_id(metas)

    pueue_state = client.status() if pre.get("pueued_running") else {"groups": {}, "tasks": []}
    for j in manifest.jobs:
        if j.group not in pueue_state.get("groups", {}):
            warnings.append(f"pueue group {j.group!r} not configured yet on target (run setup_popos_queue.sh).")

    conflicts = _check_duplicate_inflight_artifacts(manifest, pueue_state.get("tasks", []), meta_by_id)
    if conflicts and not force:
        for c in conflicts:
            errors.append(
                f"In-flight job #{c['existing']['pueue_id']} ({c['existing']['name']}, {c['existing']['state']}) "
                f"already targets artifact {c['artifact']!r} (pass --force to override)."
            )

    batch_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{manifest.batch}"
    plan_jobs: list[dict[str, Any]] = []
    est_active_min = 0.0
    for j in manifest.jobs:
        will_skip = bool(j.artifact and j.artifact in existing_artifacts and not force)
        if not will_skip:
            est_active_min += j.est_min
        plan_jobs.append(
            {
                "name": j.name,
                "group": j.group,
                "depends_on": j.depends_on,
                "est_min": j.est_min,
                "run_dir": j.run_dir,
                "artifact": j.artifact,
                "action": "skip_exists" if will_skip else ("enqueue_paused" if paused else "enqueue"),
                "cmd": j.cmd,
            }
        )

    if dry_run or errors:
        payload = {
            "ok": len(errors) == 0,
            "dry_run": dry_run,
            "batch_id": batch_id,
            "sync_mode": sync_mode,
            "host": "local" if client.local else client.host,
            "disk_free_gb": pre.get("disk_free_gb"),
            "gpu": pre.get("gpu"),
            "est_active_min": round(est_active_min, 1),
            "errors": errors,
            "warnings": warnings,
            "jobs": plan_jobs,
        }

        def _print_dry(p: dict[str, Any]) -> None:
            print(f"Batch: {p['batch_id']} (sync={p['sync_mode']}, host={p['host']}, dry_run={p['dry_run']})")
            print(f"Target disk free: {p['disk_free_gb']} GB | GPU: {p['gpu'] or 'none'}")
            for idx, pj in enumerate(p["jobs"], 1):
                deps = f" [after {', '.join(pj['depends_on'])}]" if pj["depends_on"] else ""
                print(f"  {idx}. [{pj['group']}] {pj['name']} -> {pj['action']} (~{pj['est_min']:.0f}m){deps}")
            print(f"Estimated active runtime: ~{p['est_active_min'] / 60.0:.2f}h ({p['est_active_min']:.0f} min)")
            for w in p["warnings"]:
                print(f"[WARN] {w}")
            for e in p["errors"]:
                print(f"[ERROR] {e}", file=sys.stderr)

        _emit(payload, as_json=as_json, text_fn=_print_dry)
        return 0 if not errors else 1

    # Sync / snapshot code
    prov = git_revision_info(REPO_ROOT)
    if sync_mode == "snapshot":
        snap_info = create_snapshot(
            REPO_ROOT,
            batch_id,
            host=client.host,
            remote_root=client.remote_root,
            local=client.local,
        )
        exec_cwd = snap_info["snapshot_dir"]
        prov = {k: snap_info.get(k) for k in ("git_rev", "git_branch", "git_dirty")}
    elif sync_mode == "live":
        if not client.local:
            sync_live(REPO_ROOT)
        exec_cwd = pre["remote_root"]
    else:  # no-sync
        exec_cwd = pre["remote_root"]

    venv_py = pre["venv_python"]
    name_to_pueue_id: dict[str, int] = {}
    submitted_jobs: list[dict[str, Any]] = []
    to_enqueue: list[int] = []

    for j in manifest.jobs:
        if j.artifact and j.artifact in existing_artifacts and not force:
            submitted_jobs.append(
                {
                    "name": j.name,
                    "group": j.group,
                    "pueue_id": None,
                    "status": "skipped_exists",
                    "artifact": j.artifact,
                    "run_dir": j.run_dir,
                }
            )
            continue

        after_ids: list[int] = []
        for dep in j.depends_on:
            if dep in name_to_pueue_id:
                after_ids.append(name_to_pueue_id[dep])
            else:
                ext_id = parse_external_dep(dep)
                if ext_id is not None:
                    after_ids.append(ext_id)

        job_uid = f"{batch_id}__{j.name}__{uuid.uuid4().hex[:6]}"
        meta: dict[str, Any] = {
            "job_uid": job_uid,
            "batch_id": batch_id,
            "name": j.name,
            "description": j.description,
            "group": j.group,
            "cmd": j.cmd,
            "cwd": exec_cwd,
            "env": j.env,
            "run_dir": j.run_dir,
            "artifact": j.artifact,
            "depends_on": j.depends_on,
            "after_pueue_ids": after_ids,
            "est_min": j.est_min,
            "force": force,
            "sync_mode": sync_mode,
            "submitted_by": submitted_by,
            "submitted_at": _now_iso(),
            "status": "stashed" if paused else "queued",
            "pueue_id": None,
            **prov,
        }
        remote_meta_path = client.write_meta(job_uid, meta)

        runner_cmd_parts = [
            f"PYTHONPATH={shlex.quote(exec_cwd)}",
            shlex.quote(venv_py),
            "-m",
            "shared.queue.runner",
            "--meta",
            shlex.quote(remote_meta_path),
        ]
        if force:
            runner_cmd_parts.append("--force")

        # Add stashed first so we can stamp pueue_id into meta before runner.py executes (zero race!).
        pueue_id = client.add(
            " ".join(runner_cmd_parts),
            group=j.group,
            label=j.name,
            cwd=exec_cwd,
            after_ids=after_ids,
            stashed=True,
        )
        name_to_pueue_id[j.name] = pueue_id

        meta["pueue_id"] = pueue_id
        client.write_meta(job_uid, meta)
        if not paused:
            to_enqueue.append(pueue_id)

        submitted_jobs.append(
            {
                "name": j.name,
                "job_uid": job_uid,
                "group": j.group,
                "pueue_id": pueue_id,
                "after_pueue_ids": after_ids,
                "status": "stashed" if paused else "queued",
                "run_dir": j.run_dir,
                "artifact": j.artifact,
            }
        )

    if to_enqueue:
        client.enqueue_tasks(to_enqueue)

    result = {
        "ok": True,
        "batch_id": batch_id,
        "sync_mode": sync_mode,
        "cwd": exec_cwd,
        "host": "local" if client.local else client.host,
        "paused": paused,
        "est_active_min": round(est_active_min, 1),
        "jobs": submitted_jobs,
    }

    def _print_submit(r: dict[str, Any]) -> None:
        print(f"Submitted batch {r['batch_id']} to {r['host']} (cwd={r['cwd']})")
        for sj in r["jobs"]:
            tid = f"#{sj['pueue_id']}" if sj["pueue_id"] is not None else "SKIP"
            deps = f" after={sj.get('after_pueue_ids')}" if sj.get("after_pueue_ids") else ""
            print(f"  {tid:>5s}  [{sj['group']}] {sj['name']} ({sj['status']}){deps}")

    _emit(result, as_json=as_json, text_fn=_print_submit)
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    client = _make_client(args)
    try:
        pre = client.preflight()
        pueue_state = client.status() if pre.get("pueued_running") else {"groups": {}, "tasks": []}
    except PueueError as exc:
        payload = {"ok": False, "host": "local" if client.local else client.host, "error": str(exc)}
        _emit(payload, as_json=args.json, text_fn=lambda p: print(f"[ERROR] {p['error']}", file=sys.stderr))
        return 1

    groups = pueue_state.get("groups", {})
    ok = bool(pre.get("remote_root_exists") and pre.get("venv_exists") and pre.get("pueued_running"))
    payload = {
        "ok": ok,
        "host": "local" if client.local else client.host,
        "remote_root": pre.get("remote_root"),
        "venv_exists": pre.get("venv_exists"),
        "pueue_installed": pre.get("pueue_installed"),
        "pueue_version": pre.get("pueue_version"),
        "pueued_running": pre.get("pueued_running"),
        "groups": groups,
        "dashboard_service": pre.get("dashboard_service"),
        "dashboard_listening": pre.get("dashboard_listening"),
        "disk_free_gb": pre.get("disk_free_gb"),
        "disk_total_gb": pre.get("disk_total_gb"),
        "gpu": pre.get("gpu"),
    }

    def _print_doc(p: dict[str, Any]) -> None:
        print(f"=== hula-q doctor ({p['host']}) ===")
        print(f"  repo root:  {p['remote_root']} (venv={'ok' if p['venv_exists'] else 'MISSING'})")
        print(f"  pueue:      {p['pueue_version'] or 'MISSING'} (daemon={'running' if p['pueued_running'] else 'STOPPED'})")
        grp_str = ", ".join(f"{k}={v['parallel_tasks']}({v['status']})" for k, v in p["groups"].items()) or "none"
        print(f"  groups:     {grp_str}")
        print(f"  dashboard:  service={p['dashboard_service']}, port_8787={'listening' if p['dashboard_listening'] else 'closed'}")
        print(f"  disk (/):   {p['disk_free_gb']} GB free / {p['disk_total_gb']} GB total")
        print(f"  GPU:        {p['gpu'] or 'unavailable'}")
        print(f"  overall:    {'OK' if p['ok'] else 'NEEDS SETUP (run scripts/setup_popos_queue.sh)'}")

    _emit(payload, as_json=args.json, text_fn=_print_doc)
    return 0 if ok else 1


def cmd_status(args: argparse.Namespace) -> int:
    client = _make_client(args)
    pre = client.preflight()
    if not pre.get("pueued_running"):
        payload = {"ok": False, "error": "pueued is not running on target host"}
        _emit(payload, as_json=args.json, text_fn=lambda p: print(f"[ERROR] {p['error']}", file=sys.stderr))
        return 1

    st = client.status()
    meta_by_id = _index_metas_by_pueue_id(pre.get("metas", {}))
    tasks = st["tasks"]
    if args.group:
        tasks = [t for t in tasks if t["group"] == args.group]

    run_dirs = sorted({meta_by_id[t["id"]]["run_dir"] for t in tasks if t["id"] in meta_by_id and meta_by_id[t["id"]].get("run_dir")})
    live_runs = client.fetch_live_run_summaries(run_dirs)

    enriched: list[dict[str, Any]] = []
    remaining_est_min = 0.0
    for t in tasks:
        m = meta_by_id.get(t["id"], {})
        rd = m.get("run_dir")
        live = live_runs.get(rd) if rd else None
        est = float(m.get("est_min") or 0.0)
        if t["state"] in ("queued", "stashed"):
            remaining_est_min += est
        elif t["state"] == "running":
            if live and live.get("eta_sec") is not None:
                remaining_est_min += float(live["eta_sec"]) / 60.0
            else:
                remaining_est_min += est

        state = t["state"]
        if state == "done" and m.get("status") == "skipped_exists":
            state = "skipped_exists"
        elif state == "failed" and m.get("status") == "failed_missing_artifact":
            state = "failed_missing_artifact"

        enriched.append(
            {
                "id": t["id"],
                "name": m.get("name") or t.get("label") or f"task_{t['id']}",
                "batch_id": m.get("batch_id"),
                "group": t["group"],
                "state": state,
                "returncode": t["returncode"],
                "dependencies": t["dependencies"],
                "submitted_by": m.get("submitted_by"),
                "est_min": est,
                "elapsed_s": m.get("elapsed_s"),
                "run_dir": rd,
                "artifact": m.get("artifact"),
                "live_run": live,
                "command": t["command"],
            }
        )

    payload = {
        "ok": True,
        "host": "local" if client.local else client.host,
        "gpu": pre.get("gpu"),
        "disk_free_gb": pre.get("disk_free_gb"),
        "groups": st["groups"],
        "remaining_est_min": round(remaining_est_min, 1),
        "tasks": enriched,
    }

    def _print_status(p: dict[str, Any]) -> None:
        grp_str = " | ".join(
            f"{k}: {v['status']} (slots={v['parallel_tasks']})" for k, v in p["groups"].items()
        )
        print(f"=== hula-q status ({p['host']}) ===  {grp_str}")
        print(f"GPU: {p['gpu'] or 'n/a'} | Disk free: {p['disk_free_gb']} GB | Est remaining: ~{p['remaining_est_min']:.0f} min")
        if not p["tasks"]:
            print("  (queue is empty)")
            return
        print(f"{'ID':>4}  {'GRP':4} {'STATE':12} {'NAME':30} {'DEPS':10} {'PROGRESS / RUN'}")
        for t in p["tasks"]:
            deps = ",".join(f"#{d}" for d in t["dependencies"]) if t["dependencies"] else "-"
            prog = ""
            lr = t.get("live_run")
            if lr and lr.get("step") is not None:
                tot = lr.get("total_steps") or "?"
                loss = f" loss={lr['train_loss']:.3f}" if lr.get("train_loss") is not None else ""
                eta = f" eta={lr['eta_sec']/60:.0f}m" if lr.get("eta_sec") is not None else ""
                prog = f"step {lr['step']}/{tot}{loss}{eta}"
            elif t.get("elapsed_s") is not None:
                prog = f"{t['elapsed_s']/60.0:.1f}m"
            elif t.get("est_min"):
                prog = f"~{t['est_min']:.0f}m"
            print(f"{t['id']:>4}  {t['group']:4} {t['state']:12} {t['name'][:30]:30} {deps:10} {prog}")

    _emit(payload, as_json=args.json, text_fn=_print_status)
    return 0


def cmd_submit(args: argparse.Namespace) -> int:
    manifest = load_manifest(Path(args.manifest))
    if args.no_sync:
        sync_mode = "none"
    elif args.sync_live:
        sync_mode = "live"
    elif args.snapshot:
        sync_mode = "snapshot"
    else:
        sync_mode = "snapshot" if manifest.snapshot else "none"

    client = _make_client(args)
    return _submit_manifest(
        manifest,
        client,
        dry_run=args.dry_run,
        force=args.force,
        paused=args.paused,
        sync_mode=sync_mode,
        submitted_by=args.submitted_by,
        as_json=args.json,
    )


def cmd_add(args: argparse.Namespace) -> int:
    raw_cmd = list(args.cmd)
    if raw_cmd and raw_cmd[0] == "--":
        raw_cmd = raw_cmd[1:]
    if not raw_cmd:
        raise ManifestError("No command supplied after `--`.")

    client = _make_client(args)
    after_resolved: list[str] = []
    if args.after:
        pre = client.preflight()
        st = client.status() if pre.get("pueued_running") else {"tasks": []}
        meta_by_id = _index_metas_by_pueue_id(pre.get("metas", {}))
        for ref in args.after:
            tid = _resolve_task_ref(ref, st.get("tasks", []), meta_by_id)
            after_resolved.append(f"pueue:{tid}")

    if args.no_sync:
        sync_mode = "none"
    elif args.sync_live:
        sync_mode = "live"
    else:
        sync_mode = "snapshot"

    manifest = build_single_job_manifest(
        name=args.name,
        cmd=raw_cmd,
        group=args.group,
        after=after_resolved,
        est_min=args.est_min,
        run_dir=args.run_dir,
        artifact=args.artifact,
        requires_paths=args.requires,
        description=args.description,
        snapshot=(sync_mode == "snapshot"),
    )
    return _submit_manifest(
        manifest,
        client,
        dry_run=args.dry_run,
        force=args.force,
        paused=args.paused,
        sync_mode=sync_mode,
        submitted_by=args.submitted_by,
        as_json=args.json,
    )


def cmd_logs(args: argparse.Namespace) -> int:
    client = _make_client(args)
    pre = client.preflight()
    st = client.status()
    meta_by_id = _index_metas_by_pueue_id(pre.get("metas", {}))
    tid = _resolve_task_ref(args.target, st["tasks"], meta_by_id)

    if args.follow:
        return client.follow_log(tid)

    text = client.log(tid, tail=args.tail)
    payload = {"ok": True, "pueue_id": tid, "tail": args.tail, "output": text}
    _emit(payload, as_json=args.json, text_fn=lambda p: print(p["output"]))
    return 0


def cmd_pause(args: argparse.Namespace) -> int:
    client = _make_client(args)
    client.pause_group(args.group)
    payload = {"ok": True, "action": "pause", "group": args.group}
    _emit(payload, as_json=args.json, text_fn=lambda p: print(f"Paused group: {p['group']}"))
    return 0


def cmd_resume(args: argparse.Namespace) -> int:
    client = _make_client(args)
    target = args.target
    if target in (*ALLOWED_GROUPS, "all"):
        client.start_group(target)
        payload = {"ok": True, "action": "start_group", "target": target}
        _emit(payload, as_json=args.json, text_fn=lambda p: print(f"Resumed group: {p['target']}"))
        return 0

    pre = client.preflight()
    st = client.status()
    meta_by_id = _index_metas_by_pueue_id(pre.get("metas", {}))
    tid = _resolve_task_ref(target, st["tasks"], meta_by_id)
    client.enqueue_task(tid)
    payload = {"ok": True, "action": "enqueue_task", "pueue_id": tid}
    _emit(payload, as_json=args.json, text_fn=lambda p: print(f"Enqueued stashed task #{p['pueue_id']}"))
    return 0


def cmd_cancel(args: argparse.Namespace) -> int:
    client = _make_client(args)
    pre = client.preflight()
    st = client.status()
    meta_by_id = _index_metas_by_pueue_id(pre.get("metas", {}))
    tid = _resolve_task_ref(args.target, st["tasks"], meta_by_id)
    task = next((t for t in st["tasks"] if t["id"] == tid), None)
    action = client.cancel_task(tid, state=task["state"] if task else None)
    dependents = [t["id"] for t in st["tasks"] if tid in t["dependencies"]]
    payload = {"ok": True, "action": action, "pueue_id": tid, "dependent_ids": dependents}
    _emit(
        payload,
        as_json=args.json,
        text_fn=lambda p: print(f"{p['action'].capitalize()} task #{p['pueue_id']} (dependents: {p['dependent_ids']})"),
    )
    return 0


def cmd_restart(args: argparse.Namespace) -> int:
    client = _make_client(args)
    pre = client.preflight()
    st = client.status()
    meta_by_id = _index_metas_by_pueue_id(pre.get("metas", {}))
    tid = _resolve_task_ref(args.target, st["tasks"], meta_by_id)
    client.restart_task(tid)
    payload = {"ok": True, "action": "restart", "pueue_id": tid}
    _emit(payload, as_json=args.json, text_fn=lambda p: print(f"Restarted task #{p['pueue_id']}"))
    return 0


def cmd_gc(args: argparse.Namespace) -> int:
    client = _make_client(args)
    st = client.status()
    active_paths = {t["path"] for t in st["tasks"] if t["state"] in IN_FLIGHT_STATES and t.get("path")}
    snap_res = gc_snapshots(
        host=client.host,
        active_paths=active_paths,
        keep_days=args.days,
        dry_run=args.dry_run,
        local=client.local,
    )
    cleaned_pueue = False
    if args.clean_tasks and not args.dry_run:
        client.clean()
        cleaned_pueue = True
    payload = {"ok": True, "cleaned_pueue": cleaned_pueue, **snap_res}
    _emit(
        payload,
        as_json=args.json,
        text_fn=lambda p: print(
            f"Snapshots removed: {len(p['removed'])}, kept: {len(p['kept'])} (dry_run={p['dry_run']})"
        ),
    )
    return 0


def cmd_dashboard(args: argparse.Namespace) -> int:
    client = _make_client(args)
    host = "localhost" if client.local else str(client.host)
    tunnel_cmd = f"ssh -N -L {args.port}:127.0.0.1:{args.port} {host}"
    url = f"http://localhost:{args.port}"

    if args.action == "tunnel":
        if client.local:
            print(f"Dashboard is local: {url}")
            return 0
        print(f"Opening SSH tunnel: {tunnel_cmd}")
        print(f"Dashboard URL: {url}")
        import subprocess

        return subprocess.run(["ssh", "-N", "-L", f"{args.port}:127.0.0.1:{args.port}", host], check=False).returncode

    pre = client.preflight()
    payload = {
        "ok": bool(pre.get("dashboard_listening")),
        "url": url,
        "tunnel_cmd": tunnel_cmd,
        "dashboard_service": pre.get("dashboard_service"),
        "dashboard_listening": pre.get("dashboard_listening"),
    }

    def _print_dash(p: dict[str, Any]) -> None:
        print(f"Dashboard service: {p['dashboard_service']} (port {args.port}: {'listening' if p['dashboard_listening'] else 'closed'})")
        print(f"Tunnel command:    {p['tunnel_cmd']}")
        print(f"URL:               {p['url']}")

    _emit(payload, as_json=args.json, text_fn=_print_dash)
    return 0 if payload["ok"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hula-q", description="Project Hula job queue CLI (pueue wrapper)")
    parser.add_argument("--host", default=_default_host(), help="SSH host alias (default: popos or $HULA_QUEUE_HOST)")
    parser.add_argument("--local", action="store_true", help="Run directly against local pueue (no SSH)")
    parser.add_argument("--remote-root", default=os.environ.get("HULA_REMOTE_ROOT", "~/Projects/hula"))
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")

    sub = parser.add_subparsers(dest="subcmd", required=True)

    p_doc = sub.add_parser("doctor", help="Check SSH, pueued, dashboard, GPU, disk, and venv health")
    p_doc.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    p_doc.set_defaults(func=cmd_doctor)

    p_st = sub.add_parser("status", help="Show queue status, GPU telemetry, and linked run progress")
    p_st.add_argument("--group", choices=ALLOWED_GROUPS, default=None)
    p_st.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    p_st.set_defaults(func=cmd_status)

    p_sub = sub.add_parser("submit", help="Submit a YAML/JSON batch manifest")
    p_sub.add_argument("manifest", help="Path to YAML or JSON queue manifest")
    p_sub.add_argument("--dry-run", action="store_true", help="Validate & preview plan without enqueueing")
    p_sub.add_argument("--force", action="store_true", help="Re-run even if artifacts exist or are in-flight")
    p_sub.add_argument("--paused", action="store_true", help="Enqueue tasks stashed/paused instead of starting immediately")
    sync_grp = p_sub.add_mutually_exclusive_group()
    sync_grp.add_argument("--snapshot", action="store_true", help="Run from an immutable hardlink snapshot (default)")
    sync_grp.add_argument("--no-sync", action="store_true", help="Run directly in existing ~/Projects/hula without syncing")
    sync_grp.add_argument("--sync-live", action="store_true", help="Run sync_to_popos.sh into live checkout before queueing")
    p_sub.add_argument("--submitted-by", default=_default_submitted_by(), help="Tag submitter (human/agent)")
    p_sub.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    p_sub.set_defaults(func=cmd_submit)

    p_add = sub.add_parser("add", help="Enqueue a single ad-hoc job")
    p_add.add_argument("--name", required=True, help="Job name (alphanumeric, _, -, .)")
    p_add.add_argument("--group", choices=ALLOWED_GROUPS, default="gpu")
    p_add.add_argument("--after", action="append", default=[], help="Dependency pueue ID or job name (repeatable)")
    p_add.add_argument("--run-dir", default=None, help="Linked telemetry directory (e.g. runs/mantis_turbo/pilot)")
    p_add.add_argument("--artifact", default=None, help="Expected output artifact path (idempotency + verification)")
    p_add.add_argument("--est-min", type=float, default=0.0, help="Estimated runtime in minutes")
    p_add.add_argument("--requires", action="append", default=[], help="Required path on target host (repeatable)")
    p_add.add_argument("--description", default="", help="Human-readable description")
    p_add.add_argument("--dry-run", action="store_true")
    p_add.add_argument("--force", action="store_true")
    p_add.add_argument("--paused", action="store_true")
    add_sync = p_add.add_mutually_exclusive_group()
    add_sync.add_argument("--snapshot", action="store_true")
    add_sync.add_argument("--no-sync", action="store_true")
    add_sync.add_argument("--sync-live", action="store_true")
    p_add.add_argument("--submitted-by", default=_default_submitted_by())
    p_add.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    p_add.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to execute (prefix with --)")
    p_add.set_defaults(func=cmd_add)

    p_log = sub.add_parser("logs", help="View or follow logs for a job ID or name")
    p_log.add_argument("target", help="pueue task ID or job name")
    p_log.add_argument("--tail", type=int, default=200, help="Number of trailing lines (default: 200)")
    p_log.add_argument("--follow", "-f", action="store_true", help="Stream live output")
    p_log.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    p_log.set_defaults(func=cmd_logs)

    p_pause = sub.add_parser("pause", help="Pause a queue group (finishes running job, holds queued)")
    p_pause.add_argument("group", nargs="?", default="gpu", choices=(*ALLOWED_GROUPS, "all"))
    p_pause.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    p_pause.set_defaults(func=cmd_pause)

    p_res = sub.add_parser("resume", help="Resume a paused group (gpu/cpu/all) or enqueue a stashed task ID/name")
    p_res.add_argument("target", nargs="?", default="gpu")
    p_res.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    p_res.set_defaults(func=cmd_resume)

    p_can = sub.add_parser("cancel", help="Kill a running task or remove a queued task")
    p_can.add_argument("target", help="pueue task ID or job name")
    p_can.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    p_can.set_defaults(func=cmd_cancel)

    p_rst = sub.add_parser("restart", help="Restart a failed/finished task in-place")
    p_rst.add_argument("target", help="pueue task ID or job name")
    p_rst.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    p_rst.set_defaults(func=cmd_restart)

    p_gc = sub.add_parser("gc", help="Prune old unreferenced workspace snapshots")
    p_gc.add_argument("--days", type=int, default=7, help="Keep snapshots newer than N days (default: 7)")
    p_gc.add_argument("--clean-tasks", action="store_true", help="Also run `pueue clean` to remove finished tasks")
    p_gc.add_argument("--dry-run", action="store_true")
    p_gc.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    p_gc.set_defaults(func=cmd_gc)

    p_dash = sub.add_parser("dashboard", help="Check dashboard status or open SSH tunnel")
    p_dash.add_argument("action", nargs="?", default="status", choices=("status", "tunnel"))
    p_dash.add_argument("--port", type=int, default=8787)
    p_dash.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    p_dash.set_defaults(func=cmd_dashboard)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ManifestError, PueueError, FileNotFoundError) as exc:
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
