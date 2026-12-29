"""Unit tests for `shared.queue` (manifest DAGs, pueue normalization, runner wrapper, CLI)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from shared.queue.cli import main as cli_main
from shared.queue.manifest import (
    ManifestError,
    build_single_job_manifest,
    load_manifest,
    validate_manifest_dict,
)
from shared.queue.pueue_client import (
    extract_pueue_log,
    normalize_pueue_payload,
    normalize_pueue_status,
    parse_pueue_task_id,
)
from shared.queue.runner import run_job
from shared.queue.snapshot import build_snapshot_rsync_cmd


def test_manifest_toposort_and_external_dep():
    m = validate_manifest_dict(
        {
            "batch": "test_dag",
            "defaults": {"group": "gpu"},
            "jobs": [
                {"name": "train_1b", "depends_on": ["pack_data", "pilot"], "cmd": ["python", "-V"]},
                {"name": "pack_data", "group": "cpu", "cmd": "python -V"},
                {"name": "pilot", "depends_on": ["pueue:7"], "cmd": ["python", "-V"]},
            ],
        }
    )
    names = [j.name for j in m.jobs]
    assert names.index("pack_data") < names.index("train_1b")
    assert names.index("pilot") < names.index("train_1b")
    assert m.jobs[names.index("pack_data")].group == "cpu"
    assert m.jobs[names.index("train_1b")].group == "gpu"
    assert m.snapshot is True


def test_manifest_rejects_cycles_and_unknown_deps():
    with pytest.raises(ManifestError, match="cycle"):
        validate_manifest_dict(
            {
                "jobs": [
                    {"name": "a", "depends_on": ["b"], "cmd": ["echo", "a"]},
                    {"name": "b", "depends_on": ["a"], "cmd": ["echo", "b"]},
                ]
            }
        )

    with pytest.raises(ManifestError, match="unknown dependency"):
        validate_manifest_dict(
            {
                "jobs": [
                    {"name": "a", "depends_on": ["nonexistent"], "cmd": ["echo", "a"]},
                ]
            }
        )

    with pytest.raises(ManifestError, match="group"):
        validate_manifest_dict({"jobs": [{"name": "a", "group": "tpu", "cmd": ["echo", "a"]}]})


def test_example_manifests_parse_cleanly():
    repo_root = Path(__file__).resolve().parents[1]
    for p in sorted((repo_root / "queues" / "examples").glob("*.yaml")):
        m = load_manifest(p)
        assert len(m.jobs) >= 2
        assert m.snapshot is True


def test_pueue_status_normalization_v3_and_v4():
    assert normalize_pueue_status("Queued")["state"] == "queued"
    assert normalize_pueue_status({"Running": {"start": "2026-12-25T10:00:00Z"}})["state"] == "running"
    assert normalize_pueue_status({"Done": "Success"})["state"] == "done"
    assert normalize_pueue_status({"Done": "Success"})["returncode"] == 0
    assert normalize_pueue_status({"Done": {"Failed": 137}})["state"] == "failed"
    assert normalize_pueue_status({"Done": {"Failed": 137}})["returncode"] == 137
    # v4 wrapped result shape
    v4_ok = normalize_pueue_status({"Done": {"result": "Success", "start": "t0", "end": "t1"}})
    assert v4_ok["state"] == "done" and v4_ok["returncode"] == 0 and v4_ok["end"] == "t1"
    v4_fail = normalize_pueue_status({"Done": {"result": {"Failed": 2}, "start": "t0", "end": "t1"}})
    assert v4_fail["state"] == "failed" and v4_fail["returncode"] == 2
    assert normalize_pueue_status({"Done": {"result": "DependencyFailed"}})["state"] == "dependency_failed"
    assert normalize_pueue_status({"Stashed": {"enqueue_at": None}})["state"] == "stashed"


def test_pueue_payload_and_log_extraction():
    raw = {
        "groups": {
            "gpu": {"status": "Running", "parallel_tasks": 1},
            "cpu": {"status": "Paused", "parallel_tasks": 2},
        },
        "tasks": {
            "5": {
                "id": 5,
                "label": "mantis_pilot",
                "group": "gpu",
                "original_command": "python -m shared.queue.runner --meta x.json",
                "path": "/home/u/Projects/hula_snapshots/b1",
                "dependencies": [4],
                "status": {"Running": {"start": "2026-12-25T23:00:00Z"}},
            }
        },
    }
    norm = normalize_pueue_payload(raw)
    assert norm["groups"]["gpu"]["parallel_tasks"] == 1
    assert norm["groups"]["cpu"]["status"] == "Paused"
    assert norm["tasks"][0]["id"] == 5
    assert norm["tasks"][0]["dependencies"] == [4]
    assert norm["tasks"][0]["state"] == "running"

    assert parse_pueue_task_id("42\n") == 42
    assert parse_pueue_task_id("New task added (id 19).\n") == 19

    log_json = json.dumps({"5": {"output": "line1\nline2\nline3\nline4\n"}})
    assert extract_pueue_log(log_json, 5, tail=2) == "line3\nline4"


def test_runner_exec_artifact_verification_and_skip(tmp_path: Path):
    meta_path = tmp_path / "runs" / "queue" / "meta" / "job1.json"
    meta_path.parent.mkdir(parents=True)
    artifact = tmp_path / "runs" / "out" / "done.txt"

    # 1. Success with artifact produced
    meta = {
        "name": "write_art",
        "group": "cpu",
        "cwd": str(tmp_path),
        "artifact": str(artifact),
        "cmd": [
            sys.executable,
            "-c",
            f"from pathlib import Path; p=Path({str(artifact)!r}); p.parent.mkdir(parents=True, exist_ok=True); p.write_text('ok')",
        ],
    }
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    assert run_job(meta_path, use_inhibit=False) == 0
    saved = json.loads(meta_path.read_text(encoding="utf-8"))
    assert saved["status"] == "done"
    assert saved["returncode"] == 0

    # 2. Second run without --force skips cleanly
    assert run_job(meta_path, use_inhibit=False) == 0
    saved2 = json.loads(meta_path.read_text(encoding="utf-8"))
    assert saved2["status"] == "skipped_exists"

    # 3. Missing artifact fails with rc=2 even if subprocess returns 0
    meta_missing = tmp_path / "runs" / "queue" / "meta" / "job2.json"
    meta_missing.write_text(
        json.dumps(
            {
                "name": "no_art",
                "group": "cpu",
                "cwd": str(tmp_path),
                "artifact": str(tmp_path / "runs" / "out" / "never_created.pt"),
                "cmd": [sys.executable, "-c", "print('pretend ok')"],
            }
        ),
        encoding="utf-8",
    )
    assert run_job(meta_missing, use_inhibit=False) == 2
    saved3 = json.loads(meta_missing.read_text(encoding="utf-8"))
    assert saved3["status"] == "failed_missing_artifact"


def test_snapshot_rsync_cmd_targets_snapshots_latest(tmp_path: Path):
    cmd = build_snapshot_rsync_cmd(tmp_path, host="popos", staging_dir="~/Projects/hula_snapshots/.latest")
    assert cmd[0] == "rsync"
    assert "--delete" in cmd
    assert cmd[-1] == "popos:~/Projects/hula_snapshots/.latest/"
    # Must never overwrite runs/ or .venv/ or data/
    assert ".venv/" in cmd
    assert "runs/" in cmd
    assert "data/" in cmd


def test_cli_submit_dry_run_and_duplicate_artifact_guard(tmp_path: Path, monkeypatch, capsys):
    manifest_path = tmp_path / "batch.yaml"
    manifest_path.write_text(
        """
batch: test_batch
jobs:
  - name: step_a
    group: cpu
    est_min: 3
    artifact: runs/test/a.txt
    cmd: ["python", "-c", "print(1)"]
  - name: step_b
    group: gpu
    depends_on: [step_a]
    est_min: 10
    artifact: runs/test/b.pt
    cmd: ["python", "-c", "print(2)"]
""",
        encoding="utf-8",
    )

    class FakeClient:
        local = False
        host = "popos"
        remote_root = "~/Projects/hula"

        def preflight(self, *, requires_paths=None, artifacts=None) -> dict[str, Any]:
            return {
                "remote_root": "/home/u/Projects/hula",
                "remote_root_exists": True,
                "venv_python": "/home/u/Projects/hula/.venv/bin/python",
                "venv_exists": True,
                "pueue_installed": True,
                "pueue_version": "pueue 4.0.1",
                "pueued_running": True,
                "dashboard_service": "active",
                "dashboard_listening": True,
                "disk_free_gb": 300.0,
                "disk_total_gb": 1800.0,
                "gpu": "RTX 5070 Ti, 400, 16303, 0, 35, 18, 300",
                "missing_paths": [],
                "existing_artifacts": ["runs/test/a.txt"],
                "metas": {
                    "old_uid": {
                        "pueue_id": 9,
                        "name": "other_b",
                        "artifact": "runs/test/b.pt",
                    }
                },
            }

        def status(self) -> dict[str, Any]:
            return {
                "groups": {"gpu": {"status": "Running", "parallel_tasks": 1}, "cpu": {"status": "Running", "parallel_tasks": 2}},
                "tasks": [{"id": 9, "state": "queued", "group": "gpu", "dependencies": [], "label": "other_b", "command": ""}],
            }

    monkeypatch.setattr("shared.queue.cli._make_client", lambda _args: FakeClient())

    # Without --force: fails preflight due to duplicate in-flight artifact b.pt
    rc = cli_main(["submit", str(manifest_path), "--dry-run", "--json"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False
    assert any("runs/test/b.pt" in e for e in out["errors"])
    assert out["jobs"][0]["action"] == "skip_exists"

    # With --force: dry-run succeeds
    rc2 = cli_main(["submit", str(manifest_path), "--dry-run", "--force", "--json"])
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["ok"] is True
    assert out2["est_active_min"] == 13.0
    assert [j["action"] for j in out2["jobs"]] == ["enqueue", "enqueue"]


def test_build_single_job_manifest():
    m = build_single_job_manifest(
        name="bench_c12",
        cmd=["python", "-m", "models.mantis_turbo.bench"],
        group="gpu",
        after=["pueue:4"],
        est_min=2.5,
    )
    assert m.jobs[0].name == "bench_c12"
    assert m.jobs[0].depends_on == ["pueue:4"]


def test_kestrel50_posttrain_queues_expect_probe_summary_json():
    repo_root = Path(__file__).resolve().parents[1]
    for name in ("kestrel50_1b_overnight_posttrain_v1.yaml", "kestrel50_1b_posttrain_v2.yaml"):
        manifest = load_manifest(repo_root / "queues" / name)
        probe_jobs = [
            j
            for j in manifest.jobs
            if "shared.posttrain" in j.cmd and "rloo" in j.cmd and "--probe-only" in j.cmd
        ]
        assert probe_jobs, f"Expected an RLOO probe job in {name}"
        for job in probe_jobs:
            assert job.artifact is not None and job.artifact.endswith("/probe_summary.json")
