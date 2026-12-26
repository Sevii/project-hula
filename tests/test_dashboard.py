"""Unit tests for the modularized `shared.dashboard` package & Queue APIs."""

from __future__ import annotations

import io
import json
import time
from email.parser import BytesParser
from pathlib import Path
from typing import Any

from shared.dashboard import (
    get_queue_log,
    get_queue_status,
    get_system_status,
    list_runs,
    load_run_payload,
    make_handler,
)


def _mock_pueue_state() -> dict[str, Any]:
    return {
        "groups": {
            "gpu": {"status": "Running", "parallel_tasks": 1},
            "cpu": {"status": "Running", "parallel_tasks": 2},
        },
        "tasks": {
            "10": {
                "id": 10,
                "label": "pack_shards",
                "group": "cpu",
                "original_command": "python scripts/prepare_mantis_1b_data.py",
                "path": "/tmp/snap",
                "dependencies": [],
                "status": {"Done": {"result": "Success", "start": "2026-12-25T22:00:00Z", "end": "2026-12-25T22:10:00Z"}},
            },
            "11": {
                "id": 11,
                "label": "mantis_pilot",
                "group": "gpu",
                "original_command": "python -m models.mantis_turbo.train",
                "path": "/tmp/snap",
                "dependencies": [10],
                "status": {"Running": {"start": "2026-12-25T22:10:05Z"}},
            },
        },
    }


def _make_fake_pueue_runner(calls: list[list[str]]):
    def runner(args: list[str]) -> tuple[int, str, str]:
        calls.append(list(args))
        if args[:2] == ["status", "--json"]:
            return 0, json.dumps(_mock_pueue_state()), ""
        if args[:2] == ["log", "--json"]:
            tid = args[2]
            return 0, json.dumps({tid: {"output": "\x1b[32mstep 100\x1b[0m\nstep 200\n"}}), ""
        return 0, "ok", ""

    return runner


def _seed_runs_and_meta(runs_dir: Path) -> None:
    # Seed a Mantis-Turbo run with multi-exit metrics
    run_dir = runs_dir / "mantis_turbo" / "pilot_100M"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(
        json.dumps({"arch": "mantis_turbo", "stage": "mantis_turbo", "total_steps": 1000, "param_count": 25_652_976}),
        encoding="utf-8",
    )
    (run_dir / "metrics.jsonl").write_text(
        json.dumps(
            {
                "ts": time.time(),
                "step": 250,
                "tokens_seen": 16_000_000,
                "train_loss": 3.12,
                "val_loss": 3.05,
                "val_loss_c6": 3.05,
                "val_loss_c12": 2.98,
                "val_loss_finemath": 2.81,
                "tok_per_sec": 120000.0,
                "eta_sec": 600.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Seed queue sidecar linking task #11 -> mantis_turbo/pilot_100M
    meta_dir = runs_dir / "queue" / "meta"
    meta_dir.mkdir(parents=True)
    (meta_dir / "batch1__mantis_pilot.json").write_text(
        json.dumps(
            {
                "pueue_id": 11,
                "name": "mantis_pilot",
                "batch_id": "20261225_mantis",
                "group": "gpu",
                "run_dir": "runs/mantis_turbo/pilot_100M",
                "artifact": "runs/mantis_turbo/pilot_100M/ckpt_final.pt",
                "est_min": 12.0,
                "submitted_by": "agent",
                "git_rev": "034a3db",
                "cmd": ["python", "-m", "models.mantis_turbo.train"],
            }
        ),
        encoding="utf-8",
    )


def test_runs_and_queue_api_join(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    _seed_runs_and_meta(runs_dir)

    runs = list_runs(runs_dir)
    assert len(runs) == 1
    r = runs[0]
    assert r["name"] == "mantis_turbo/pilot_100M"
    assert r["arch"] == "mantis_turbo"
    assert "val_loss_c12" in r["available_metrics"]
    assert "val_loss_finemath" in r["available_metrics"]
    assert r["queue_job"]["pueue_id"] == 11
    assert r["queue_job"]["submitted_by"] == "agent"

    payload = load_run_payload(runs_dir, "mantis_turbo/pilot_100M")
    assert payload is not None and len(payload["metrics"]) == 1

    calls: list[list[str]] = []
    q = get_queue_status(runs_dir, pueue_runner=_make_fake_pueue_runner(calls))
    assert q["available"] is True
    assert q["summary"]["running"] == 1
    assert q["summary"]["done"] == 1
    # Running task uses live eta_sec (600s = 10.0 min)
    assert q["summary"]["remaining_est_min"] == 10.0
    t11 = next(t for t in q["tasks"] if t["id"] == 11)
    assert t11["run_id"] == "mantis_turbo/pilot_100M"
    assert t11["live_run"]["last_step"] == 250
    assert t11["submitted_by"] == "agent"

    log = get_queue_log(11, tail=50, pueue_runner=_make_fake_pueue_runner(calls))
    assert log["ok"] is True
    assert "\x1b" not in log["output"]
    assert "step 200" in log["output"]

    sys_info = get_system_status(runs_dir)
    assert sys_info["disk"]["total_gb"] > 0


def _dispatch_http(
    handler_cls,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes = b"",
) -> tuple[int, dict[str, str], bytes]:
    """Invoke a BaseHTTPRequestHandler in-memory without opening a TCP socket."""
    hdrs = dict(headers or {})
    if body and "Content-Length" not in hdrs:
        hdrs["Content-Length"] = str(len(body))
    raw_req = f"{method} {path} HTTP/1.1\r\nHost: localhost\r\n"
    for k, v in hdrs.items():
        raw_req += f"{k}: {v}\r\n"
    raw_req += "\r\n"
    req_bytes = raw_req.encode("utf-8") + body
    resp_buf = io.BytesIO()

    class _FakeSock:
        def makefile(self, mode: str, *_args, **_kwargs):
            if "r" in mode:
                return io.BytesIO(req_bytes)
            return resp_buf

        def sendall(self, data: bytes) -> None:
            resp_buf.write(data)

    handler_cls(_FakeSock(), ("127.0.0.1", 12345), None)
    raw_resp = resp_buf.getvalue()
    head, _, resp_body = raw_resp.partition(b"\r\n\r\n")
    status_line, _, header_block = head.partition(b"\r\n")
    status_code = int(status_line.split()[1])
    parsed_hdrs = dict(BytesParser().parsebytes(header_block).items())
    return status_code, parsed_hdrs, resp_body


def test_dashboard_http_routes_and_csrf_guard(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    _seed_runs_and_meta(runs_dir)
    calls: list[list[str]] = []
    handler_cls = make_handler(runs_dir, pueue_runner=_make_fake_pueue_runner(calls))

    # Static shell & JS assets
    status, _, body = _dispatch_http(handler_cls, "GET", "/")
    html = body.decode("utf-8")
    assert status == 200
    assert "Project Hula" in html
    assert "/static/queue.js" in html

    status, _, _ = _dispatch_http(handler_cls, "GET", "/static/queue.js")
    assert status == 200

    status, _, _ = _dispatch_http(handler_cls, "GET", "/xray")
    assert status == 200

    # JSON APIs
    status, _, body = _dispatch_http(handler_cls, "GET", "/api/queue")
    qdata = json.loads(body.decode("utf-8"))
    assert status == 200 and qdata["available"] is True and len(qdata["tasks"]) == 2

    status, _, body = _dispatch_http(handler_cls, "GET", "/api/queue/11/log?tail=10")
    ldata = json.loads(body.decode("utf-8"))
    assert status == 200 and ldata["ok"] is True and "step 200" in ldata["output"]

    status, _, body = _dispatch_http(handler_cls, "GET", "/api/system")
    sdata = json.loads(body.decode("utf-8"))
    assert status == 200 and "disk" in sdata

    # POST without X-Hula-Action header -> 403 CSRF guard
    status, _, _ = _dispatch_http(
        handler_cls,
        "POST",
        "/api/queue/pause",
        headers={"Content-Type": "application/json"},
        body=json.dumps({"group": "gpu"}).encode("utf-8"),
    )
    assert status == 403

    # POST with X-Hula-Action header -> 200 and executes exact pueue command
    status, _, body = _dispatch_http(
        handler_cls,
        "POST",
        "/api/queue/pause",
        headers={"Content-Type": "application/json", "X-Hula-Action": "1"},
        body=json.dumps({"group": "gpu"}).encode("utf-8"),
    )
    pdata = json.loads(body.decode("utf-8"))
    assert status == 200 and pdata["ok"] is True
    assert ["pause", "-g", "gpu"] in calls

    # Invalid group rejected with 400
    status, _, _ = _dispatch_http(
        handler_cls,
        "POST",
        "/api/queue/pause",
        headers={"Content-Type": "application/json", "X-Hula-Action": "1"},
        body=json.dumps({"group": "gpu; rm -rf /"}).encode("utf-8"),
    )
    assert status == 400
