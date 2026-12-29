"""Budget and paired-control checks for the single worker. No Modal calls."""

import json
import subprocess
from pathlib import Path

import pytest
import torch

from models.kestrel25.data import validation_kind
from scripts import kestrel_starter as pilot
from scripts import modal_kestrel_starter as cloud
from shared.spectral_graft.cohorts import measure_at
from shared.spectral_graft.initialization import rms


def test_qwen_projected_rows():
    base = torch.randn(18, 8)
    ids = torch.tensor([8, 11, 13, 17])
    perm = torch.tensor([2, 3, 1, 0])
    vectors = torch.randn(4, 5)
    q, qs = pilot.qwen_pair(base, ids, vectors, perm, 3)
    untouched = ~torch.isin(torch.arange(len(base)), ids)
    for v in [q, qs]:
        torch.testing.assert_close(v[untouched], base[untouched, :5], atol=0, rtol=0)
    assert torch.equal(qs[ids], q[ids[perm]])
    torch.testing.assert_close(rms(q[ids[:3]]), rms(base[ids[:3], :5]))
    with pytest.raises(ValueError):
        pilot.qwen_pair(base, ids, vectors, torch.arange(4), 3)
    with pytest.raises(ValueError):
        pilot.qwen_pair(base, torch.tensor([2, 9, 10, 11]), vectors, perm, 3)


def test_current_recipe_and_historical_pairing():
    cfg = pilot.recipe("/tmp/example")
    assert cfg.to_dict() == json.loads(json.dumps(cfg.to_dict()))
    schedule = cfg.build_depth_schedule()
    n = 0
    pts = [0]
    for step in range(1, len(schedule) + 1):
        end = n + cfg.current_batch_tokens(n)
        if measure_at(step, n, end, validation_kind(cfg, step, len(schedule), n, end)):
            pts.append(step)
        n = end
    assert tuple(pts) == pilot.STEPS and n == 100_007_936
    historical = json.loads(Path("docs/audits/kestrel25_spectral_v1.json").read_text())[
        "arms"
    ]
    pair = {"S": historical["A"], "RF": historical["C"]}
    for r in pair.values():
        r["curve"] = {int(k): v for k, v in r["curve"].items()}
    assert pilot.compare(pair)["RF_minus_S"][1984] == pytest.approx(
        -0.00992, abs=0.00002
    )
    pair["RF"]["curve"][611]["cursor_hash"] = "drift"
    with pytest.raises(ValueError, match="Loader"):
        pilot.compare(pair)


def simulate(root, minutes, duration, timeout=None, bad_weights=False):
    seconds = [0]
    calls = []
    pins = {"inputs": {}, "weights": {"S": "ok"}}

    def invoke(action, remaining):
        calls.append(action)
        assert remaining > 0
        if action == "prepare":
            (root / "init").mkdir()
            pilot.write(
                root / "init" / "manifest.json",
                {
                    "input_hashes": {},
                    "arms": {"S": {"result_hash": "bad" if bad_weights else "ok"}},
                },
            )
            seconds[0] += 150
            return
        if action == timeout or duration > remaining:
            raise subprocess.TimeoutExpired(action, remaining)
        seconds[0] += duration
        pilot.write(
            root / "comparison.json",
            {"curves": {action: {"curve": {"1984": {"bits_per_byte": 1.2}}}}},
        )

    saves = []
    status = cloud.supervise(
        root,
        minutes * 60,
        pins,
        lambda: saves.append(json.loads((root / "status.json").read_text())),
        stage=lambda: None,
        invoke=invoke,
        now=lambda: seconds[0],
    )
    assert status == saves[-1]
    return status, calls


def test_serial_order_and_pair_budget(tmp_path):
    full, calls = simulate(tmp_path / "full", 115, 800)
    assert calls == ["prepare", *pilot.STARTER_RANKS]
    assert full["state"] == "complete"
    tight, calls = simulate(tmp_path / "tight", 60, 915)
    assert tight["state"] == "budget_stop" and calls == ["prepare", "S", "Q", "Qs"]
    slow, calls = simulate(tmp_path / "slow", 60, 1100)
    assert slow["state"] == "budget_stop" and calls == ["prepare", "S", "RE"]
    assert slow["skipped_pair"] == ["Q", "Qs"]
    for mins in [59, 121]:
        with pytest.raises(ValueError):
            cloud.check_minutes(mins)


def test_interruption_and_replay_protection(tmp_path):
    root = tmp_path / "interrupted"
    status, _ = simulate(root, 100, 840, timeout="Qs")
    assert status["state"] == "interrupted_at_deadline"
    assert status["active"] == "Qs" and set(status["completed"]) == {"S", "Q"}
    with pytest.raises(FileExistsError):
        simulate(root, 100, 840)
    with pytest.raises(ValueError, match="initializations"):
        simulate(tmp_path / "bad", 100, 840, bad_weights=True)


def test_staged_inputs_checked(tmp_path):
    for f in cloud.FILES:
        (tmp_path / f).write_bytes(b"test")
    data = {
        "cpu_check": True,
        "seed": 1729,
        "manifest_sha256": cloud.SHARDS,
        "arms": {a: {"result_hash": a} for a in pilot.STARTER_RANKS},
        "input_hashes": {f: cloud.sha(tmp_path / f) for f in cloud.FILES},
    }
    pilot.write(tmp_path / "linux-preflight.json", data)
    cloud.checked_bundle(tmp_path)
    (tmp_path / "qwen.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="preflight"):
        cloud.checked_bundle(tmp_path)
