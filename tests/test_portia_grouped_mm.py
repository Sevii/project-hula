"""CPU tests for the controlled routed expert experiment."""

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from scripts import portia_grouped_mm as exp
from shared.queue.manifest import load_manifest


def fixture():
    rng = torch.Generator().manual_seed(123)

    def rand(*shape):
        return torch.randn(shape, generator=rng).bfloat16()

    return {
        "gate_up": rand(4, 32, 16),
        "down": rand(4, 16, 16),
        "samples": [
            {
                "x": rand(32, 16),
                "dy": rand(32, 16),
                "offsets": torch.tensor([7, 7, 22, 32], dtype=torch.int32),
            }
        ],
    }


def test_replay_control(monkeypatch):
    cases, weights = exp.cases_for(fixture(), "cpu")
    assert cases["cycle_1"][2] == [7, 0, 15, 10]
    assert cases["empty"][2] == [0, 16, 0, 16]
    assert cases["balanced"][2] == [8] * 4
    assert cases["skew"][2] == [16, 6, 5, 5]

    def forbidden(*args, **kwargs):
        raise AssertionError("Loop used grouped_mm")

    monkeypatch.setattr(F, "grouped_mm", forbidden, raising=False)
    x, dy, sizes, _ = cases["cycle_1"]
    out = exp.replay("loop", cases["cycle_1"], weights)
    assert out["dgate_up"][1].count_nonzero() == out["ddown"][1].count_nonzero() == 0
    assert out["dx"].shape == x.shape
    assert dy.shape == out["output"].shape
    assert all(v.isfinite().all() for v in out.values())
    assert sum(sizes) == 32


@pytest.mark.skipif(not hasattr(F, "grouped_mm"), reason="requires PyTorch grouped_mm")
def test_paired_gradients(tmp_path):
    cases, weights = exp.cases_for(fixture(), "cpu")
    exp.check(cases, weights, tmp_path)
    report = json.loads((tmp_path / "parity.json").read_text())
    assert report.keys() == cases.keys()
    for row in report.values():
        assert set(row) == {"output", "dx", "dgate_up", "ddown"}
        assert all(v["relative_l2"] <= exp.TOLERANCE for v in row.values())


def test_bad_offsets():
    payload = fixture()
    payload["samples"][0]["offsets"][2] = 6
    with pytest.raises(ValueError, match="Invalid routing"):
        exp.cases_for(payload, "cpu")


def test_queue():
    (job,) = load_manifest(Path("queues/portia28_grouped_mm_v1.yaml")).jobs
    assert job.group == "gpu" and job.depends_on == ["pueue:323"]
    assert job.cmd[job.cmd.index("--checkpoint") + 1] in job.requires_paths
    assert job.artifact == job.run_dir + "/summary.json"
    assert int(job.cmd[-1]) * exp.BLOCK % 9 == 0
