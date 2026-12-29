"""Offline tests of Kestrel spectral fits, controls, measurement and recovery."""

import copy
import itertools
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from models.kestrel25.data import validation_kind, verify_manifest
from models.kestrel25.model import Kestrel25Transformer
from models.kestrel25.recovery import load_checkpoint
from models.kestrel25.tests.test_kestrel25 import _tiny_cfg
from models.kestrel25.tests.test_pretraining_v3 import assert_identical, tiny  # noqa: F401
from models.kestrel25.train import run_training
from scripts.run_kestrel_graft import config
from shared.evaluation.manifest import fingerprint
from shared.queue.manifest import load_manifest
from shared.spectral_graft.cohorts import bits_per_byte, measure_at, pack, scored_bytes
from shared.spectral_graft.comparison import STEPS, crossing, gate, read_curve
from shared.spectral_graft.initialization import (
    capture,
    consensus,
    fit_blocks,
    pca,
    ridge_rows,
    scaled_table,
)
from shared.spectral_graft.pilot import ARMS, EMB, install, make_patch, tensor_hash


@pytest.fixture(autouse=True)
def cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(1729)
    yield
    torch.set_num_threads(threads)


def test_alignment_is_fit_only():
    raw = torch.randn(4, 256, 16)
    table = torch.randn(128, 16)
    q = torch.linalg.qr(torch.randn(16, 16)).Q
    a = pca(raw, table, 200, 12)
    b = pca(raw @ q, table @ q, 200, 12)
    joint = consensus([a, b], 200, 8)
    one = consensus([a], 200, 8)

    def kernel(x):
        mat = x.states[0]
        return mat @ mat.T

    torch.testing.assert_close(kernel(joint), kernel(one), atol=1e-5, rtol=1e-4)
    raw[:, 200:] = torch.randn_like(raw[:, 200:]) * 200
    other = consensus([pca(raw, table, 200, 12), b], 200, 8)
    torch.testing.assert_close(
        joint.states[:, :200], other.states[:, :200], rtol=0, atol=0
    )
    torch.testing.assert_close(joint.table, other.table, rtol=0, atol=0)


def test_tied_solves_and_patch_boundaries():
    model = Kestrel25Transformer(_tiny_cfg()).eval()
    base = copy.deepcopy(model)
    x = torch.randint(8, 125, (8, 16))
    mask = torch.ones_like(x, dtype=torch.bool)
    mask[:, 0] = False
    stream = [(x, mask)]
    states = capture(model, stream)[0]
    assert states.shape == (4, 120, 64)
    proj = pca(states, model.tok_emb.weight.detach(), 90, 16)
    targets = consensus([proj], 90, 8)
    with torch.no_grad():
        model.tok_emb.weight[:, :8].copy_(
            scaled_table(targets, model.tok_emb.weight, x[mask][:90])
        )
    b = make_patch(model, base, "B", 8)
    report = fit_blocks(model, stream, targets.states, 90)
    assert len(report) == 5 and len(report["sync_core.w_down"]) == 4
    d = make_patch(model, base, "D", 8)
    assert set(d["patch"]) == set(ARMS["D"]) and torch.equal(
        d["patch"][EMB], b["patch"][EMB]
    )
    clone = copy.deepcopy(base)
    install(clone, d)
    torch.testing.assert_close(model.state_dict(), clone.state_dict(), rtol=0, atol=0)
    with pytest.raises(ValueError, match="Seeded"):
        install(clone, d)
    d["patch"][EMB][0, 0] = float("nan")
    with pytest.raises(ValueError, match="Invalid graft"):
        install(base, d)
    with torch.no_grad():
        model.tok_emb.weight[0, 9].add_(1)
    with pytest.raises(ValueError, match="outside"):
        make_patch(model, base, "D", 8)
    features = torch.randn(4, 64, 12)
    rows = torch.randn(5, 12)
    fitted = ridge_rows(features, features @ rows.T, 1e-6)
    torch.testing.assert_close(fitted, rows, atol=1e-5, rtol=1e-5)


def test_bpb_masks_and_bytes():
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file("data/lua_sft/tokenizer.json")
    seq = tok.encode("a café", add_special_tokens=False).ids
    assert scored_bytes(tok, seq) == len(" café".encode())
    ids, mask = pack([([8, 9, 10], 2), ([11, 12], 1)], 8)
    assert ids[mask].tolist() == [9, 10, 12]
    model = Kestrel25Transformer(_tiny_cfg()).train()
    total = bits_per_byte(model, {"tokens": ids, "mask": mask, "bytes": 5}, depth=2)
    assert model.training
    logits = model(ids[:, :-1], r_burrow=2, use_flex_mask=False)[0]
    ce = F.cross_entropy(logits[mask[:, 1:]], ids[mask], reduction="sum")
    assert total == pytest.approx(ce.item() / (math.log(2) * 5))
    mask[:, 4] = True
    with pytest.raises(ValueError):
        bits_per_byte(model, {"tokens": ids, "mask": mask, "bytes": 5})


def test_milestones_and_gate():
    cfg = config(1729)
    assert cfg.to_dict() == json.loads(json.dumps(cfg.to_dict()))
    n = 0
    points = {0: 0}
    for step in range(1, 1985):
        end = n + cfg.current_batch_tokens(n)
        if measure_at(step, n, end, validation_kind(cfg, step, 1984, n, end)):
            points[step] = end
        n = end
    assert STEPS.items() <= points.items()
    assert len(points) == 15
    jobs = load_manifest(Path("queues/kestrel25_spectral_v1.yaml")).jobs
    assert len(jobs) == 6 and all(
        a.name in b.depends_on for a, b in itertools.pairwise(jobs)
    )

    def result(value):
        return {
            "rows": {},
            "curve": {
                s: {"bits_per_byte": value, "tokens_seen": t, "cursor_hash": str(s)}
                for s, t in points.items()
            },
        }

    results = {a: result(v) for a, v in zip(ARMS, [1.3, 1.1, 1.2, 1.1], strict=True)}
    assert all(gate(results).values())
    results["D"]["curve"][1556]["bits_per_byte"] = 1.11
    assert not all(gate(results).values())
    results["B"]["curve"][1556]["cursor_hash"] = "different"
    with pytest.raises(ValueError, match="Unpaired"):
        gate(results)


def test_train_and_resume_graft(tiny, tmp_path, monkeypatch):  # noqa: F811
    torch.manual_seed(tiny.seed)
    baseline = Kestrel25Transformer(tiny.model, tiny.kernels)
    updated = copy.deepcopy(baseline)
    with torch.no_grad():
        updated.tok_emb.weight[:, :8].mul_(1.2)
    ids, mask = pack([([3, 4, 5, 6], 3)], 8)
    patch = make_patch(updated, baseline, "B", 8)
    path = tmp_path / "B.pt"
    artifact = {
        **patch,
        "format": "kestrel-spectral-v1",
        "manifest_sha256": verify_manifest(tiny),
        "seed": tiny.seed,
        "cohort": {"tokens": ids, "mask": mask, "bytes": 6},
        "cohort_hash": fingerprint([tensor_hash(ids), tensor_hash(mask), 6]),
    }
    torch.save(artifact, path)
    cfg = replace(tiny, spectral_init=str(path))
    run = run_training(cfg)
    logs = [json.loads(r) for r in (run / "evals.jsonl").read_text().splitlines()]
    assert [
        (r["step"], r["is_ema"]) for r in logs if r.get("validation") == "spectral_bpb"
    ] == [(0, False), (8, False), (8, True)]
    start = run / "ckpt_step_4.pt"
    monkeypatch.setattr(
        "shared.spectral_graft.pilot.install",
        lambda *_: pytest.fail("reapplied on resume"),
    )
    resumed = replace(
        cfg.from_checkpoint(load_checkpoint(start)),
        run_name="resume",
        resume_from=str(start),
    )
    assert_identical(run, run_training(resumed))
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="artifact changed"):
        run_training(replace(resumed, run_name="changed"))


def test_read_curve_and_depth_boundaries(tmp_path):
    # Exercise the two distinct formats of the original trainer's final validation rows.
    meta = {
        "seed": 1729,
        "cohort_hash": "cohort",
        "manifest_sha256": "data",
        "pilot_params": 25_210_552,
        "arms": {"D": {"sha256": "init"}},
    }
    (tmp_path / "config.json").write_text(
        json.dumps({"spectral_sha256": "init", "seed": 1729})
    )
    (tmp_path / "summary.json").write_text(
        json.dumps(
            {
                "manifest_sha256": "data",
                "params": 25_210_552,
                "tokens_seen": STEPS[1984],
                "minutes": 18,
                "peak_alloc_gib": 7.1,
                "rows_by_pool": {},
            }
        )
    )
    rows = [
        {
            "step": step,
            "tokens_seen": seen,
            "arm": "D",
            "cohort_hash": "cohort",
            "validation": "spectral_bpb",
            "bits_per_byte": loss,
            "is_ema": False,
            "last_depth": depth,
            "elapsed_s": step / 2,
        }
        for (step, seen), loss, depth in zip(
            STEPS.items(), [3.0, 1.5, 1.0, 0.9], [None, 16, 16, 8], strict=True
        )
    ]
    rows.extend(
        [
            dict(rows[-1], is_ema=True),
            {"step": 1984, "validation": "full", "val_loss_rb12": 3.14},
            {"step": 1984, "is_ema": True, "val_loss_rb12": 3.05},
        ]
    )
    (tmp_path / "evals.jsonl").write_text("\n".join(map(json.dumps, rows)))
    result = read_curve(tmp_path, "D", meta)
    assert result["weighted_final"] == {"ema": 3.05, "raw": 3.14}
    cross = crossing(result["curve"], 1.25)
    assert cross["interpolated_positions"] == (STEPS[1556] + STEPS[1679]) // 2
    result["curve"][1556]["last_depth"] = 8
    assert "interpolated_positions" not in crossing(result["curve"], 1.25)
    assert crossing(result["curve"], 0.95) is None


def test_documents_drop_partial_edges_and_masks():
    from types import SimpleNamespace

    import numpy as np

    from shared.spectral_graft.cohorts import documents

    # A streaming block can start and end in the middle of unrelated documents.
    seq = np.array([8] * 18 + [1] + [9] * 20 + [1] + [10] * 17)
    stream = SimpleNamespace(
        num_blocks=3,
        pack_mode="stream",
        eos_id=1,
        _read_block_by_id=lambda i: (seq[:-1], seq[1:], None),
    )
    assert list(documents(stream, [2])) == [((2, 19, 39), [9] * 20)]
    stream.pack_mode = "binpack"
    assert len(list(documents(stream, [2]))) == 2
    with pytest.raises(ValueError):
        list(documents(stream, [3]))
