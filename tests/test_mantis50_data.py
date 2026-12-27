"""Check the matched schedules offline and exercise actual batch transitions on tiny shards."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

from models.mantis50 import data
from shared.data import cumulative_counts

PAIRED = {"prontoqa", "lua_exec_pairs"}


@pytest.mark.parametrize("stage", ["pilot", "full"])
def test_budgets_match_cpu_replay(stage):
    cfg = data.Mantis50DataConfig(stage)
    path = Path(__file__).parents[1] / "docs" / "audits" / f"mantis50_{stage}_v1.json"
    audit = json.loads(path.read_text())
    assert audit["manifest_sha256"] == data.MANIFEST_SHA256
    assert list(audit["config"]["domain_weights"]) == list(cfg.domain_weights)
    assert audit["config"]["domain_weights"] == cfg.domain_weights
    assert audit["config"]["cooldown_domain_weights"] == cfg.cooldown_domain_weights
    assert sum(cfg.domain_weights.values()) == pytest.approx(1)
    assert sum(cfg.cooldown_domain_weights.values()) == pytest.approx(1)
    assert cfg.domain_weights["openfrontier"] == 0
    assert cfg.cooldown_domain_weights["openfrontier"] > 0

    schedule = cfg.build_depth_schedule()
    assert len(schedule) == audit["updates"]
    debt, pools, depths = {}, Counter(), Counter()
    seen = 0
    for step, depth in enumerate(schedule.depths):
        assert seen < cfg.total_tokens
        cooldown = seen >= cfg.stable_end_tokens
        assert (step >= schedule.cooldown_step) == cooldown
        assert (step >= schedule.growth_step) == (seen >= cfg.growth_tokens)
        size = cfg.current_batch_tokens(seen)
        weights = cfg.cooldown_domain_weights if cooldown else cfg.domain_weights
        counts = cumulative_counts(weights, PAIRED, size // cfg.seq_len, debt)
        assert sum(counts.values()) * cfg.seq_len == size
        assert all(counts[d] % 2 == 0 for d in PAIRED)
        for name, count in counts.items():
            easy = name in data.EASY_DOMAINS and seen < cfg.easy_split_end_tokens
            pools[name, "train_easy" if easy else "train"] += count
        seen += size
        depths[str(depth)] += size
    assert cfg.total_tokens <= seen == audit["scheduled_slots"]
    assert depths == audit["depth_slots"]
    assert len(pools) == len(audit["pools"]) == 16
    for key, info in audit["pools"].items():
        domain, split = key.split("/")
        assert pools[domain.removesuffix("_2048"), split] == info["rows"]
        assert 0 < info["rows"] <= info["capacity_rows"]


def test_stream_matches_preflight_through_resume(tmp_path, monkeypatch):
    # Use the real 2048-token shape with just ten full batch equivalents.
    monkeypatch.setitem(data.HORIZONS, "fixture", 655_360)
    monkeypatch.setattr(data, "verify_manifest", lambda cfg: data.MANIFEST_SHA256)
    cfg = data.Mantis50DataConfig("fixture", data_dir=str(tmp_path))
    rng = np.random.default_rng(123)
    for name in cfg.domain_weights:
        splits = ["train", "train_easy"] if name in data.EASY_DOMAINS else ["train"]
        for split in splits:
            folder = tmp_path / name / split
            folder.mkdir(parents=True)
            if name in PAIRED:
                (folder / "paired_manifest.json").write_text("{}")
            for sub in ("twin_a", "twin_b") if name in PAIRED else ("",):
                root = folder / sub
                root.mkdir(exist_ok=True)
                ids = rng.integers(3, 8192, size=80 * cfg.seq_len + 1, dtype=np.uint16)
                ids.tofile(root / "ids.bin")
                (root / "manifest.json").write_text(
                    json.dumps({"shards": [{"file": "ids.bin", "tokens": len(ids)}]})
                )
    loader = data.open_training_stream(cfg)
    assert loader.cumulative and loader.single_pass
    assert loader.role_weights["loop_fuel"].w_answer == 6.0
    assert loader.role_weights["openfrontier"].w_answer == 1.5
    assert loader.role_weights["code"].w_answer == 1.0
    seen = 0
    for step in range(len(cfg.build_depth_schedule())):
        saved = {"step": step, "loader_state": loader.state_dict()}
        batch = data.next_batch(cfg, loader, seen, "cpu")
        if step:
            resumed = data.open_training_stream(cfg, saved)
            other = data.next_batch(cfg, resumed, seen, "cpu")
            for a, b in zip(batch.microbatches, other.microbatches, strict=True):
                assert a.domains == b.domains
                assert torch.equal(a.input_ids, b.input_ids)
        assert batch.global_valid_tokens == cfg.current_batch_tokens(seen)
        assert loader.weights == (
            cfg.cooldown_domain_weights
            if seen >= cfg.stable_end_tokens
            else cfg.domain_weights
        )
        seen += batch.global_valid_tokens
    assert loader.rows_used == {k: v["rows"] for k, v in data.budget_plan(cfg).items()}
    with pytest.raises(StopIteration):
        data.next_batch(cfg, loader, seen, "cpu")


def test_wrong_manifest_and_invalid_batch_are_rejected(monkeypatch):
    monkeypatch.setattr(data, "verify_manifest", lambda cfg: "other")
    with pytest.raises(ValueError, match="manifest"):
        data.open_training_stream(data.Mantis50DataConfig())
    with pytest.raises(ValueError, match="microbatch"):
        data.Mantis50DataConfig(micro_batch_size=1)
