"""Unit tests for the matched live-state multi-binding counterfactual twins generator."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from scripts.loop_fuel.live_state_twins import (
    HELDOUT_TEMPLATES,
    HELDOUT_VAR_NAMES,
    LIVE_LEVELS,
    TRAIN_TEMPLATES,
    TRAIN_VAR_NAMES,
    UPDATE_LEVELS,
    generate_dataset,
    grade_prediction,
)


def test_live_state_twins_invariants(tmp_path: Path) -> None:
    meta = generate_dataset(
        tmp_path,
        train_pairs_per_cell=10,
        val_pairs_per_cell=4,
        test_pairs_per_cell=6,
        seed=1729,
    )
    assert meta["splits"]["train"]["pairs"] == 12 * 10
    assert meta["splits"]["val_id"]["pairs"] == 12 * 4
    assert meta["splits"]["test_heldout"]["pairs"] == 12 * 6

    all_prompts: dict[str, set[str]] = {}
    for split in ("train", "val_id", "test_heldout"):
        rows = [json.loads(line) for line in (tmp_path / f"{split}.jsonl").read_text().splitlines()]
        all_prompts[split] = {r["prompt"] for r in rows}
        assert len(all_prompts[split]) == len(rows)

        # Group by pair_id and verify counterfactual flips + exact matching metadata
        by_pair: dict[str, list[dict]] = defaultdict(list)
        lens_by_l: dict[int, list[int]] = defaultdict(list)
        for r in rows:
            by_pair[r["pair_id"]].append(r)
            lens_by_l[r["live_vars"]].append(len(r["prompt"]))
            if split == "test_heldout":
                assert r["template"] in HELDOUT_TEMPLATES
                for tv in TRAIN_VAR_NAMES:
                    assert f" {tv} " not in f" {r['prompt']} "
            else:
                assert r["template"] in TRAIN_TEMPLATES
                for hv in HELDOUT_VAR_NAMES:
                    assert f" {hv} " not in f" {r['prompt']} "

        # Every pair flips answer and has identical (L, U, template)
        flip_kinds = set()
        for gid, pair in by_pair.items():
            assert len(pair) == 2, gid
            a, b = pair[0], pair[1]
            assert a["answer"] != b["answer"]
            assert a["live_vars"] == b["live_vars"]
            assert a["updates"] == b["updates"]
            assert a["template"] == b["template"]
            flip_kinds.add(a["flip_kind"])
        assert "assign_flip" in flip_kinds
        assert "transpose" in flip_kinds

        # Verify length matching across L in {1, 2, 4, 8} (mean chars within 15%)
        means = [sum(lens_by_l[lv]) / len(lens_by_l[lv]) for lv in LIVE_LEVELS]
        assert max(means) / min(means) < 1.15, f"Unmatched prompt lengths across L: {means}"

    # Zero cross-split prompt overlap
    assert all_prompts["train"].isdisjoint(all_prompts["val_id"])
    assert all_prompts["train"].isdisjoint(all_prompts["test_heldout"])
    assert all_prompts["val_id"].isdisjoint(all_prompts["test_heldout"])

    # Verify strict integer grader
    assert grade_prediction(" 14", "14") == {"valid": True, "strict_ok": True}
    assert grade_prediction("-3\n", "-3") == {"valid": True, "strict_ok": True}
    assert grade_prediction(" 15", "14") == {"valid": True, "strict_ok": False}
    assert grade_prediction("answer is 14", "14") == {"valid": False, "strict_ok": False}
