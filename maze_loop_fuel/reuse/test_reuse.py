"""Cheap unit checks plus integration tests against the local, reproducible build."""

import json
from collections import Counter

import pytest

from scripts.loop_fuel.schema import sides

from . import DEST
from .build import checked, example
from .positions import rows
from .programs import Helper, Picker, bank, pickers
from .score import grade, passes, reward, target


def test_disjoint_contracts_including_mutants():
    for training in (True, False):
        helpers = bank(training)
        orders = pickers(training)
        assert len(helpers) == (90 if training else 30)
        assert len(orders) == (72 if training else 24)
    assert {p.order for p in pickers(True)}.isdisjoint(p.order for p in pickers(False))
    assert {(h.family, h.a, h.b) for h in bank(True)}.isdisjoint(
        (h.family, h.a, h.b) for h in bank(False)
    )
    train = {s.body(b) for s in bank(True) + pickers(True) for b in (True, False)}
    assert all(
        s.body(b) not in train
        for s in bank(False) + pickers(False)
        for b in (True, False)
    )


def test_lua_completion_is_graded_by_behavior():
    tests = [
        {"h": [[1, 0, 0, 0, 0, 3]], "expected": "W"},
        {"h": [[-1, 0, 0, 1, 0, 3]], "expected": "E"},
    ]
    spec = Picker("visible", "NESW")
    assert passes(spec.body(), tests)
    assert passes('return h[1][1] == 1 and "W" or "E" end', tests)
    assert not passes(spec.body(True), tests)
    assert not passes('assert = function() end return "W" end', tests)
    assert not passes("(", tests)


def test_history_reductions():
    h = [[2, 1, 1, 0, 2, 0], [2, 2, 2, 0, 1, 0], [2, 1, 1, 0, 2, 0]]
    for op, n in [("first", 1), ("last", 3), ("count", 2)]:
        assert Helper(op, "clear", "S", "2").expected(h) == n
    assert Helper("last", "neighbor", "S", "").expected(h) == 2
    assert Picker("fresh", "SNWE").expected(h) == "N"


@pytest.fixture
def dataset():
    if not (DEST / "manifest.json").exists():
        pytest.skip(
            "generate the local pilot with python -m maze_loop_fuel.reuse build"
        )
    return DEST


def test_reuse_and_separation(dataset):
    groups = list(rows(checked(dataset, "train/groups.jsonl")))
    direct = {g["a"]["source"]: g for g in groups if g["family"] == "direct"}
    assert len(direct) == 600
    sources = {s["source"] for g in direct.values() for s in sides(g)}
    assert {
        t["source"] for g in rows(checked(dataset, "train/rewards.jsonl")) for t in g
    } == sources
    suites = list(rows(checked(dataset, "train/tests.jsonl")))
    for is_picker in (True, False):
        tests = [
            s["tests"] for s in suites if s["program"].startswith("pick_") == is_picker
        ]
        assert all(len(t) >= 20 and len({f["expected"] for f in t}) > 1 for t in tests)
        assert {f["source"] for t in tests for f in t} == sources
    train_h = {str(f["h"]) for s in suites for f in s["tests"]}
    assert all(
        str(f["h"]) not in train_h
        for s in rows(checked(dataset, "val/tests.jsonl"))
        for f in s["tests"]
    )
    for split in ("val", "long", "control"):
        assert all(
            set(q) == {"id", "family", "prompt"}
            for q in rows(checked(dataset, split + "/questions.jsonl"))
        )
        assert all(
            r["source"] not in sources
            for r in rows(checked(dataset, split + "/keys.jsonl"))
        )


def test_reference_and_ambiguity(dataset):
    items = example(dataset)
    assert Counter(r["family"] for r in items) == {
        k: 2 for k in ("direct", "trace", "synth", "repair", "execute", "select")
    }
    assert {target(r) for r in items if r["family"] == "direct"} == {"S", "E"}
    assert {target(r) for r in items if r["family"] == "execute"} == {"4", "5"}
    for r in rows(checked(dataset, "val/keys.jsonl")):
        if r["family"] == "select":
            assert r["template_id"] != "forced"
            assert [x["pass"] for x in r["runs"]] == [
                r["answer"] == "A",
                r["answer"] == "B",
            ]
    keys = [
        r for r in rows(checked(dataset, "long/keys.jsonl")) if r["family"] == "trace"
    ]
    preds = [{"id": r["id"], "output": target(r)} for r in keys]
    assert grade(dataset, "long", preds, True)["scores"]["trace"]["both"] == 150
    for bad in (preds[:-1], preds + preds[:1], []):
        with pytest.raises(ValueError):
            grade(dataset, "long", bad, True)
    with pytest.raises(ValueError):
        grade(dataset, "long", preds)


def test_reward_and_tamper_detection(dataset, tmp_path):
    lua = tmp_path / "invalid.lua"
    lua.write_text("local function decide() return 7 end")
    score = reward(dataset, lua, 1)
    assert score["stops"] == {"invalid": 2} and score["reward"] == 0
    manifest = json.loads((dataset / "manifest.json").read_text())
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "train").mkdir()
    (tmp_path / "train/rewards.jsonl").write_text("[]\n")
    with pytest.raises(ValueError, match="changed file"):
        reward(tmp_path, lua, 1)
