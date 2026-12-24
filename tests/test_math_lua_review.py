"""The quality review is a read-only pilot view. It must preserve incomplete grades."""

from pathlib import Path

import pytest

from scripts import review_math_lua_pilot as review
from shared.evaluation.math_lua import runner, suite


def test_review_resolves_ids_once():
    records = [
        {"task": "gsm8k", "id": f"gsm8k-{prefix}0000"} for prefix in review.MATH_HOLDS
    ] + [
        {"task": "mbpp-lua", "id": f"mbpp_{number}_test"} for number in review.LUA_HOLDS
    ]
    assert set(review.holds(records)) == {p["id"] for p in records}
    with pytest.raises(ValueError, match="missing"):
        review.holds(records[1:])
    colliding = dict(records[0], id=records[0]["id"] + "a")
    with pytest.raises(ValueError, match="ambiguous"):
        review.holds([*records, colliding])


def test_rejects_confirmation(monkeypatch, tmp_path):
    monkeypatch.setattr(
        review.report, "load_result", lambda _: ({"split": "confirm"}, [], [])
    )
    with pytest.raises(ValueError, match="pilot"):
        review.review(tmp_path, tmp_path)


@pytest.mark.skipif(
    not (review.ROOT / suite.DEFAULT / "manifest.json").exists(),
    reason="local freeze absent",
)
def test_review_coverage_and_missing_grades(monkeypatch):
    bundle = review.ROOT / suite.DEFAULT
    _, prompts = suite.load_prompts(bundle, "pilot")
    excluded = review.holds(prompts)
    info = {
        **runner.describe(prompts),
        "manifest_hash": review.MANIFEST,
        "split": "pilot",
        "checkpoint_hash": "example",
        "items_hash": "example",
        "chat": False,
    }
    rows = []
    for p in prompts:
        hit = int(p["id"] in excluded or p["task"] == suite.BBH[0])
        r = {k: p[k] for k in ("id", "group", "task")}
        r.update(
            valid=hit,
            correct=hit,
            status="pass" if hit else "empty",
            stop="eos",
            prediction=None,
            new_tokens=1,
            grade_s=0,
            prefill_s=0,
            decode_s=0,
            diagnostic_s=0,
            constant=0,
        )
        rows.append(r)
    monkeypatch.setattr(review.report, "load_result", lambda _: (info, rows, []))
    result = review.review(Path("test"), bundle)
    assert result["n_core"] == 468
    assert [result["tasks"][t]["n"] for t in suite.CORE] == [93, 100, 100, 100, 75]
    assert result["domains"] == pytest.approx(
        {"math": 0, "logic": 1 / 3, "lua": 0, "overall": 1 / 9}
    )
    assert sum(r["correct"] for r in rows) == 132
    sample = next(
        r for r in rows if r["task"] == "mbpp-lua" and r["id"] not in excluded
    )
    sample.update(valid=None, correct=None, status="unavailable")
    result = review.review(Path("test"), bundle)
    assert result["tasks"]["mbpp-lua"]["score"] is None
    assert set(result["domains"]) == {"math", "logic"}
    sample["group"] = "changed"
    with pytest.raises(ValueError, match="records"):
        review.review(Path("test"), bundle)
