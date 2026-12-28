"""Check review coverage independently of the reviewer assignments."""

from collections import Counter
from pathlib import Path

import pytest

with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import review_sft_luna as review


@pytest.mark.parametrize(
    "rows",
    [
        "",
        "I101\tKeep\tLooks right\nI101\tAnswer\tWrong return",
        "I102\tAnswer\tWrong return",
        "I101\tOther\tUnclear",
        "I101\tKeep\t ",
    ],
)
def test_reject_invalid_review(tmp_path, rows):
    tsv = tmp_path / "decisions.tsv"
    tsv.write_text(rows)
    with pytest.raises(ValueError):
        review.read_decisions(tsv, {"I101"})


@pytest.mark.skipif(
    not (review.ROOT / "review.jsonl").exists(), reason="Local Luna review required"
)
def test_complete_review():
    records = review.collect()
    assert Counter(r["reviewer"] for r in records) == {
        f"gpt-6-luna/{c}": 475 for c in "abc"
    }
    prior = review.build.sample.excluded_ids() | set(review.build.sample.NOTES)
    covered = set()
    for ds in ("lua", "assistant"):
        path = review.build.OUT / f"{ds}_sft" / "candidates_1000"
        rows = list(review.build.audit.read_bundle(path, ds))
        for r in records:
            if r["dataset"] != ds:
                continue
            _, _, item, grader = rows[r["line"] - 1]
            assert r["line"] > 100 and item["id"] == r["id"]
            assert item["messages"] == r["messages"] and grader == r["private"]
            assert r["id"] not in prior | covered
            covered.add(r["id"])
        assert all(row[2]["id"] in covered | prior for row in rows[100:])
    assert len(covered) == 1425
    assert {r["id"] for r in records if "probe" in r} == review.PROBES.keys()
