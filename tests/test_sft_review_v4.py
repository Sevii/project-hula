"""Replay the v3 follow-up fixes and ensure the next review is independent."""

import json
from collections import Counter
from pathlib import Path

import pytest

with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import apply_sft_review_v4 as build
    from scripts import review_sft_sample_v3 as sample
    from scripts import sft_lua_checks as checks


def test_review_sets():
    ledger = json.loads(build.LEDGER.read_text())
    assert Counter(p["rule"] for p in ledger["changes"].values()) == {
        "error_location": 4,
        "row_fields": 3,
        "aliased_result": 2,
        "truthy_predicate": 1,
        "sparse_length": 1,
        "new_commitment": 1,
    }
    assert set(ledger["changes"]).isdisjoint(sample.NOTES)
    assert set(sample.PROBES) == {k for k in sample.NOTES if k[0] in "IFE"}
    assert set(sample.FAULTS) == {k for k in sample.NOTES if k[0] == "T"}
    assert Counter(v[0] for v in sample.NOTES.values()) == {
        "Keep": 33,
        "Answer": 9,
        "Prompt": 6,
        "Grader": 2,
    }


def test_trace_drift(monkeypatch):
    monkeypatch.setattr(checks.lua, "run_lua", lambda src, wasm: ("ok", "changed"))
    r = {
        "id": "X999",
        "messages": [{"content": "```lua\nprint(1)\n```"}, {"content": "One."}],
    }
    flags = []
    checks.validate_lua(
        r, {"expected_trace": "1"}, None, lambda *args: flags.append(args), []
    )
    assert flags[0][:2] == ("fail", "trace_changed")


@pytest.mark.skipif(
    not (build.prior.OUT / "new_findings.jsonl").exists(), reason="v3 bundles required"
)
def test_followup_validation():
    tok = build.audit.tokenizer()
    ledger, rows, original = build.prepare(tok, 4)
    fixed = [row for row in rows if row[2]["id"] in ledger["changes"]]
    assert len(original) == len(fixed) == 12
    results = build.audit.run_checks(fixed, tok, 4, {})
    assert all(not r["issues"] for r in results)
    assert sum("expected_trace" in r["checks"] for r in results) == 4


@pytest.mark.skipif(
    not (build.OUT / "review.md").exists(), reason="v4 bundles required"
)
def test_disjoint_stratified_sample():
    rows = sample.draw()
    assert Counter(ds for ds, _, _, _ in rows) == {"lua": 25, "assistant": 25}
    assert len({r["primary_intent"] for _, _, r, _ in rows}) == 17
    assert {r["id"] for _, _, r, _ in rows} == sample.NOTES.keys()
    assert sample.excluded_ids().isdisjoint(sample.NOTES)
