"""Regression checks for the Luna correction batches and reviewed exports."""

import json
from collections import Counter
from pathlib import Path

import pytest

with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import apply_sft_review_v6 as build


def test_review_ledger():
    changes = json.loads(
        build.LEDGER.read_text(), object_pairs_hook=build.gen.unique_keys
    )["changes"]
    counts = Counter(
        ("assistant" if k.startswith("GA-") else "lua", p["decision"])
        for k, p in changes.items()
    )
    assert counts == build.BATCHES
    assert sum(p["batch"] == "grader" for p in changes.values()) == 45
    for k, p in changes.items():
        assert p["reason"] and p["private"]
        if p["decision"] == "Grader":
            assert p["batch"] == "grader" and not build.base.TURNS.keys() & p.keys()
        elif p["decision"] == "Prompt":
            assert p["user"]
        else:
            assert p.get("answer") or p.get("first_answer")
        if k.startswith("GA-M"):
            assert p["private"]["requires_revision"]
            assert "follow-up" in p["private"]["criterion"].lower()


def test_sign_requires_exact_length():
    patch = json.loads(build.LEDGER.read_text())["changes"]["GA-M184"]
    answer = patch["answer"]
    checks = patch["private"]["checks"]
    assert checks["exact_words"] == 20
    build.gen.check(answer, checks)
    with pytest.raises(build.gen.Retry):
        build.gen.check(answer + " Today.", checks)
    with pytest.raises(build.gen.Retry):
        build.gen.check(" ".join(answer.split()[:-1]), checks)


def test_grader_cannot_touch_message():
    original = {
        "dataset": "assistant",
        "line": 110,
        "messages": [],
        "private": {"id": "GA-M103"},
        "decision": "Grader",
    }
    old = ("assistant", 110, {"id": "GA-M103", "messages": []}, original["private"])
    bad = {
        "decision": "Grader",
        "batch": "grader",
        "answer": "modified",
        "reason": "invalid",
    }
    with pytest.raises(ValueError, match="Grader-only"):
        build.check_scope(old, old, bad, original)


@pytest.mark.skipif(
    not build.QUEUE.exists(), reason="Local v5 queue and exports required"
)
def test_queue_replay():
    tok = build.audit.tokenizer()
    _, rows, queued = build.prepare(tok)
    assert len(rows) == 2000 and len(queued) == 124
    evidence = build.replay(rows, queued)
    assert len(evidence) == 60
    assert build.luna.PROBES.keys() <= evidence.keys()
    fixed = [r for r in rows if r[2]["id"] in queued]
    results = build.audit.run_checks(fixed, tok, 4, {})
    assert len(results) == 124 and all(not r["issues"] for r in results)
