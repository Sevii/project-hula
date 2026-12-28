"""Check that reviewed Lua cases still fail closed on changes or weak tests."""

import json
from collections import Counter
from pathlib import Path

import pytest

with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import apply_sft_review_v7 as build
    from scripts import sft_lua_checks as lua


def test_ledger():
    changes = json.loads(
        build.LEDGER.read_text(), object_pairs_hook=build.gen.unique_keys
    )["changes"]
    assert len(changes) == 80
    assert sum(int(k[1:]) <= 100 for k in changes) == 12
    assert Counter(p["action"] for p in changes.values()) == {
        "boundary_test": 7,
        "strict_comparator": 6,
        "empty_input": 2,
        "expected_error": 4,
        "equivalent_boundary": 61,
    }
    for p in changes.values():
        assert p["reason"] and set(p) == {"reason", "action", "private"}
        if p["action"] == "equivalent_boundary":
            assert p["private"]["equivalent_boundary"]["reason"] == p["reason"]


def run(record, check):
    flags, ran = [], []
    lua.validate_lua(
        record, check, build.audit.WASM, lambda *args: flags.append(args), ran
    )
    return [f[1] for f in flags], ran


@pytest.mark.skipif(not build.audit.WASM.exists(), reason="Lua worker required")
def test_review_needs_detectable_failure():
    code = "function clamp(x) if x < 0 then return 0 end return x end"
    record = {
        "id": "I999",
        "messages": [{"content": "Clamp a number to zero."}, {"content": code}],
    }
    check = {"tests": "assert(clamp(0)==0)"}
    assert "boundary_survived" in run(record, check)[0]
    check["equivalent_boundary"] = {
        "change": lua.mutation(code)[1],
        "reason": "Zero already equals the bound.",
    }
    check["review_sha256"] = lua.review_digest(record, check)
    assert run(record, check)[0] == ["direction_survived"]
    check["tests"] += "\nassert(clamp(1)==1)"
    assert run(record, check)[0] == ["stale_review"]
    check["review_sha256"] = lua.review_digest(record, check)
    flags, ran = run(record, check)
    assert not flags and "direction_mutation" in ran
    record["messages"][-1]["content"] += "\n-- revised"
    assert run(record, check)[0] == ["stale_review"]


@pytest.mark.skipif(not build.audit.WASM.exists(), reason="Lua worker required")
def test_expected_error_requires_exact_failure_and_correction():
    record = {
        "id": "X999",
        "messages": [
            {"content": "```lua\nassert(false)\n```"},
            {"content": "The assertion fails."},
        ],
    }
    check = {"corrected_example": "print(42)", "corrected_output": "42"}
    assert run(record, check)[0] == ["snippet_error"]
    check["expected_error"] = "candidate:1: assertion failed!"
    check["review_sha256"] = lua.review_digest(record, check)
    assert run(record, check)[0] == []
    check["corrected_output"] = "43"
    check["review_sha256"] = lua.review_digest(record, check)
    assert run(record, check)[0] == ["correction_failed"]
    check.update(corrected_output="42", expected_error="some other failure")
    check["review_sha256"] = lua.review_digest(record, check)
    assert run(record, check)[0] == ["unexpected_trace"]


@pytest.mark.skipif(not build.QUEUE.exists(), reason="Local v6 exports required")
def test_all_eighty_reviews():
    tok = build.audit.tokenizer()
    ledger, rows, before = build.prepare(tok, 4)
    assert len(before) == 80
    targets = [r for r in rows if r[2]["id"] in ledger["changes"]]
    results = build.audit.run_checks(targets, tok, 4, {})
    assert all(not r["issues"] for r in results)
    ran = Counter(k for r in results for k in r["checks"])
    assert ran["review_integrity"] == 80
    assert ran["direction_mutation"] == 61
    assert ran["expected_error"] == 4
    assert ran["reviewed_mutation"] == 15
