"""Regression checks for the pinned expansion review and offline replay."""

import json
from collections import Counter
from pathlib import Path

import pytest

with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import apply_sft_review as review
    from scripts import sft_lua_checks as code

LEDGER = json.loads(review.LEDGER.read_text())
PATCHES = LEDGER["changes"]


def test_batch_coverage():
    assert Counter((k.startswith("GA-"), p["batch"]) for k, p in PATCHES.items()) == {
        (False, "review"): 26,
        (True, "review"): 13,
        (False, "grader"): 80,
        (True, "grader"): 51,
    }
    for k, p in PATCHES.items():
        assert p["reason"] and p["rules"]
        if p["batch"] == "review":
            assert p.keys() & review.TURNS.keys()
        if k.startswith("GA-M"):
            assert "Follow-up" in p["private"]["criterion"] and p["private"]["checks"]
        for issue in p.get("expected", []):
            assert issue["level"] != "fail"
            if issue["rule"] == "boundary_survived":
                assert {"fault_substitution", "additional_mutant"} & p["private"].keys()
            elif issue["rule"] == "snippet_error":
                assert p["private"]["corrected_example"]
            else:
                assert issue["rule"] == "edit_unchanged_passes" and k in (
                    "E157",
                    "E202",
                )


def test_reconciliation_rejects_changes():
    issue = {"level": "review", "rule": "snippet_error", "detail": "original error"}
    ledger = {"pilot_findings": {}, "changes": {"X1": {"expected": [issue]}}}
    review.reconcile([{"id": "X1", "issues": [issue]}], ledger)
    for issues in (
        [],
        [dict(issue, detail="different")],
        [issue, dict(issue, level="fail")],
    ):
        with pytest.raises(ValueError, match="X1"):
            review.reconcile([{"id": "X1", "issues": issues}], ledger)


def test_targeted_fault_requires_an_assertion(monkeypatch):
    monkeypatch.setattr(code.lua, "verify", lambda *args: None)
    record = {
        "id": "I998",
        "messages": [
            {"content": "Add one."},
            {"content": "function f(x) return x+1 end"},
        ],
    }
    check = {"tests": "assert(f(1)==2)", "fault_substitution": ["x+1", "x-1"]}
    for status, output, ok in (
        ("error", "assertion failed!", True),
        ("ok", "", False),
        ("error", "nil value", False),
        ("syntax", "", False),
    ):
        flags = []

        def fake_run(src, wasm, state=status, message=output):
            assert "x-1" in src
            return state, message

        monkeypatch.setattr(code.lua, "run_lua", fake_run)
        code.validate_lua(
            record, check, None, lambda *args, flags=flags: flags.append(args), []
        )
        assert (not flags) == ok


@pytest.mark.skipif(
    not (review.audit.DATA / "lua_sft/expansion_900/manifest.json").exists(),
    reason="Local exports required",
)
def test_source_and_review_alignment():
    tok = review.audit.tokenizer()
    rows = review.load_rows(LEDGER, tok)
    assert len(rows) == 2000
    queue = review.audit.DATA / "sft_validation/expansion/queue.jsonl"
    if queue.exists():
        expected = {
            row["id"]: row["status"]
            for row in map(json.loads, queue.read_text().splitlines())
        }
        assert expected == {k: p["batch"] for k, p in PATCHES.items()}
    for ds in ("lua", "assistant"):
        before = list(
            review.audit.read_bundle(
                review.audit.DATA / f"{ds}_sft" / "candidates_1000", ds
            )
        )
        after = [r for r in rows if r[0] == ds]
        for original, result in zip(before, after, strict=True):
            r, c = result[2:]
            key = r["id"]
            if key not in PATCHES:
                assert result == original
                continue
            assert result[1] > 100 and r["id"] == original[2]["id"] == c["id"]
            assert r["tokens"] == review.gen.measure(r["messages"], tok)
            if "append_test" in PATCHES[key].get("private", {}):
                assert c["tests"].startswith(original[3]["tests"] + "\n")
            if key.startswith("GA-M"):
                with pytest.raises(review.gen.Retry):
                    review.gen.check("Unrelated answer.", c["checks"])
                # A previous reply can satisfy the topic keywords while ignoring the edit.
                stale = dict(r, messages=[*r["messages"][:3], r["messages"][1]])
                failures = []
                review.audit.validate_assistant(
                    stale, c, lambda *args, failures=failures: failures.append(args), []
                )
                assert any(f[0] == "fail" for f in failures), key


@pytest.mark.skipif(not review.audit.WASM.exists(), reason="Optional local Lua worker")
def test_weighted_schedule_against_exhaustive_subsets():
    from itertools import combinations
    from random import Random

    rng = Random(193)
    script = [PATCHES["I193"]["answer"]]
    for _ in range(50):
        events = [
            (rng.choice("AB"), rng.randrange(9), rng.randrange(10)) for _ in range(8)
        ]
        valid = [e for e in events if e[1] < e[2]]
        best = 0
        for n in range(1, len(valid) + 1):
            for subset in combinations(valid, n):
                if len({e[0] for e in subset}) > 1:
                    continue
                if all(
                    a[2] <= b[1] or b[2] <= a[1] for a, b in combinations(subset, 2)
                ):
                    best = max(best, sum(end - start for _, start, end in subset))
        items = ",".join(
            f'{{room="{room}",start={start},finish={end}}}'
            for room, start, end in events
        )
        script.append(f"assert(longest_span({{{items}}},{best})=={best})")
        script.append(f"assert(longest_span({{{items}}},{best + 1})==0)")
    assert review.lua.run_lua("\n".join(script), review.audit.WASM) == ["ok", ""]
