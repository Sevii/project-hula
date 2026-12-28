"""Check the third quality sample corrections and replay their independent probes."""

import json
from collections import Counter
from pathlib import Path

import pytest

with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import apply_sft_review_v5 as build


CHANGES = json.loads(build.LEDGER.read_text())["changes"]
QUEUE = build.sample.REPORT / "queue.jsonl"


def test_review_decisions():
    decisions = {k: p["decision"] for k, p in CHANGES.items()}
    assert decisions == {
        k: d for k, (d, _) in build.sample.NOTES.items() if d != "Keep"
    }
    assert Counter(decisions.values()) == {"Prompt": 6, "Answer": 9, "Grader": 2}
    assert {k for k, p in CHANGES.items() if p["batch"] == "grader"} == {"E199", "P102"}


def test_two_sentence_notes():
    patch = CHANGES["GA-M131"]
    for prefix in ["first_", ""]:
        build.gen.check(patch[prefix + "answer"], patch["private"][prefix + "checks"])
    with pytest.raises(build.gen.Retry, match="sentence count"):
        build.gen.check(
            "Mr. and Mrs. Patel will arrive on Saturday at 6 p.m. and would like a quiet room away from the lift.",
            patch["private"]["checks"],
        )


@pytest.mark.skipif(not build.audit.WASM.exists(), reason="Lua worker required")
def test_independent_histogram_iterators():
    code = (
        CHANGES["I366"]["answer"]
        + """
local counts = layer_color_counts({{paths={{color="z"},{color="a"},{color="z"}}}})
local first, second = pairs(counts), pairs(counts)
assert(first()=="z" and second()=="z")
assert(second()=="a" and first()=="a")
assert(first()==nil and second()==nil)
"""
    )
    assert build.audit.lua.run_lua(code, build.audit.WASM)[0] == "ok"


@pytest.mark.skipif(
    not QUEUE.exists() or not build.audit.WASM.exists(),
    reason="Sample and Lua worker required",
)
def test_diagnostic_grader():
    rows = [json.loads(s) for s in QUEUE.read_text().splitlines()]
    code = next(r for r in rows if r["id"] == "E199")["messages"][-1]["content"]
    tests = CHANGES["E199"]["private"]["tests"]

    def accepts(replacement):
        src = code.replace('"error: missing input"', replacement)
        return build.audit.lua.run_lua(src + "\n" + tests, build.audit.WASM)[0] == "ok"

    assert accepts('nil, "Input required"')
    assert accepts('"Expected an argument"')
    assert not accepts("nil")
    assert not accepts('"  "')


@pytest.mark.skipif(not QUEUE.exists(), reason="v4 and sample bundles required")
def test_rechecked_sample():
    tok = build.audit.tokenizer()
    _, rows = build.prepare(tok)
    evidence = build.replay(rows)
    assert len(evidence) == 50
    assert evidence["I366"] == "Probe passed"
    assert evidence["T142"] == "Fault caught"
    selected = [r for r in rows if r[2]["id"] in evidence]
    results = build.audit.run_checks(selected, tok, 4, {})
    assert len(results) == 50 and all(not r["issues"] for r in results)
