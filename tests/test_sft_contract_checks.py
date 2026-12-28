"""Regression and independent examples for the second sample review."""

import json
from pathlib import Path

import pytest

with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import apply_sft_review_v3 as build
    from scripts import sft_contract_checks as rules
    from scripts import sft_lua_checks as lua


def signals(intent, prompt, answer, *, intro=(), criterion=""):
    found = []
    record = {
        "primary_intent": intent,
        "messages": [{"content": s} for s in (*intro, prompt, answer)],
    }
    rules.assistant_contracts(
        record,
        {"criterion": criterion, "checks": {}},
        lambda *args: found.append(args[1]),
        [],
    )
    return found


@pytest.mark.parametrize(
    "intent,prompt,answer,expected",
    [
        (
            "uncertainty",
            "Deadline was April 3.",
            "Finished April 19 against April 3, two weeks late.",
            ["delay_duration"],
        ),
        (
            "uncertainty",
            "Planned finish February 28.",
            "February 28 to March 1 is two days late.",
            [],
        ),
        (
            "uncertainty",
            "Deadline was April 3.",
            "Finished April 19, 14 days after its April 3 target.",
            ["delay_duration"],
        ),
        (
            "uncertainty",
            "Deadline was April 3.",
            "Finished April 19, 16 days after its April 3 target.",
            [],
        ),
        (
            "rewrite",
            "Send a status report on the ferry.",
            "We will notify you tomorrow.",
            ["new_commitment"],
        ),
        ("rewrite", "We will notify customers.", "We will notify you tomorrow.", []),
        (
            "summary",
            "Give only the main disagreement.",
            "Red versus blue. No decision was reached.",
            ["summary_scope"],
        ),
        (
            "summary",
            "Summarize the whole meeting.",
            "Red versus blue. No decision was reached.",
            [],
        ),
        (
            "instruction",
            "Split 11 pens fairly among four people.",
            "Give them 3 pens each.",
            ["allocation_total"],
        ),
        (
            "instruction",
            "Split 12 pens fairly among four people.",
            "Give them 3 pens each.",
            [],
        ),
        (
            "instruction",
            "Divide 11 pens evenly among four people.",
            "About 3 pens per person.",
            ["uneven_split"],
        ),
    ],
)
def test_assistant_contracts(intent, prompt, answer, expected):
    assert signals(intent, prompt, answer) == expected


def test_followup_budget():
    intro = ("One pen per person per session.", "One pen per person per week.")
    prompt = "What can I get with only £20?"
    assert set(signals("multi_turn", prompt, "Total £21.", intro=intro)) == {
        "budget_rate",
        "budget_followup",
        "budget_overrun",
    }
    assert signals(
        "multi_turn",
        prompt,
        "Five pens at £2 each cost £12.",
        intro=("Plan a purchase.", "Pens."),
        criterion="Stay under £20.",
    ) == ["unit_cost"]
    assert (
        signals(
            "multi_turn",
            prompt,
            "Five pens at £2 each cost £10.",
            intro=("Plan a purchase.", "Pens."),
            criterion="Stay under £20.",
        )
        == []
    )


def language_flags(kind, prompt, response, **checks):
    flags = []
    record = {
        "id": kind + "991",
        "messages": [{"content": s} for s in (prompt, response)],
    }
    rules.lua_contracts(
        record, checks, build.audit.WASM, lambda *args: flags.append(args[1]), []
    )
    return flags


def test_schema_and_callback_coverage():
    assert language_flags(
        "C", "A table maps IDs to strings. Update each entry's label.", "Which label?"
    ) == ["scalar_record"]
    assert language_flags(
        "I",
        "Records with integer score and rank fields.",
        "",
        tests='local x={rank="blue"}',
    ) == ["field_type"]
    assert language_flags(
        "E",
        "Add a callback.",
        "function visit() end",
        tests="visit(function(x, n) end)",
    ) == ["callback_contract"]
    assert (
        language_flags(
            "E",
            "Add a callback fn(x, n).",
            "function visit() end",
            tests="visit(function(x, n) end)",
        )
        == []
    )


def test_keyed_copy_does_not_reorder_rows():
    flags = []

    def record(*args):
        flags.append(args[1])

    lua.lua_text(
        "I992", "Preserve row order.", "for k,v in pairs(r) do t[k]=v end", record
    )
    assert not flags
    lua.lua_text(
        "I992", "Preserve row order.", "for k,v in pairs(r) do t[#t+1]=v end", record
    )
    assert flags == ["unordered_pairs"]


@pytest.mark.skipif(not build.audit.WASM.exists(), reason="Lua worker unavailable")
def test_truthy_mutation_and_result_identity():
    count = "function count(x, fn) local n=0 for _,v in ipairs(x) do if fn(v) then n=n+1 end end return n end"
    assert language_flags(
        "T",
        "Count truthy results.",
        "assert(count({1}, function() return true end)==1)",
        reference=count,
    ) == ["truthy_predicate"]
    assert (
        language_flags(
            "T",
            "Count truthy results.",
            "assert(count({1}, function() return 0 end)==1)",
            reference=count,
        )
        == []
    )
    fresh = "function f(data) local out = {} for i, v in ipairs(data) do out[i]=v end return out end"
    assert language_flags(
        "T", "Make a new table.", "assert(f({1})[1]==1)", reference=fresh
    ) == ["aliased_result"]
    assert (
        language_flags(
            "T", "Make a new table.", "local t={1} assert(f(t)~=t)", reference=fresh
        )
        == []
    )


@pytest.mark.skipif(
    not (build.v2.OUT / "lua_sft/expansion_900/manifest.json").exists(),
    reason="Local v2 exports required",
)
def test_fifteen_corrections_and_thirty_five_controls():
    tok = build.audit.tokenizer()
    ledger, rows, before = build.prepare(tok, 4)
    changed = ledger["changes"]
    assert len(changed) == 15 and sum(bool(r["issues"]) for r in before) == 15
    original = {r["id"]: (r, c) for _, _, r, c in build.sample.draw()}
    reviewed = [row for row in rows if row[2]["id"] in original]
    results = build.audit.run_checks(reviewed, tok, 4, {})
    assert len(results) == 50 and not any(r["issues"] for r in results)
    for _, _, r, c in reviewed:
        key = r["id"]
        old, checks = original[key]
        assert (r["messages"] != old["messages"]) == (key in changed and key != "F127")
        if key == "F127":
            assert c["tests"].startswith(checks["tests"] + "\n")
        if key not in changed:
            assert (r, c) == original[key]
    assert json.loads(build.LEDGER.read_text()) == ledger
