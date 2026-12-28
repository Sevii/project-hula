"""Offline regression tests for validation, separation of evidence and triage."""

import json
from pathlib import Path

import pytest

with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import sft_assistant_checks as general
    from scripts import sft_lua_checks as code
    from scripts import validate_sft as audit


def assistant_flags(*contents, intent="constraints", **extra):
    messages = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": s}
        for i, s in enumerate(contents)
    ]
    flags = []
    general.validate_assistant(
        {"messages": messages, "primary_intent": intent},
        {"criterion": "Initial", "checks": {}, **extra},
        lambda *args: flags.append(args[1]),
        [],
    )
    return flags


@pytest.mark.parametrize(
    "user,answer,expected",
    [
        (
            "Give me exactly two lines, each under three words.",
            "First line\nNext line",
            [],
        ),
        ("Write exactly two lines.", "One", ["list_size"]),
        ("Keep it under 3 words.", "One two three", ["word_limit"]),
        ("Write three bullet points.", "- red\n- green\n- blue", []),
        (
            "Include the word 'snacks' and must not include the word 'fun.'",
            "Free snacks!",
            [],
        ),
        ("Do not use the word 'fun'.", "Fundraising", []),
        ("Start with the word 'Now'.", "Later.", ["literal_constraint"]),
        ("Use active voice.", "The goal was missed.", ["passive_voice"]),
        ("Give a short heading.", "Our 2025 Goal", ["new_year"]),
        ("Calculate it.", "$3.25 + $1.50 = $4.75", []),
        ("Calculate it.", "4 × 3 = 13", ["arithmetic"]),
        ("Calculate it.", "4 × 3 + 5 = 17", []),
        ("Calculate it.", "12/20 = 60%", []),
    ],
)
def test_rules(user, answer, expected):
    assert assistant_flags(user, answer) == expected


def test_turn_order_and_declared_checks():
    flags = assistant_flags(
        "First draft",
        "Bad first turn",
        "Make it shorter.",
        "Another far longer answer",
        intent="multi_turn",
        first_checks={"exact": "draft"},
        checks={"contains": ["answer"]},
    )
    assert flags == ["declared_rule", "not_shorter"]
    assert assistant_flags(
        "JSON", '{"n":true}', intent="json", checks={"json_value": {"n": 1}}
    ) == ["declared_rule"]
    assert assistant_flags(
        "Value?",
        "soup",
        intent="extraction",
        checks={"exact": "soup"},
        criterion="soup (or crackers)",
    ) == ["alternate_exact"]


def test_mutations_and_negation():
    assert code.mutation("local x='a<b'\n-- 4 > 3\nreturn 1 << 2") is None
    assert code.mutation("return a <= b")[0] == "return a < b"
    flags = []
    for text in (
        "Do not implement the function.",
        "Write assertions and do not define the function.",
    ):
        code.lua_text("T101", text, "assert(a)", lambda *args: flags.append(args))
    assert not flags
    code.lua_text(
        "T101",
        "Write a Lua function. Only give tests.",
        "assert(a)",
        lambda *args: flags.append(args),
    )
    assert flags[0][1] == "conflicting_task"


def test_duplicate_prompt_and_stale_history():
    rows = []
    results = []
    for key, text in [("a", "Same task"), ("b", "same   TASK"), ("c", "revised")]:
        rows.append(("lua", 1, {"id": key, "messages": [{"content": text}]}, {}))
        results.append({"id": key, "issues": []})
    prior = {
        "c": {
            "messages": [{"content": "previous"}],
            "decision": "Answer",
            "note": "old",
        }
    }
    audit.combine(rows, results, prior)
    assert [r["status"] for r in results] == ["fail", "fail", "unflagged"]


def test_prior_review_cannot_count_as_a_new_detection():
    r = {"id": "a", "messages": [{"content": "unique"}]}
    result = {"id": "a", "issues": []}
    audit.combine(
        [("lua", 1, r, {})],
        [result],
        {"a": {**r, "decision": "Prompt", "note": "ambiguous"}},
    )
    assert result["automatic"] == "unflagged"
    assert result["status"] == "review"


def test_bad_role_does_not_call_lua():
    r = {
        "id": "I998",
        "split": "train",
        "primary_intent": "implement",
        "messages": [{"role": "assistant", "content": "x"}],
    }
    result = audit.validate(("lua", 1, r, {}), None)
    assert result["issues"][0]["rule"] == "messages"


def test_checksum_precedes_evaluation(tmp_path):
    (tmp_path / "records.jsonl").write_text("corruption")
    (tmp_path / "manifest.json").write_text(
        json.dumps({"sha256": {"records.jsonl": "old"}})
    )
    with pytest.raises(ValueError, match="Checksum mismatch"):
        list(audit.read_bundle(tmp_path, "lua"))


@pytest.mark.skipif(not audit.WASM.exists(), reason="Optional local Lua 5.4 worker")
def test_edit_with_weak_check_passes_old_code():
    record = {
        "id": "E999",
        "messages": [
            {"content": "Add an optional y.\n```lua\nfunction f(x) return x end\n```"},
            {"content": "function f(x,y) return x+(y or 0) end"},
        ],
    }
    flags = []
    code.validate_lua(
        record,
        {"tests": "assert(f(2)==2)"},
        audit.WASM,
        lambda *args: flags.append(args),
        [],
    )
    assert flags[0][:2] == ("grader", "edit_unchanged_passes")


def test_remainder_not_mistaken_for_incorrect_division():
    assert assistant_flags("Divide.", "26 ÷ 4 = 6 remainder 2") == []
    assert (
        assistant_flags("From 8:15 for 25 minutes.", "Ends at 8:40.", intent="summary")
        == []
    )
    assert assistant_flags("Meet at 8:15.", "Meet at 8:40.", intent="summary") == [
        "new_time"
    ]


def test_timeout_from_mutant_only(monkeypatch):
    def broken_mutant(src, wasm):
        assert "x >= 0" in src
        raise code.lua.Retry("Lua timeout")

    monkeypatch.setattr(code.lua, "verify", lambda *args: "passed")
    monkeypatch.setattr(code.lua, "run_lua", broken_mutant)
    ran = []
    record = {
        "id": "I988",
        "messages": [
            {"content": "Return whether x is positive."},
            {"content": "function f(x) return x > 0 end"},
        ],
    }
    code.validate_lua(record, {"tests": "assert(f(1))"}, None, pytest.fail, ran)
    assert "mutant_timeout" in ran


def test_sample_selection_stratified_and_order_independent():
    rows = [
        ("lua", i, {"id": f"I{i}", "primary_intent": "implement"}, {})
        for i in range(30)
    ]
    rows += [
        ("assistant", i, {"id": f"GA-S{i}", "primary_intent": "summary"}, {})
        for i in range(15)
    ]
    selected = audit.select(rows, "sample")
    assert len(selected) == 3
    assert [r[0] for r in selected] == ["lua", "lua", "assistant"]
    assert selected == audit.select(rows[::-1], "sample")[::-1]


def test_report_ranks_by_severity_and_redacts(tmp_path):
    rows = [
        ("lua", i, {"id": k, "messages": [{"role": "user", "content": content}]}, {})
        for i, (k, content) in enumerate([("a", "normal"), ("b", "redact me")])
    ]
    results = [
        {
            "id": k,
            "line": pos,
            "dataset": "lua",
            "intent": "fix",
            "checks": [],
            "issues": [{"level": level, "rule": rule, "detail": "review"}],
        }
        for pos, (k, level, rule) in enumerate(
            [("a", "grader", "weak"), ("b", "fail", "sensitive_or_leak")]
        )
    ]
    audit.combine(rows, results, {})
    audit.report(rows, results, tmp_path, "sample")
    assert "redact me" not in (tmp_path / "queue.md").read_text()
    queue = [json.loads(l) for l in (tmp_path / "queue.jsonl").read_text().splitlines()]
    assert [r["id"] for r in queue] == ["b", "a"]
    assert json.loads((tmp_path / "summary.json").read_text())["queue"] == 2
