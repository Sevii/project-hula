"""Regression checks for the offline SFT diversity audit."""

import csv
import json
from pathlib import Path

import pytest

with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import audit_sft_diversity as audit


def row(key, *texts, fmt=None, family="family", dataset="lua"):
    return {
        "id": key,
        "family_id": family,
        "primary_intent": "demo",
        "dataset": dataset,
        "output_format": fmt,
        "messages": [
            {"role": ("user", "assistant")[i % 2], "content": s}
            for i, s in enumerate(texts)
        ],
    }


def pairs(rows):
    items = list(map(audit.features, rows))
    return audit.find_pairs(rows, items, audit.similarities(items))


def test_lua_lexing():
    lex = audit.lua_tokens
    assert lex('local x = "--"; -- note\nreturn x') == lex('local y="--";return y')
    assert lex("--[=[not code]=]\nreturn [=[hey--]=]", mask=True) == (
        "return",
        "<string>",
    )
    assert lex("return x+x") != lex("return x+y")
    assert lex("return a<b") != lex("return a<=b")
    assert lex("math.min(x,y)") != lex("math.max(x,y)")
    assert lex("return true", mask=True) != lex("return false", mask=True)


def test_renames_and_changed_constants():
    code = "function add(t) local s=0 for i=1,#t do s=s+t[i] end return s end"
    renamed = (
        code.replace("add", "sum")
        .replace("t[", "v[")
        .replace("(t)", "(v)")
        .replace("#t", "#v")
    )
    rows = [
        row("a", "Add", code, fmt="code"),
        row(
            "b",
            "Totals",
            f"Sum.\n```lua\n{renamed}\n```",
            fmt="sentence_and_code",
            family="other",
        ),
        row("c", "Offset", code.replace("s=0", "s=1"), fmt="code"),
    ]
    found = pairs(rows)
    assert len(found) == 3
    assert all(p["queue"] == "inspect" for p in found)
    assert [p["reasons"] for p in found].count("changed_literals") == 2
    assert not next(p for p in found if p["reasons"] == "renamed_solution")[
        "same_family"
    ]
    groups = audit.repeated_groups(rows, list(map(audit.features, rows)), found)
    (shape,) = [g for g in groups if g["kind"] == "solution_shape"]
    assert (shape["count"], shape["families"]) == (3, 2)


def test_context_and_short_answers():
    rows = [
        row("a", "Where?", "Paris", "When?", "MISSING"),
        row("b", "Where?", "Rome", "When?", "MISSING"),
        row("c", "Where?", "Paris", "When?", "Today", dataset="assistant"),
    ]
    (pair,) = pairs(rows)
    assert (pair["left"], pair["right"], pair["dataset"]) == ("a", "c", "mixed")
    assert pair["reasons"] == "identical_context"


def test_code_question_boilerplate():
    prefix = "Predict the exact standard output and skip all explanations.\n```lua\n"
    rows = [
        row("p", prefix + "print(1)\n```", "1"),
        row("q", prefix + "print(2)\n```", "2"),
    ]
    assert pairs(rows) == []


def test_matching_prose_and_followup():
    text = (
        "The blue bicycle is available for pickup tomorrow morning by the city library."
    )
    rows = [
        row("p", "Choose", "Blue", text, text),
        row("q", "Pick", "Green", text, text),
    ]
    (pair,) = pairs(rows)
    assert {"similar_prompt", "similar_answer"} <= set(pair["reasons"].split())
    assert pair["queue"] == "compare"


@pytest.mark.skipif(
    not (audit.DEFAULT / "lua_sft").exists() or not audit.validation.WASM.exists(),
    reason="Requires local v7 bundles and pinned Lua worker",
)
def test_full_report(tmp_path):
    summary = audit.run(audit.DEFAULT, tmp_path)
    assert summary == json.loads((tmp_path / "summary.json").read_text())
    assert summary["rows"] == 2000
    assert summary["comparisons"] == 1999000
    with (tmp_path / "pairs.csv").open() as f:
        found = list(csv.DictReader(f))
    with (tmp_path / "rows.csv").open() as f:
        index = list(csv.DictReader(f))
    assert len(index) == 2000
    assert (
        len({frozenset([p["left"], p["right"]]) for p in found})
        == len(found)
        == summary["pairs"]
    )
    assert sum(int(r["inspect"]) + int(r["compare"]) for r in index) == 2 * len(found)
    assert len(audit.ids(found)) == summary["matched_rows"]
    assert any(p["left"] == "I115" and p["right"] == "I145" for p in found)
