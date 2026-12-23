"""Offline coverage for the two 900-conversation expansions."""

import json
from collections import Counter
from pathlib import Path

import pytest

with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import assistant_expansion as briefs
    from scripts import expand_sft as expand
    from scripts import export_sft as export
    from scripts import generate_assistant_sft as assistant
    from scripts import generate_lua_sft as lua


def test_quotas_and_disjoint_ids():
    lua_tasks = expand.lua_tasks()
    general = briefs.specifications()
    assert len(lua_tasks) == len(general) == 900
    assert set(lua_tasks).isdisjoint(lua.briefs())
    assert set(general).isdisjoint(t["id"] for t in assistant.load_tasks())
    for batch in range(9):
        segment = slice(batch * 100, (batch + 1) * 100)
        assert Counter(k[0] for k in list(lua_tasks)[segment]) == lua.COUNTS
        assert Counter(k[3] for k in list(general)[segment]) == {
            c: n for c, (_, n) in assistant.CATEGORIES.items()
        }


def test_brief_targets_and_required_followup():
    specs = briefs.specifications()
    row = {"user": "Return the status as JSON.", "criterion": "A boolean flag."}
    with pytest.raises(lua.Retry):
        briefs.make_task(specs["GA-M101"], row)
    expected = {"open": True}
    task = briefs.make_task(specs["GA-J101"], {**row, "expected": json.dumps(expected)})
    assert task["checks"] == {"json_value": expected}
    assert task["requests"] == [row["user"]]
    with pytest.raises(lua.Retry):
        assistant.check('{"open": 1}', task["checks"])


def test_prediction_preserves_executable_code():
    row = {"user": "Write a program\n```lua\nprint(4)\n```", "assistant": "4"}
    updated = expand.lua_candidate("P101", row)
    assert "Write a program" not in updated["user"]
    assert lua.fenced(updated["user"]) == lua.fenced(row["user"])
    assert row["assistant"] == updated["assistant"]


def test_duplicate_and_marker_rejection():
    def record(key, question):
        return {"id": key, "messages": [{"role": "user", "content": question}]}

    with pytest.raises(ValueError, match="Duplicate prompts"):
        export.check_unique([record("a", " Hello World"), record("b", "hello\nworld")])
    with pytest.raises(ValueError, match="Check content"):
        export.check_unique([record("a", "<|eos|>")])


@pytest.mark.parametrize("dataset", ["lua", "assistant"])
def test_local_snapshot_when_available(dataset):
    directory = expand.output(dataset)
    combined = directory.parent / "candidates_1000"
    if not (combined / "manifest.json").exists():
        pytest.skip("Local candidate snapshot unavailable")
    pilot = directory.parent / "reviewed_v1"
    base = export.lines(
        pilot / ("candidates.jsonl" if dataset == "lua" else "train.jsonl")
    )
    full = export.lines(combined / "candidates.jsonl")
    assert full == base + export.lines(directory / "candidates.jsonl")
    assert len(full) == 1000
    assert sum(len(row["messages"]) == 4 for row in full) == (
        100 if dataset == "assistant" else 0
    )
    for folder in (directory, combined):
        manifest = export.load(folder / "manifest.json")
        for filename, sha in manifest["sha256"].items():
            assert lua.digest((folder / filename).read_bytes()) == sha
        assert all(
            set(row) == {"id", "messages"}
            for row in export.lines(folder / "candidates.jsonl")
        )
