"""The full-release audit must catch mismatches after writing and shuffling splits."""

import pytest

from scripts.audit_prontoqa import check_history, check_targets
from scripts.generate_prontoqa import (
    Chain,
    completion,
    make_pair,
    save_json,
    write_jsonl,
)
from shared.posttrain.prontoqa_io import held_out
from shared.posttrain.verifiers.prontoqa import verify_pair


def fixture_pair():
    return make_pair(
        Chain("Max", ("wumpus", "numpus"), "hot", False, True),
        "Sam",
        ("impus", "lorpus"),
        1,
        ["Sam", "numpus", "lorpus", "Max", "wumpus", "impus"],
        "if_then",
        "test_in_range",
        {},
    )


def test_join_held_out_by_id(tmp_path):
    pair = fixture_pair()
    prompts = [{k: r[k] for k in ("question", "problem_id")} for r in pair]
    keys = [{k: v for k, v in r.items() if k != "question"} for r in pair]
    write_jsonl(tmp_path / "prompts.jsonl", prompts)
    write_jsonl(tmp_path / "keys.jsonl", reversed(keys))
    joined = list(held_out(tmp_path))
    assert joined == pair
    verify_pair(*joined)

    for bad in (keys[:1], keys + keys[:1], keys + [{"problem_id": "orphan"}]):
        write_jsonl(tmp_path / "keys.jsonl", bad)
        with pytest.raises(ValueError, match="key"):
            list(held_out(tmp_path))

    write_jsonl(tmp_path / "keys.jsonl", keys)
    write_jsonl(tmp_path / "prompts.jsonl", pair)
    with pytest.raises(ValueError, match="prompt fields"):
        list(held_out(tmp_path))


def test_suffix_audit(tmp_path):
    pair = fixture_pair()
    write_jsonl(tmp_path / "train.jsonl", pair)
    write_jsonl(tmp_path / "reason.jsonl", [{"target": completion(r)} for r in pair])
    write_jsonl(
        tmp_path / "direct.jsonl", [{"target": completion(r, "all")} for r in pair]
    )
    assert check_targets(tmp_path) == {"0": 2, "1": 2, "2": 0, "4": 0, "8": 0, "all": 0}
    pair[0]["steps"][0]["derived_fact"] = "Sam is cold."
    write_jsonl(tmp_path / "train.jsonl", pair)
    with pytest.raises(ValueError, match="deduction"):
        check_targets(tmp_path)


def test_history_by_id_requires_unchanged_examples(tmp_path):
    full, old = tmp_path / "full", tmp_path / "smoke"
    (full / "subsets").mkdir(parents=True)
    old.mkdir()
    pair = fixture_pair()
    save_json(full / "subsets/smoke.json", sorted(r["problem_id"] for r in pair))
    stages = {"smoke": {"2": 1}}
    for name in ("train.jsonl", "reason.jsonl", "direct.jsonl"):
        write_jsonl(old / name, pair)
        write_jsonl(full / name, reversed(pair))
    assert check_history(full, stages) == {"smoke": 2}
    pair[0]["answer"] = not pair[0]["answer"]
    write_jsonl(full / "direct.jsonl", pair)
    with pytest.raises(ValueError, match="earlier row changed"):
        check_history(full, stages)
