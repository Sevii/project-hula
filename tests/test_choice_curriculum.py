import json
from collections import Counter
from random import Random

import pytest
import torch

from maze_loop_fuel.rl.test_training import small_model
from scripts.choice_curriculum import (
    ARMS,
    MC_ITEMS,
    OUT,
    SOURCE,
    TASKS,
    TRACKING_NAMES,
    make,
    puzzle,
    render,
    tokenizer,
)
from scripts.compare_curriculum import choice_rows, paired
from scripts.loop_fuel.overlap import Exclusions
from scripts.loop_fuel.schema import TOKENIZER, digest
from scripts.run_m5_alignment_sft import verify_choices
from scripts.score_choice_curriculum import decision, metrics, score_batch, views
from shared.model_api import evaluation_kwargs


@pytest.mark.parametrize("task", TASKS)
def test_balanced_edit_and_permutation_scoring(task):
    names = MC_ITEMS if task == "mc_order" else TRACKING_NAMES
    family = puzzle(Random(12), task, names[:3], 3)
    assert family["facts"]["base"][1] != family["facts"]["change"][1]
    base = render(family, "base", "ABC")
    harmless = render(family, "irrelevant", "ABC")
    assert base[1] == harmless[1] and base[0] != harmless[0]
    cases = list(views(family))
    assert len(cases) == 45
    oracle = []
    constant = []
    for row in cases:
        hit = [i == row["target"] for i in range(3)]
        oracle.append(decision(row, [float(x) for x in hit], hit, None))
        constant.append(decision(row, [-1, 0, -2], [False, True, False], None))
    assert metrics(oracle)[task]["abc"]["all_correct"] == 1
    scores = metrics(constant)[task]
    assert scores["base_permutations"]["hits"] == 2
    assert scores["base_permutations"]["same_letter_all"] == 1
    assert scores["abc"]["valid"] == 18 and not scores["abc"]["base_and_change_correct"]
    with pytest.raises(ValueError):
        metrics(oracle[:-1])


def test_small_pools_preserve_assignment_and_avoid_family_overlap():
    pools, held, index, _ = make(Random(123), [], Exclusions(), n=4)
    seen = set()
    for arm in ARMS:
        ids = [r["family"] for r in index if r["arm"] == arm]
        assert len(set(ids)) == (8 if arm == "paired" else 48)
        assert seen.isdisjoint(ids)
        seen.update(ids)
        for task in TASKS:
            assert Counter(r["completion"] for r in pools[arm][task]) == dict.fromkeys(
                [" (A)", " (B)", " (C)"], 8
            )
    assert not seen.intersection(r["family"] for split in held.values() for r in split)


def test_identical_m5_slots_and_checksums(tmp_path):
    if not (OUT / "manifest.json").exists():
        pytest.skip("local choices release absent")
    source = SOURCE.read_bytes().splitlines(keepends=True)
    arms = [
        (OUT / f"{arm}.jsonl").read_bytes().splitlines(keepends=True) for arm in ARMS
    ]
    kept = 0
    for old, a, b in zip(source, *arms, strict=True):
        if json.loads(old)["category"] not in TASKS:
            assert old == a == b
            kept += 1
        else:
            assert json.loads(a)["completion"] == json.loads(b)["completion"]
    assert kept == 5400
    parent = tmp_path / "parent"
    parent.write_bytes(b"fixture")
    verify_choices(
        OUT / "paired.jsonl",
        TOKENIZER,
        parent,
        digest(OUT / "manifest.json"),
        digest(parent),
    )
    for name in ("test.jsonl", "dev.jsonl"):
        with pytest.raises(ValueError, match="training arm"):
            verify_choices(
                OUT / name,
                TOKENIZER,
                parent,
                digest(OUT / "manifest.json"),
                digest(parent),
            )


@torch.inference_mode()
def test_score_matches_teacher_forcing_per_example():
    if not TOKENIZER.is_file():
        pytest.skip("tokenizer absent")
    model = small_model().eval()
    tok = tokenizer()
    family = puzzle(Random(1), TASKS[0], MC_ITEMS[:3], 3)
    group = list(views(family))
    rows = [group[i] for i in (0, 1, 2, -1)]
    kwargs = evaluation_kwargs(model)
    batched = score_batch(model, tok, rows, kwargs)
    for view, pred in zip(rows, batched, strict=True):
        single = score_batch(model, tok, [view], kwargs)[0]
        assert pred["logp_with_eos"] == pytest.approx(single["logp_with_eos"], abs=1e-4)
        assert (pred["letter_logits"] is None) == (view["order"] is None)


def test_family_comparison_requires_every_order_and_matching_roster(tmp_path):
    family = puzzle(Random(8), TASKS[0], MC_ITEMS[:3], 3)
    decisions = tmp_path / "decisions.jsonl"
    with decisions.open("w") as f:
        for view in views(family):
            hit = [i == view["target"] for i in range(3)]
            if view["variant"] == "change" and view["order"] == "ABC":
                hit = [False] * 3
            print(json.dumps(decision(view, [1, 0, 0], hit, None)), file=f)
    report = {"decisions": digest(decisions)}
    result = choice_rows(tmp_path / "report.json", report, [family])
    assert result[f"{TASKS[0]}/abc/decisive"] == {family["family"]: False}
    assert result[f"{TASKS[0]}/abc/irrelevant"] == {family["family"]: True}
    with pytest.raises(ValueError, match="changed decisions"):
        choice_rows(tmp_path / "report.json", {"decisions": ""}, [family])
    with pytest.raises(ValueError, match="unmatched"):
        paired({"a": False}, {"b": True})
    assert paired({"a": False}, {"a": True})["ci95_pp"] == [100, 100]
