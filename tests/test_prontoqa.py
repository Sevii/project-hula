"""Fixtures are independent of the reference checkout and the generated dataset."""

import json
from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts import generate_prontoqa as gen
from shared.posttrain.verifiers.prontoqa import (
    family_id,
    normalized_prompt,
    solve,
    verify_dataset,
    verify_pair,
    verify_record,
    verify_view,
)


def example(h=2, edit=1, template="every", negative=False, negated_query=True):
    left = ("impus", "zumpus", "tumpus", "lempus", "jompus")[:h]
    right = ("wumpus", "bompus", "gorpus", "dumpus", "lorpus")[:h]
    chain = gen.Chain("Fae", left, "hot", negative, negated_query)
    order = [*right, "Fae", *reversed(left), "Sam"]
    return gen.make_pair(chain, "Sam", right, edit, order, template, "train", {})


@pytest.mark.parametrize("template", ["every", "each", "if_then"])
@pytest.mark.parametrize("h", range(1, 6))
def test_chain_lengths_and_all_swaps(h, template):
    for edit in range(h):
        for negative in (True, False):
            for negated in (True, False):
                a, b = example(h, edit, template, negative, negated)
                result = verify_pair(a, b)
                assert result.paths[0][0] == "impus"
                assert result.answer == (negative == negated)
                assert verify_pair(b, a).answer != result.answer
                assert len(result.steps) == h
                assert Counter(a["question"].split()) == Counter(b["question"].split())
                assert len(a["question"].splitlines()[0].split(". ")) == 2 * h + 2


def test_independent_english_replay():
    question = (
        "Every lorpus is not hot. Sam is a lorpus. Every impus is hot. Fae is an impus.\n"
        "True or false: Fae is not hot."
    )
    s = solve(question)
    assert s.answer is False
    assert s.steps == [
        {
            "input_fact": "Fae is an impus.",
            "rule_id": 3,
            "rule": "Every impus is hot.",
            "derived_fact": "Fae is hot.",
        }
    ]
    context, query = question.split("\n")
    reordered = ". ".join(reversed(context[:-1].split(". "))) + ".\n" + query
    assert normalized_prompt(reordered) == normalized_prompt(question)
    assert solve(reordered).family == s.family


@pytest.mark.parametrize(
    "bad",
    [
        ("Fae is an impus.", "Sam is an impus."),  # duplicate fact
        ("Fae is an impus.", "Fae is a impus."),
        ("Fae is an impus.", "Fae is a wumpus."),
        ("Every impus is a zumpus.", "Every impus is an impus."),  # cycle
        ("Every impus is a zumpus.", "Every impus is a lorpus."),
        ("Every zumpus is hot.", "Every zumpus is cold."),
        ("Every zumpus is hot.", "Every zumpus is not hot."),
        ("Every zumpus is hot.", "Every zumpus is hot. Every zumpus is not hot."),
        ("Every zumpus is hot.", "Every zumpus is hot. Every lorpus is hot."),
        ("Every zumpus is hot.", ""),
        ("True or false: Fae", "True or false: Max"),
    ],
)
def test_broken_contexts(bad):
    prompt = example()[0]["question"]
    assert bad[0] in prompt
    with pytest.raises(ValueError):
        solve(prompt.replace(*bad))


def test_invalid_proofs_and_pairs():
    a, b = example()
    for change in (
        {"answer": True},
        {"answer": "False"},
        {"answer": 0},
        {"hops": 3},
        {"initial_fact": "Sam is an impus."},
        {"family_id": "collision"},
        {"steps": a["steps"][:-1]},
        {"steps": a["steps"][1:]},
        {"steps": b["steps"]},
    ):
        with pytest.raises(ValueError):
            verify_record(a | change)
    for key, value in (
        ("rule_id", 1),
        ("rule", "Every impus is cold."),
        ("derived_fact", "Sam is a zumpus."),
        ("input_fact", "Fae is a wumpus."),
    ):
        bad = deepcopy(a)
        bad["steps"][0][key] = value
        with pytest.raises(ValueError):
            verify_record(bad)
    with pytest.raises(ValueError, match="swap"):
        verify_pair(a | {"edit_position": 0}, b | {"edit_position": 0})
    with pytest.raises(ValueError, match="split"):
        verify_pair(a, b | {"split": "dev"})
    with pytest.raises(ValueError, match="incomplete"):
        verify_dataset([a], {"2": 1})
    with pytest.raises(ValueError, match="duplicate"):
        verify_dataset([a, a], {"2": 1})


def test_rendered_training_boundaries():
    row, _ = example()
    direct = "<answer>False</answer><|eos|>"
    assert gen.completion(row) == (
        "<think>Fae is an impus.\nEvery impus is a zumpus.\nFae is a zumpus.\n"
        "Every zumpus is hot.\nFae is hot.</think>" + direct
    )
    assert (
        gen.completion(row, 1)
        == "<think>Every zumpus is hot.\nFae is hot.</think>" + direct
    )
    for removal in (2, 4, 8, "all"):
        assert gen.completion(row, removal) == direct
    for mode in ("reason", "direct"):
        view = {
            "problem_id": row["problem_id"],
            "prefix": f"<|bos|><|user|>{row['question']}\n<|assistant|><|{mode}|>",
            "target": gen.completion(row) if mode == "reason" else direct,
        }
        verify_view(row, view, mode)
        for change in (
            {"target": view["target"][:-1]},
            {"target": view["target"] + direct},
            {"prefix": view["prefix"] + row["initial_fact"]},
            {"problem_id": "wrong"},
        ):
            with pytest.raises(ValueError):
                verify_view(row, view | change, mode)


def test_partition_grouping():
    key = family_id("hot", ["impus", "wumpus"], ["lorpus", "gorpus"])
    assert key == family_id("hot", ["lorpus", "wumpus"], ["impus", "gorpus"])
    assert gen.partition(key, 4) == gen.partition(key, 5) == "test_depth"
    assert gen.partition(key, 2) != "test_depth"


def test_nested_sampling_and_retry_limit(monkeypatch):
    config = json.loads(gen.CONFIG.read_text())
    names = gen.name_pool(config)
    up = SimpleNamespace(
        available_entity_names=["Fae", "Sam"],
        np=SimpleNamespace(random=SimpleNamespace(seed=lambda _: None)),
    )

    def draw(*_):
        return gen.Chain(
            "Fae",
            (gen.random.choice(names),),
            "hot",
            False,
            gen.random.choice((True, False)),
        )

    monkeypatch.setattr(gen, "draw", draw)
    first = {"smoke": {"1": 10}}
    small = gen.sample(up, config, "train", first, set(), set())
    big = gen.sample(up, config, "train", first | {"pilot": {"1": 20}}, set(), set())
    assert small[3]["smoke"] == big[3]["smoke"]
    assert all(r in big[0] for r in small[0])
    assert all(gen.partition(r["family_id"], 1) == "train" for r in big[0])
    monkeypatch.setattr(gen, "draw", lambda *_: None)
    with pytest.raises(ValueError, match="short of"):
        gen.sample(up, config, "train", first, set(), set())
