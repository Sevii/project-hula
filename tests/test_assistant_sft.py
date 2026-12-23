"""Offline checks for the assistant pilot and its per-turn cache."""

import json
from collections import Counter
from pathlib import Path

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import generate_assistant_sft as gen


def test_tasks():
    tasks = gen.load_tasks()
    assert len(tasks) == 100
    assert len({t["category"] for t in tasks[:10]}) == 10
    assert Counter(t["category"] for t in tasks) == {
        k: v[1] for k, v in gen.CATEGORIES.items()
    }
    assert sum(len(t["requests"]) for t in tasks) == 110
    for t in tasks:
        assert t["criterion"] and t["topic"]
        assert ("first_checks" in t) == (t["category"] == "M")


@pytest.mark.parametrize(
    "answer",
    ['{"a":1}', '{"a":true,"a":true}', '{"a":true,"b":1}', '```json\n{"a":true}\n```'],
)
def test_json_type_keys_and_format(answer):
    rules = {"json_value": {"a": True}}
    gen.check('{"a": true}', rules)
    with pytest.raises(gen.Retry):
        gen.check(answer, rules)


def test_contradictory_conclusion_and_bad_format():
    tasks = {r["id"]: r for r in gen.load_tasks()}
    with pytest.raises(gen.Retry, match="prefix"):
        gen.check("No. 22 minutes, leaving 3.", tasks["GA-G01"]["checks"])
    with pytest.raises(gen.Retry, match="imperative"):
        gen.check(
            "Wash the plates\nDry the plates\nStore plates", tasks["GA-K04"]["checks"]
        )
    with pytest.raises(gen.Retry, match="control"):
        gen.check("<think>guess</think>4", {})


def test_multiturn_resume_export_and_mask(tmp_path, monkeypatch):
    # A byte tokenizer keeps the test independent of the local Hula artifacts.
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    tok = Tokenizer(models.BPE({char: i for i, char in enumerate(alphabet)}, []))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok_path = tmp_path / "tokenizer.json"
    tok.save(str(tok_path))
    task = next(t for t in gen.load_tasks() if t["id"] == "GA-M02")
    calls = []
    results = iter(["wrong", "96 buttons", "wrong", "wrong", "72 buttons"])

    def simulate(token, history):
        assert token == "fake"
        assert task["criterion"] not in str(history)
        calls.append(history)
        return next(results), {"completion_tokens": 2}

    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setattr(gen, "chat", simulate)
    assert gen.conversation(task, cache, tok, "fake", attempts=2) is None
    assert gen.conversation(task, cache, tok) is None
    result = gen.conversation(task, cache, tok, "fake")
    assert result == gen.conversation(task, cache, tok)
    assert len(calls) == 5
    assert calls[-1][1:] == result["messages"][:-1]
    assert result["messages"][1]["content"] == "96 buttons"
    assert result["tokens"]["target_with_eos"] == len(b"72 buttons") + 1
    assert result["usage"] == {"completion_tokens": 4}
    gen.export(tmp_path, [task], tok, tok_path)
    assert json.loads((tmp_path / "candidates.jsonl").read_text()) == {
        "id": task["id"],
        "messages": result["messages"],
    }
    assert json.loads((tmp_path / "checks.jsonl").read_text())["first_checks"]
    with pytest.raises(ValueError, match="changed"):
        gen.conversation({**task, "requests": ["Different", "Second"]}, cache, tok)
