"""Offline tests for filtering and adding Smol-SmolTalk to a v9 run."""

from collections import Counter

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from data_build.build_smol_sft import Exclusions, passes_checks, select, variants
from shared.posttrain import cli
from shared.posttrain.contracts import load_sft_bundles


def messages(*texts):
    return [
        {"role": ("user", "assistant")[i % 2], "content": text}
        for i, text in enumerate(texts)
    ]


def byte_tokenizer():
    chars = pre_tokenizers.ByteLevel.alphabet()
    tokenizer = Tokenizer(
        models.BPE(vocab={ch: i for i, ch in enumerate(chars)}, merges=[])
    )
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(["<|eos|>", "<|pad|>"])
    return tokenizer


def test_summary_keeps_system_task_and_only_renders_supported_roles():
    row = {
        "source": "smol-summarize-20k",
        "messages": [
            {"role": "system", "content": "Summarize in one line."},
            *messages(
                "Buses leave at noon. Be early.", "Arrive before noon for the bus."
            ),
        ],
    }
    ((intent, pair),) = variants(row)
    assert intent == "summary"
    assert pair == messages(
        "Summarize in one line.\n\nBuses leave at noon. Be early.",
        "Arrive before noon for the bus.",
    )
    assert row["messages"][0]["role"] == "system"


def test_exclude_eval_phrases_and_duplicate_requests_and_answers():
    blocked = Exclusions()
    blocked.reserve("A cat ran around the corner to meet a man carrying bread.")
    assert blocked.overlaps(
        "Question! a CAT ran around the corner to meet a man carrying bread, why?"
    )
    blocked.reserve("Count the wolves.")
    assert blocked.overlaps("COUNT the   wolves?")
    remaining = Counter(instruction=3)
    tok = byte_tokenizer()

    def pick(user, answer):
        row = {"source": "smol-magpie-ultra-short", "messages": messages(user, answer)}
        return select(row, "id", remaining, blocked, tok)

    assert pick("Count the wolves.", "There are two of them.") is None
    assert pick("Explain the term dawn.", "Dawn is the start of daylight.")
    assert pick("Explain the TERM dawn!", "It is the first light.") is None
    assert pick("When does day begin?", "Dawn is the start of daylight!") is None
    assert pick("What does dawn mean?", "An <|eos|> attack.") is None
    assert remaining == {"instruction": 2}


def test_overlong_turns_are_never_cut_and_only_one_prefix_is_kept():
    tok = byte_tokenizer()
    row = {
        "source": "smol-magpie-ultra-short",
        "messages": messages(
            "What is a beetle?", "A type of insect.", "Explain in detail.", "x" * 160
        ),
    }
    remaining = Counter(instruction=1, multi_turn=1)
    record = select(row, "r", remaining, Exclusions(), tok)
    assert record["messages"] == row["messages"][:2]
    assert remaining == {"multi_turn": 1, "instruction": 0}
    row["messages"][-1]["content"] = "Beetles have hard wing covers."
    record = select(row, "r2", remaining, Exclusions(), tok)
    assert record["messages"] == row["messages"]
    assert record["primary_intent"] == "multi_turn"
    assert (
        record["tokens"]["target_with_eos"] == len(row["messages"][-1]["content"]) + 1
    )


def test_bad_arithmetic_and_list_count_fail():
    assert not passes_checks(
        "instruction", messages("How much is six plus seven?", "6 + 7 = 14.")
    )
    assert not passes_checks(
        "constraints", messages("Give exactly 2 bullet points.", "* One")
    )
    assert passes_checks(
        "constraints", messages("Give exactly 2 bullet points.", "* One\n* Two")
    )


def test_extra_bundles_are_additive_with_stable_order(tmp_path, monkeypatch):
    for name in ("lua", "assistant"):
        (tmp_path / f"{name}_sft/candidates_1000").mkdir(parents=True)
    captured = []
    monkeypatch.setattr(cli, "run_sft", lambda cfg: captured.append(cfg) or {})
    args = [
        "sft",
        "--ckpt",
        "parent.pt",
        "--tokenizer",
        "tok.json",
        "--data-root",
        str(tmp_path),
        "--run-dir",
        "out",
        "--dry-run",
    ]
    assert cli.main(args) == 0
    assert captured[-1].custom_bundles is None
    assert (
        cli.main(
            args + ["--extra-bundle", "z", "last", "--extra-bundle", "smol", "new"]
        )
        == 0
    )
    assert [ds for ds, _ in captured[-1].custom_bundles] == [
        "lua",
        "assistant",
        "smol",
        "z",
    ]


def test_duplicate_bundle_name_cannot_shadow_resume_hashes(tmp_path):
    # Fail before attempting to read a second manifest.
    import hashlib
    import json

    sample = {"id": "r1", "messages": messages("First question", "First answer")}
    record = {
        **sample,
        "split": "train",
        "primary_intent": "instruction",
        "family_id": "f1",
    }
    hashes = {}
    for name, item in [("candidates.jsonl", sample), ("records.jsonl", record)]:
        raw = json.dumps(item).encode()
        (tmp_path / name).write_bytes(raw)
        hashes[name] = hashlib.sha256(raw).hexdigest()
    (tmp_path / "manifest.json").write_text(
        json.dumps({"dataset": "smol", "sha256": hashes})
    )
    with pytest.raises(ValueError, match="Duplicate SFT dataset name"):
        load_sft_bundles([("smol", tmp_path), ("smol", tmp_path / "other")])
