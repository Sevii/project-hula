"""Context and repeatability checks with local fixture shards and a byte tokenizer."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from shared.evaluation import manifest as suite
from shared.evaluation import report
from shared.evaluation.runner import check_checkpoint


def tokenizer():
    vocab = {s: i for i, s in enumerate(["<|eos|>"] + sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    return tok


@pytest.fixture
def build_args(tmp_path, monkeypatch):
    tok_path = tmp_path / "tokenizer.json"
    tokenizer().save(str(tok_path))
    for domain in suite.MIX:
        directory = tmp_path / domain / "val"
        directory.mkdir(parents=True)
        ids = np.random.default_rng(1729).integers(1, 257, 33 * 4096 + 1, dtype=np.uint16)
        ids[::173] = 0
        ids.tofile(directory / "ids.bin")
        (directory / "manifest.json").write_text(json.dumps({"shards": [{"file": "ids.bin"}]}))
    for name in ("val_id", "val_ood", "pointer_grid", "babi", "gym", "holdout"):
        (tmp_path / f"{name}.jsonl").touch()
    harness = tmp_path / "harness.jsonl"
    harness.write_text(
        "".join(
            json.dumps({"task": "lambada", "prompt": "a" * size, "target": "yes"}) + "\n"
            for size in (2032, 2033)
        )
    )
    # Preserve all 32 shifted loss blocks per domain, with a small generation pool.
    quotas = {f"loss/{d}": (2, 32) for d in suite.MIX}
    quotas.update(prose=(4, 16), lambada=(1, 1))
    monkeypatch.setattr(suite, "quotas", lambda: quotas)
    return SimpleNamespace(
        tokenizer=tok_path,
        data_dir=tmp_path,
        synth_eval_dir=tmp_path,
        sources=tmp_path,
        holdout=tmp_path / "holdout.jsonl",
        seed=1729,
        synth_train=None,
        context_length=2048,
    )


def test_build_deterministic_and_disjoint(build_args):
    short = suite.build(build_args)
    assert short == suite.build(build_args)
    assert short["version"] == "hula-2" and short["context_length"] == 2048
    assert short["rejected"]["context"] == 1
    assert len(suite.validate(short, "quick")) == 11
    assert len(suite.validate(short, "mid")) == 113
    for domain in suite.MIX:
        path = build_args.data_dir / domain / "val" / "ids.bin"
        ids = np.fromfile(path, dtype=np.uint16)
        start = short["calibration_offsets"][domain]
        assert short["calibration"][domain] == ids[start : start + 2048].tolist()
        for item in short["items"]:
            if item["group"] == f"loss/{domain}":
                offset = item["offset"]
                assert offset + 2048 < start or start + 2048 <= offset
                assert item["ids"] == ids[offset : offset + 2049].tolist()
    del build_args.context_length
    legacy = suite.build(build_args)
    assert legacy["version"] == "hula-1" and "context_length" not in legacy
    assert suite.context_length(legacy) == 4096
    assert len(suite.validate(legacy, "mid")) == 113
    build_args.context_length = 4096
    assert suite.build(build_args) == legacy


def test_checkpoint_and_tokenizer_compatibility(build_args):
    manifest = suite.build(build_args)
    cfg = SimpleNamespace(max_seq_len=2048, vocab_size=257)
    tok = tokenizer()
    check_checkpoint(cfg, {}, manifest, tok)
    with pytest.raises(ValueError, match="4096"):
        check_checkpoint(cfg, {}, {"version": "hula-1"}, tok)
    with pytest.raises(ValueError, match="vocabulary"):
        check_checkpoint(SimpleNamespace(max_seq_len=2048, vocab_size=256), {}, manifest, tok)
    with pytest.raises(ValueError, match="checksum"):
        check_checkpoint(cfg, {"tokenizer_sha256": "other"}, manifest, tok)
    manifest["tokenizer"] = "other"
    with pytest.raises(ValueError, match="checksum"):
        suite.validate(manifest, "quick")


def test_validate_rechecks_context_even_for_mid_only_rows(build_args):
    manifest = suite.build(build_args)
    with pytest.raises(ValueError, match="context length"):
        suite.validate({**manifest, "context_length": 4096}, "quick")
    with pytest.raises(ValueError, match="context length"):
        suite.context_length({"version": "hula-1", "context_length": 2048})
    block = next(i for i in manifest["items"] if i["group"] == "loss/code" and not i["quick"])
    manifest["calibration_offsets"]["code"] = block["offset"]
    with pytest.raises(ValueError, match="overlaps"):
        suite.validate(manifest, "quick")
    block["ids"].pop()
    block["id"] = suite.fingerprint({k: v for k, v in block.items() if k != "id"})
    with pytest.raises(ValueError, match="length"):
        suite.validate(manifest, "quick")


def test_recheck_all_prompt_paths(build_args):
    manifest = suite.build(build_args)
    item = next(i for i in manifest["items"] if i["group"] == "lambada")
    item["length"] -= 1
    item["id"] = suite.fingerprint({k: v for k, v in item.items() if k != "id"})
    with pytest.raises(ValueError, match="length"):
        suite.validate(manifest, "mid")

    def validate_case(case):
        manifest["items"] = [{"id": "probe", **case}]
        suite._validate_context(manifest, 2048)

    # The last teacher-forced label is never fed to the model.
    choice = {"group": "hellaswag", "prompt": "ab", "length": 2, "choices": ["x", "y" * 2046]}
    validate_case(choice)
    choice["choices"][1] += "y"
    with pytest.raises(ValueError, match="exceeds context"):
        validate_case(choice)
    story = {"group": "babi/qa3", "prompt": "a", "length": 1, "target": "y", "blind": "b" * 2036}
    validate_case(story)
    with pytest.raises(ValueError, match="exceeds context"):
        validate_case({**story, "blind": story["blind"] + "b"})
    graph = {"prompt": "a", "length": 1, "target": "b"}
    pair = {"group": "edit/2", **graph, "other": graph, "control": graph}
    validate_case(pair)
    for variant in ("other", "control"):
        with pytest.raises(ValueError, match="exceeds context"):
            validate_case({**pair, variant: {**graph, "prompt": "a" * 2025, "length": 2025}})


def test_report_rejects_incompatible_runs_and_changed_predictions(monkeypatch):
    summary = {
        "version": "hula-2",
        "suite": "quick",
        "context_length": 2048,
        "manifest_hash": "m",
        "tokenizer": "t",
        "checkpoint_hash": "c",
        "inference": {"n_passes": 6, "kv_policy": "per_loop"},
    }
    row = {"id": "1", "group": "babi/qa1", "blind": {"token_ids": [5], "decode_s": 1.0}}
    other = {**summary}
    changed = {**row, "blind": {"token_ids": [6], "decode_s": 2.0}}
    monkeypatch.setattr(report, "load", lambda path: (summary, [row]) if path == "a" else (other, [changed]))
    with pytest.raises(ValueError, match="separate runs"):
        report.compare("a", "a", verify_repeat=True)
    with pytest.raises(ValueError, match="Repeat mismatch"):
        report.compare("a", "b", verify_repeat=True)
    other["checkpoint_hash"] = "d"
    with pytest.raises(ValueError, match="same checkpoint"):
        report.compare("a", "b", verify_repeat=True)
    other["inference"] = {"n_passes": 2, "kv_policy": "per_loop"}
    with pytest.raises(ValueError, match="inference"):
        report.compare("a", "b")
    other["context_length"] = 4096
    with pytest.raises(ValueError, match="context"):
        report.compare("a", "b")
    assert report._repeat_equal(row, {**row, "blind": {"token_ids": [5], "decode_s": 2.0}})
