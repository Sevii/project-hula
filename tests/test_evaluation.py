"""CPU tests with native small Loop30 checkpoints. No downloaded tasks required."""

import random
import re
import subprocess
from collections import Counter
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from hula.config import Loop30ModelConfig
from hula.evaluation.manifest import VERSION, fingerprint, graph, quotas, validate
from hula.evaluation.python_tasks import problems
from hula.evaluation.report import compare, interval, stats
from hula.evaluation.sandbox import grade
from hula.evaluation.scoring import decode, evaluate_item, judge, nll, stop_at
from hula.model import Loop30Transformer, _apply_gate_override
from scripts.prepare_eval_sources import babi_rows

CPU = torch.device("cpu")


def tiny(mode="one_pass"):
    torch.manual_seed(67)
    vocab = {s: i for i, s in enumerate(["<|eos|>"] + sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    config = Loop30ModelConfig(
        mode=mode,
        d_model=8,
        n_q_heads=1,
        n_kv_heads=1,
        head_dim=8,
        d_ff=16,
        n_input_blocks=1,
        n_output_blocks=1,
        n_core_blocks=1,
        vocab_size=len(vocab),
    )
    return Loop30Transformer(config).eval(), tokenizer


def test_quotas_and_coverage():
    items = [{"group": k, "index": i, "quick": i < q} for k, (q, m) in quotas().items() for i in range(m)]
    for item in items:
        item["id"] = fingerprint(item)
    manifest = {"version": VERSION, "items": items}
    quick = validate(manifest, "quick")
    assert len(quick) == 438
    assert len(validate(manifest, "mid")) == 4464
    groups = Counter(x["group"] for x in quick)
    assert sum(x.startswith("grid/") and n == 4 for x, n in groups.items()) == 20
    assert sum(x.startswith("synth/") and n == 10 for x, n in groups.items()) == 10
    items.pop()
    with pytest.raises(ValueError, match="quotas"):
        validate(manifest, "quick")


def test_babi_hides_prior_answers_and_later_facts():
    items = list(
        babi_rows(
            "1 Sam left.\n2 Where?\tsecret\t1\n3 Sam moved.\n4 Q?\toffice\t3\n5 Later.\n1 New.\n2 Q?\tno\t1"
        )
    )
    assert items == [
        {"story": "Sam left.\nSam moved.", "question": "Q?", "target": "office"},
        {"story": "New.", "question": "Q?", "target": "no"},
    ]


@pytest.mark.parametrize("hops", [2, 8])
def test_graph_edits(hops):
    item = graph(random.Random(42), hops, 45)

    def walk(r):
        edges = dict(re.findall(r"(n\d+)>(n\d+)", r["prompt"]))
        src = re.search(r"START=(n\d+)", r["prompt"])[1]
        for _ in range(hops):
            src = edges[src]
        assert src == r["target"]
        return edges

    edges = walk(item)
    assert walk(item["other"]) == edges and item["other"]["target"] != item["target"]
    changed = walk(item["control"])
    assert sum(v != changed[k] for k, v in edges.items()) == 2
    assert item["control"]["target"] == item["target"]


def test_pass2_shuffle_excludes_padding_and_suffix():
    g = torch.arange(16.0).view(1, 16, 1)
    cfg = {"mode": "p2_shuffle", "generator": torch.Generator().manual_seed(3), "prompt_length": 9}
    assert _apply_gate_override(g, "x", 1, cfg) is g
    a = _apply_gate_override(g, "x", 2, cfg)
    assert torch.equal(a[:, 9:], g[:, 9:])
    assert torch.equal(a.sort(dim=1).values, g) and not torch.equal(a, g)
    assert torch.equal(_apply_gate_override(g[:, :1], "x", 2, cfg), g[:, :1])
    cfg = {"mode": "p2_mean", "values": {"x": 0.125}}
    assert _apply_gate_override(g, "x", 1, cfg) is g
    assert (_apply_gate_override(g, "x", 2, cfg) == 0.125).all()


@torch.inference_mode()
@pytest.mark.parametrize("mode", ["one_pass", "two_pass_gated"])
def test_cached_generation_and_target_nll(mode):
    model, tok = tiny(mode)
    prompt = "ab" * 127 + "a"
    ids = tok.encode(prompt).ids
    pred = decode(model, tok, ids, "synth", CPU)
    output = []
    for _ in range(24):
        logits, _, _ = model(torch.tensor([ids + output]))
        token = logits[0, -1].argmax().item()
        if token == 0:
            break
        output.append(token)
    assert len(output) > 2
    assert tok.decode(output) == pred["raw"]
    suffix = tok.encode(" 128").ids
    ref = 0.0
    for i, t in enumerate(suffix):
        logits, _, _ = model(torch.tensor([ids + suffix[:i]]))
        ref -= logits[0, -1].log_softmax(-1)[t].item()
    assert nll(model, ids, suffix, CPU) == pytest.approx(ref, abs=1e-5)
    item = {"prompt": prompt, "group": "synth/id/arithmetic", "id": "0", "stratum": "+"}
    for target in ("128", "unrelated"):
        row = evaluate_item(model, tok, dict(item, target=target), CPU)
        assert row["raw"] == pred["raw"]
        assert row["stop"] == pred["stop"]


def test_stopping():
    assert stop_at("lambada", " hello! world") == ("hello!", "word")
    assert stop_at("code", "    a\nb") == ("    a\n", "newline")
    assert stop_at("body", "    return 0\ndef f") == ("    return 0\n", "dedent")
    assert stop_at("synth", "12\nextra") is None
    assert judge("synth", {"completion": "12 extra", "stop": "eos"}, "12", "") == 0
    assert judge("synth", {"completion": "12", "stop": "limit"}, "12", "") == 0
    assert judge("gym", {"completion": "YES", "stop": "newline"}, "yes", "gym/spell_backward/easy") == 1
    assert judge("code", {"completion": "  x\n", "stop": "newline"}, "x\n", "") == 0


def test_python_bank_and_fallback():
    tasks = list(problems())
    assert Counter(k for k, _ in tasks) == {"body": 24, "expression": 24}
    assert len({r["name"] for _, r in tasks}) == 48
    for kind, row in tasks:
        assert len(row["tests"]) >= 5
        assert grade(row, " 0" if kind == "expression" else "    return 0", True) == {
            "parse": 1,
            "status": "unavailable",
        }
    assert grade(tasks[0][1], " )", True)["status"] == "syntax"


@pytest.mark.parametrize(
    "reply,status", [(b"[7,0]", "pass"), (b"[5,0]", "failed"), (b"[0,7]", "exception"), (None, "timeout")]
)
def test_isolated_worker_contract(monkeypatch, reply, status):
    def fake(cmd, **kw):
        assert "--network=none" in cmd and "--read-only" in cmd and "--pull=never" in cmd
        assert "--cap-drop=ALL" in cmd and "--user=65534:65534" in cmd
        if reply is None:
            raise subprocess.TimeoutExpired(cmd, kw["timeout"])
        return SimpleNamespace(returncode=0, stdout=reply)

    monkeypatch.setattr(subprocess, "run", fake)
    result = grade(next(problems())[1], " x%10", True, "local-image")
    assert result["status"] == status
    assert result["pass_at_1"] == int(status == "pass")


def test_summary_and_comparison(tmp_path, monkeypatch):
    import numpy as np

    rows = [
        {
            "group": "grid/128/2",
            "stratum": "all",
            "elapsed_s": 1,
            "accuracy": 1,
            "target_nll": 2,
            "target_bytes": 2,
            "target_tokens": 1,
        }
    ]
    assert stats(rows)["answer_loss"] == 2
    assert interval(rows, [dict(rows[0], accuracy=0)], "accuracy", np.random.default_rng(0)) == [1.0, 1.0]

    def load(path):
        return {"version": VERSION, "suite": "quick", "manifest_hash": str(path)}, []

    monkeypatch.setattr("hula.evaluation.report.load", load)
    with pytest.raises(ValueError, match="manifest_hash"):
        compare(tmp_path / "x", tmp_path / "y")
