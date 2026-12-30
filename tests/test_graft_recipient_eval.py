"""Regression tests for the paired v3 reasoning sample and recipient promotion rule."""

import math
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer

from shared.evaluation.manifest import fingerprint
from shared.spectral_graft import prontoqa as qa
from shared.spectral_graft import recipient_eval as ev
from shared.spectral_graft.cohorts import pack
from shared.spectral_graft.pilot import tensor_hash


@pytest.fixture
def questions():
    tok = Tokenizer.from_file("data/lua_sft/tokenizer.json")

    def encode(facts, label, name="Sam"):
        return tok.encode(
            f"{facts}\nTrue or false: {name} is bright.\nAnswer: {label}",
            add_special_tokens=False,
        ).ids

    return tok, encode("Sam is bright.", "True"), encode("Sam is not bright.", "False")


def test_pairs_are_complete_aligned_and_unique(questions):
    tok, a, b = questions
    docs = qa.pair_documents([a], [b], tok)
    assert [d[0].tolist() for d in docs] == [a, b]
    for sides in [([a], []), ([a], [a]), ([b], [a]), ([a, a], [b, b])]:
        with pytest.raises(ValueError):
            qa.pair_documents(*sides, tok)
    wrong = tok.encode(tok.decode(b).replace("false: Sam", "false: Dana")).ids
    with pytest.raises(ValueError, match="Mismatched"):
        qa.pair_documents([a], [wrong], tok)


class CappedHead(torch.nn.Module):
    """A causal native head with a known first answer and a separate continuation."""

    def __init__(self, label):
        super().__init__()
        self.tok_emb = torch.nn.Embedding(8192, 1)
        self.label = label
        self.cfg = SimpleNamespace(eos_id=1)

    def forward(self, ids, *, intra_doc_mask, use_flex_mask, passes):
        assert not self.training and not use_flex_mask and passes == 4
        self.packed = intra_doc_mask
        pred = torch.where(ids == self.label[0], self.label[1], self.label[0])
        raw = torch.zeros((*ids.shape, 8192)).scatter_(-1, pred.unsqueeze(-1), 120.0)
        return 30 * torch.tanh(0.25 * raw / 30), None, None


def test_constant_answer_cannot_solve_a_pair(questions):
    tok, a, b = questions
    docs = qa.pair_documents([a], [b], tok)
    model = CappedHead(a[-2:]).train()
    rows = qa.score_documents(model, docs, forward_kwargs={"passes": 4})
    stats = qa.summarize(docs, rows)
    assert model.training and not model.packed
    assert (
        stats["accuracy_pct"] == 50
        and stats["both_correct"] == stats["both_wrong"] == 0
    )
    assert stats["pair_correct"] == [[True, False]]
    assert stats["by_fact_count"]["1"]["correct_false"] == 0
    model.label = [a[-2], b[-1]]
    bad = qa.score_documents(model, docs, batch_size=1, forward_kwargs={"passes": 4})
    assert qa.summarize(docs, bad)["both_wrong"] == 1


@pytest.fixture
def frozen(monkeypatch):
    docs = [([6, 5], 1), ([7, 5], 1), ([8, 7], 1)]
    tokens, mask = pack(docs, 12)
    frozen = {"tokens": tokens, "mask": mask, "bytes": 10}
    monkeypatch.setattr(
        ev, "DOMAINS", {"prose": (1, 2), "lua_starcoder": (1, 5), "prontoqa": (1, 3)}
    )
    monkeypatch.setattr(
        ev, "BPB_SHA256", fingerprint([tensor_hash(tokens), tensor_hash(mask), 10])
    )
    return frozen


def test_native_logits_and_byte_pooling(frozen):
    model = CappedHead([5, 6]).train()
    result = ev.score_bpb(model, frozen, forward_kwargs={"passes": 4})
    assert model.training and model.packed
    cap = 30 * math.tanh(1)
    hit = math.log2(1 + 8191 * math.exp(-cap))
    assert result["prose_code_bpb"] == pytest.approx(2 * hit / 7, abs=1e-6)
    assert result["legacy_overall_bpb"] == pytest.approx(
        (3 * hit + cap / math.log(2)) / 10, abs=1e-6
    )
    frozen["tokens"][0, 0] += 1
    with pytest.raises(ValueError, match="cohort"):
        ev.score_bpb(model, frozen)


def test_final_report_uses_both_views_and_rejects_a_changed_roster(
    monkeypatch, questions, frozen
):
    tok, a, b = questions
    docs = qa.pair_documents([a], [b], tok)
    monkeypatch.setattr(qa, "ROSTER_SHA256", qa.roster_hash(docs))
    monkeypatch.setattr(qa, "PAIR_COUNT", 1)
    monkeypatch.setattr(ev, "LUA_SHA256", fingerprint(list(range(600))))
    lua = arm(1.0, 1.0, 1.0)["lua"]
    weights = {"prose": 0.91, "prontoqa": 0.09}
    losses = {"val_loss_prose": 2.0, "val_loss_prontoqa": 1.0, "val_loss": 1.91}
    model = CappedHead(a[-2:])
    result = ev.score_final(
        model, frozen, docs, losses, weights, lua, forward_kwargs={"passes": 4}
    )
    assert result["prontoqa"]["pair_correct"] == [[True, False]]
    assert result["weighted_loss_without_prontoqa"] == pytest.approx(2.0)
    assert result["weighted_loss"] == pytest.approx(1.91)
    assert ev.compare(result, result)["advance"] is False
    with pytest.raises(ValueError, match="both sides"):
        ev.score_final(model, frozen, docs[::-1], losses, weights, lua)
    with pytest.raises(ValueError, match="Lua roster"):
        ev.score_final(model, frozen, docs, losses, weights, lua[:-1])


def test_weighted_loss_is_renormalized_and_checked():
    weights = {"code": 0.31, "prose": 0.6, "prontoqa": 0.09, "other": 0.0}
    losses = {
        "val_loss_code": 1.0,
        "val_loss_prose": 2.0,
        "val_loss_prontoqa": 3.0,
        "val_loss": 1.78,
    }
    got = ev.validation_losses(losses, weights)
    assert got["weighted_loss_without_prontoqa"] == pytest.approx(1.51 / 0.91)
    assert got["weighted_loss"] == pytest.approx(1.78)
    losses["val_loss"] = 1.0
    with pytest.raises(ValueError, match="full loss"):
        ev.validation_losses(losses, weights)


def arm(prose, lua, pronto):
    return {
        "cohort_sha256": ev.BPB_SHA256,
        "mix_sha256": "same",
        "domain_bpb": {"prose": prose, "lua_starcoder": lua, "prontoqa": pronto},
        "document_bits": {
            "prose": [33565 * prose / 13] * 13,
            "lua_starcoder": [21854 * lua / 17] * 17,
        },
        "prose_code_bpb": (33565 * prose + 21854 * lua) / 55419,
        "legacy_overall_bpb": (33565 * prose + 21854 * lua + 19224 * pronto) / 74643,
        "weighted_loss_without_prontoqa": prose,
        "prontoqa": {
            "roster_sha256": qa.ROSTER_SHA256,
            "pair_correct": [[False, True]] * qa.PAIR_COUNT,
        },
        "lua": [{"pair_id": i, "hops": "family", "both": False} for i in range(600)],
    }


def test_legacy_reversal_and_promotion_guards(monkeypatch):
    monkeypatch.setattr(ev, "LUA_SHA256", fingerprint(list(range(600))))
    ref, trial = arm(1.0, 1.0, 0.7), arm(0.99, 0.98, 1.2)
    assert trial["legacy_overall_bpb"] > ref["legacy_overall_bpb"]
    assert ev.compare(ref, trial)["advance"]
    assert not ev.compare(trial, ref)["advance"]
    assert ev.compare(ref, arm(0.95, 1.01, 2.0))["advance"]
    assert ev.compare(ref, arm(0.95, 1.011, 0.5))["flags"] == ["lua_starcoder"]
    assert ev.compare(ref, dict(trial, weighted_loss_without_prontoqa=1.0))[
        "flags"
    ] == ["weighted_loss_without_prontoqa"]
    for row in ref["lua"][:30]:
        row["both"] = True
    assert ev.compare(ref, trial)["flags"] == ["lua_execution"]
    trial["prontoqa"]["roster_sha256"] = "other"
    with pytest.raises(ValueError, match="roster"):
        ev.compare(ref, trial)


def test_interval_must_exclude_zero(monkeypatch):
    monkeypatch.setattr(ev, "LUA_SHA256", fingerprint(list(range(600))))
    ref, trial = arm(1.0, 1.0, 0.7), arm(0.99, 0.99, 0.7)
    parts = trial["document_bits"]["prose"]
    parts[0] += 1400
    parts[1] -= 1400
    result = ev.compare(ref, trial)
    assert result["prose_code_bpb"]["gain_pct"] > 0
    assert result["prose_code_bpb"]["ci95_pct"][0] < 0
    assert result["flags"] == ["prose_code_bpb"]
