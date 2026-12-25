"""Unit tests for generalized Loop-Fuel sampler, pair collation, and Stage 2 iCoT trainer."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from models.trapdoor24.icot import (
    LOOP_FUEL_BUCKETS,
    LoopFuelBatchSampler,
    collate_icot_batch,
    split_loop_fuel_train_val,
)

TOK_PATH = Path("data/lua_sft/tokenizer.json")
PILOT_TRAIN = Path("data/loop_fuel/pilot_10k_v2/train.jsonl")


def _tok() -> Tokenizer:
    return Tokenizer.from_file(str(TOK_PATH))


def test_loop_fuel_sampler_pair_safety_and_oversize_rejection():
    tok = _tok()
    good_pair = {
        "pair_id": "p1",
        "family": "syllogism_multi_template",
        "depth": 2,
        "a": {
            "record_id": "r1",
            "family": "syllogism_multi_template",
            "prompt": "Every wumpus is a jompus. Alex is a wumpus. True or false: Alex is a jompus.\nAnswer:",
            "trace": ["Alex:wumpus", "Alex:jompus"],
            "answer": " True",
        },
        "b": {
            "record_id": "r2",
            "family": "syllogism_multi_template",
            "prompt": "Every wumpus is not a jompus. Alex is a wumpus. True or false: Alex is a jompus.\nAnswer:",
            "trace": ["Alex:wumpus", "Alex:!jompus"],
            "answer": " False",
        },
    }
    good_single = {
        "record_id": "r3",
        "family": "word_math_steps",
        "depth": 2,
        "prompt": "Sam has 5 apples and buys 3 more. Answer:",
        "trace": ["+3=8"],
        "answer": " 8",
    }
    oversized_pair = {
        "pair_id": "p_big",
        "family": "syllogism_multi_template",
        "depth": 2,
        "a": {**good_pair["a"], "prompt": "word " * 700 + "Answer:"},
        "b": {**good_pair["b"]},
    }

    sampler = LoopFuelBatchSampler([good_pair, good_single, oversized_pair], tok, max_len=512, seed=42)
    assert sampler.rejected_count == 1
    assert sampler.families == ["syllogism_multi_template", "word_math_steps"]

    # Draw microbatches across Phase 2B (stochastic drop) and verify twins share drop_steps & stay adjacent
    eos_id = tok.token_to_id("<|eos|>")
    pad_id = tok.token_to_id("<|pad|>")
    assert eos_id is not None and pad_id is not None
    for step in (10, 50, 90):
        items, pad_len, fam, _ = sampler.sample_microbatch(
            batch_size=4, step=step, p2a_end=25, p2b_end=75, phase2c_anchor_prob=0.1
        )
        assert pad_len in LOOP_FUEL_BUCKETS
        if fam == "syllogism_multi_template":
            assert len(items) == 4
            assert items[0][3] == items[1][3]
            assert items[2][3] == items[3][3]
            assert items[0][2] != items[1][2]
        xs, _ys, ws, vm, _, _ = collate_icot_batch(
            tok, items, max_len=pad_len, eos_id=eos_id, pad_id=pad_id,
            w_trace=1.0, w_answer=4.0, w_eos=1.0, device=torch.device("cpu"),
        )
        assert xs.shape == (len(items), pad_len)
        assert (ws.sum(dim=1) > 0).all()  # No silently empty rows!
        assert (vm.sum(dim=1) > 0).all()


def test_pilot_10k_v2_loads_zero_rejects_and_clean_split():
    if not PILOT_TRAIN.exists():
        return
    tok = _tok()
    recs = [json.loads(l) for l in PILOT_TRAIN.open("r", encoding="utf-8") if l.strip()]
    train_recs, val_by_fam = split_loop_fuel_train_val(recs, val_per_family=40, seed=123)
    assert len(val_by_fam) == 5
    for fam, vlist in val_by_fam.items():
        assert len(vlist) == 40, f"{fam} expected 40 val groups"

    # Zero ID overlap between train and val
    def _ids(rs):
        out = set()
        for r in rs:
            if r.get("pair_id"):
                out.add(r["pair_id"])
            if "record_id" in r:
                out.add(r["record_id"])
        return out

    val_all = [r for vs in val_by_fam.values() for r in vs]
    assert not (_ids(train_recs) & _ids(val_all))

    sampler = LoopFuelBatchSampler(train_recs, tok, max_len=512, seed=456)
    assert sampler.rejected_count == 0
    assert len(sampler.families) == 5
