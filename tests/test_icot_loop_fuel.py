"""Unit tests for generalized Loop-Fuel sampler, pair collation, and Stage 2 iCoT trainer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer

from models.trapdoor24.icot import (
    LOOP_FUEL_BUCKETS,
    LoopFuelBatchSampler,
    _lf_slices,
    collate_icot_batch,
    load_loop_fuel_val,
    sample_drop_steps,
    split_loop_fuel_train_val,
)
from scripts.loop_fuel.schema import BOOL, LOGIC, MATH, PILOT_FAMILIES
from scripts.prepare_icot_data import render_icot_target
from scripts.run_loop_fuel_bridge import M06_MATH_OVERRIDE, gate
from shared.optim import weighted_cross_entropy_sum_and_z_loss

TOK_PATH = Path("data/lua_sft/tokenizer.json")
PILOT_TRAIN = Path("data/loop_fuel/pilot_10k_v2/train.jsonl")


def _tok() -> Tokenizer:
    return Tokenizer.from_file(str(TOK_PATH))


def test_prime_long_bucket_splits_keep_twins_and_loss_weights():
    for length, sizes in [(128, [20]), (288, [20]), (512, [12, 8]), (1024, [6, 6, 6, 2])]:
        inputs = torch.empty(20, length)
        parts = list(_lf_slices(inputs, 6144))
        assert [len(inputs[s]) for s in parts] == sizes
        assert all((s.start or 0) % 2 == 0 for s in parts)
    with pytest.raises(ValueError, match="two padded rows"):
        list(_lf_slices(inputs, 1024))

    x = torch.randn(20, 8, 12, requires_grad=True)
    target = torch.randint(12, (20, 8))
    weights = torch.rand(20, 8)
    valid = weights > 0.3
    weights[~valid] = 0

    def gradient(limit):
        x.grad = None
        for part in _lf_slices(target, limit):
            ce, _, _, z = weighted_cross_entropy_sum_and_z_loss(
                x[part], target[part], weights[part], valid_mask=valid[part], z_loss_coeff=1e-4
            )
            (ce / weights.sum() + z / valid.sum()).backward()
        return x.grad

    torch.testing.assert_close(gradient(48), gradient(None))


def test_row_sampling_counts_twins_and_reports_rendered_tokens_by_window():
    tok = _tok()

    def row(prompt):
        return {"family": "short", "prompt": prompt, "trace": ["x=1", "x=2"], "answer": " 2"}

    pairs = [
        {"family": "proof", "a": row(f"item {i} yes " * 4), "b": row(f"item {i} no " * 4)}
        for i in range(4)
    ]
    records = [*pairs, *(row(f"Q{i}?") for i in range(4))]
    sampler = LoopFuelBatchSampler(records, tok, balance_mode="row")
    for step in (0, 100):
        seen = set()
        tokens = {"proof": 0, "short": 0}
        for _ in range(3):
            items, bucket, family, _ = sampler.sample_microbatch(4, step, 25, 75)
            assert len(items) == 4 and bucket == 128
            for p, tr, ans, d in items:
                assert p not in seen
                seen.add(p)
                prefix, answer = render_icot_target(tr, ans, d)
                tokens[family] += 1 + sum(len(tok.encode(s).ids) for s in (p, prefix, answer))
        assert len(seen) == 12
        metrics = sampler.window_metrics()
        assert metrics["lf_row_share"] == {"proof": 2 / 3, "short": 1 / 3}
        assert metrics["lf_token_share"]["proof"] == tokens["proof"] / sum(tokens.values())
        assert metrics["lf_padded_token_share"] == metrics["lf_row_share"]
        assert metrics["lf_drop_frac"] == dict.fromkeys(tokens, float(step == 100))
    with pytest.raises(ValueError, match="even"):
        sampler.sample_microbatch(3, 0, 25, 75)


def test_explicit_validation_must_be_present_complete_and_disjoint(tmp_path):
    train = [{"family": "task", "a": {"prompt": "one"}, "b": {"prompt": "two"}}]
    path = tmp_path / "val.jsonl"
    with pytest.raises(FileNotFoundError):
        load_loop_fuel_val(path, train)
    path.write_text("")
    with pytest.raises(ValueError, match="families"):
        load_loop_fuel_val(path, train)
    path.write_text(json.dumps({"family": "task", "prompt": "two"}))
    with pytest.raises(ValueError, match="overlaps"):
        load_loop_fuel_val(path, train)
    item = {"family": "task", "prompt": "three"}
    path.write_text(json.dumps(item))
    assert load_loop_fuel_val(path, train) == {"task": [item]}


def test_bridge_gate_requires_all_five_scores_and_full_holdouts():
    families = {
        f: {"n_rows": 400, "n_pairs": 200} if f == LOGIC else {"n_rows": 300, "n_pairs": 100}
        for f in PILOT_FAMILIES
    }
    families[BOOL].update(row_acc=0.90, paired_acc=0.60)
    families[MATH].update(row_acc=0.25, paired_acc=0.05)
    pronto = {
        "dev": {"paired_acc": 0.90, "n_pairs": 200},
        "test_in_range": {"paired_acc": 0.80, "n_pairs": 200},
    }
    lua = {"n_items": 240, "exact_match": 0.60}
    assert gate(pronto, families, lua)["go"]
    families[BOOL]["paired_acc"] = 0.59
    assert not gate(pronto, families, lua)["go"]
    with pytest.raises(ValueError, match="incomplete"):
        gate(pronto, families, {**lua, "n_items": 60})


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


def test_m06_word_math_drop_schedule_retains_full_traces_and_preserves_other_families():
    import random

    ov = M06_MATH_OVERRIDE[MATH]
    # 1. Still 100% d=0 at step 1200 (delayed p2a_end=1400 vs global 1000)
    rng = random.Random(1)
    assert all(
        sample_drop_steps(3, 1200, 1000, 3000, rng, total_steps=4000, override=ov) == 0
        for _ in range(50)
    )
    # 2. Retains >= 15% d=0 even late in Phase 2B (step 2800)
    rng = random.Random(2)
    draws_2b = [
        sample_drop_steps(3, 2800, 1000, 3000, rng, total_steps=4000, override=ov)
        for _ in range(400)
    ]
    assert draws_2b.count(0) / len(draws_2b) > 0.18
    # 3. Phase 2C (step 3600): ONLY d=0 (complete trace) or d=3 (direct), ZERO d=2 single-step truncation!
    rng = random.Random(3)
    draws_2c = [
        sample_drop_steps(3, 3600, 1000, 3000, rng, total_steps=4000, override=ov)
        for _ in range(400)
    ]
    assert set(draws_2c) == {0, 3}
    assert 0.10 < draws_2c.count(0) / len(draws_2c) < 0.22
    # 4. Exact backward compatibility when override=None (other 4 families untouched!)
    rng_a, rng_b = random.Random(99), random.Random(99)
    for st in (500, 1500, 2500, 3500):
        da = sample_drop_steps(3, st, 1000, 3000, rng_a, phase2c_anchor_prob=0.10)
        db = sample_drop_steps(
            3, st, 1000, 3000, rng_b, phase2c_anchor_prob=0.10, total_steps=4000, override=None
        )
        assert da == db


def test_path_a_release_schedule_1024_bucket_halving_and_r20():
    import random

    from models.trapdoor24.icot import _sample_r_burrow
    from scripts.run_loop_fuel_release import PATH_A_OVERRIDES

    tok = _tok()
    # 1. Path A keeps word_math_steps 100% d=0 across all steps 0..total_steps-1
    rng = random.Random(7)
    for st in (0, 2500, 5000, 7500, 9999):
        assert all(
            sample_drop_steps(
                4, st, 2500, 7500, rng, total_steps=10000, override=PATH_A_OVERRIDES[MATH]
            )
            == 0
            for _ in range(30)
        )
    # 2. Other families (no override) still compress cleanly to d=L in Phase 2C
    draws = [
        sample_drop_steps(4, 9000, 2500, 7500, rng, phase2c_anchor_prob=0.10, total_steps=10000)
        for _ in range(200)
    ]
    assert set(draws) <= {3, 4} and draws.count(4) > 150

    # 3. 1024-token long pointer bucket automatically halves microbatch size for VRAM safety
    long_prompt = "Graph: " + " ".join(f"n{i:03d}>n{i+1:03d}" for i in range(85)) + "\nFollow 2 from n000:"
    long_recs = [
        {
            "family": "pointer_chasing_trace",
            "prompt": f"{long_prompt} #{k}",
            "trace": ["n001"],
            "answer": " n002",
        }
        for k in range(24)
    ]
    sampler = LoopFuelBatchSampler(long_recs, tok, max_len=1024, balance_mode="row", seed=11)
    assert sampler.rejected_count == 0
    items, pad_len, fam, _ = sampler.sample_microbatch(20, 0, 250, 750)
    assert fam == "pointer_chasing_trace" and pad_len == 1024 and len(items) == 10

    # 4. R_burrow=20 sampling reaches 20 in Phase 2B/2C when enabled
    r_draws = [_sample_r_burrow(8000, 2500, 7500, random.Random(i), allow_r20=True) for i in range(200)]
    assert set(r_draws) == {8, 12, 16, 20}


def test_loop_fuel_teacher_kl_scales_by_lf_microbatches(tmp_path: Path, monkeypatch) -> None:
    from dataclasses import replace

    from tokenizers import models as tok_models
    from tokenizers import pre_tokenizers

    from models.kestrel25.model import Kestrel25Transformer
    from models.kestrel25.tests.test_kestrel25 import _tiny_cfg
    from models.trapdoor24 import icot

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    vocab = ["<|pad|>", "<|eos|>", "<unk>", "add", "one", "two", "three", "four", "|"]
    tok_path = tmp_path / "tok.json"
    tok = Tokenizer(tok_models.WordLevel({t: i for i, t in enumerate(vocab)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(tok_path))

    base = Kestrel25Transformer(replace(_tiny_cfg(), vocab_size=len(vocab)))
    init = tmp_path / "base.pt"
    torch.save(
        {
            "arch": base.ARCH,
            "model_config": base.cfg.to_dict(),
            "model_state_dict": base.state_dict(),
        },
        init,
    )

    def math_row(prompt, answer):
        return (
            json.dumps(
                {
                    "family": "word_math_steps",
                    "prompt": prompt,
                    "trace": ["add"],
                    "answer": answer,
                }
            )
            + "\n"
        )

    examples = [
        ("add one one", "two"),
        ("add one two", "three"),
        ("add two two", "four"),
        ("add one three", "four"),
    ]
    fuel = tmp_path / "fuel.jsonl"
    fuel.write_text("".join(math_row(p, a) for p, a in examples), encoding="utf-8")
    val = tmp_path / "val.jsonl"
    val.write_text(math_row("add two one", "three"), encoding="utf-8")

    # Constant KL = 1.0 per KL microbatch so logged kl_loss must equal 1.0 (not 3/2 = 1.5)
    kl_calls = 0

    def fake_kl(logits, *args, **kwargs):
        nonlocal kl_calls
        kl_calls += 1
        return logits.sum() * 0.0 + 1.0

    monkeypatch.setattr(icot, "_compute_teacher_kl", fake_kl)
    icot.run_icot(
        icot.Trapdoor24ICoTConfig(
            init_from=str(init),
            tokenizer_path=str(tok_path),
            runs_dir=str(tmp_path),
            run_name="kl_scale",
            loop_fuel_jsonl=str(fuel),
            loop_fuel_val_jsonl=str(val),
            device="cpu",
            compile_model=False,
            total_steps=4,
            warmup_steps=1,
            phase2a_frac=0.25,
            phase2b_frac=0.50,
            pq_mbs_per_step=2,
            lf_mbs_per_step=3,
            lf_batch_size=2,
            lf_max_len=16,
            kl_coeff=0.5,
            log_every=1,
            eval_every=100,
        )
    )
    metrics = [
        json.loads(line)
        for line in (tmp_path / "kl_scale" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    # Steps 3 and 4 (0-indexed 2 and 3) are in Phase 2C (2 steps * 3 lf_mbs = 6 calls)
    assert kl_calls == 6
    p2c_rows = [m for m in metrics if m["phase"] == "2C"]
    assert len(p2c_rows) == 2
    for row in p2c_rows:
        assert row["kl_loss"] == pytest.approx(1.0, abs=1e-6)

