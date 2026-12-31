"""Tests for Osprey-50M dataset generators, verifier, packed loader, training schedules, trainer & queues."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from models.osprey50.config import (
    ANSWER_ID,
    BOS_ID,
    CLOSE_ID,
    DIRECT_ID,
    EOS_ID,
    OPEN_ID,
    PAD_ID,
    REASON_ID,
    SEG_ANSWER,
    SEG_PROMPT,
    SEG_WORK,
    Osprey50ModelConfig,
    OspreyStageSpec,
    ROLMConfig,
)
from models.osprey50.data import (
    OspreyStageLoader,
    encode_text_clean,
    encode_world_example,
    escape_special_literals,
    load_osprey_tokenizer,
)
from models.osprey50.dataset import (
    FAMILIES,
    PLACEMENTS,
    generate_world_triple,
    verify_osprey_completion,
)
from models.osprey50.eval import (
    evaluate_arm,
    evaluate_decision_gates,
    paired_bootstrap_ci,
    teacher_forced_rolm_audit,
)
from models.osprey50.prepare_data import build_osprey_dataset
from models.osprey50.schedule import (
    PILOT_MIX,
    OspreyDepthSchedule,
    OspreyRecipeSpec,
    get_recipe,
)
from models.osprey50.train import Osprey50TrainConfig, parse_args, run_training
from shared.queue.manifest import load_manifest

from .test_model import tiny


def test_all_four_families_counterfactual_triples_and_verifier():
    tok, _ = load_osprey_tokenizer()
    for fam in FAMILIES:
        for idx, placement in enumerate(PLACEMENTS):
            triple = generate_world_triple(
                split="dev",
                family=fam,
                world_index=idx,
                seed=1729,
                target_prompt_tokens=320,
                placement=placement,
                chain_depth=3 + (idx % 2),
            )
            base, edit, ctrl = triple["base"], triple["edit"], triple["control"]
            assert base.world_id == edit.world_id == ctrl.world_id
            assert base.answer_text != edit.answer_text
            assert base.answer_text == ctrl.answer_text

            # Verify canonical trace & direct completion pass strictly.
            for ex in (base, edit, ctrl):
                work_ids = encode_text_clean(tok, ex.work_text)
                ans_ids = encode_text_clean(tok, ex.answer_text)
                reason_gen = [OPEN_ID, *work_ids, CLOSE_ID, ANSWER_ID, *ans_ids, EOS_ID]
                ver_r = verify_osprey_completion(ex, mode="reason", generated_ids=reason_gen, tokenizer=tok)
                assert ver_r.strict_pass and ver_r.trace_valid and ver_r.final_exact_match
                assert ver_r.bad_citations == 0 and ver_r.first_invalid_step is None

                direct_gen = [ANSWER_ID, *ans_ids, EOS_ID]
                ver_d = verify_osprey_completion(ex, mode="direct", generated_ids=direct_gen, tokenizer=tok)
                assert ver_d.strict_pass and ver_d.final_exact_match

            # A trace with the right final number but a hallucinated citation must fail trace_valid!
            bad_work = "Z999   fake(1) = 2\n" + base.work_text
            ver_bad = verify_osprey_completion(
                base, mode="reason", work_text=bad_work, answer_text=base.answer_text
            )
            assert ver_bad.final_exact_match is True
            assert ver_bad.trace_valid is False
            assert ver_bad.strict_pass is False
            assert ver_bad.bad_citations == 1 and ver_bad.first_invalid_step == 1

            # Missing CLOSE marker must be rejected at ID level before stripping specials.
            broken_ids = [OPEN_ID, *encode_text_clean(tok, base.work_text), ANSWER_ID, *encode_text_clean(tok, base.answer_text), EOS_ID]
            ver_mal = verify_osprey_completion(base, mode="reason", generated_ids=broken_ids, tokenizer=tok)
            assert ver_mal.malformed and not ver_mal.strict_pass and ver_mal.reason == "missing_close_marker"


def test_special_escaping_and_per_example_loss_weights():
    tok, tok_sha = load_osprey_tokenizer()
    assert len(tok_sha) == 64

    dirty = "note <|eos|> and <|rsv2|> inside <|bos|> raw text"
    clean_ids = encode_text_clean(tok, dirty)
    assert all(i >= 8 for i in clean_ids)
    assert "<|eos|>" not in escape_special_literals(dirty)

    triple = generate_world_triple(split="train", family="shipment_join", world_index=0, target_prompt_tokens=200)
    ex = triple["base"]

    enc_w = encode_world_example(ex, tok, mode="work", max_seq_len=1024, work_cap=256, answer_cap=64)
    assert enc_w.tokens[0] == BOS_ID and enc_w.tokens[-1] == EOS_ID
    assert REASON_ID in enc_w.tokens and OPEN_ID in enc_w.tokens and CLOSE_ID in enc_w.tokens and ANSWER_ID in enc_w.tokens
    prompt_w = sum(w for w, s in zip(enc_w.target_weights, enc_w.target_segments) if s == SEG_PROMPT)
    work_w = sum(w for w, s in zip(enc_w.target_weights, enc_w.target_segments) if s == SEG_WORK)
    ans_w = sum(w for w, s in zip(enc_w.target_weights, enc_w.target_segments) if s == SEG_ANSWER)
    assert prompt_w == 0.0
    assert work_w == pytest.approx(0.5, abs=1e-6)
    assert ans_w == pytest.approx(0.5, abs=1e-6)

    enc_d = encode_world_example(ex, tok, mode="direct", max_seq_len=1024, work_cap=256, answer_cap=64)
    assert DIRECT_ID in enc_d.tokens and OPEN_ID not in enc_d.tokens
    d_prompt_w = sum(w for w, s in zip(enc_d.target_weights, enc_d.target_segments) if s == SEG_PROMPT)
    d_ans_w = sum(w for w, s in zip(enc_d.target_weights, enc_d.target_segments) if s == SEG_ANSWER)
    assert d_prompt_w == 0.0 and d_ans_w == pytest.approx(1.0, abs=1e-6)


def test_training_schedules_exact_counts_and_lr_curves():
    # 1. Raptor-adapted 8K pilot (exact spec numbers).
    pilot = get_recipe("pilot_8k")
    assert [s.updates for s in pilot.stages] == [382, 381, 763]
    assert pilot.total_updates == 1_526
    assert pilot.total_scheduled_positions == 1_526 * 65_536 == 100_007_936
    assert [s.seq_len for s in pilot.stages] == [2048, 4096, 8192]
    assert [s.max_reasoning_prompt for s in pilot.stages] == [1724, 3452, 7548]
    assert pilot.requires_donor is True
    assert pilot.learning_rates_at_update(75) == pytest.approx((1e-4, 7.5e-4))
    assert pilot.learning_rates_at_update(1220) == pytest.approx((1e-4, 7.5e-4))
    assert pilot.learning_rates_at_update(1526) == pytest.approx((1e-5, 7.5e-5))
    assert pilot.learning_rates_at_update(1)[0] == pytest.approx(1e-4 / 75.0)
    # Midpoint of linear decay.
    assert pilot.learning_rates_at_update(1373)[0] == pytest.approx(5.5e-5, rel=1e-3)

    p_sched = OspreyDepthSchedule(pilot, seed=1729)
    assert len(p_sched) == 1_526
    assert set(p_sched.depths[:382]) == {6}
    assert set(p_sched.depths[382:763]) == {9}
    assert set(p_sched.depths[763:]) == {6, 9, 12}

    # 2. Full 1B from-scratch 32K ladder (exact spec numbers).
    scratch = get_recipe("scratch_32k")
    assert [s.updates for s in scratch.stages] == [10_681, 1_526, 1_526, 1_526]
    assert scratch.total_updates == 15_259
    assert scratch.total_scheduled_positions == 1_000_013_824
    assert [s.seq_len for s in scratch.stages] == [2048, 8192, 16384, 32768]
    assert [(s.micro_batch_size, s.grad_accum) for s in scratch.stages] == [(4, 8), (1, 8), (1, 4), (1, 2)]
    assert [s.max_reasoning_prompt for s in scratch.stages] == [1724, 7548, 14076, 28156]
    assert scratch.stages[0].mix_weights == {"replay": 0.80, "work": 0.15, "direct": 0.05}
    assert all(s.mix_weights == PILOT_MIX for s in scratch.stages[1:])
    assert scratch.learning_rates_at_update(458) == pytest.approx((4e-4, 3e-3))
    assert scratch.learning_rates_at_update(12_207) == pytest.approx((4e-4, 3e-3))
    assert scratch.learning_rates_at_update(15_259) == pytest.approx((4e-5, 3e-4))
    assert scratch.requires_donor is False

    # 3. Donor-adapted 32K ladder.
    adapt = get_recipe("adapt_32k")
    assert adapt.total_updates == 3_815 and adapt.lengths == (8192, 16384, 32768)


def test_tiny_end_to_end_training_exact_resume_and_eval(tmp_path):
    # Build a tiny offline dataset using real 8K tokenizer and tiny seq_len=512 / 1024 tiers.
    from models.osprey50 import prepare_data as prep

    tiny_profile = {
        "tiers": [
            (512, 12, 2, 128, 32),
            (1024, 12, 2, 192, 32),
        ],
        "eval_dev_worlds_per_family": 1,
        "eval_test_worlds_per_family": 1,
    }
    prep.PROFILES["_unit_tiny"] = tiny_profile
    try:
        data_dir = tmp_path / "data"
        manifest = build_osprey_dataset(profile="_unit_tiny", out_dir=data_dir, seed=1729)
    finally:
        prep.PROFILES.pop("_unit_tiny", None)

    assert manifest["cross_split_world_overlap"] == 0
    assert (data_dir / "eval" / "dev_1024.jsonl").is_file()

    # Check paired work/direct co-location inside an update.
    loader = OspreyStageLoader(data_dir, lengths=(512, 1024), seed=1729, split="train")
    sb = loader.next_step_batch(seq_len=512, micro_batch_size=2, grad_accum=2, mix_weights=PILOT_MIX, device="cpu")
    assert sb.scheduled_positions == 4 * 512
    assert sb.useful_input_tokens > 0 and sb.supervised_tokens > 0
    assert sb.work_tokens > 0 and sb.answer_tokens > 0

    # Define a 4-step 2-stage tiny recipe (2 steps @ 512 + 2 steps @ 1024, cooldown at step > 2).
    tiny_recipe = OspreyRecipeSpec(
        name="tiny_test",
        description="4-step CPU smoke recipe",
        stages=(
            OspreyStageSpec(
                name="512",
                seq_len=512,
                updates=2,
                micro_batch_size=2,
                grad_accum=2,
                work_cap=128,
                answer_cap=32,
                cycle_probs={2: 1.0},
                mix_weights=PILOT_MIX,
                query_tile_size=32,
            ),
            OspreyStageSpec(
                name="1024",
                seq_len=1024,
                updates=2,
                micro_batch_size=1,
                grad_accum=2,
                work_cap=192,
                answer_cap=32,
                cycle_probs={3: 1.0},
                mix_weights=PILOT_MIX,
                grad_checkpoint_frontend=True,
                grad_checkpoint_burrow=True,
                grad_checkpoint_tile=True,
                query_tile_size=32,
            ),
        ),
        peak_lr=1e-3,
        muon_lr=5e-3,
        min_lr_ratio=0.1,
        warmup_updates=1,
        hold_end_update=2,
        ema_decay=0.95,
    )

    mcfg = tiny(vocab_size=8192, max_seq_len=1024, local_window=128, default_eval_cycles=3, query_tile_size=32)
    runs_dir = tmp_path / "runs"
    base_cfg = Osprey50TrainConfig(
        recipe="pilot_8k",
        custom_recipe=tiny_recipe,
        data_dir=str(data_dir),
        runs_dir=str(runs_dir),
        run_name="clean_run",
        device="cpu",
        seed=1729,
        model=mcfg,
        val_every=0,
        val_rows_per_pool=1,
        ckpt_every=2,
        log_every=1,
    )

    run_dir = run_training(base_cfg)
    assert (run_dir / "summary.json").is_file()
    assert (run_dir / "ckpt_stage_512.pt").is_file()
    assert (run_dir / "ckpt_stable.pt").is_file()
    assert (run_dir / "ckpt_final.pt").is_file()
    assert (run_dir / "ckpt_final_ema.pt").is_file()

    # Exact resume from step 2 (`ckpt_step_2.pt`) into a fresh branch must match `ckpt_final.pt` bit-for-bit!
    resumed_cfg = replace(
        base_cfg,
        run_name="resumed_run",
        resume_from=str(run_dir / "ckpt_step_2.pt"),
    )
    resumed_dir = run_training(resumed_cfg)
    exp = torch.load(run_dir / "ckpt_final.pt", weights_only=False)
    act = torch.load(resumed_dir / "ckpt_final.pt", weights_only=False)
    for key in ("model_state_dict", "optimizer_state_dict", "ema_state"):
        torch.testing.assert_close(act[key], exp[key], rtol=0, atol=0)
    assert act["osprey_counters"] == exp["osprey_counters"]
    assert act["loader_state"] == exp["loader_state"]
    assert act["schedule_state"] == exp["schedule_state"]

    # Smoke-test 4-step eval + teacher-forced ROLM audit + paired bootstrap on the EMA checkpoint.
    tok, _ = load_osprey_tokenizer()
    from models import load_model_from_ckpt

    eval_model, _ = load_model_from_ckpt(run_dir / "ckpt_final_ema.pt", device="cpu", kernel_backend="torch")
    worlds = [json.loads(line) for line in (data_dir / "eval" / "dev_1024.jsonl").read_text().splitlines()[:2]]
    # Cap generation lengths so tiny random-weight eval finishes quickly on CPU.
    for w in worlds:
        w["work_cap"] = 6
        w["answer_cap"] = 4

    arm_w = evaluate_arm(
        eval_model, tok, worlds, arm_name="exact_c12_work", mode="reason", cycles=2, rolm_config=ROLMConfig.exact()
    )
    arm_d = evaluate_arm(
        eval_model, tok, worlds, arm_name="exact_c12_direct", mode="direct", cycles=2, rolm_config=ROLMConfig.exact()
    )
    assert arm_w["worlds"] == 2 and arm_w["episodes"] == 6
    gates = evaluate_decision_gates({"exact_c12_work": arm_w, "exact_c12_direct": arm_d}, n_boot=100)
    assert "work_vs_direct_triples" in gates
    ci = paired_bootstrap_ci([0.1, 0.2, 0.3], n_boot=200)
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]

    tf = teacher_forced_rolm_audit(
        eval_model,
        tok,
        worlds,
        cycles=9,
        rolm_config=ROLMConfig(enabled=True, header=8, tail=16, max_chunks=8, min_route_len=64, summary_fp16=False),
        max_worlds=1,
        max_work_positions=4,
    )
    assert tf["positions"] > 0 and tf["mean_kl_nats"] >= 0.0


def test_queue_manifests_and_train_cli():
    queues_dir = Path(__file__).parents[3] / "queues"
    expected_manifests = (
        "osprey50_data_pilot_8k.yaml",
        "osprey50_preflight.yaml",
        "osprey50_pilot_8k.yaml",
        "osprey50_scratch_32k.yaml",
    )
    for fname in expected_manifests:
        mf = load_manifest(queues_dir / fname)
        assert mf.snapshot and len(mf.jobs) >= 1
        for job in mf.jobs:
            if job.cmd[:3] == ["python", "-m", "models.osprey50.train"]:
                cfg = parse_args(job.cmd[3:])
                assert job.run_dir == f"{cfg.runs_dir}/{cfg.run_name}"
                assert job.artifact == f"{job.run_dir}/summary.json"
                spec = cfg.resolved_recipe()
                assert spec.total_updates in (1_526, 15_259, 3_815)
