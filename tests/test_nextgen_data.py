"""End-to-end tests for the `nextgen_1b_v1` pretraining data pipeline, generators, WASM Lua verification, and loader."""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from models.chameleon38.config import Chameleon38TrainConfig
from models.chameleon38.tests.test_model import tiny as tiny_chameleon
from models.chameleon38.train import parse_args as parse_chameleon_args
from models.chameleon38.train import run_training as run_chameleon_training
from models.kestrel25.data import budget_plan, validation_data, verify_manifest
from models.mantis50.data import Mantis50DataConfig, check_manifest
from models.mantis50.nextgen_data import (
    NEXTGEN_EASY_DOMAINS,
    NEXTGEN_MIX_PERCENT,
    NEXTGEN_RECIPE,
    NEXTGEN_ROOT,
    build_role_weights_for_cfg,
)
from models.nautilus24.train import parse_args as parse_nautilus_args
from models.termite35.train import parse_args as parse_termite_args
from models.weaver29.train import parse_args as parse_weaver_args
from scripts.nextgen_data import (
    generate_lua_func_tests,
    generate_reading_twins,
    generate_schema_tables_logs,
    generate_state_transitions,
)
from scripts.audit_kestrel_pretrain import replay
from scripts.prepare_nextgen_data import DEFAULT_TOKENIZER, build_nextgen_dataset
from shared.queue.manifest import load_manifest


def test_nextgen_mix_ratios_role_weights_and_cli_parsing():
    st = math.fsum(v[0] for v in NEXTGEN_MIX_PERCENT.values())
    cd = math.fsum(v[1] for v in NEXTGEN_MIX_PERCENT.values())
    assert abs(st - 100.0) < 1e-9 and abs(cd - 100.0) < 1e-9
    assert len(NEXTGEN_MIX_PERCENT) == 17

    cfg = Mantis50DataConfig(stage="1b", data_recipe=NEXTGEN_RECIPE, data_dir=NEXTGEN_ROOT)
    assert cfg.recipe == NEXTGEN_RECIPE
    assert len(cfg.domain_weights) == 17 and len(cfg.cooldown_domain_weights) == 17

    rw = build_role_weights_for_cfg(cfg)
    assert rw["prose_dclm"].w_answer == 1.0
    assert rw["reading_twins"].w_answer == 5.0 and rw["reading_twins"].w_prompt == 0.25
    assert rw["prontoqa"].w_answer == 5.0
    assert rw["lua_func_tests"].w_answer == 2.0 and rw["lua_func_tests"].w_prompt == 0.35
    assert rw["schema_tables_logs"].w_answer == 2.0
    assert rw["loop_fuel_pretrain"].w_answer == 1.5 and rw["openfrontier"].w_answer == 1.5

    # Verify all four Wave-1 CLIs accept `--data-recipe nextgen_1b_v1` cleanly
    for parser in (parse_chameleon_args, parse_termite_args, parse_weaver_args, parse_nautilus_args):
        tcfg = parser(["--stage", "1b", "--run-name", "ng_test", "--pretrain-v2", "--data-recipe", NEXTGEN_RECIPE])
        assert tcfg.recipe == NEXTGEN_RECIPE
        assert tcfg.data_dir == NEXTGEN_ROOT
        assert tcfg.mask_all_eos_transitions is True
        assert tcfg.depth_schedule_mode == "progressive"


def test_four_new_generators_quality_balance_and_wasm_verification(tmp_path):
    # 1. reading_twins: counterfactual answer flip, exact A-E cyclic balance, train/val separation
    rt_tr = tmp_path / "rt_train.jsonl"
    rt_va = tmp_path / "rt_val.jsonl"
    res_tr = generate_reading_twins(rt_tr, num_pairs=40, split="train", easy=False, seed=101)
    res_va = generate_reading_twins(rt_va, num_pairs=20, split="val", easy=False, seed=102)
    assert res_tr["pairs"] == 40 and res_va["pairs"] == 20
    # 20 MCQ pairs => 40 sides across 5 letters => balanced distribution
    assert sum(res_tr["mcq_letter_counts"].values()) == 40
    assert min(res_tr["mcq_letter_counts"].values()) >= 4

    tr_prompts = set()
    for line in rt_tr.read_text().splitlines():
        item = json.loads(line)
        assert item["a"]["answer"] != item["b"]["answer"]
        assert item["a"]["prompt"] != item["b"]["prompt"]
        tr_prompts.add(item["a"]["prompt"])
        tr_prompts.add(item["b"]["prompt"])
    for line in rt_va.read_text().splitlines():
        item = json.loads(line)
        assert item["a"]["prompt"] not in tr_prompts and item["b"]["prompt"] not in tr_prompts

    # 2. schema_tables_logs: all 4 sub-families present
    sc_path = tmp_path / "schema.jsonl"
    sc_res = generate_schema_tables_logs(sc_path, num_examples=40, split="train", seed=201)
    assert sc_res["examples"] == 40
    assert all(v == 10 for v in sc_res["families"].values())

    # 3. state_transitions: all 4 sub-families present
    st_path = tmp_path / "state.jsonl"
    st_res = generate_state_transitions(st_path, num_examples=40, split="train", seed=301)
    assert st_res["examples"] == 40
    assert all(v == 10 for v in st_res["families"].values())

    # 4. lua_func_tests: execute EVERY generated Lua 5.4 function + assert suite in pinned lua.wasm!
    lf_path = tmp_path / "lua_func.jsonl"
    has_node = shutil.which("node") is not None
    lf_res = generate_lua_func_tests(lf_path, num_examples=32, split="train", seed=401, verify_wasm=has_node)
    assert lf_res["examples"] == 32
    assert lf_res["wasm_failed"] == 0
    assert len(lf_res["families"]) == 8


def test_end_to_end_smoke_pack_manifest_budget_and_chameleon_train(tmp_path, monkeypatch):
    # Pack a miniature 17-domain nextgen_1b_v1 dataset at seq_len=256 using real tokenizer + binpack
    out_dir = tmp_path / "shards_8k_nextgen_v1"
    has_node = shutil.which("node") is not None
    build_summary = build_nextgen_dataset(
        output_dir=out_dir,
        source_v3_dir=None,
        tokenizer_path=DEFAULT_TOKENIZER,
        block_size=256,
        smoke=True,
        verify_wasm=has_node,
        use_python_packer=True,
    )
    assert (out_dir / "MANIFEST.json").is_file()
    manifest = json.loads((out_dir / "MANIFEST.json").read_text())
    assert manifest["recipe"] == NEXTGEN_RECIPE
    assert len(manifest["validation_blocks"]) == 16  # all 17 domains except lua_exec_pairs
    assert "reading_twins_256" in manifest["validation_blocks"]
    assert build_summary["manifest_files"] > 40

    # Configure a tiny 17-domain nextgen_1b_v1 training run on Chameleon-38M!
    base_cfg = tiny_chameleon(vocab_size=8192, max_seq_len=256)

    class SmallNextGenConfig(Chameleon38TrainConfig):
        horizons = {**Chameleon38TrainConfig.horizons, "pilot": 5_120}

        def __post_init__(self):
            # Relax seq_len==2048 check for the 256-token CPU smoke fixture while keeping all mix/quota logic live
            for i, key in enumerate(("domain_weights", "cooldown_domain_weights")):
                weights = {d: p[i] / 100 for d, p in NEXTGEN_MIX_PERCENT.items()}
                object.__setattr__(self, key, weights)

    cfg = SmallNextGenConfig(
        model=base_cfg,
        data_recipe=NEXTGEN_RECIPE,
        data_dir=str(out_dir),
        stage="pilot",
        runs_dir=str(tmp_path / "runs"),
        run_name="chameleon_nextgen_smoke",
        device="cpu",
        seq_len=256,
        micro_batch_size=2,
        initial_batch_tokens=512,
        batch_tokens=1024,
        val_batches=1,
        ckpt_every=0,
        log_every=1,
        mask_all_eos_transitions=True,
        depth_schedule_mode="progressive",
        save_pre_growth_ckpt=True,
    )

    # Verify manifest, single-pass budget_plan across all 17 domains & 4 easy splits, and full CPU audit replay
    digest = check_manifest(cfg)
    assert digest == verify_manifest(cfg)
    plan = budget_plan(cfg)
    assert any("reading_twins_256/train_easy" in k for k in plan)
    assert any("reading_twins_256/train" in k and "easy" not in k for k in plan)
    assert any("schema_tables_logs_256/train" in k for k in plan)
    assert any("state_transitions_256/train" in k for k in plan)
    assert any("lua_func_tests_256/train" in k for k in plan)
    audit_report = replay(cfg)
    assert audit_report["scheduled_slots"] == 5_120
    assert len(audit_report["domains"]) == 17
    assert any(p["cooldown"] for p in audit_report["phases"])

    run_dir = run_chameleon_training(cfg)
    assert (run_dir / "ckpt_pre_growth.pt").is_file()
    assert (run_dir / "ckpt_stable.pt").is_file()
    assert (run_dir / "ckpt_final.pt").is_file()
    assert (run_dir / "ckpt_final_ema.pt").is_file()

    # Verify evals.jsonl logged reading_twins in routing_by_domain!
    eval_lines = [json.loads(ln) for ln in (run_dir / "evals.jsonl").read_text().splitlines() if ln.strip()]
    full_evals = [e for e in eval_lines if e.get("validation") == "full"]
    assert full_evals and "reading_twins" in full_evals[-1].get("routing_by_domain", {})


def test_nextgen_data_build_queue_manifest():
    queues_dir = Path(__file__).parents[1] / "queues"
    batch = load_manifest(queues_dir / "nextgen_1b_v1_data_build.yaml")
    assert len(batch.jobs) == 2
    assert batch.jobs[0].name == "nextgen_1b_v1_pack"
    assert list(batch.jobs[1].depends_on) == ["nextgen_1b_v1_pack"]

    pilots = load_manifest(queues_dir / "nextgen_1b_v1_wave1_pilots.yaml")
    assert len(pilots.jobs) == 5
    assert [j.name for j in pilots.jobs] == [
        "mantis_raptor_nextgen1b_ctrl_100m_v1",
        "chameleon38_nextgen1b_pilot_100m_v1",
        "termite35_nextgen1b_pilot_100m_v1",
        "weaver29_nextgen1b_pilot_100m_v1",
        "nautilus24_nextgen1b_pilot_100m_v1",
    ]
    assert all("--data-recipe" in j.cmd and NEXTGEN_RECIPE in j.cmd for j in pilots.jobs)
