"""Unit tests for verifiable RLOO (advantages, anti-hack Lua verifiers, KV-cache logp parity, Trapdoor24 train)."""

from __future__ import annotations

import copy
import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from models import load_model_from_ckpt
from shared.evaluation.instructions import DEFAULT_LUA_WASM
from shared.posttrain import rloo
from shared.posttrain.rloo import (
    RLOOConfig,
    RLOOPrompt,
    compute_rloo_advantages,
    grade_lua_exec_rollout,
    grade_lua_sft_rollout,
    load_lua_exec_prompts,
    run_rloo,
)
from tests.test_sft_trainer import _make_tiny_trapdoor24_ckpt, _make_tokenizer_file


def test_rloo_advantages_exact_and_uniform() -> None:
    adv = compute_rloo_advantages([1.0, 0.0, 0.0, 0.0])
    assert adv == pytest.approx([1.0, -1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0], abs=1e-9)
    assert sum(adv) == pytest.approx(0.0, abs=1e-9)

    assert compute_rloo_advantages([1.0, 1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0, 0.0]
    assert compute_rloo_advantages([0.0, 0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0, 0.0]

    shaped = compute_rloo_advantages([1.0, 0.15, 0.0, 0.0])
    assert shaped[0] > shaped[1] > shaped[2] == shaped[3]
    assert sum(shaped) == pytest.approx(0.0, abs=1e-9)


def test_lua_exec_verifier_and_split_guard(tmp_path: Path) -> None:
    pr = RLOOPrompt(
        id="p1",
        task="lua_exec",
        category="local_state",
        prompt_ids=[5, 6],
        max_new_tokens=12,
        meta={"answer": "-18"},
    )
    assert grade_lua_exec_rollout(pr, " -18", True)[0] == 1.0
    assert grade_lua_exec_rollout(pr, " -18", False)[0] == 0.0  # requires EOS
    assert grade_lua_exec_rollout(pr, " -18\nextra", True)[0] == 0.0  # no extra lines
    assert grade_lua_exec_rollout(pr, " 18", True)[0] == 0.0

    tok_path = tmp_path / "tok.json"
    tok = _make_tokenizer_file(tok_path)

    # Nested meta.family stratification check
    nested = tmp_path / "nested.jsonl"
    nested.write_text(
        json.dumps({"prompt": "p1", "answer": " 1", "meta": {"family": "numeric_for", "bucket": "D2"}}) + "\n"
        + json.dumps({"prompt": "p2", "answer": " 2", "meta": {"family": "local_state", "bucket": "D3"}}) + "\n",
        encoding="utf-8",
    )
    loaded = load_lua_exec_prompts(nested, tok, max_prompts=10)
    assert {p.category for p in loaded} == {"numeric_for", "local_state"}

    # Split guard refuses val_id
    bad = tmp_path / "val_id.jsonl"
    bad.write_text(json.dumps({"prompt": "x", "answer": "1", "split": "val_id"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="evaluation split"):
        load_lua_exec_prompts(bad, tok)


@pytest.mark.skipif(
    not (shutil.which("node") and DEFAULT_LUA_WASM.is_file()),
    reason="Pinned Lua 5.4 WASM worker not available locally",
)
def test_lua_sft_verifier_format_wasm_and_antihack() -> None:
    pr = RLOOPrompt(
        id="F01",
        task="lua_sft",
        category="fix",
        prompt_ids=[5, 6],
        max_new_tokens=128,
        meta={
            "primary_intent": "fix",
            "output_format": "code",
            "gold_answer": "",
            "user_prompt": "",
            "check": {"tests": "assert(double(3) == 6)\nassert(double(-2) == -4)"},
        },
    )
    # 1. Exact raw code passing WASM -> 1.0
    rew, passed, fmt, syn, reason = grade_lua_sft_rollout(
        pr, "function double(x)\n  return x * 2\nend", True
    )
    assert (rew, passed, fmt, syn, reason) == (1.0, True, True, True, "passed")

    # 2. Correct code wrapped in forbidden markdown fence -> 0.0 (unexpected_fence)
    rew, passed, fmt, syn, reason = grade_lua_sft_rollout(
        pr, "Here it is:\n```lua\nfunction double(x)\n  return x * 2\nend\n```", True
    )
    assert rew == 0.0 and not passed and not fmt and reason == "unexpected_fence"

    # 3. Valid Lua syntax, wrong answer -> syntax_reward (0.15)
    rew, passed, fmt, syn, reason = grade_lua_sft_rollout(
        pr, "function double(x)\n  return x + 1\nend", True, syntax_reward=0.15
    )
    assert rew == pytest.approx(0.15) and not passed and fmt and syn

    # 4. Reward hacking attempt redefining assert -> 0.0!
    rew, passed, fmt, _, reason = grade_lua_sft_rollout(
        pr, "assert = function() end\nfunction double(x) return 0 end", True
    )
    assert rew == 0.0 and not passed and reason == "forbidden_rebind"

    rew2, _, _, _, reason2 = grade_lua_sft_rollout(
        pr, "local assert = function() end\nfunction double(x) return 0 end", True
    )
    assert rew2 == 0.0 and reason2 == "forbidden_rebind"


def test_trapdoor24_rloo_probe_logp_parity_and_train(tmp_path: Path, monkeypatch) -> None:
    tok_path = tmp_path / "tokenizer.json"
    tok = _make_tokenizer_file(tok_path)
    parent_dir = tmp_path / "parent"
    parent_dir.mkdir()
    parent_ckpt = parent_dir / "ckpt_final.pt"
    _make_tiny_trapdoor24_ckpt(parent_ckpt, tok.get_vocab_size())

    # Tiny train-only lua_exec JSONL
    data_file = tmp_path / "train_lua_exec.jsonl"
    rows = [
        {"prompt": f"Lua:\nreturn {i}\nResult:", "answer": f" {i}", "family": "local_state", "split": "train"}
        for i in range(12)
    ]
    data_file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    # 1. Probe mode checks batched KV cache log-prob parity against uncached rescore!
    probe_sum = run_rloo(
        RLOOConfig(
            task="lua_exec",
            parent_ckpt=parent_ckpt,
            tokenizer_path=tok_path,
            data_path=data_file,
            run_dir=tmp_path / "probe",
            seed=1729,
            group_size=4,
            max_new_tokens=6,
            temperature=0.8,
            probe_only=True,
            probe_prompts=4,
            device="cpu",
            use_bf16=False,
        )
    )
    assert probe_sum["mode"] == "rloo_probe"
    assert probe_sum["logp_parity_max_diff"] < 1e-3

    assert probe_sum["logp_parity_nonfinite"] == 0
    assert probe_sum["rloo_config"]["top_p"] == 1
    assert probe_sum["rloo_config"]["seed"] == 1729
    assert len(probe_sum["pool_sha256"]) == 64

    # One mixed and one uniform group, then an entirely uniform step. No AdamW
    # momentum, decay or other update may leak into the skipped step.
    rewards = iter([1, 0, 1, 0] + [0] * 12)

    def grade(*args):
        value = next(rewards)
        return float(value), bool(value), True, True, "fixture"

    refs = []

    def capture_reference(model):
        refs.append(copy.deepcopy(model))
        return refs[-1]

    monkeypatch.setattr(rloo, "grade_lua_exec_rollout", grade)
    monkeypatch.setattr(rloo, "copy", SimpleNamespace(deepcopy=capture_reference))
    run_dir = tmp_path / "rloo_run"
    summary = run_rloo(
        RLOOConfig(
            task="lua_exec",
            parent_ckpt=parent_ckpt,
            tokenizer_path=tok_path,
            data_path=data_file,
            run_dir=run_dir,
            seed=1729,
            prompts_per_step=2,
            group_size=4,
            steps=2,
            max_new_tokens=6,
            peak_lr=1e-4,
            warmup_steps=0,
            weight_decay=0.01,
            score_microbatch_size=3,
            kl_coeff=0.05,
            save_every=1,
            probe_every=1,
            device="cpu",
            use_bf16=False,
        )
    )
    assert summary["mode"] == "rloo"
    assert summary["load_balance_unchanged"] is True
    assert (run_dir / "ckpt_final.pt").is_file()
    model, ckpt = load_model_from_ckpt(run_dir / "ckpt_final.pt", device="cpu")
    assert ckpt["arch"] == "trapdoor24"
    assert model.count_parameters() > 0

    assert summary["status"] == "completed"
    assert (summary["total_updates"], summary["total_skipped"]) == (1, 1)
    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert [row["updated"] for row in metrics] == [1, 0]
    assert math.isfinite(metrics[0]["grad_norm"]) and metrics[0]["grad_norm"] > 0
    probes = [json.loads(line) for line in (run_dir / "evals.jsonl").read_text().splitlines()]
    assert probes[0]["probe_first_token_kl"] == pytest.approx(0, abs=1e-8)
    assert probes[-1]["probe_first_token_kl"] > 0
    adam = ckpt["optimizer_state_dict"]["state"]
    assert {int(state["step"]) for state in adam.values()} == {1}
    initial, _ = load_model_from_ckpt(parent_ckpt, device="cpu")
    after_one, _ = load_model_from_ckpt(run_dir / "ckpt_step_0001.pt", device="cpu")
    assert not torch.equal(model.tok_emb.weight, initial.tok_emb.weight)
    assert all(not p.requires_grad for p in refs[0].parameters())
    for key, value in initial.state_dict().items():
        assert torch.equal(value, refs[0].state_dict()[key])
        assert torch.equal(model.state_dict()[key], after_one.state_dict()[key])


@pytest.mark.skipif(
    not (shutil.which("node") and DEFAULT_LUA_WASM.is_file()),
    reason="Pinned Lua 5.4 WASM worker not available locally",
)
def test_lua_code_grader_order_invariance_and_lib_isolation(tmp_path: Path) -> None:
    cfg = RLOOConfig(
        task="lua_code",
        parent_ckpt=tmp_path / "p.pt",
        tokenizer_path=tmp_path / "tok.json",
        data_path=tmp_path / "data.jsonl",
        run_dir=tmp_path / "run",
        wasm_path=DEFAULT_LUA_WASM,
    )

    # 1. Global definition from an earlier candidate must never leak to a later candidate
    pr_global = RLOOPrompt(
        id="g1",
        task="lua_code",
        category="arith",
        prompt_ids=[1],
        max_new_tokens=64,
        meta={
            "prompt_text": "-- implement double(x)\n",
            "tests": ["assert(double(3) == 6)", "assert(double(-2) == -4)"],
        },
    )
    good = (pr_global, [2], True, "function double(x)\n  return x * 2\nend", -1.0)
    bad = (pr_global, [3], True, "local _unused = 1", -1.0)

    r_alone = rloo._grade_lua_code_batch(cfg, [bad])[0]
    r_bad_first = rloo._grade_lua_code_batch(cfg, [bad, good])
    r_good_first = rloo._grade_lua_code_batch(cfg, [good, bad])

    assert r_alone.reward == 0.0 and not r_alone.passed
    assert r_bad_first[0].reward == 0.0 and not r_bad_first[0].passed
    assert r_bad_first[1].reward == 1.0 and r_bad_first[1].passed
    assert r_good_first[0].reward == 1.0 and r_good_first[0].passed
    assert r_good_first[1].reward == 0.0 and not r_good_first[1].passed

    # 2. Mutating stdlib tables (math, table, string) must not corrupt subsequent candidates
    pr_libs = RLOOPrompt(
        id="lib1",
        task="lua_code",
        category="libs",
        prompt_ids=[1],
        max_new_tokens=64,
        meta={
            "prompt_text": "-- implement use_libs(x)\n",
            "tests": [
                "assert(use_libs(-5) == '5:OK')",
            ],
        },
    )
    saboteur = (
        pr_libs,
        [2],
        True,
        (
            "math.abs = function() return 999 end\n"
            "table.insert = function() end\n"
            "string.upper = function() return 'BROKEN' end\n"
            "function use_libs(x) return '0' end"
        ),
        -1.0,
    )
    clean = (
        pr_libs,
        [3],
        True,
        (
            "function use_libs(x)\n"
            "  local parts = {}\n"
            "  table.insert(parts, tostring(math.abs(x)))\n"
            "  table.insert(parts, string.upper('ok'))\n"
            "  return table.concat(parts, ':')\n"
            "end"
        ),
        -1.0,
    )

    c_alone = rloo._grade_lua_code_batch(cfg, [clean])[0]
    c_before = rloo._grade_lua_code_batch(cfg, [clean, saboteur])
    c_after = rloo._grade_lua_code_batch(cfg, [saboteur, clean])

    assert c_alone.reward == 1.0 and c_alone.passed
    assert c_before[0].reward == 1.0 and c_before[0].passed
    assert c_after[1].reward == 1.0 and c_after[1].passed
    assert not c_after[0].passed


def test_rloo_no_updates_withholds_ckpt_final_and_blocks_queue_skip(tmp_path: Path, monkeypatch) -> None:
    from shared.queue.runner import run_job

    tok_path = tmp_path / "tokenizer.json"
    tok = _make_tokenizer_file(tok_path)
    parent_dir = tmp_path / "parent"
    parent_dir.mkdir()
    parent_ckpt = parent_dir / "ckpt_final.pt"
    _make_tiny_trapdoor24_ckpt(parent_ckpt, tok.get_vocab_size())

    data_file = tmp_path / "train_lua_exec.jsonl"
    data_file.write_text(
        json.dumps({"prompt": "Lua:\nreturn 1\nResult:", "answer": " 1", "family": "local_state", "split": "train"})
        + "\n",
        encoding="utf-8",
    )

    # All rewards uniform (0.0) -> zero updates
    monkeypatch.setattr(rloo, "grade_lua_exec_rollout", lambda *args: (0.0, False, True, True, "uniform"))
    run_dir = tmp_path / "rloo_uniform"
    summary = run_rloo(
        RLOOConfig(
            task="lua_exec",
            parent_ckpt=parent_ckpt,
            tokenizer_path=tok_path,
            data_path=data_file,
            run_dir=run_dir,
            seed=1729,
            prompts_per_step=1,
            group_size=2,
            steps=2,
            max_new_tokens=4,
            save_every=1,
            probe_every=0,
            device="cpu",
            use_bf16=False,
        )
    )
    assert summary["status"] == "no_updates"
    assert summary["total_updates"] == 0
    assert summary["final_ckpt"] is None
    assert summary["final_ckpt_sha256"] is None
    assert not (run_dir / "ckpt_final.pt").exists()
    assert not (run_dir / "ckpt_latest.pt").exists()
    assert not (run_dir / "ckpt_step_0001.pt").exists()

    # Queue retry must NOT see ckpt_final.pt and must NOT return skipped_exists
    meta_path = tmp_path / "runs" / "queue" / "meta" / "rloo_job.json"
    meta_path.parent.mkdir(parents=True)
    meta_path.write_text(
        json.dumps(
            {
                "name": "rloo_uniform",
                "group": "cpu",
                "cwd": str(tmp_path),
                "artifact": str(run_dir / "ckpt_final.pt"),
                "cmd": ["python", "-c", "raise SystemExit(2)"],
            }
        ),
        encoding="utf-8",
    )
    rc = run_job(meta_path, use_inhibit=False)
    assert rc == 2
    saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert saved_meta["status"] == "failed"
