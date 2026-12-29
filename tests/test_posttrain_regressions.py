"""Regression controls for strict v2 Lua grading, RLOO and SFT provenance."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer

from models.trapdoor24.eval import eval_lua_exec
from shared.evaluation import instructions as grading
from shared.posttrain import cli, rloo
from shared.posttrain.contracts import discover_v9_bundles, prepare_run_dir
from shared.posttrain.datasets import SFTDataset
from shared.posttrain.format import training_messages
from shared.posttrain.sft import SFTConfig, run_sft
from tests.test_sft_trainer import (
    _make_tiny_parent_ckpt,
    _make_tiny_trapdoor24_ckpt,
    _make_tokenizer_file,
    _write_fixture_v9_root,
)

requires_wasm = pytest.mark.skipif(
    not (shutil.which("node") and grading.DEFAULT_LUA_WASM.is_file()),
    reason="Lua WASM unavailable",
)


def test_sampling_distribution_and_unequal_length_gradients():
    logits = torch.tensor([[2.7, 0.0]])
    tok, lp = rloo._sample_next_token(logits, temperature=0.8, top_p=0.95)
    assert tok.item() == 0 and lp.item() == 0
    torch.testing.assert_close(
        rloo._policy_log_probs(logits, 0.8, 1.0), (logits / 0.8).log_softmax(-1)
    )

    # The first response ends immediately. The second reaches the cap.
    scores = torch.randn(2, 4, requires_grad=True)
    mask = torch.tensor([[1, 0, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
    advantages = torch.tensor([1.0, -1.0])
    loss = rloo._sequence_policy_loss(scores.masked_fill(~mask, 0), advantages, 4)
    loss.backward()
    torch.testing.assert_close(
        scores.grad, torch.tensor([[-0.25, 0, 0, 0], [0.25] * 4])
    )


def test_rloo_rejects_invalid_training_settings(tmp_path):
    cfg = rloo.RLOOConfig(
        "lua_exec", tmp_path / "parent.pt", tmp_path, tmp_path, tmp_path / "run"
    )
    for kw in ({"top_p": 0.95}, {"temperature": 0}, {"group_size": 1}):
        with pytest.raises(ValueError):
            rloo.run_rloo(replace(cfg, **kw))


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {"split": "dev"},
        {"split": "train", "meta": {"split": "val_id"}},
        {"split": "unknown"},
        {"meta": {"family": "local_state", "bucket": "D4"}},
        {"bucket": "D4", "meta": {"bucket": "D2", "split": "train"}},
    ],
)
def test_refuse_unverified_execution_data(tmp_path, metadata):
    tok = _make_tokenizer_file(tmp_path / "tok.json")
    rows = tmp_path / "train.jsonl"
    rows.write_text(json.dumps(dict(prompt="p", answer="1", **metadata)))
    with pytest.raises(ValueError):
        rloo.load_lua_exec_prompts(rows, tok)


def test_exec_eval_scores_complete_generation_with_eos(tmp_path):
    tok = _make_tokenizer_file(tmp_path / "tok.json")
    generated = iter([(" 1", True), (" 1", False), (" 1\nextra", True), (" 1\n", True)])

    class Stub:
        def generate_asymmetric(self, inp, *, eos_id, **kwargs):
            text, stopped = next(generated)
            return torch.tensor([tok.encode(text).ids + ([eos_id] if stopped else [])])

    rows = tmp_path / "exec.jsonl"
    base = {
        "prompt": "p",
        "answer": " 1",
        "family": "lua_builtins",
        "bucket": "D4",
        "ops": 10,
    }
    rows.write_text(
        "".join(
            json.dumps({**base, **m}) + "\n"
            for m in [
                {},
                {"depth_version": 2},
                {"family": "local_functions", "ops": 8},
                {"family": "numeric_for"},
            ]
        )
    )
    report = eval_lua_exec(Stub(), tok, rows, r_burrow=1, device=torch.device("cpu"))
    assert report["exact_match"] == 0.25
    assert report["first_line_accuracy"] == 1
    assert report["d4_depth_items"] == 2
    assert report["d4_depth_exact_match"] == 0


@requires_wasm
def test_only_actual_assertions_can_kill_mutants(tmp_path):
    fixtures = {
        "reference": "function f(x) return x * 2 end",
        "alternate": "function f(x) return x + x end",
        "mutant": "function f(x) return 0 end",
    }
    prompt = {"id": "T", "dataset": "lua", "primary_intent": "test", "split": "dev"}
    key = dict(**prompt, family_id="example", entry_name="f", **fixtures)
    rl = rloo.RLOOPrompt(
        "T",
        "lua_sft",
        "test",
        [5],
        64,
        {"primary_intent": "test", "output_format": "code", "check": fixtures},
    )
    for code, expected in [
        ('assert(f(2) == 4, "custom message")', True),
        ("local x = f(2) -- assert", False),
        ('assert(true) if f(2) ~= 4 then error("assertion failed") end', False),
        ("assert(true)", False),
    ]:
        generation = {"raw_text": code, "eos": True, "stop": "eos", "new_tokens": 20}
        assert grading.grade_item(prompt, key, generation)["passed"] is expected
        assert rloo.grade_lua_sft_rollout(rl, code, True)[1] is expected
    missing = tmp_path / "missing.wasm"
    assert (
        grading.grade_item(prompt, key, generation, wasm_path=missing)["passed"] is None
    )
    with pytest.raises(RuntimeError, match="unavailable"):
        rloo.grade_lua_sft_rollout(rl, code, True, wasm_path=missing)


@requires_wasm
def test_reviewed_lua_prefixes_caps_and_grading_controls():
    root = Path("data/sft_reviewed_v9")
    tok_path = Path("data/lua_sft/tokenizer.json")
    if not root.is_dir() or not tok_path.is_file():
        pytest.skip("Reviewed v9 data unavailable")
    tok = Tokenizer.from_file(str(tok_path))
    ds = SFTDataset.from_v9_root(root, tok_path)
    prompts = {p.id: p for p in rloo.load_lua_sft_prompts(root, tok)}
    assert len(prompts) == 850
    for p in prompts.values():
        ex = ds.by_id[p.id]
        assert p.prompt_ids == ex.prompt_ids
        assert ex.supervised_tokens <= p.max_new_tokens
        assert len(p.prompt_ids) + p.max_new_tokens <= 1024
    assert "only raw Lua" in prompts["E103"].meta["user_prompt"]
    assert "one fenced Lua" in prompts["E104"].meta["user_prompt"]

    def score(key, text=None, **kwargs):
        p = prompts[key]
        return rloo.grade_lua_sft_rollout(
            p, p.meta["gold_answer"] if text is None else text, True, **kwargs
        )[0]

    for key in (
        "E13",
        "E103",
        "E104",
        "I01",
        "I07",
        "I30",
        "F143",
        "F235",
        "P01",
        "T01",
    ):
        assert score(key) == 1, key
    assert score("P01", prompts["P01"].meta["gold_answer"].strip()) == 0
    assert score("I01", "local " + prompts["I01"].meta["gold_answer"]) == 0
    assert score("I01", "--", syntax_reward=0.15) == 0
    assert score("T01", "assert(circular_at({1,2,3},0)==3)") == 0


def test_unhashed_fixtures_refused(tmp_path):
    tok_path = tmp_path / "tok.json"
    tok = _make_tokenizer_file(tok_path)
    _write_fixture_v9_root(tmp_path, tok_path, 1)
    folder = discover_v9_bundles(tmp_path)[0][1]
    (folder / "checks.jsonl").write_text('{"id":"I01"}\n')
    with pytest.raises(ValueError, match="checks.jsonl checksum"):
        rloo.load_lua_sft_prompts(tmp_path, tok, tokenizer_path=tok_path)


def test_resume_rejects_order_schedule_and_optimizer_drift(tmp_path):
    tok_path = tmp_path / "tok.json"
    tok = _make_tokenizer_file(tok_path)
    parent = tmp_path / "parent.pt"
    _make_tiny_parent_ckpt(parent, tok.get_vocab_size())
    _write_fixture_v9_root(tmp_path, tok_path, 4)
    cfg = SFTConfig(
        parent_ckpt=parent,
        tokenizer_path=tok_path,
        data_root=tmp_path,
        run_dir=tmp_path / "full",
        device="cpu",
        max_tokens=256,
        batch_size=4,
        microbatch_size=2,
        save_every=1,
        expert_probe_every=0,
    )
    run_sft(cfg)
    resume = cfg.run_dir / "ckpt_step_0001.pt"
    branch = replace(cfg, run_dir=tmp_path / "branch", resume=resume)
    for mismatch, kwargs in [
        ("ordered_ids_sha256", {"custom_bundles": discover_v9_bundles(tmp_path)[::-1]}),
        ("weight_decay", {"weight_decay": 0.25}),
        ("peak_lr", {"peak_lr": cfg.peak_lr * 5}),
    ]:
        with pytest.raises(ValueError, match=mismatch):
            run_sft(replace(branch, **kwargs))
    for mismatch in ("cursor", "optimizer weight_decay", "optimizer lr"):
        state = torch.load(resume, weights_only=False, map_location="cpu")
        if mismatch == "cursor":
            state["posttrain_state"]["cursor"] += 1
        else:
            state["optimizer_state_dict"]["param_groups"][0][mismatch.split()[1]] = 0.5
        bad = tmp_path / "bad.pt"
        torch.save(state, bad)
        with pytest.raises(ValueError, match=mismatch):
            run_sft(replace(branch, resume=bad))
    assert not branch.run_dir.exists()
    with pytest.raises(ValueError, match="already complete"):
        run_sft(replace(cfg, resume=resume))

    prior = torch.load(parent, weights_only=False, map_location="cpu")
    prior["tokenizer_sha256"] = "0" * 64
    torch.save(prior, parent)
    for dry_run in (True, False):
        with pytest.raises(ValueError, match="tokenizer checksum"):
            run_sft(replace(cfg, run_dir=branch.run_dir, dry_run=dry_run))
    with pytest.raises(ValueError, match="tokenizer checksum"):
        rloo.run_rloo(
            rloo.RLOOConfig(
                "lua_exec", parent, tok_path, tmp_path, branch.run_dir, device="cpu"
            )
        )


def test_run_directory_identity_and_cursor(tmp_path):
    run_id = prepare_run_dir(tmp_path)
    resume = {"run_id": run_id, "stage_step": 1, "cursor": 4}
    (tmp_path / "config.json").write_text(json.dumps({"run_id": run_id}))
    (tmp_path / "metrics.jsonl").write_text('{"step":1,"stage_examples_seen":4}\n')
    assert prepare_run_dir(tmp_path, resume=resume) == run_id
    with pytest.raises(ValueError, match="log cursor"):
        prepare_run_dir(tmp_path, resume={**resume, "cursor": 3})
    with pytest.raises(ValueError, match="another run"):
        prepare_run_dir(tmp_path, resume={**resume, "run_id": "other"})
    with pytest.raises(ValueError, match="empty"):
        prepare_run_dir(tmp_path)


def test_cli_reports_wholly_uniform_run(tmp_path, monkeypatch):
    tok_path = tmp_path / "tok.json"
    tok = _make_tokenizer_file(tok_path)
    parent = tmp_path / "parent.pt"
    _make_tiny_trapdoor24_ckpt(parent, tok.get_vocab_size())
    train = tmp_path / "train.jsonl"
    train.write_text('{"prompt":"p","answer":"1","split":"train"}\n')
    run_dir = tmp_path / "run"
    monkeypatch.setattr(
        rloo,
        "grade_lua_exec_rollout",
        lambda *args: (0, False, False, False, "fixture"),
    )
    status = cli.main(
        [
            "rloo",
            "--task",
            "lua_exec",
            "--ckpt",
            str(parent),
            "--tokenizer",
            str(tok_path),
            "--data-path",
            str(train),
            "--run-dir",
            str(run_dir),
            "--device",
            "cpu",
            "--prompts-per-step",
            "1",
            "--group-size",
            "2",
            "--max-new-tokens",
            "2",
            "--steps",
            "1",
            "--probe-every",
            "0",
        ]
    )
    assert status == 2
    summary = json.loads((run_dir / "run_summary.json").read_text())
    assert summary["status"] == "no_updates"
    assert summary["total_updates"] == 0 and summary["total_skipped"] == 1
    assert summary["final_ckpt"] is None and summary["final_ckpt_sha256"] is None
    assert not (run_dir / "ckpt_final.pt").exists()


def test_m5_sft_step_invariant_to_microbatch_size(tmp_path: Path, monkeypatch) -> None:
    from models import load_model_from_ckpt
    from scripts.run_m5_alignment_sft import run_m5_sft

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    tok_path = tmp_path / "tok.json"
    tok = _make_tokenizer_file(tok_path)
    parent_ckpt = tmp_path / "parent.pt"
    _make_tiny_trapdoor24_ckpt(parent_ckpt, tok.get_vocab_size())

    # Strongly unequal completion lengths inside the same global batch of 4
    sft_jsonl = tmp_path / "sft.jsonl"
    rows = [
        {"prompt": "Lua:\nreturn 1\nResult:", "completion": " 1"},
        {"prompt": "Lua:\nreturn 2\nResult:", "completion": " " + " ".join(["2"] * 18)},
        {"prompt": "Lua:\nreturn 3\nResult:", "completion": " 3"},
        {"prompt": "Lua:\nreturn 4\nResult:", "completion": " " + " ".join(["4"] * 14)},
    ]
    sft_jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    outputs = []
    for mbs in (4, 2, 1):
        ema_path = run_m5_sft(
            parent_ckpt,
            sft_jsonl,
            tok_path,
            tmp_path / f"run_mbs_{mbs}",
            epochs=1,
            batch_size=4,
            micro_batch_size=mbs,
            peak_lr=1e-3,
            warmup_steps=0,
            seed=20261226,
            kernels="torch",
        )
        raw_model, _ = load_model_from_ckpt(ema_path.with_name("ckpt_final.pt"), "cpu")
        outputs.append(raw_model.state_dict())

    for alt in outputs[1:]:
        for k, v_ref in outputs[0].items():
            torch.testing.assert_close(alt[k], v_ref, atol=1e-5, rtol=1e-4)


@requires_wasm
def test_same_lua_code_with_opposite_visible_format_instructions():
    code = "function double(x) return x*2 end"
    fenced = f"This doubles the argument.\n```lua\n{code}\n```"
    for fmt, target, wrong, cue in [
        ("code", code, fenced, "raw Lua"),
        ("sentence_and_code", fenced, code, "fenced Lua"),
    ]:
        msgs = [
            {"role": "user", "content": "Fix double."},
            {"role": "assistant", "content": target},
        ]
        view = training_messages(msgs, "lua", "fix", fmt)
        assert cue in view[0]["content"]
        assert view[1] == msgs[1] and msgs[0]["content"] == "Fix double."
        meta = {
            "primary_intent": "fix",
            "check": {"tests": "assert(double(3)==6)"},
            "output_format": fmt,
            "gold_answer": target,
            "user_prompt": view[0]["content"],
        }
        p = rloo.RLOOPrompt("F01", "lua_sft", "fix", [5], 64, meta)
        assert rloo.grade_lua_sft_rollout(p, target, True)[0] == 1
        assert rloo.grade_lua_sft_rollout(p, wrong, True)[0] == 0
