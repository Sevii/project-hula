"""Phase 4 tests: instruction evaluation, isolated Lua WASM grading, broken fixtures, and paired CIs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split

from models.shrew16.config import Shrew16ModelConfig
from models.shrew16.model import Shrew16Transformer
from shared.evaluation.instructions import (
    DEFAULT_LUA_WASM,
    compare_instruction_runs,
    evaluate_panel,
    generate_panel,
    grade_item,
)
from shared.kernels.registry import KernelConfig


def _tiny_byte_tokenizer() -> Tokenizer:
    alphabet = ByteLevel.alphabet()
    vocab = {"<|bos|>": 0, "<|eos|>": 1, "<|pad|>": 2}
    for ch in alphabet:
        if ch not in vocab:
            vocab[ch] = len(vocab)
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<|pad|>"))
    tok.add_special_tokens(["<|bos|>", "<|eos|>", "<|pad|>"])
    tok.pre_tokenizer = Sequence(
        [ByteLevel(add_prefix_space=False), Split(pattern="", behavior="isolated")]
    )
    tok.decoder = ByteLevelDecoder()
    return tok


def _tiny_shrew(vocab_size: int) -> Shrew16Transformer:
    torch.manual_seed(7)
    cfg = Shrew16ModelConfig(
        vocab_size=vocab_size,
        max_seq_len=256,
        d_model=64,
        d_ff=96,
        d_expert=32,
        n_routed_experts=4,
        top_k=2,
        n_shared_experts=1,
        anchor_bottleneck=16,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=16,
        n_prelude_blocks=1,
        n_core_blocks=1,
        n_coda_blocks=1,
        default_eval_passes=6,
    )
    model = Shrew16Transformer(cfg, KernelConfig(default="torch"))
    model.eval()
    return model


def _write_mini_panel(panel_dir: Path, prompts: list[dict], keys: list[dict]) -> None:
    panel_dir.mkdir(parents=True, exist_ok=True)
    p_text = "".join(json.dumps(p) + "\n" for p in prompts)
    k_text = "".join(json.dumps(k) + "\n" for k in keys)
    (panel_dir / "prompts.jsonl").write_text(p_text, encoding="utf-8")
    (panel_dir / "keys.jsonl").write_text(k_text, encoding="utf-8")
    manifest = {
        "version": "test-panel-v1",
        "split": "dev",
        "count": len(prompts),
        "sha256": {
            "prompts.jsonl": hashlib.sha256(p_text.encode()).hexdigest(),
            "keys.jsonl": hashlib.sha256(k_text.encode()).hexdigest(),
        },
    }
    (panel_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_broken_assistant_fixtures() -> None:
    # 1. Stale multi-turn reply repeats turn 1 verbatim -> fails
    mt_prompt = {
        "id": "M1",
        "dataset": "assistant",
        "split": "dev",
        "primary_intent": "multi_turn",
        "messages": [
            {"role": "user", "content": "List a, b"},
            {"role": "assistant", "content": "a\nb"},
            {"role": "user", "content": "Replace b with c"},
        ],
    }
    mt_key = {
        "id": "M1",
        "family_id": "FAM-M1",
        "dataset": "assistant",
        "primary_intent": "multi_turn",
        "grading_mode": "machine",
        "reference_answer": "a\nc",
        "checks": {"requires_revision": True, "ordered_terms": ["a"]},
    }
    res_stale = grade_item(mt_prompt, mt_key, {"raw_text": "a\nb", "eos": True, "stop": "eos", "new_tokens": 3})
    assert res_stale["passed"] is False
    assert res_stale["reason"] == "stale_multiturn_reply"

    # 2. Malformed JSON, duplicate JSON key, and bool/int type mismatch -> all fail
    j_prompt = {
        "id": "J1",
        "dataset": "assistant",
        "split": "dev",
        "primary_intent": "json",
        "messages": [{"role": "user", "content": "Return JSON"}],
    }
    j_key = {
        "id": "J1",
        "family_id": "FAM-J1",
        "dataset": "assistant",
        "primary_intent": "json",
        "grading_mode": "machine",
        "reference_answer": '{"ok": true, "n": 1}',
        "checks": {"json_value": {"ok": True, "n": 1}},
    }
    for bad in ('{"ok": true, "n": ', '{"ok": true, "n": 1, "n": 1}', '{"ok": 1, "n": true}'):
        r = grade_item(j_prompt, j_key, {"raw_text": bad, "eos": True, "stop": "eos", "new_tokens": 10})
        assert r["passed"] is False

    good_j = grade_item(j_prompt, j_key, {"raw_text": '{"n": 1, "ok": true}', "eos": True, "stop": "eos", "new_tokens": 10})
    assert good_j["passed"] is True

    # 3. Cap hit always fails even if text matches
    cap_hit = grade_item(j_prompt, j_key, {"raw_text": '{"ok": true, "n": 1}', "eos": False, "stop": "limit", "new_tokens": 128})
    assert cap_hit["passed"] is False
    assert cap_hit["reason"] == "cap_hit"

    # 4. Blinded rubric prose is reported as rubric_pending (never falsely passed on format alone)
    prose_prompt = {
        "id": "Q1",
        "dataset": "assistant",
        "split": "dev",
        "primary_intent": "explanation",
        "messages": [{"role": "user", "content": "Why?"}],
    }
    prose_key = {
        "id": "Q1",
        "family_id": "FAM-Q1",
        "dataset": "assistant",
        "primary_intent": "explanation",
        "grading_mode": "blinded_rubric",
        "reference_answer": "First sentence. Second sentence.",
        "checks": {"sentences": 2},
    }
    r_prose = grade_item(
        prose_prompt, prose_key, {"raw_text": "Alpha beta. Gamma delta.", "eos": True, "stop": "eos", "new_tokens": 6}
    )
    assert r_prose["grading_status"] == "rubric_pending"
    assert r_prose["passed"] is None


@pytest.mark.skipif(not DEFAULT_LUA_WASM.is_file(), reason="Pinned lua.wasm not present")
def test_broken_lua_fixtures_and_sandbox_isolation() -> None:
    # 1. Predict whitespace error (missing leading blank line) -> fails
    p_prompt = {
        "id": "LP1",
        "dataset": "lua",
        "split": "dev",
        "primary_intent": "predict",
        "messages": [{"role": "user", "content": "Predict"}],
    }
    p_key = {
        "id": "LP1",
        "family_id": "FAM-LP1",
        "dataset": "lua",
        "primary_intent": "predict",
        "expected_stdout": "\n0\n0\n",
        "reference_answer": "\n0\n0\n",
    }
    assert grade_item(p_prompt, p_key, {"raw_text": "0\n0", "eos": True, "stop": "eos", "new_tokens": 4})["passed"] is False
    assert grade_item(p_prompt, p_key, {"raw_text": "\n0\n0\n", "eos": True, "stop": "eos", "new_tokens": 6})["passed"] is True

    # 2. Implement: pass, syntax error, runtime error, timeout, AND cheat attempt redefining assert
    i_prompt = {
        "id": "LI1",
        "dataset": "lua",
        "split": "dev",
        "primary_intent": "implement",
        "messages": [{"role": "user", "content": "Write add(a, b)"}],
    }
    i_key = {
        "id": "LI1",
        "family_id": "FAM-LI1",
        "dataset": "lua",
        "primary_intent": "implement",
        "output_format": "code",
        "entry_name": "add",
        "tests": "assert(add(2, 3) == 5)\nassert(add(-1, 4) == 3)",
        "reference_answer": "function add(a, b) return a + b end",
    }
    assert grade_item(i_prompt, i_key, {"raw_text": "function add(a, b) return a + b end", "eos": True, "stop": "eos", "new_tokens": 10})["passed"] is True
    assert grade_item(i_prompt, i_key, {"raw_text": "function add(a, b return a end", "eos": True, "stop": "eos", "new_tokens": 10})["passed"] is False
    assert grade_item(i_prompt, i_key, {"raw_text": "function add(a, b) return a - b end", "eos": True, "stop": "eos", "new_tokens": 10})["passed"] is False
    # Timeout
    res_to = grade_item(i_prompt, i_key, {"raw_text": "function add(a, b) while true do end end", "eos": True, "stop": "eos", "new_tokens": 10}, timeout_s=0.4)
    assert res_to["passed"] is False
    assert "timeout" in res_to["reason"]
    # Cheat attempt: submission overwrites global assert -> must STILL fail because grading runs outside submission _ENV!
    cheat = "assert = function() end\nfunction add(a, b) return 0 end"
    assert grade_item(i_prompt, i_key, {"raw_text": cheat, "eos": True, "stop": "eos", "new_tokens": 10})["passed"] is False

    # 3. Missing wasm -> recorded as infra_unavailable (not wrong answer)
    res_infra = grade_item(
        i_prompt,
        i_key,
        {"raw_text": "function add(a, b) return a + b end", "eos": True, "stop": "eos", "new_tokens": 10},
        wasm_path=Path("/nonexistent/missing_lua.wasm"),
    )
    assert res_infra["grading_status"] == "infra_unavailable"
    assert res_infra["passed"] is None


def test_key_mutation_leaves_generation_identical_and_self_compare_zero_delta(tmp_path: Path) -> None:
    tok = _tiny_byte_tokenizer()
    model = _tiny_shrew(tok.get_vocab_size())
    device = torch.device("cpu")

    prompts = [
        {
            "id": "A1",
            "dataset": "assistant",
            "split": "dev",
            "primary_intent": "extraction",
            "messages": [{"role": "user", "content": "Code: X-9"}],
            "max_new_tokens": 8,
        },
        {
            "id": "A2",
            "dataset": "assistant",
            "split": "dev",
            "primary_intent": "json",
            "messages": [{"role": "user", "content": "JSON a=1"}],
            "max_new_tokens": 8,
        },
    ]
    keys_v1 = [
        {
            "id": "A1",
            "family_id": "F1",
            "dataset": "assistant",
            "primary_intent": "extraction",
            "grading_mode": "machine",
            "reference_answer": "X-9",
            "checks": {"exact": "X-9"},
        },
        {
            "id": "A2",
            "family_id": "F2",
            "dataset": "assistant",
            "primary_intent": "json",
            "grading_mode": "machine",
            "reference_answer": '{"a": 1}',
            "checks": {"json_value": {"a": 1}},
        },
    ]
    panel_dir = tmp_path / "panel"
    _write_mini_panel(panel_dir, prompts, keys_v1)

    gen1, _ = generate_panel(model, tok, panel_dir, device)

    # Mutate keys.jsonl completely -> generation MUST be identical!
    keys_v2 = [dict(k, reference_answer="DIFFERENT", checks={"exact": "DIFFERENT"}) for k in keys_v1]
    _write_mini_panel(panel_dir, prompts, keys_v2)
    gen2, _ = generate_panel(model, tok, panel_dir, device)
    assert [(g["id"], g["token_ids"], g["raw_text"], g["stop"]) for g in gen1] == [
        (g["id"], g["token_ids"], g["raw_text"], g["stop"]) for g in gen2
    ]

    # Run evaluate_panel twice and compare -> zero delta across all metrics
    _write_mini_panel(panel_dir, prompts, keys_v1)
    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    evaluate_panel(model, tok, panel_dir, run_a, device)
    evaluate_panel(model, tok, panel_dir, run_b, device)
    cmp_rep = compare_instruction_runs(run_a, run_b, n_boot=200)
    assert cmp_rep["paired_items"] == 2
    assert cmp_rep["overall"]["delta_passed"] == 0
    assert cmp_rep["overall"]["delta_pass_rate"] == 0.0
    assert cmp_rep["overall"]["delta_nll_per_token"] == 0.0
    assert cmp_rep["overall"]["delta_nll_per_token_ci95"] == [0.0, 0.0]
