"""Verify Phase 2 tokenizer refit, bits-per-UTF-8-byte eval, Lua 5.4 dialect audit, and Loop Fuel disjointness."""

import json

import torch

from models.mantis_raptor import MantisRaptorModelConfig, MantisRaptorTransformer
from scripts.build_mantis_tokenizer_v2 import (
    evaluate_bits_per_utf8_byte,
    fit_mantis_bpe,
    verify_tokenizer_contract,
)
from scripts.prepare_pretrain_v2_data import (
    PRETRAIN_V2_MIXES,
    audit_lua_54_jsonl,
    classify_lua_source,
    validate_pretrain_mix,
    verify_loop_fuel_disjointness,
)


def test_fit_mantis_bpe_contract_and_bits_per_utf8_byte():
    corpus = [
        "Every zumpus is a tumpus. Every tumpus is not shy. Answer: True\n",
        "local function sum(t) local s = 0 for i = 1, #t do s = s + t[i] end return s end\n",
        "(0,0) 0 1 3 0 E\n(1,0) 0 0 1 1 S\n(1,1) 1 0 0 0 N\n(1,0) 0 1 1 0 W\n",
        "SELECT SUM(qty) FROM stock WHERE warehouse=7 AND color='blue'\n",
        "CALC: 0123456789 + 9876543210 = 9999999999\n",
    ] * 8
    tok = fit_mantis_bpe(corpus, vocab_size=320, min_frequency=1)
    contract = verify_tokenizer_contract(tok, expected_vocab_size=320)
    assert contract["special_tokens_verified"]
    assert contract["individual_digits_verified"]
    assert contract["directions_single_token"]
    assert contract["probe_bytes_per_token"] > 0

    # Bits-per-UTF-8-byte evaluation on a tiny Raptor model.
    torch.manual_seed(1729)
    cfg = MantisRaptorModelConfig(
        vocab_size=320,
        d_model=32,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ff_prelude=64,
        d_ff_sync=64,
        d_ff_coda=80,
        n_routed_experts=4,
        d_expert=16,
        mhc_sig_dim=4,
        mhc_delta_dim=8,
        mhc_hidden_dim=8,
        anchor_bottleneck=8,
        compare_rank=8,
        max_seq_len=64,
        sinkhorn_iters=3,
    )
    model = MantisRaptorTransformer(cfg).eval()
    bpb = evaluate_bits_per_utf8_byte(
        model,
        ["Every zumpus is a tumpus. Answer: True\n", "local x = 1 + 2\nreturn x\n"],
        tok,
        device="cpu",
        cycles=3,
    )
    assert bpb["docs_scored"] == 2
    assert bpb["bits_per_utf8_byte"] > 0
    assert bpb["total_utf8_bytes"] > 0


def test_pretrain_v2_mixes_lua_dialect_audit_and_loop_fuel_disjointness(tmp_path):
    for name, mix in PRETRAIN_V2_MIXES.items():
        validate_pretrain_mix(mix)
        assert "schema_tables_logs" in mix and "state_transitions" in mix, name

    # Lua 5.4 dialect classifier & JSONL audit.
    samples = [
        {"text": "local function gcd(a, b)\n  while b ~= 0 do a, b = b, a % b end\n  return a\nend\nassert(gcd(12, 8) == 4)\n"},
        {"text": "local Players = game:GetService('Players')\nlocal x: number = 1\n"},
        {"text": "vim.opt.number = true\nvim.keymap.set('n', '<leader>w', ':w<CR>')\n"},
        {"text": "local f = CreateFrame('Frame', 'MyAddon', UIParent)\n"},
        {"text": "local ffi = require('ffi')\nffi.cdef[[ int printf(const char *fmt, ...); ]]\n"},
    ]
    assert classify_lua_source(samples[0]["text"])["clean_lua54"] is True
    assert "luau_roblox" in classify_lua_source(samples[1]["text"])["dialects"]
    assert "neovim_config" in classify_lua_source(samples[2]["text"])["dialects"]
    assert "wow_addon" in classify_lua_source(samples[3]["text"])["dialects"]
    assert "luajit_ffi" in classify_lua_source(samples[4]["text"])["dialects"]

    raw_path = tmp_path / "lua_raw.jsonl"
    clean_path = tmp_path / "lua_clean.jsonl"
    raw_path.write_text("".join(json.dumps(r) + "\n" for r in samples), encoding="utf-8")
    audit = audit_lua_54_jsonl(raw_path, clean_out_jsonl=clean_path)
    assert audit["total_docs"] == 5 and audit["clean_lua54_docs"] == 1
    assert audit["clean_with_function"] == 1 and audit["clean_with_assert"] == 1
    assert len(clean_path.read_text().splitlines()) == 1

    # Loop Fuel disjointness verifier.
    pre_lf = tmp_path / "pre_lf.jsonl"
    s2_disjoint = tmp_path / "s2_disjoint.jsonl"
    s2_overlap = tmp_path / "s2_overlap.jsonl"
    pre_lf.write_text(
        json.dumps({"a": {"prompt": "Rule A -> B. Answer:"}, "b": {"prompt": "Rule A -> C. Answer:"}}) + "\n",
        encoding="utf-8",
    )
    s2_disjoint.write_text(
        json.dumps({"a": {"prompt": "Rule X -> Y. Answer:"}, "b": {"prompt": "Rule X -> Z. Answer:"}}) + "\n",
        encoding="utf-8",
    )
    s2_overlap.write_text(
        json.dumps({"a": {"prompt": "Rule A  ->  B.  Answer:"}, "b": {"prompt": "Rule X -> Z. Answer:"}}) + "\n",
        encoding="utf-8",
    )
    assert verify_loop_fuel_disjointness(pre_lf, s2_disjoint)["disjoint"] is True
    ov = verify_loop_fuel_disjointness(pre_lf, s2_overlap)
    assert ov["disjoint"] is False and ov["overlap_count"] == 1
