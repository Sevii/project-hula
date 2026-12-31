"""CPU unit tests for the 300M follow-up Lua panels, document-isolated BPB, RailSafeAdamW,
SFT collation, and Loop30 Stage-2 two-pass conversion compatibility.
"""

from __future__ import annotations

import math

import torch
from tokenizers import Tokenizer

from models.loop30.config import (
    LOOP30_INIT_GATE_BIAS_P1,
    LOOP30_STAGE1_EXACT_PARAMS,
    Loop30ModelConfig,
)
from models.loop30.model import Loop30Transformer
from scripts.loop30_stage0_followup_worker import (
    LOOP30_V02_INIT_GATE_BIAS_P2,
    RailSafeAdamW,
    _build_stage2_rsmuon_groups,
    _collate_sft_batch,
    bits_per_byte_doc_isolated,
    score_lua_panel_loop30,
)
from shared.spectral_graft.cohorts import bits_per_byte, pack
from shared.spectral_graft.lua_panels import (
    build_lua_1200_confirmation_panel,
    build_pointer_stress_panel,
    paired_slice_bootstrap,
)
from shared.spectral_graft.stage0_loop30 import make_layout


def _tiny_loop30_cfg(mode: str = "one_pass", unshare: bool = False) -> Loop30ModelConfig:
    return Loop30ModelConfig(
        vocab_size=256,
        d_model=64,
        d_ff=192,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=16,
        n_input_blocks=1,
        n_core_blocks=2,
        n_output_blocks=1,
        max_seq_len=128,
        mode=mode,
        intra_doc_mask=(mode == "one_pass"),
        init_gate_bias_p1=LOOP30_INIT_GATE_BIAS_P1,
        init_gate_bias_p2=LOOP30_V02_INIT_GATE_BIAS_P2,
        unshare_pass2_norms=unshare,
    )


def test_doc_isolated_bpb_matches_intra_doc_mask_and_works_on_2pass() -> None:
    torch.manual_seed(7)
    cfg1 = _tiny_loop30_cfg("one_pass")
    m1 = Loop30Transformer(cfg1).eval()

    docs = [
        ([10, 11, 12, 13, 14, 15, 16], 6),
        ([20, 21, 22, 23, 24], 4),
        ([30, 31, 32, 33, 34, 35, 36, 37, 38], 8),
    ]
    tokens, mask = pack(docs, length=32, eos=1, pad=2)
    cohort = {"tokens": tokens, "mask": mask, "bytes": 100}

    doc_bits_packed: list[float] = []
    bpb_packed = bits_per_byte(m1, cohort, batch_size=2, document_bits=doc_bits_packed)

    doc_bits_iso: list[float] = []
    bpb_iso = bits_per_byte_doc_isolated(m1, cohort, document_bits=doc_bits_iso)

    assert abs(bpb_packed - bpb_iso) < 1e-4, f"{bpb_packed} vs {bpb_iso}"
    assert len(doc_bits_iso) == len(doc_bits_packed) == 3
    for a, b in zip(doc_bits_packed, doc_bits_iso, strict=True):
        assert abs(a - b) < 1e-3

    # Convert to two_pass_gated and verify disable_p2 matches 1-pass (up to p1=0.99 gate)!
    cfg2 = _tiny_loop30_cfg("two_pass_gated", unshare=True)
    m2 = Loop30Transformer(cfg2).eval()
    m2.load_from_one_pass_state(m1.state_dict())
    bpb_2p = bits_per_byte_doc_isolated(m2, cohort)
    bpb_2p_no_p2 = bits_per_byte_doc_isolated(m2, cohort, gate_override={"mode": "disable_p2"})
    assert math.isfinite(bpb_2p) and math.isfinite(bpb_2p_no_p2)
    assert abs(bpb_2p_no_p2 - bpb_iso) < 0.05


def test_rail_safe_adamw_preserves_ballast_rail() -> None:
    torch.manual_seed(11)
    cfg = _tiny_loop30_cfg("one_pass")
    m = Loop30Transformer(cfg)
    d_star = cfg.d_model - 1
    rail_start = cfg.d_model - 2
    with torch.no_grad():
        m.tok_emb.weight[:, d_star].fill_(5.0)
        for blk in m.all_blocks():
            blk.wo.weight[d_star, :].zero_()
            blk.w_down.weight[d_star, :].zero_()

    opt = RailSafeAdamW(
        m,
        lr=1e-3,
        weight_decay=0.01,
        rail_start=rail_start,
        d_star=d_star,
        freeze_ballast_rail=True,
    )
    x = torch.randint(3, 200, (2, 16))
    y = torch.randint(3, 200, (2, 16))
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        logits, _, _ = m(x, intra_doc_mask=False, use_flex_mask=False)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1))
        loss.backward()
        opt.step()

    assert torch.allclose(m.tok_emb.weight[:, d_star], torch.full((cfg.vocab_size,), 5.0))
    for blk in m.all_blocks():
        assert torch.all(blk.wo.weight[d_star, :] == 0.0)
        assert torch.all(blk.w_down.weight[d_star, :] == 0.0)


def test_sft_collation_masks_only_answer_and_eos() -> None:
    ex1 = ([10, 11, 12], [50, 1])  # len 5 -> targets len 4: [11, 12, 50, 1], answer at idx 2, 3
    ex2 = ([20, 21], [60, 61, 1])  # len 5 -> targets len 4: [21, 60, 61, 1], answer at idx 1, 2, 3
    inp, tgt, w = _collate_sft_batch([ex1, ex2], pad_id=2, max_seq_len=64)
    assert inp.shape == tgt.shape == w.shape
    assert w[0, :4].tolist() == [0.0, 0.0, 1.0, 1.0]
    assert tgt[0, 2:4].tolist() == [50, 1]
    assert w[1, :4].tolist() == [0.0, 1.0, 1.0, 1.0]
    assert tgt[1, 1:4].tolist() == [60, 61, 1]
    assert w[:, 4:].sum().item() == 0.0


def test_stage2_rsmuon_groups_cover_all_params_and_freeze_ballast() -> None:
    torch.manual_seed(13)
    cfg2 = _tiny_loop30_cfg("two_pass_gated", unshare=True)
    m2 = Loop30Transformer(cfg2)
    layout = make_layout(cfg2.d_model, rank=16, readout_mode="dual_tied", b0=5.0)
    groups = _build_stage2_rsmuon_groups(m2, has_rails=True, layout=layout, gate_lr_mult=2.0)
    grouped_ids = [id(p) for g in groups for p in g["params"]]
    model_ids = [id(p) for p in m2.parameters() if p.requires_grad]
    assert len(grouped_ids) == len(set(grouped_ids)) == len(model_ids)
    assert set(grouped_ids) == set(model_ids)
    gate_groups = [g for g in groups if g.get("group") == "adam_gates"]
    assert len(gate_groups) == 1 and gate_groups[0]["lr_mult"] == 2.0


def test_pointer_stress_panel_properties_and_bootstrap() -> None:
    tok = Tokenizer.from_file("data/lua_sft/tokenizer.json")
    pairs, meta = build_pointer_stress_panel(tok, pairs_per_cell=4, seed=99, verify_wasm=True)
    assert len(pairs) == 48  # 12 cells x 4
    assert meta["wasm_passed"] == 96
    # Verify every pair has distinct answers and no first-lookup strategy can solve any pair.
    for p in pairs:
        assert p["a"][1] != p["b"][1]
        fl = f" {p['first_lookup']}"
        assert not (p["a"][1] == fl and p["b"][1] == fl)

    # Verify bootstrap CI works deterministically
    tr = [{"pair_id": p["pair_id"], "hops": p["hops"], "both": (i % 3 == 0)} for i, p in enumerate(pairs)]
    rf = [{"pair_id": p["pair_id"], "hops": p["hops"], "both": False} for p in pairs]
    boot = paired_slice_bootstrap(tr, rf, strata_key="hops", seed=1729, draws=500)
    assert boot["trial_correct"] == 16 and boot["ref_correct"] == 0 and boot["gained"] == 16 and boot["lost"] == 0


def test_lua1200_panel_fingerprint_and_scorer_on_2pass() -> None:
    tok = Tokenizer.from_file("data/lua_sft/tokenizer.json")
    pairs, meta = build_lua_1200_confirmation_panel(tok, verify_wasm=False)
    assert meta["pair_count"] == 1200
    assert meta["slice_counts"] == {
        "one_lookup_suffices": 12,
        "primary_outside_two": 1086,
        "substring": 102,
    }
    # Smoke-test greedy scorer on a tiny 2-pass Loop30 with 8192 vocab.
    cfg2 = Loop30ModelConfig(
        vocab_size=8192,
        d_model=64,
        d_ff=128,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=16,
        n_input_blocks=1,
        n_core_blocks=1,
        n_output_blocks=1,
        max_seq_len=256,
        mode="two_pass_gated",
        intra_doc_mask=False,
        unshare_pass2_norms=True,
    )
    m2 = Loop30Transformer(cfg2).eval()
    scored = score_lua_panel_loop30(m2, tok, pairs[:3], batch_size=4)
    assert len(scored) == 3
    for r in scored:
        assert "pred_a" in r and "pred_b" in r and isinstance(r["both"], bool)


def test_audit_panels_against_v3_shards_detects_exact_and_renamed(tmp_path) -> None:
    import json

    import numpy as np

    from shared.spectral_graft.lua_panels import (
        audit_panels_against_v3_shards,
        code_sha,
        lua_key_sha,
    )

    tok = Tokenizer.from_file("data/lua_sft/tokenizer.json")
    seq_len = 128

    code_exact = "local a = 5\nlocal b = 3\nreturn a + b"
    code_orig = "local x = 10\nlocal y = 2\nreturn x - y"
    code_renamed = "local p = 10\nlocal q = 2\nreturn p - q"
    code_clean = "local k = 7\nreturn k * 4"

    # Build minimal binpack shards under lua_exec_128/train and lua_exec_pairs_128/train/twin_a
    doc1 = tok.encode(f"Lua:\n{code_exact}\nResult: 8", add_special_tokens=False).ids + [1]
    doc2 = tok.encode(f"-- Predict Lua 5.4 return value\n{code_renamed}\n-- Output: 8", add_special_tokens=False).ids + [1]

    def write_pool(folder, docs_ids):
        folder.mkdir(parents=True, exist_ok=True)
        arr = np.full(seq_len + 1, 2, dtype=np.uint16)
        cur = 0
        for d in docs_ids:
            arr[cur : cur + len(d)] = d
            cur += len(d)
        arr.tofile(folder / "shard_00000.bin")
        (folder / "manifest.json").write_text(
            json.dumps(
                {
                    "pack_mode": "binpack",
                    "eos_id": 1,
                    "pad_id": 2,
                    "block_stride": seq_len + 1,
                    "shards": [{"file": "shard_00000.bin", "tokens": seq_len + 1}],
                }
            )
        )

    write_pool(tmp_path / "lua_exec_128/train", [doc1])
    write_pool(tmp_path / "lua_exec_pairs_128/train/twin_a", [doc2])
    write_pool(tmp_path / "lua_exec_pairs_128/train/twin_b", [doc2])
    (tmp_path / "lua_exec_pairs_128/train/paired_manifest.json").write_text(
        json.dumps({"twin_a": "twin_a", "twin_b": "twin_b"})
    )

    panel = [
        {
            "pair_id": "p_exact",
            "code_a_sha": code_sha(code_exact),
            "code_b_sha": code_sha(code_clean),
            "key_a_sha": lua_key_sha(code_exact),
            "key_b_sha": lua_key_sha(code_clean),
        },
        {
            "pair_id": "p_renamed",
            "code_a_sha": code_sha(code_clean),
            "code_b_sha": code_sha(code_orig),
            "key_a_sha": lua_key_sha(code_clean),
            "key_b_sha": lua_key_sha(code_orig),
        },
        {
            "pair_id": "p_clean",
            "code_a_sha": code_sha(code_clean),
            "code_b_sha": code_sha(code_clean),
            "key_a_sha": lua_key_sha(code_clean),
            "key_b_sha": lua_key_sha(code_clean),
        },
    ]

    rep = audit_panels_against_v3_shards(tmp_path, tok, {"test_panel": panel}, seq_len=seq_len)
    pr = rep["panels"]["test_panel"]
    assert pr["exact_any_side_pairs"] == 1
    assert pr["contaminated_pair_ids_exact"] == ["p_exact"]
    assert pr["lua_key_any_side_pairs"] == 2
    assert pr["contaminated_pair_ids_key"] == ["p_exact", "p_renamed"]

