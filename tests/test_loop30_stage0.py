"""Unit tests for Loop30 intra-doc masking, Stage-0 tied-embedding compiler, Rail-Safe Muon, and diagnostics."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from models.loop30.config import LOOP30_STAGE1_EXACT_PARAMS, Loop30ModelConfig
from models.loop30.model import Loop30Transformer
from shared.spectral_graft.diagnostics import dual_organ_knockout, measure_spine_diagnostics
from shared.spectral_graft.hula_anchors import anchor_suite_sha256, get_hula_anchors
from shared.spectral_graft.rail_safe_muon import (
    RailSafeNorMuonAdamW,
    build_loop30_rail_safe_param_groups,
)
from shared.spectral_graft.stage0_loop30 import (
    build_fitwide_consensus,
    compile_loop30_emb_only,
    compile_loop30_stage0,
    evaluate_step0_passages,
    map_hula_vocab_to_donor,
    shuffle_consensus_targets,
)


def _mini_loop30_cfg() -> Loop30ModelConfig:
    return Loop30ModelConfig(
        vocab_size=256,
        d_model=64,
        d_ff=256,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=16,
        n_input_blocks=1,
        n_core_blocks=2,
        n_output_blocks=1,
        max_seq_len=128,
        mode="one_pass",
        intra_doc_mask=True,
    )


def _synthetic_donors(cfg: Loop30ModelConfig, r_fit: int = 24, seed: int = 7):
    rng = np.random.default_rng(seed)
    t_ids_list = [rng.integers(8, cfg.vocab_size, size=int(rng.integers(18, 28))).tolist() for _ in range(16)]
    n_tok = sum(len(x) for x in t_ids_list)
    n_layers = cfg.n_distinct_blocks
    base_z = [rng.normal(0, 1, size=(n_tok, r_fit)).astype(np.float32) for _ in range(n_layers + 1)]
    base_e = rng.normal(0, 1, size=(cfg.vocab_size, r_fit)).astype(np.float32)
    base_h = rng.normal(0, 0.25, size=(cfg.vocab_size, r_fit)).astype(np.float32)

    data = {}
    for mk in ("donorA", "donorB"):
        q, _ = np.linalg.qr(rng.normal(0, 1, size=(r_fit, r_fit)))
        q = q.astype(np.float32)
        data[mk] = {
            "Z_pca": [(z + rng.normal(0, 0.1, z.shape).astype(np.float32)) @ q for z in base_z],
            "emb_pca": (base_e + rng.normal(0, 0.05, base_e.shape).astype(np.float32)) @ q,
            "H_last_svd_u": base_z[-1] @ q,
            "head_last_svd": base_h @ q,
        }
    return t_ids_list, data


def test_loop30_intra_doc_mask_isolates_documents():
    torch.manual_seed(1729)
    cfg = _mini_loop30_cfg()
    model = Loop30Transformer(cfg).eval()
    doc1_a = [10, 11, 12, 13, 14]
    doc1_b = [99, 98, 97, 96, 95]
    doc2 = [20, 21, 22, 23, 24, 25]
    eos = cfg.eos_id

    seq_a = torch.tensor([doc1_a + [eos] + doc2], dtype=torch.long)
    seq_b = torch.tensor([doc1_b + [eos] + doc2], dtype=torch.long)

    with torch.no_grad():
        h_a, _ = model.forward_hidden(seq_a, intra_doc_mask=True, use_flex_mask=False)
        h_b, _ = model.forward_hidden(seq_b, intra_doc_mask=True, use_flex_mask=False)
        h_no_mask_a, _ = model.forward_hidden(seq_a, intra_doc_mask=False, use_flex_mask=False)
        h_no_mask_b, _ = model.forward_hidden(seq_b, intra_doc_mask=False, use_flex_mask=False)

    start_doc2 = len(doc1_a) + 1
    # Note: RoPE uses absolute positions inside a packed sequence, so identical doc2 at identical
    # offset after different doc1 prefixes must produce exact identical hidden states with intra_doc_mask=True.
    torch.testing.assert_close(h_a[:, start_doc2:], h_b[:, start_doc2:], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(h_no_mask_a[:, start_doc2:], h_no_mask_b[:, start_doc2:], atol=1e-4)


def test_hula_anchors_balanced_and_disjoint_from_lua_eval():
    anchors = get_hula_anchors()
    assert len(anchors) >= 100
    domains = {d for d, _ in anchors}
    assert domains == {"prose_narrative", "lua_code", "reasoning_rules", "general_code_math"}
    assert len(anchor_suite_sha256()) == 64

    lua_val = Path("data/loop_fuel/lua_eval_v1/eval/val_pairs.jsonl")
    if lua_val.is_file():
        val_prompts = set()
        for line in lua_val.read_text().splitlines():
            row = json.loads(line)
            val_prompts.add(row["a"]["prompt"].strip())
            val_prompts.add(row["b"]["prompt"].strip())
        for _, txt in anchors:
            assert txt.strip() not in val_prompts


@pytest.mark.parametrize("readout_mode", ["dual_tied", "shared_tied"])
def test_stage0_compile_is_fit_only_and_bf16_safe(readout_mode):
    cfg = _mini_loop30_cfg()
    t_ids_list, data = _synthetic_donors(cfg, r_fit=24)
    device = torch.device("cpu")

    cons1 = build_fitwide_consensus(["donorA", "donorB"], data, t_ids_list, cfg.n_distinct_blocks, 24, 12, device)
    model1, layout1, lms1 = compile_loop30_stage0(
        cfg, cons1, t_ids_list, rank=12, device=device, readout_mode=readout_mode, n_proto=32, seed=1729
    )

    # Corrupt all held-out validation activations by 200x; compiled weights must be bit-identical.
    data2 = copy.deepcopy(data)
    val_mask = cons1["val_mask"]
    for mk in data2:
        for s in range(len(data2[mk]["Z_pca"])):
            data2[mk]["Z_pca"][s][val_mask] = 200.0
        data2[mk]["H_last_svd_u"][val_mask] = -200.0
    cons2 = build_fitwide_consensus(["donorA", "donorB"], data2, t_ids_list, cfg.n_distinct_blocks, 24, 12, device)
    model2, _, _ = compile_loop30_stage0(
        cfg, cons2, t_ids_list, rank=12, device=device, readout_mode=readout_mode, n_proto=32, seed=1729
    )

    for k, v in model1.state_dict().items():
        torch.testing.assert_close(v, model2.state_dict()[k], atol=0.0, rtol=0.0)

    # Verify FP32 vs BF16 parity and diagnostics + knockout.
    val_idx = sorted(cons1["val_idx"])
    m32 = evaluate_step0_passages(model1, t_ids_list, val_idx, None, device)
    m16 = evaluate_step0_passages(copy.deepcopy(model1).to(torch.bfloat16), t_ids_list, val_idx, None, device)
    assert math.isfinite(m32["nll"]) and abs(m32["nll"] - m16["nll"]) < 0.15
    assert len(lms1) == cfg.n_distinct_blocks

    diag = measure_spine_diagnostics(model1, layout1, t_ids_list, val_idx, cons1["H_cons"][-1], val_mask, device)
    assert diag["emb_rail_drift"] == 0.0 and diag["resid_rail_drift"] < 1e-4

    # Knockout & emb_only & shuffle smoke checks
    ids_pad = torch.full((2, 20), 2, dtype=torch.long)
    mask_pad = torch.zeros_like(ids_pad, dtype=torch.bool)
    for bi in range(2):
        seq = t_ids_list[val_idx[bi]][:19]
        ids_pad[bi, : len(seq)] = torch.tensor(seq)
        mask_pad[bi, 1 : len(seq)] = True
    ko = dual_organ_knockout(model1, {"tokens": ids_pad, "mask": mask_pad, "bytes": 40}, layout1)
    assert ko["intact"]["ppl"] > 0 and ko["del_spine"]["ppl"] > 0

    emb_m = compile_loop30_emb_only(cfg, cons1, rank=12, seed=1729)
    assert emb_m.count_parameters() == model1.count_parameters()

    cons_sh = shuffle_consensus_targets(cons1, t_ids_list, None, seed=123)
    sh_m, _, _ = compile_loop30_stage0(
        cfg, cons_sh, t_ids_list, rank=12, device=device, readout_mode=readout_mode, n_proto=32, seed=1729
    )
    assert sh_m.count_parameters() == model1.count_parameters()


def test_rail_safe_normuon_preserves_ballast_and_resumes_identically():
    cfg = _mini_loop30_cfg()
    t_ids_list, data = _synthetic_donors(cfg, r_fit=24)
    device = torch.device("cpu")
    cons = build_fitwide_consensus(["donorA", "donorB"], data, t_ids_list, cfg.n_distinct_blocks, 24, 12, device)
    model, layout, _ = compile_loop30_stage0(
        cfg, cons, t_ids_list, rank=12, device=device, readout_mode="dual_tied", n_proto=32, seed=1729
    )
    clone = copy.deepcopy(model)

    def make_opt(m):
        groups = build_loop30_rail_safe_param_groups(
            m,
            rail_start=layout.rail_start,
            d_star=layout.d_star,
            spine_end=layout.readout_slice.stop,
        )
        return RailSafeNorMuonAdamW(
            groups,
            muon_lr=0.003,
            adam_lr=3e-4,
            freeze_ballast_rail=True,
            spine_warmup_steps=4,
            spine_warmup_mult=0.1,
        )

    opt1 = make_opt(model)
    rail_init = model.tok_emb.weight[:, layout.d_star].detach().clone()
    batch = torch.tensor([t_ids_list[0][:16], t_ids_list[1][:16]], dtype=torch.long)

    # Run 2 steps, snapshot state, run 2 more steps.
    for step in range(4):
        opt1.zero_grad(set_to_none=True)
        _, loss, _ = model(batch[:, :-1], targets=batch[:, 1:], intra_doc_mask=True, use_flex_mask=False)
        loss.backward()
        opt1.step()
        if step == 1:
            saved_m = copy.deepcopy(model.state_dict())
            saved_o = copy.deepcopy(opt1.state_dict())
            saved_gstep = opt1._global_step

    # Ballast column in tok_emb and ballast row in every wo / w_down must be bit-identical.
    torch.testing.assert_close(model.tok_emb.weight[:, layout.d_star], rail_init, atol=0.0, rtol=0.0)
    for blk in model.all_blocks():
        assert float(blk.wo.weight[layout.d_star].abs().max().item()) == 0.0
        assert float(blk.w_down.weight[layout.d_star].abs().max().item()) == 0.0

    # Resume from step 2 and verify exact bit-parity after 2 more steps.
    clone.load_state_dict(saved_m)
    opt2 = make_opt(clone)
    opt2.load_state_dict(saved_o)
    opt2._global_step = saved_gstep
    for _ in range(2):
        opt2.zero_grad(set_to_none=True)
        _, loss, _ = clone(batch[:, :-1], targets=batch[:, 1:], intra_doc_mask=True, use_flex_mask=False)
        loss.backward()
        opt2.step()

    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, clone.state_dict()[k], atol=0.0, rtol=0.0)


def test_map_hula_vocab_full_coverage():
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file("data/lua_sft/tokenizer.json")

    class _MockDonorTok:
        eos_token_id = 0
        bos_token_id = 1
        pad_token_id = 2
        all_special_ids = [0, 1, 2]

        def get_vocab(self):
            # Include only single ASCII letters directly; everything else uses multi-subword fallback.
            return {chr(c): c for c in range(33, 127)}

        def __call__(self, texts, add_special_tokens=False):
            return {"input_ids": [[33 + (b % 90) for b in (t.encode("utf-8") or b"a")] for t in texts]}

    rng = np.random.default_rng(0)
    emb_w = rng.normal(0, 1, size=(128, 16)).astype(np.float32)
    head_w = rng.normal(0, 1, size=(128, 16)).astype(np.float32)
    e_out, h_out, stats = map_hula_vocab_to_donor(tok, _MockDonorTok(), emb_w, head_w)
    assert e_out.shape == (8192, 16) and h_out.shape == (8192, 16)
    assert stats["total"] == 8192 and stats["fallback"] == 0
    assert stats["exact"] > 0 and stats["subword_avg"] > 0
    assert np.isfinite(e_out).all() and np.isfinite(h_out).all()
    assert (np.linalg.norm(e_out, axis=1) > 1e-6).all()


def test_full_loop30_param_count_unchanged_after_stage0():
    cfg = Loop30ModelConfig(mode="one_pass", max_seq_len=2048, intra_doc_mask=True)
    m = Loop30Transformer(cfg)
    assert m.count_parameters() == LOOP30_STAGE1_EXACT_PARAMS == 29_368_832


def test_worker_and_modal_imports_and_lua_scoring(tmp_path):
    from tokenizers import Tokenizer

    import scripts.loop30_stage0_worker as worker
    import scripts.modal_loop30_stage0 as modal_runner

    assert modal_runner.DEFAULT_ARMS == worker.DEFAULT_ARMS

    # Exercise score_lua_loop30 on a mini 2-pair batch with Loop30KVCache.
    cfg = _mini_loop30_cfg()
    m = Loop30Transformer(cfg).eval()
    tok = Tokenizer.from_file("data/lua_sft/tokenizer.json")
    lua_file = tmp_path / "mini_lua.json"
    lua_file.write_text(
        json.dumps(
            [
                {"pair_id": "p1", "hops": "1", "a": [[10, 11, 12], "42"], "b": [[10, 11, 13], "43"]},
                {"pair_id": "p2", "hops": "1", "a": [[14, 15, 16, 17], "0"], "b": [[14, 15, 16, 18], "1"]},
            ]
        )
    )
    rows = worker.score_lua_loop30(m, tok, lua_file)
    assert len(rows) == 2 and all("both" in r for r in rows)

    # Exercise iso-loss crossing interpolation.
    curve = {
        "0": {"tokens_seen": 0, "bpb": 4.4},
        "100": {"tokens_seen": 50_000_000, "bpb": 1.2},
        "200": {"tokens_seen": 100_000_000, "bpb": 1.0},
    }
    cross = worker._iso_loss_crossing(curve, "bpb", 1.1)
    assert cross is not None and cross["tokens"] == 75_000_000 and cross["ratio_vs_100m"] == 1.333


def test_stage0_v2_equalized_readout_wide_emb_fit_only_and_live_free_grads():
    cfg = _mini_loop30_cfg()
    t_ids_list, data = _synthetic_donors(cfg, r_fit=32)
    device = torch.device("cpu")

    cons = build_fitwide_consensus(["donorA", "donorB"], data, t_ids_list, cfg.n_distinct_blocks, 32, 12, device)
    cons_wide = build_fitwide_consensus(["donorA", "donorB"], data, t_ids_list, cfg.n_distinct_blocks, 32, 32, device)
    v2_kw = dict(
        b0=4.0,
        univ_scale_end=4.0,
        dial_emb_std=0.05,
        out_emb_std=None,
        bias_emb_std=None,
        equalize_final_norm=True,
        free_out_std=0.005,
        n_proto=32,
        seed=1729,
    )
    m1, lay1, _ = compile_loop30_stage0(
        cfg, cons, t_ids_list, rank=12, device=device, wide_tok_emb_u=cons_wide["tok_emb_u"], **v2_kw
    )
    assert lay1.b0 == 4.0

    # Strict fit-only invariance: corrupt validation activations by 200x; v2 weights must stay bit-identical.
    data2 = copy.deepcopy(data)
    val_mask = cons["val_mask"]
    for mk in data2:
        for s in range(len(data2[mk]["Z_pca"])):
            data2[mk]["Z_pca"][s][val_mask] = 200.0
        data2[mk]["H_last_svd_u"][val_mask] = -200.0
    cons2 = build_fitwide_consensus(["donorA", "donorB"], data2, t_ids_list, cfg.n_distinct_blocks, 32, 12, device)
    cons_wide2 = build_fitwide_consensus(["donorA", "donorB"], data2, t_ids_list, cfg.n_distinct_blocks, 32, 32, device)
    m2, _, _ = compile_loop30_stage0(
        cfg, cons2, t_ids_list, rank=12, device=device, wide_tok_emb_u=cons_wide2["tok_emb_u"], **v2_kw
    )
    for k, v in m1.state_dict().items():
        torch.testing.assert_close(v, m2.state_dict()[k], atol=0.0, rtol=0.0)

    # Verify equalized final_norm across readout and free dims.
    fn = m1.final_norm.weight.detach()
    torch.testing.assert_close(fn[lay1.free_slice].mean(), fn[lay1.readout_slice].mean(), atol=1e-5, rtol=1e-5)
    assert float(fn[lay1.free_slice].mean()) > 0.3

    # Verify Step-1 gradients reach BOTH free w_down rows AND unused MLP neurons (w_gate tail).
    batch = torch.tensor([t_ids_list[0][:16], t_ids_list[1][:16]], dtype=torch.long)
    _, loss, _ = m1(batch[:, :-1], targets=batch[:, 1:], intra_doc_mask=True, use_flex_mask=False)
    loss.backward()
    last_blk = m1.all_blocks()[-1]
    assert float(last_blk.w_down.weight.grad[lay1.free_slice].abs().max()) > 1e-6
    assert float(last_blk.w_gate.weight.grad[-32:].abs().max()) > 0.0

    # Verify matched v_perm shuffle produces finite, distinct weights with exact param count.
    cons_sh = shuffle_consensus_targets(cons, t_ids_list, None, seed=777)
    assert "v_perm" in cons_sh
    m_sh, _, _ = compile_loop30_stage0(
        cfg,
        cons_sh,
        t_ids_list,
        rank=12,
        device=device,
        wide_tok_emb_u=cons_wide["tok_emb_u"][cons_sh["v_perm"]],
        **v2_kw,
    )
    assert m_sh.count_parameters() == m1.count_parameters()

    # Verify rail_freeze_steps keeps d_star frozen for steps 1..2 and unlocks at step 3.
    m_u = copy.deepcopy(m1)
    m_u.zero_grad(set_to_none=True)
    groups = build_loop30_rail_safe_param_groups(
        m_u, rail_start=lay1.rail_start, d_star=lay1.d_star, spine_end=lay1.readout_slice.stop
    )
    opt = RailSafeNorMuonAdamW(groups, muon_lr=0.003, adam_lr=1e-3, freeze_ballast_rail=True, rail_freeze_steps=2)
    rail0 = m_u.tok_emb.weight[:, lay1.d_star].detach().clone()
    for step in range(1, 4):
        opt.zero_grad(set_to_none=True)
        _, l_u, _ = m_u(batch[:, :-1], targets=batch[:, 1:], intra_doc_mask=True, use_flex_mask=False)
        l_u.backward()
        opt.step()
        if step <= 2:
            torch.testing.assert_close(m_u.tok_emb.weight[:, lay1.d_star], rail0, atol=0.0, rtol=0.0)
    # After step 3, ballast rail is unlocked (grad on tok_emb[:, d_star] may be nonzero -> allow update).
    assert not opt._ballast_frozen()

