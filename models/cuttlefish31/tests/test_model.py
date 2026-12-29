"""Architecture, damped Householder contraction, 2x Sync alternation, BF16 & kill-switch tests for Cuttlefish-31M."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from models.cuttlefish31 import (
    CUTTLEFISH31_EXACT_PARAMS,
    Cuttlefish31ModelConfig,
    Cuttlefish31Transformer,
)
from shared.muon import MuonAdamW


def tiny(**overrides) -> Cuttlefish31ModelConfig:
    base = {
        "vocab_size": 64,
        "d_model": 64,
        "n_q_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 16,
        "d_ff_prelude": 96,
        "d_ff_sync": 96,
        "d_ff_coda": 112,
        "anchor_bottleneck": 16,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "d_expert": 32,
        "top_k": 2,
        "k_lanes": 4,
        "n_op_groups": 4,
        "op_dim": 8,
        "op_rank": 2,
        "op_comp_hidden": 32,
        "d_ff_op": 128,
        "default_eval_cycles": 4,
        "max_train_cycles": 6,
        "max_seq_len": 64,
    }
    base.update(overrides)
    return Cuttlefish31ModelConfig(**base)


def test_full_width_exact_param_count_kv_depth_triple_and_2x_sync():
    cfg = Cuttlefish31ModelConfig()
    assert cfg.expected_param_count() == CUTTLEFISH31_EXACT_PARAMS
    assert cfg.depth_triple == (6, 9, 12)
    assert cfg.sync_blocks == 2
    model = Cuttlefish31Transformer(cfg)
    assert model.count_parameters() == CUTTLEFISH31_EXACT_PARAMS
    assert len(model.base.sync_core) == 2
    assert len(model.base.sync_anchor) == 2
    assert model.compare is None
    assert model.base.burrow_core.mhc is not None
    assert model._sync_block(0) is model.base.sync_core[0]
    assert model._sync_block(1) is model.base.sync_core[1]
    assert model._sync_block(2) is model.base.sync_core[0]
    assert model._sync_block(3) is model.base.sync_core[1]

    cache = model.make_cache(batch_size=1, max_seq_len=2048, dtype=torch.bfloat16, device="cpu")
    assert cache.persistent_bytes() == 12 * 1024 * 1024

    # BF16 fast-weight state footprint: 4 x 64 x 64 x 2B == 32.0 KiB/token
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        m_ops = model.fast_op.init_operators(torch.randn(1, 4, cfg.d_model))
        assert m_ops.dtype == torch.bfloat16
        assert m_ops.numel() * m_ops.element_size() // 4 == 32 * 1024


def test_damped_householder_identity_contraction_and_freeze_c1():
    torch.manual_seed(0)
    model = Cuttlefish31Transformer(tiny()).eval()
    fo = model.fast_op

    with torch.no_grad():
        m_mat = fo.init_operators(torch.randn(1, 2, 64))
        eye = torch.eye(fo.op_dim).view(1, 1, 1, fo.op_dim, fo.op_dim)
        for step_i in range(30):
            u = F.normalize(torch.randn(1, 2, 4, fo.op_dim), dim=-1)
            v = F.normalize(torch.randn(1, 2, 4, fo.op_dim), dim=-1)
            beta = torch.rand(1, 2, 4, 1) if step_i < 24 else torch.full((1, 2, 4, 1), 1.0 if step_i % 2 == 0 else 0.5)
            m_fast = fo.damped_householder_update(m_mat, u, v, beta)
            h_u = eye - (2.0 * beta).unsqueeze(-1) * torch.einsum("btgi,btgj->btgij", u, u)
            h_v = eye - (2.0 * beta).unsqueeze(-1) * torch.einsum("btgi,btgj->btgij", v, v)
            m_ref = h_u @ m_mat @ h_v
            torch.testing.assert_close(m_fast, m_ref, atol=1e-5, rtol=1e-5)
            m_mat = m_fast
            assert torch.linalg.matrix_norm(m_mat, ord=2).max().item() <= 1.0 + 1e-5

        # freeze_c1 updates M on cycle 0 and keeps M bit-exact unchanged on cycles >= 1
        lanes = torch.randn(1, 3, 4, 64)
        h_sync = torch.randn(1, 3, 64)
        m0 = fo.init_operators(h_sync)
        p0 = model._pool_lanes(lanes)
        l1, m1, b1 = fo.step(lanes, p0, m0, h_sync, cycle_idx=0, op_mode="freeze_c1", rmsnorm_backend="torch", swiglu_backend="torch")
        assert b1.mean().item() > 0.0 and not torch.equal(m1, m0)
        _, m2, b2 = fo.step(l1, model._pool_lanes(l1), m1, h_sync, cycle_idx=1, op_mode="freeze_c1", rmsnorm_backend="torch", swiglu_backend="torch")
        assert b2.abs().max().item() == 0.0
        torch.testing.assert_close(m2, m1, rtol=0.0, atol=0.0)


def test_bf16_autocast_forward_backward_and_single_token_cache_bypass(monkeypatch):
    torch.manual_seed(5)
    model = Cuttlefish31Transformer(tiny()).train()
    for seq_t in (32, 1):
        model.zero_grad(set_to_none=True)
        x = torch.randint(2, 64, (1, seq_t))
        y = torch.randint(2, 64, (1, seq_t))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits, loss, _ = model(x, targets=y, cycles=4, intra_doc_mask=False)
        assert logits is not None and loss is not None
        assert torch.isfinite(logits).all() and torch.isfinite(loss)
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Nonfinite BF16 grad on {name} (T={seq_t})"

    # Single-token decode & cycles=0 must NOT invoke grouped_weight_cache
    called: list[int] = []
    orig_cache = model.base.burrow_core.moe.grouped_weight_cache

    def spy_cache(*args, **kwargs):
        called.append(1)
        return orig_cache(*args, **kwargs)

    monkeypatch.setattr(model.base.burrow_core.moe, "grouped_weight_cache", spy_cache)
    with model._moe_weight_cache(torch.device("cuda"), n_tokens=1, cycles=9):
        pass
    with model._moe_weight_cache(torch.device("cuda"), n_tokens=32, cycles=0):
        pass
    assert called == []


def test_diagnostics_respect_active_mask():
    torch.manual_seed(23)
    model = Cuttlefish31Transformer(tiny()).eval()
    x1 = torch.randint(2, 64, (2, 16))
    x2 = x1.clone()
    x2[:, 9:] = torch.randint(2, 64, (2, 7))
    mask = torch.zeros(2, 16, dtype=torch.bool)
    mask[:, :9] = True

    with torch.no_grad():
        l1, _, d1 = model(x1, cycles=4, active_mask=mask, return_diagnostics=True, intra_doc_mask=False)
        l2, _, d2 = model(x2, cycles=4, active_mask=mask, return_diagnostics=True, intra_doc_mask=False)
        torch.testing.assert_close(l1[:, :9], l2[:, :9], atol=1e-5, rtol=1e-5)
        assert d1 is not None and d2 is not None
        assert d1["op_spec_norm_max"] <= 1.0 + 1e-5
        assert d1["op_offdiag_energy_frac"] > 0.0
        for key, val1 in d1.items():
            if isinstance(val1, float):
                assert val1 == pytest.approx(d2[key], rel=1e-5, abs=1e-6), f"{key} changed under masked suffix"
            else:
                assert val1 == d2[key]


def test_param_groups_single_coverage_muon_hygiene_and_step0_grads():
    torch.manual_seed(1729)
    model = Cuttlefish31Transformer(tiny()).train()
    groups = model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    seen = [id(p) for g in groups for p in g["params"]]
    expected = [id(p) for p in model.parameters()]
    assert len(seen) == len(set(seen)) == len(expected)

    fo = model.fast_op
    muon_ids = {
        id(fo.w_sub_in.weight),
        id(fo.w_sub_out.weight),
        id(fo.w_gate.weight),
        id(fo.w_up.weight),
        id(fo.w_down.weight),
    }
    adam_decay_ids = {id(fo.w_comp_down.weight), id(fo.w_comp_up.weight), id(fo.w_lane_write.weight)}
    nodecay_ids = {id(fo.op_in_norm.weight), id(fo.w_comp_up.bias), id(fo.w_lane_write.bias)}
    for g in groups:
        for p in g["params"]:
            if g["use_muon"]:
                assert p.ndim in (2, 3)
            if p.ndim == 1:
                assert not g["use_muon"] and g["weight_decay"] == 0.0
            if id(p) in muon_ids:
                assert g["use_muon"] and math.isclose(g["lr_mult"], 0.7)
            if id(p) in adam_decay_ids:
                assert not g["use_muon"] and math.isclose(g["weight_decay"], 0.1)
            if id(p) in nodecay_ids:
                assert not g["use_muon"] and g["weight_decay"] == 0.0

    opt = MuonAdamW(groups, muon_lr=3e-3, adam_lr=4e-4)
    x = torch.randint(2, 64, (2, 10))
    y = torch.randint(2, 64, (2, 10))
    for step_idx in range(2):
        opt.zero_grad(set_to_none=True)
        model.reset_load_stats()
        logits, _, _ = model(x, cycles=4, track_load=True)
        F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, f"Missing grad on {name} at step {step_idx}"
            assert torch.isfinite(p.grad).all(), f"Nonfinite grad on {name} at step {step_idx}"
            if step_idx == 1 or name.startswith("fast_op."):
                assert p.grad.abs().sum().item() > 0.0, f"Zero grad on {name} at step {step_idx}"
        # Verify BOTH (u,v) rows and beta rows of w_comp_up received non-zero gradients on step 0!
        if step_idx == 0:
            per_g = fo.op_rank * (2 * fo.op_dim + 1)
            vec_d = 2 * fo.op_rank * fo.op_dim
            g_w = fo.w_comp_up.weight.grad.view(fo.n_op_groups, per_g, fo.op_comp_hidden)
            assert g_w[:, :vec_d, :].abs().sum().item() > 0.0
            assert g_w[:, vec_d:, :].abs().sum().item() > 0.0
        opt.step()
        model.update_load_balance_biases(0.05, zero_center=True)
    assert model.base.burrow_core.moe.load_balance_bias.mean().abs().item() < 1e-6


def test_asymmetric_prefill_cached_decode_and_doc_isolation():
    torch.manual_seed(7)
    model = Cuttlefish31Transformer(tiny()).eval()
    ids = torch.randint(2, 64, (1, 14))

    for cyc in (0, 2, 4, 8):
        with torch.no_grad():
            full = model(ids, cycles=cyc, intra_doc_mask=False)[0]
            kv = model.make_cache(batch_size=1, max_seq_len=32, dtype=torch.float32, device="cpu")
            assert model(ids[:, :-1], cycles=0, cache=kv, prefix_only=True)[0] is None
            last = model(ids[:, -1:], cycles=cyc, cache=kv)[0]
            torch.testing.assert_close(last, full[:, -1:], atol=1e-5, rtol=1e-5)

    gen = model.generate_asymmetric(ids[:, :8], max_new_tokens=4, cycles_answer=4, compare_options=None)
    assert gen.shape[0] == 1 and 1 <= gen.shape[1] <= 4
    with pytest.raises(ValueError, match="compare_options"):
        model.generate_asymmetric(ids[:, :8], max_new_tokens=1, cycles_answer=4, compare_options={"bad": True})

    # Packed-document isolation
    ids_pack = torch.randint(2, 64, (3, 24))
    ids_pack[0, 9] = 1
    ids_pack[1, 9:] = ids_pack[0, 9:]
    ids_pack[2, :16] = ids_pack[0, :16]
    with torch.no_grad():
        logits = model(ids_pack, cycles=4, intra_doc_mask=True)[0]
        torch.testing.assert_close(logits[0, 10:], logits[1, 10:], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(logits[0, :16], logits[2, :16], atol=1e-5, rtol=1e-5)


def test_checkpointing_gradient_load_parity_and_kill_switches():
    torch.manual_seed(11)
    ref = Cuttlefish31Transformer(tiny(grad_checkpoint_burrow=False, checkpoint_gear_b=False)).train()
    gb_ckp = Cuttlefish31Transformer(tiny(grad_checkpoint_burrow=False, checkpoint_gear_b=True)).train()
    full_ckp = Cuttlefish31Transformer(tiny(grad_checkpoint_burrow=True, checkpoint_gear_b=True)).train()
    gb_ckp.load_state_dict(ref.state_dict())
    full_ckp.load_state_dict(ref.state_dict())

    x = torch.randint(2, 64, (2, 10))
    y = torch.randint(2, 64, (2, 10))
    for m in (ref, gb_ckp, full_ckp):
        m.reset_load_stats()
        logits, _, _ = m(x, cycles=4, track_load=True)
        F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).backward()

    for (_, p1), (_, p2), (_, p3) in zip(
        ref.named_parameters(), gb_ckp.named_parameters(), full_ckp.named_parameters(), strict=True
    ):
        assert p1.grad is not None and p2.grad is not None and p3.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(p1.grad, p3.grad, atol=1e-5, rtol=1e-4)

    expected_loads = 4 * 2 * 10 * 2
    assert ref.base.burrow_core.moe._load_total.item() == expected_loads
    assert gb_ckp.base.burrow_core.moe._load_total.item() == expected_loads
    assert full_ckp.base.burrow_core.moe._load_total.item() == expected_loads

    ref.eval()
    with torch.no_grad():
        base_logits, _, diag = ref(x, cycles=6, return_diagnostics=True)
        assert diag is not None and diag["op_spec_norm_max"] <= 1.0 + 1e-5

        for kw in (
            {"op_mode": "diagonal"},
            {"op_mode": "freeze_c1"},
            {"op_mode": "no_square"},
            {"collapse_lanes": True},
        ):
            alt, _, _ = ref(x, cycles=6, **kw)
            assert alt is not None and torch.isfinite(alt).all()
            assert not torch.equal(alt, base_logits)
