"""Architecture, deep-chamber shielding, occupancy writes, cache parity, and kill-switch tests for Nautilus-24M."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from models.nautilus24 import (
    NAUTILUS24_EXACT_PARAMS,
    Nautilus24ModelConfig,
    Nautilus24Transformer,
)
from shared.muon import MuonAdamW


def tiny(**overrides) -> Nautilus24ModelConfig:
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
        "n_shared_experts": 0,
        "d_expert": 32,
        "top_k": 3,
        "n_stacks": 2,
        "stack_depth": 8,
        "stack_ctrl_hidden": 16,
        "default_eval_cycles": 4,
        "max_train_cycles": 6,
        "max_seq_len": 64,
    }
    base.update(overrides)
    return Nautilus24ModelConfig(**base)


def test_full_width_exact_param_count_kv_and_no_mhc():
    cfg = Nautilus24ModelConfig()
    assert cfg.expected_param_count() == NAUTILUS24_EXACT_PARAMS
    model = Nautilus24Transformer(cfg)
    assert model.count_parameters() == NAUTILUS24_EXACT_PARAMS
    assert len(model.base.sync_core) == 1
    assert model.compare is None
    assert model.base.burrow_core.mhc is None
    assert model.base.burrow_core.p_lane is None
    assert model.base.burrow_core.anchor is None

    cache = model.make_cache(batch_size=1, max_seq_len=2048, dtype=torch.bfloat16, device="cpu")
    assert cache.persistent_bytes() == 12 * 1024 * 1024


def test_deep_chamber_shielding_occupancy_writes_and_tau_annealing():
    torch.manual_seed(0)
    model = Nautilus24Transformer(tiny()).eval()
    st = model.stacks

    with torch.no_grad():
        chambers = torch.randn(1, 4, 2, 8, 32)
        chambers[:, :, :, 5:, :] = 0.0
        alpha = torch.zeros(1, 4, 2, 8)
        alpha[..., 4] = 1.0
        occ = torch.zeros(1, 4, 2, 8)
        occ[..., :5] = 1.0

        top_f = st.read_top(chambers, alpha)
        u_moe = torch.randn(1, 4, 64)
        ch_n, al_n, occ_n, probs = st.update_stacks(chambers, alpha, occ, top_f, u_moe, stack_mode="normal")

        # Chambers 0..3 strictly untouched (zero Sinkhorn mixing or write blur!)
        torch.testing.assert_close(ch_n[:, :, :, :4, :], chambers[:, :, :, :4, :], rtol=0.0, atol=0.0)
        # Empty chamber 5 gets full-magnitude write (no p_push shrinkage)
        v_new = st.w_push_val(u_moe).view(1, 4, 2, 32)
        torch.testing.assert_close(ch_n[:, :, :, 5, :], v_new, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(al_n.sum(dim=-1), torch.ones(1, 4, 2), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(probs.sum(dim=-1), torch.ones(1, 4, 2), atol=1e-6, rtol=1e-6)
        assert occ_n.min().item() >= 0.0 and occ_n.max().item() <= 1.0

        # flat_register forces p_push == p_pop == 0 => depth remains strictly 0
        ch0, al0, oc0 = st.init_state(torch.randn(1, 4, 64))
        _, al_flat, _, probs_flat = st.update_stacks(
            ch0, al0, oc0, st.read_top(ch0, al0), u_moe, stack_mode="flat_register"
        )
        assert probs_flat[..., 0].max().item() < 1e-6 and probs_flat[..., 1].max().item() < 1e-6
        torch.testing.assert_close(al_flat[..., 0], torch.ones(1, 4, 2), atol=1e-6, rtol=1e-6)

        # max_depth_2 keeps all mass in chambers 0..1
        ch_d2, al_d2, oc_d2 = ch0, al0, oc0
        for _ in range(5):
            ch_d2, al_d2, oc_d2, _ = st.update_stacks(
                ch_d2, al_d2, oc_d2, st.read_top(ch_d2, al_d2), u_moe, stack_mode="max_depth_2"
            )
        assert al_d2[..., 2:].abs().max().item() == 0.0

    # Temperature annealing schedule persists in state_dict
    model.on_train_step_start(seen=400, total_tokens=1000, stable_end_tokens=800)
    assert model.stacks.op_tau.item() == pytest.approx(0.625, rel=1e-6)
    clone = Nautilus24Transformer(tiny())
    clone.load_state_dict(model.state_dict())
    assert clone.stacks.op_tau.item() == pytest.approx(0.625, rel=1e-6)


def test_param_groups_single_coverage_muon_hygiene_and_step0_grads():
    torch.manual_seed(1729)
    model = Nautilus24Transformer(tiny()).train()
    groups = model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    seen = [id(p) for g in groups for p in g["params"]]
    expected = [id(p) for p in model.parameters()]
    assert len(seen) == len(set(seen)) == len(expected)

    st = model.stacks
    ctrl_ids = {id(st.w_op_down.weight), id(st.w_op_up.weight)}
    nodecay_ids = {id(st.stack_id_bias), id(st.w_op_up.bias), id(st.top_anchor.w_up.bias)}
    for g in groups:
        for p in g["params"]:
            if g["use_muon"]:
                assert p.ndim in (2, 3)
            if p.ndim == 1:
                assert not g["use_muon"] and g["weight_decay"] == 0.0
            if id(p) in ctrl_ids:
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
            if step_idx == 1 or (name.startswith("stacks.") and "top_anchor.w_down" not in name):
                assert p.grad.abs().sum().item() > 0.0, f"Zero grad on {name} at step {step_idx}"
        opt.step()
        model.update_load_balance_biases(0.05, zero_center=True)
    assert model.base.burrow_core.moe.load_balance_bias.mean().abs().item() < 1e-6


def test_asymmetric_prefill_cached_decode_and_doc_isolation():
    torch.manual_seed(7)
    model = Nautilus24Transformer(tiny()).eval()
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
    ref = Nautilus24Transformer(tiny(grad_checkpoint_burrow=False)).train()
    ckp = Nautilus24Transformer(tiny(grad_checkpoint_burrow=True)).train()
    ckp.load_state_dict(ref.state_dict())

    x = torch.randint(2, 64, (2, 10))
    y = torch.randint(2, 64, (2, 10))
    for m in (ref, ckp):
        m.reset_load_stats()
        logits, _, _ = m(x, cycles=4, track_load=True)
        F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).backward()

    for (_, p1), (_, p2) in zip(ref.named_parameters(), ckp.named_parameters(), strict=True):
        assert p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-4)

    expected_loads = 4 * 2 * 10 * 3
    assert ref.base.burrow_core.moe._load_total.item() == expected_loads
    assert ckp.base.burrow_core.moe._load_total.item() == expected_loads

    ref.eval()
    with torch.no_grad():
        base_logits, _, diag = ref(x, cycles=6, return_diagnostics=True)
        assert diag is not None
        assert diag["stack_mean_depth"] > 0.0
        assert sum(diag[k] for k in ("op_prob_push", "op_prob_pop", "op_prob_replace", "op_prob_noop")) == pytest.approx(
            1.0, abs=1e-4
        )

        for kw in (
            {"stack_mode": "flat_register"},
            {"stack_mode": "fifo_corrupt"},
            {"stack_mode": "max_depth_2"},
            {"ste_ops": True},
        ):
            alt, _, _ = ref(x, cycles=6, **kw)
            assert alt is not None and torch.isfinite(alt).all()
            assert not torch.equal(alt, base_logits)
