"""Architecture, Kuramoto trig identity, unitarity, NoPE binding, BF16 autocast & kill-switch tests for Firefly-27M."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from models.firefly27 import (
    FIREFLY27_EXACT_PARAMS,
    Firefly27ModelConfig,
    Firefly27Transformer,
    apply_nope_phase_rotation,
)
from shared.muon import MuonAdamW


def tiny(**overrides) -> Firefly27ModelConfig:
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
        "kuramoto_rank": 8,
        "d_ff_phase": 96,
        "default_eval_cycles": 4,
        "max_train_cycles": 6,
        "max_seq_len": 64,
    }
    base.update(overrides)
    return Firefly27ModelConfig(**base)


def test_full_width_exact_param_count_kv_depth_triple_and_donor_structure():
    cfg = Firefly27ModelConfig()
    assert cfg.expected_param_count() == FIREFLY27_EXACT_PARAMS
    assert cfg.depth_triple == (6, 9, 12)
    model = Firefly27Transformer(cfg)
    assert model.count_parameters() == FIREFLY27_EXACT_PARAMS
    assert len(model.base.sync_core) == 1
    assert model.compare is None
    assert model.base.burrow_core.mhc is not None
    assert model.base.burrow_core.p_lane is not None

    cache = model.make_cache(batch_size=1, max_seq_len=2048, dtype=torch.bfloat16, device="cpu")
    assert cache.persistent_bytes() == 12 * 1024 * 1024


def test_kuramoto_trig_identity_unitarity_nope_binding_and_order_param():
    torch.manual_seed(0)
    model = Firefly27Transformer(tiny()).eval()
    kr = model.kuramoto

    with torch.no_grad():
        lanes = torch.randn(2, 3, 4, 64)
        theta = torch.empty(2, 3, 4, 32).uniform_(-math.pi, math.pi)
        lanes_next, theta_next, d_theta = kr.step(
            lanes, theta, cycle_idx=0, phase_mode="normal", swiglu_backend="torch"
        )
        assert lanes_next.shape == lanes.shape
        assert theta_next.dtype == torch.float32
        assert theta_next.min().item() >= -math.pi - 1e-6 and theta_next.max().item() <= math.pi + 1e-6

        # Exact rank-R trigonometric Kuramoto identity vs O((K*n_osc)^2) pairwise sum
        u_lane = lanes.float() * torch.rsqrt(lanes.float().pow(2).mean(dim=-1, keepdim=True) + kr.eps)
        omega_ref = 0.5 * torch.tanh(kr.w_omega(u_lane) + kr.b_omega.view(1, 1, 4, 32))
        w_ij = kr.a_osc @ kr.b_osc.T
        brute = torch.zeros_like(theta)
        for k_idx in range(4):
            for l_idx in range(4):
                sin_diff = torch.sin(theta[:, :, l_idx, :].unsqueeze(-2) - theta[:, :, k_idx, :].unsqueeze(-1))
                brute[:, :, k_idx, :] += kr.g_lane[l_idx, k_idx] * (sin_diff * w_ij).sum(dim=-1)
        d_theta_ref = omega_ref + brute / math.sqrt(float(kr.kuramoto_rank))
        torch.testing.assert_close(d_theta, d_theta_ref, atol=1e-5, rtol=1e-5)

        # Uncoupled mode zeroes coupling so d_theta == omega_ref exactly
        _, _, d_theta_unc = kr.step(lanes, theta, cycle_idx=0, phase_mode="uncoupled", swiglu_backend="torch")
        torch.testing.assert_close(d_theta_unc, omega_ref, atol=1e-6, rtol=1e-6)

        # Strictly unitary 2x2 lane rotation preserves L2 norm identically
        l_rot = kr.unitary_rotate_lanes(lanes, d_theta)
        torch.testing.assert_close(l_rot.norm(dim=-1), lanes.float().norm(dim=-1), atol=1e-5, rtol=1e-5)

        # NoPE phase rotation leaves RoPE slice untouched, preserves NoPE norm, and implements cos(phi_q - phi_k)
        q_raw = torch.randn(1, 4, 5, 16)
        k_raw = torch.randn(1, 4, 5, 16)
        phi = torch.randn(1, 4, 5, 4)
        q_rot = apply_nope_phase_rotation(q_raw, phi, rotary_dim=8)
        k_rot = apply_nope_phase_rotation(k_raw, phi, rotary_dim=8)
        torch.testing.assert_close(q_rot[..., :8], q_raw[..., :8], rtol=0.0, atol=0.0)
        torch.testing.assert_close(q_rot[..., 8:].norm(dim=-1), q_raw[..., 8:].norm(dim=-1), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            (q_rot[..., 8:] * k_rot[..., 8:]).sum(dim=-1),
            (q_raw[..., 8:] * k_raw[..., 8:]).sum(dim=-1),
            atol=1e-5,
            rtol=1e-5,
        )

        # Order parameter R_sync_coh boundaries
        r_sync_1, r_lane_1 = kr.order_parameters(torch.full((1, 2, 4, 32), 1.1))
        torch.testing.assert_close(r_sync_1, torch.ones(1, 2), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(r_lane_1, torch.ones(1, 2), atol=1e-6, rtol=1e-6)
        uniform_angles = torch.linspace(-math.pi, math.pi, 33)[:-1].view(1, 1, 1, 32).expand(1, 2, 4, 32)
        r_sync_0, _ = kr.order_parameters(uniform_angles)
        assert r_sync_0.max().item() < 1e-5


def test_explicit_gear_a_to_kuramoto_ordering_and_ood_depth_stability(monkeypatch):
    torch.manual_seed(9)
    model = Firefly27Transformer(tiny()).eval()
    order: list[str] = []
    orig_a = model._gear_a_step
    orig_b = model._gear_b_step

    def spy_a(*args, **kwargs):
        order.append("A")
        return orig_a(*args, **kwargs)

    def spy_b(*args, **kwargs):
        order.append("B")
        return orig_b(*args, **kwargs)

    monkeypatch.setattr(model, "_gear_a_step", spy_a)
    monkeypatch.setattr(model, "_gear_b_step", spy_b)

    x = torch.randint(2, 64, (1, 10))
    with torch.no_grad():
        logits, _, diag = model(x, cycles=4, return_diagnostics=True, intra_doc_mask=False)
    assert order == ["A", "B", "A", "B", "A", "B", "A", "B"]
    assert logits is not None and torch.isfinite(logits).all()
    assert diag is not None and 0.0 <= diag["r_sync_coh"] <= 1.0

    # OOD depth stretch out to C=24 stays finite and well-scaled
    monkeypatch.setattr(model, "_gear_a_step", orig_a)
    monkeypatch.setattr(model, "_gear_b_step", orig_b)
    with torch.no_grad():
        ood, _, ood_diag = model(x, cycles=24, return_diagnostics=True, intra_doc_mask=False)
    assert ood is not None and torch.isfinite(ood).all()
    assert ood_diag is not None and 0.0 <= ood_diag["r_sync_coh"] <= 1.0


def test_bf16_autocast_forward_backward_and_single_token_cache_bypass(monkeypatch):
    torch.manual_seed(5)
    model = Firefly27Transformer(tiny()).train()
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
    model = Firefly27Transformer(tiny()).eval()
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
        assert "r_sync_coh" in d1 and "kuramoto_cross_lane_coh" in d1
        for key, val1 in d1.items():
            if isinstance(val1, float):
                assert val1 == pytest.approx(d2[key], rel=1e-5, abs=1e-6), f"{key} changed under masked suffix"
            else:
                assert val1 == d2[key]


def test_param_groups_single_coverage_muon_hygiene_and_step0_grads():
    torch.manual_seed(1729)
    model = Firefly27Transformer(tiny()).train()
    groups = model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    seen = [id(p) for g in groups for p in g["params"]]
    expected = [id(p) for p in model.parameters()]
    assert len(seen) == len(set(seen)) == len(expected)

    kr = model.kuramoto
    muon_ids = {id(kr.w_gate.weight), id(kr.w_up.weight), id(kr.w_down.weight)}
    adam_decay_ids = {
        id(kr.w_theta0.weight),
        id(kr.w_k_phase.weight),
        id(kr.w_q_phase.weight),
        id(kr.w_omega.weight),
        id(kr.a_osc),
        id(kr.b_osc),
    }
    nodecay_ids = {id(kr.b_omega), id(kr.g_lane)}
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
            if step_idx == 1 or name.startswith("kuramoto."):
                assert p.grad.abs().sum().item() > 0.0, f"Zero grad on {name} at step {step_idx}"
        opt.step()
        model.update_load_balance_biases(0.05, zero_center=True)
    assert model.base.burrow_core.moe.load_balance_bias.mean().abs().item() < 1e-6


def test_asymmetric_prefill_cached_decode_and_doc_isolation():
    torch.manual_seed(7)
    model = Firefly27Transformer(tiny()).eval()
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
    ref = Firefly27Transformer(tiny(grad_checkpoint_burrow=False)).train()
    ckp = Firefly27Transformer(tiny(grad_checkpoint_burrow=True)).train()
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

    expected_loads = 4 * 2 * 10 * 2
    assert ref.base.burrow_core.moe._load_total.item() == expected_loads
    assert ckp.base.burrow_core.moe._load_total.item() == expected_loads

    ref.eval()
    with torch.no_grad():
        base_logits, _, diag = ref(x, cycles=6, return_diagnostics=True)
        assert diag is not None and 0.0 <= diag["r_sync_coh"] <= 1.0

        for kw in (
            {"phase_mode": "zero_nope_phase"},
            {"phase_mode": "uncoupled"},
            {"phase_mode": "scramble_theta"},
            {"collapse_lanes": True},
        ):
            alt, _, _ = ref(x, cycles=6, **kw)
            assert alt is not None and torch.isfinite(alt).all()
            assert not torch.equal(alt, base_logits)

        # scramble_theta is deterministic across repeated calls
        s1, _, _ = ref(x, cycles=6, phase_mode="scramble_theta")
        s2, _, _ = ref(x, cycles=6, phase_mode="scramble_theta")
        torch.testing.assert_close(s1, s2, rtol=0.0, atol=0.0)
