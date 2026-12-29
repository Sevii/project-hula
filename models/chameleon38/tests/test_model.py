"""Architecture, Chebyshev weight-synthesis, invariance, cache parity, and kill-switch tests for Chameleon-38M."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from models.chameleon38 import (
    CHAMELEON38_EXACT_PARAMS,
    Chameleon38ModelConfig,
    Chameleon38Transformer,
)
from shared.muon import MuonAdamW


def tiny(**overrides) -> Chameleon38ModelConfig:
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
        "n_cheb_bases": 6,
        "d_ff_burrow": 128,
        "compare_rank": 8,
        "default_eval_cycles": 4,
        "max_train_cycles": 6,
        "ode_ref_depth": 4,
        "max_seq_len": 64,
    }
    base.update(overrides)
    return Chameleon38ModelConfig(**base)


def test_full_width_exact_param_count_kv_and_independent_sync():
    cfg = Chameleon38ModelConfig()
    assert cfg.expected_param_count() == CHAMELEON38_EXACT_PARAMS
    model = Chameleon38Transformer(cfg)
    assert model.count_parameters() == CHAMELEON38_EXACT_PARAMS

    cache = model.make_cache(batch_size=1, max_seq_len=2048, dtype=torch.bfloat16, device="cpu")
    assert cache.persistent_bytes() == 12 * 1024 * 1024

    # All 4 Sync blocks have distinct storage
    sync_ptrs = {blk.w_gate.weight.data_ptr() for blk in model.base.sync_core}
    assert len(sync_ptrs) == 4

    # 6 Chebyshev bases fit comfortably in RTX 5070 Ti 48 MiB L2 cache
    basis_mib = (
        6 * cfg.single_virtual_layer_params() * 2 / (1024**2)
    )
    assert abs(basis_mib - 36.375) < 0.01

    # Shared norms only (no signed Chebyshev mixing of RMSNorm weights)
    assert model.base.burrow_core.wq is None
    assert model.base.burrow_core.wo is None
    assert model.base.burrow_core.moe is None


def test_qr_orthogonality_equal_variance_and_chebyshev_coefficients():
    torch.manual_seed(0)
    cfg = tiny()
    model = Chameleon38Transformer(cfg)
    cb = model.cheb_burrow

    # Initial bases are mutually orthogonal with equal variance
    assert cb.ortho_loss().item() < 1e-10
    for k in range(cfg.n_cheb_bases):
        assert abs(cb.w_q_basis[k].std(unbiased=False).item() - cfg.init_std) < 1e-4
        assert abs(cb.w_down_basis[k].std(unbiased=False).item() - cfg.residual_init_std) < 1e-4

    # Unit-L2 coefficient norm => constant synthesized variance across every virtual depth tau
    coeffs = cb.coefficients(12, cheb_mode="normal")
    torch.testing.assert_close(coeffs.norm(dim=-1), torch.ones(12), atol=1e-5, rtol=1e-5)
    for l in range(12):
        wq, wo, wg, wu, wd = cb.synthesize_layer(coeffs[l], torch.float32)
        assert abs(wq.std(unbiased=False).item() - cfg.init_std) < 5e-4
        assert abs(wo.std(unbiased=False).item() - cfg.residual_init_std) < 5e-4
        assert abs(wg.std(unbiased=False).item() - cfg.init_std) < 5e-4
        assert abs(wu.std(unbiased=False).item() - cfg.init_std) < 5e-4
        assert abs(wd.std(unbiased=False).item() - cfg.residual_init_std) < 5e-4

    # freeze_tau_mid produces identical coefficients at every virtual layer
    c_mid = cb.coefficients(8, cheb_mode="freeze_tau_mid")
    for l in range(1, 8):
        torch.testing.assert_close(c_mid[l], c_mid[0], atol=0.0, rtol=0.0)

    # reverse_tau reverses the depth trajectory exactly
    c_norm = cb.coefficients(8, cheb_mode="normal")
    c_rev = cb.coefficients(8, cheb_mode="reverse_tau")
    torch.testing.assert_close(c_rev, c_norm.flip(0), atol=1e-6, rtol=1e-6)

    # basis0_only selects [1, 0, ..., 0]
    c_b0 = cb.coefficients(4, cheb_mode="basis0_only")
    expected_b0 = torch.zeros(4, cfg.n_cheb_bases)
    expected_b0[:, 0] = 1.0
    torch.testing.assert_close(c_b0, expected_b0)


def test_param_groups_single_coverage_muon_hygiene_and_step0_grads():
    torch.manual_seed(1729)
    model = Chameleon38Transformer(tiny()).train()
    groups = model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    seen = [id(p) for g in groups for p in g["params"]]
    expected = [id(p) for p in model.parameters()]
    assert len(seen) == len(set(seen)) == len(expected)

    mixer_ids = {id(model.cheb_burrow.a_cheb), id(model.cheb_burrow.g_cheb)}
    basis_ids = {
        id(model.cheb_burrow.w_q_basis),
        id(model.cheb_burrow.w_o_basis),
        id(model.cheb_burrow.w_gate_basis),
        id(model.cheb_burrow.w_up_basis),
        id(model.cheb_burrow.w_down_basis),
    }
    for g in groups:
        for p in g["params"]:
            if p.ndim == 1:
                assert not g["use_muon"] and g["weight_decay"] == 0.0
            if id(p) in mixer_ids:
                assert not g["use_muon"] and g["weight_decay"] == 0.0 and math.isclose(g["lr_mult"], 0.5)
            if id(p) in basis_ids:
                assert g["use_muon"] and p.ndim == 3 and math.isclose(g["lr_mult"], 0.7)

    opt = MuonAdamW(groups, muon_lr=3e-3, adam_lr=4e-4)
    x = torch.randint(2, 64, (2, 10))
    y = torch.randint(2, 64, (2, 10))
    for step_idx in range(2):
        opt.zero_grad(set_to_none=True)
        logits, _, _ = model(x, cycles=6)
        aux = model.auxiliary_loss()
        assert aux is not None
        (F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)) + aux).backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, f"Missing grad on {name} at step {step_idx}"
            assert torch.isfinite(p.grad).all(), f"Nonfinite grad on {name} at step {step_idx}"
            if step_idx == 1 or name.startswith("cheb_burrow."):
                assert p.grad.abs().sum().item() > 0.0, f"Zero grad on {name} at step {step_idx}"
        opt.step()


def test_asymmetric_prefill_cached_materialized_decode_and_doc_isolation():
    torch.manual_seed(7)
    model = Chameleon38Transformer(tiny()).eval()
    ids = torch.randint(2, 64, (1, 14))

    for cyc in (0, 2, 4, 8):
        with torch.no_grad():
            full = model(ids, cycles=cyc, intra_doc_mask=False, use_materialized=False)[0]
            full_mat = model(ids, cycles=cyc, intra_doc_mask=False, use_materialized=True)[0]
            torch.testing.assert_close(full_mat, full, atol=1e-5, rtol=1e-5)

            kv = model.make_cache(batch_size=1, max_seq_len=32, dtype=torch.float32, device="cpu")
            assert model(ids[:, :-1], cycles=0, cache=kv, prefix_only=True)[0] is None
            last = model(ids[:, -1:], cycles=cyc, cache=kv)[0]
            torch.testing.assert_close(last, full[:, -1:], atol=1e-5, rtol=1e-5)

    # In-place mutation auto-invalidates materialized cache
    with torch.no_grad():
        before = model(ids, cycles=4, intra_doc_mask=False, use_materialized=True)[0].clone()
        model.cheb_burrow.a_cheb.add_(0.2)
        after_mat = model(ids, cycles=4, intra_doc_mask=False, use_materialized=True)[0]
        after_dyn = model(ids, cycles=4, intra_doc_mask=False, use_materialized=False)[0]
        torch.testing.assert_close(after_mat, after_dyn, atol=1e-5, rtol=1e-5)
        assert not torch.equal(before, after_mat)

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


def test_checkpointing_gradient_parity_and_kill_switches():
    torch.manual_seed(11)
    ref = Chameleon38Transformer(tiny(grad_checkpoint_burrow=False)).train()
    ckp = Chameleon38Transformer(tiny(grad_checkpoint_burrow=True)).train()
    ckp.load_state_dict(ref.state_dict())

    x = torch.randint(2, 64, (2, 10))
    y = torch.randint(2, 64, (2, 10))
    for m in (ref, ckp):
        logits, _, _ = m(x, cycles=6)
        F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).backward()

    for (_, p1), (_, p2) in zip(ref.named_parameters(), ckp.named_parameters(), strict=True):
        assert p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-4)

    # Diagnostics and all causal kill-switches
    ref.eval()
    with torch.no_grad():
        base_logits, _, diag = ref(x, cycles=6, return_diagnostics=True)
        assert diag is not None
        assert diag["dt_scale"] == pytest.approx(4.0 / 6.0)
        assert diag["basis_down_mean_abs_cos"] < 1e-5
        assert diag["coeff_step_tv"] > 0.0
        assert len(diag["compare_by_cycle"]) == 6

        for kw in (
            {"cheb_mode": "freeze_tau_mid"},
            {"cheb_mode": "reverse_tau"},
            {"cheb_mode": "basis0_only"},
            {"ode_scale": False},
            {"gear": "skip"},
            {"gear": "flip_diff"},
            {"collapse_lanes": True},
        ):
            alt, _, _ = ref(x, cycles=6, **kw)
            assert alt is not None and torch.isfinite(alt).all()
            assert not torch.equal(alt, base_logits)

        # At L=6 with freeze_tau_mid, coeff_step_tv == 0 and start_end_cos == 1
        _, _, mid_diag = ref(x, cycles=6, cheb_mode="freeze_tau_mid", return_diagnostics=True)
        assert mid_diag is not None
        assert mid_diag["coeff_step_tv"] == pytest.approx(0.0, abs=1e-6)
        assert mid_diag["coeff_start_end_cos"] == pytest.approx(1.0, abs=1e-5)
