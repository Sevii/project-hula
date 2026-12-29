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
from shared.kernels.registry import KernelConfig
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


def test_inference_mode_cache_and_parameter_replacement_invalidation():
    torch.manual_seed(23)
    src = Chameleon38Transformer(tiny()).eval()
    alt = Chameleon38Transformer(tiny()).eval()
    ids = torch.randint(2, 64, (1, 12))

    with torch.no_grad():
        ref_logits = src(ids, cycles=4, intra_doc_mask=False, use_materialized=False)[0]
        alt_logits = alt(ids, cycles=4, intra_doc_mask=False, use_materialized=False)[0]

    # Loading & running cached materialized decode inside torch.inference_mode() must succeed
    with torch.inference_mode():
        inf_model = Chameleon38Transformer(tiny()).eval()
        inf_model.load_state_dict(src.state_dict())
        assert inf_model.cheb_burrow.w_q_basis.is_inference()

        inf_mat = inf_model(ids, cycles=4, intra_doc_mask=False, use_materialized=True)[0]
        torch.testing.assert_close(inf_mat, ref_logits, atol=1e-5, rtol=1e-5)

        kv = inf_model.make_cache(batch_size=1, max_seq_len=32, dtype=torch.float32, device="cpu")
        inf_model(ids[:, :-1], cycles=0, cache=kv, prefix_only=True)
        inf_cached = inf_model(ids[:, -1:], cycles=4, cache=kv)[0]
        torch.testing.assert_close(inf_cached, ref_logits[:, -1:], atol=1e-5, rtol=1e-5)

        # load_state_dict(assign=True) inside inference_mode must clear cached materialized weights
        inf_model.load_state_dict(alt.state_dict(), assign=True)
        inf_after_assign = inf_model(ids, cycles=4, intra_doc_mask=False, use_materialized=True)[0]
        torch.testing.assert_close(inf_after_assign, alt_logits, atol=1e-5, rtol=1e-5)

    # load_state_dict(assign=True) and direct parameter replacement outside inference_mode
    with torch.no_grad():
        _ = src(ids, cycles=4, intra_doc_mask=False, use_materialized=True)[0]
        src.load_state_dict(alt.state_dict(), assign=True)
        after_assign = src(ids, cycles=4, intra_doc_mask=False, use_materialized=True)[0]
        torch.testing.assert_close(after_assign, alt_logits, atol=1e-5, rtol=1e-5)

        src.cheb_burrow.a_cheb = torch.nn.Parameter(src.cheb_burrow.a_cheb.detach() * 2.0 + 0.1)
        dyn_replaced = src(ids, cycles=4, intra_doc_mask=False, use_materialized=False)[0]
        mat_replaced = src(ids, cycles=4, intra_doc_mask=False, use_materialized=True)[0]
        torch.testing.assert_close(mat_replaced, dyn_replaced, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("cycles", "grad_ckpt"),
    [(6, False), (9, False), (12, False), (12, True)],
)
def test_single_bf16_basis_bank_retained_across_virtual_layers(cycles: int, grad_ckpt: bool):
    torch.manual_seed(31)
    model = Chameleon38Transformer(tiny(grad_checkpoint_burrow=grad_ckpt)).train()
    x = torch.randint(2, 64, (2, 8))

    basis_params = (
        model.cheb_burrow.w_q_basis,
        model.cheb_burrow.w_o_basis,
        model.cheb_burrow.w_gate_basis,
        model.cheb_burrow.w_up_basis,
        model.cheb_burrow.w_down_basis,
    )
    basis_sizes = {p.numel() * 2 for p in basis_params}
    expected_bytes = sum(p.numel() * 2 for p in basis_params)
    retained_bf16_storages: dict[int, int] = {}

    def _pack(t: torch.Tensor):
        nbytes = t.untyped_storage().nbytes()
        if t.dtype == torch.bfloat16 and nbytes in basis_sizes:
            retained_bf16_storages[t.untyped_storage().data_ptr()] = nbytes
        return t

    with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits, _, _ = model(x, cycles=cycles)
        assert len(retained_bf16_storages) == 5
        assert sum(retained_bf16_storages.values()) == expected_bytes
        logits.float().sum().backward()

    for p in (*basis_params, model.cheb_burrow.a_cheb, model.cheb_burrow.g_cheb):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0.0


def test_autocast_safe_coefficients_and_explicit_fp32_materialization():
    torch.manual_seed(37)
    model = Chameleon38Transformer(tiny()).eval()
    ids = torch.randint(2, 64, (1, 10))

    with torch.no_grad():
        ref_coeffs = model.cheb_burrow.coefficients(6)
        ref_logits = model(ids, cycles=6, intra_doc_mask=False, use_materialized=False)[0]

        with torch.autocast("cpu", dtype=torch.bfloat16):
            ac_coeffs = model.cheb_burrow.coefficients(6)
            assert ac_coeffs.dtype == torch.float32
            torch.testing.assert_close(ac_coeffs, ref_coeffs, atol=0.0, rtol=0.0)

            fp32_layers = model.materialize_for_depth(6, dtype=torch.float32)
            assert len(fp32_layers) == 6
            assert all(w.dtype == torch.float32 for layer in fp32_layers for w in layer)

        # Subsequent FP32 forward hitting the cached FP32 materialization must succeed and match ref
        cached_fp32 = model(ids, cycles=6, intra_doc_mask=False, use_materialized=True)[0]
        assert cached_fp32.dtype == torch.float32
        torch.testing.assert_close(cached_fp32, ref_logits, atol=1e-5, rtol=1e-5)


def test_complete_ode_scaling_and_zero_step_identity(monkeypatch):
    torch.manual_seed(41)
    model = Chameleon38Transformer(tiny()).eval()
    b, t = 2, 10
    d = model.cfg.d_model
    lanes = torch.randn(b, t, model.cfg.k_lanes, d)
    h_sync = torch.randn(b, t, d)
    k_mem = torch.randn(b, model.cfg.n_kv_heads, t, model.cfg.head_dim)
    v_mem = torch.randn(b, model.cfg.n_kv_heads, t, model.cfg.head_dim)
    cos = model.base.rope_cos[:, :, :t, :]
    sin = model.base.rope_sin[:, :, :t, :]

    common = dict(
        rmsnorm_backend="torch",
        swiglu_backend="torch",
        sinkhorn_backend="torch",
        mhc_scatter_backend="torch",
        mhc_mix_backend="torch",
        block_mask=None,
        dense_mask=None,
        is_cached=False,
        start_pos=0,
        collapse_lanes=False,
    )

    with torch.no_grad():
        c0 = model.cheb_burrow.coefficients(4)[0]
        wq, wo, wg, wu, wd = model.cheb_burrow.synthesize_layer(c0, torch.float32)

        # Check both full weights and zeroed synthesized projections (isolating mHC mixing + Sync anchor)
        for weights in (
            (wq, wo, wg, wu, wd),
            tuple(torch.zeros_like(w) for w in (wq, wo, wg, wu, wd)),
        ):
            w_kw = dict(w_q=weights[0], w_o=weights[1], w_gate=weights[2], w_up=weights[3], w_down=weights[4])
            out_0 = model._virtual_gear_a_step(lanes, h_sync, k_mem, v_mem, cos, sin, dt_scale=0.0, **w_kw, **common)
            out_half = model._virtual_gear_a_step(lanes, h_sync, k_mem, v_mem, cos, sin, dt_scale=0.5, **w_kw, **common)
            out_1 = model._virtual_gear_a_step(lanes, h_sync, k_mem, v_mem, cos, sin, dt_scale=1.0, **w_kw, **common)

            assert torch.equal(out_0, lanes)
            delta_1 = (out_1 - lanes).norm().item()
            delta_half = (out_half - lanes).norm().item()
            assert delta_1 > 0.0
            assert delta_half == pytest.approx(0.5 * delta_1, rel=1e-5, abs=1e-6)
            torch.testing.assert_close(out_half - lanes, 0.5 * (out_1 - lanes), atol=1e-6, rtol=1e-5)

        # Full forward with dt_scale=0.0 must equal cycles=0 (exact identity across Gear A + Gear B)
        ids = torch.randint(2, 64, (1, 10))
        out_c0 = model(ids, cycles=0, intra_doc_mask=False)[0]
        monkeypatch.setattr(model.cfg, "ode_dt_scale", lambda depth, ode_scale=None: 0.0)
        out_dt0 = model(ids, cycles=6, intra_doc_mask=False)[0]
        torch.testing.assert_close(out_dt0, out_c0, atol=0.0, rtol=0.0)


def test_ortho_loss_pairwise_sum_and_reference_ce_backend():
    torch.manual_seed(43)
    cfg = tiny(n_cheb_bases=6, ortho_reg_coeff=1e-3)
    model = Chameleon38Transformer(cfg).eval()
    cb = model.cheb_burrow

    # Identical bases => all K*(K-1)/2 = 15 pairwise squared cosines equal 1.0 => sum == 15.0
    with torch.no_grad():
        cb.w_down_basis.copy_(cb.w_down_basis[0:1].expand_as(cb.w_down_basis))
    assert cb.ortho_loss().item() == pytest.approx(15.0, rel=1e-5)
    aux = model.auxiliary_loss()
    assert aux is not None and aux.item() == pytest.approx(15.0 * cfg.ortho_reg_coeff, rel=1e-5)

    # Reference cross_entropy backend must accept targets without TypeError and match torch backend
    torch_model = Chameleon38Transformer(cfg, KernelConfig(default="torch")).eval()
    ref_model = Chameleon38Transformer(cfg, KernelConfig(default="ref")).eval()
    ref_model.load_state_dict(torch_model.state_dict())
    x = torch.randint(2, 64, (2, 10))
    y = torch.randint(2, 64, (2, 10))
    with torch.no_grad():
        t_logits, t_loss, _ = torch_model(x, targets=y, cycles=4)
        r_logits, r_loss, _ = ref_model(x, targets=y, cycles=4)
    assert t_loss is not None and r_loss is not None
    torch.testing.assert_close(r_logits, t_logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(r_loss, t_loss, atol=1e-5, rtol=1e-5)
