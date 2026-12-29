"""Architecture, FiLM mode, invariance, cache parity, and intervention tests for Kestrel-50M."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from models.kestrel25.kernels.reference import (
    MODE_COUPLED_MULT,
    MODE_DECOUPLED_ADD,
    MODE_DECOUPLED_MULT,
    MODE_DISABLE,
    MODE_NORMAL,
    MODE_UNIFORM_MULT,
    MODE_UNIFORM_P,
    film_swiglu_ref,
)
from models.kestrel50 import (
    KESTREL50_EXACT_PARAMS,
    Kestrel50ModelConfig,
    Kestrel50Transformer,
)
from models.mantis_prime.config import MantisPrimeModelConfig
from models.mantis_raptor.config import MantisRaptorModelConfig


def tiny(**overrides) -> Kestrel50ModelConfig:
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
        "n_compare_experts": 8,
        "d_expert": 32,
        "top_k": 4,
        "d_ff_burrow": 64,
        "d_ff_compare": 64,
        "group_size": 16,
        "compare_rank": 8,
        "default_eval_cycles": 4,
        "max_train_cycles": 6,
        "max_seq_len": 64,
    }
    base.update(overrides)
    return Kestrel50ModelConfig(**base)


def test_full_width_exact_param_count_kv_and_flops():
    cfg = Kestrel50ModelConfig()
    assert cfg.expected_param_count() == KESTREL50_EXACT_PARAMS
    model = Kestrel50Transformer(cfg)
    assert model.count_parameters() == KESTREL50_EXACT_PARAMS

    cache = model.make_cache(batch_size=1, max_seq_len=2048, dtype=torch.bfloat16, device="cpu")
    assert cache.persistent_bytes() == 12 * 1024 * 1024

    # Verify all 4 Sync blocks are independent storage
    sync_ptrs = {blk.w_gate.weight.data_ptr() for blk in model.base.sync_core}
    assert len(sync_ptrs) == 4

    # Verify MFLOPs vs Prime and Raptor at C=9
    prime_c9 = MantisPrimeModelConfig().training_flops_per_token(2048, 9) / 1e6
    raptor_c9 = MantisRaptorModelConfig().training_flops_per_token(2048, 9) / 1e6
    k50_c9 = cfg.training_flops_per_token(2048, 9) / 1e6
    k50_ref_c9 = Kestrel50ModelConfig(mid_refresh=True).training_flops_per_token(2048, 9) / 1e6
    assert abs(k50_c9 - 370.83) < 0.05
    assert abs(k50_ref_c9 - 390.10) < 0.05
    assert k50_c9 < prime_c9 < raptor_c9
    assert k50_ref_c9 < raptor_c9


def test_param_groups_single_coverage_and_hygiene():
    model = Kestrel50Transformer(tiny())
    groups = model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    seen = [id(p) for g in groups for p in g["params"]]
    expected = [id(p) for p in model.parameters()]
    assert len(seen) == len(set(seen)) == len(expected)

    gain_ids = {
        id(model.gear_a_film.gain_shift),
        id(model.gear_a_film.gain_scale),
        id(model.compare.film.gain_shift),
        id(model.compare.film.gain_scale),
    }
    router_ids = {id(model.gear_a_film.router.weight), id(model.compare.film.router.weight)}
    for g in groups:
        for p in g["params"]:
            if id(p) in gain_ids:
                assert not g["use_muon"] and g["weight_decay"] == 0.0
            if id(p) in router_ids:
                assert not g["use_muon"] and g["weight_decay"] == 0.1


@pytest.mark.parametrize(
    "mode_id",
    [
        MODE_NORMAL,
        MODE_UNIFORM_P,
        MODE_DISABLE,
        MODE_DECOUPLED_ADD,
        MODE_DECOUPLED_MULT,
        MODE_UNIFORM_MULT,
        MODE_COUPLED_MULT,
    ],
)
def test_film_swiglu_all_modes_finite_and_differentiable(mode_id: int):
    torch.manual_seed(0)
    gate = torch.randn(4, 32, requires_grad=True)
    up = torch.randn(4, 32, requires_grad=True)
    codes = torch.randn(4, 4, 2, 16).tanh().detach().requires_grad_(True)
    s_prior = torch.randn(4, 4, requires_grad=True)
    gs = torch.full((2,), 0.15, requires_grad=True)
    gc = torch.full((2,), 0.12, requires_grad=True)

    out = film_swiglu_ref(gate, up, codes, s_prior, gs, gc, mode_id=mode_id)
    assert out.shape == gate.shape and torch.isfinite(out).all()
    out.square().mean().backward()
    assert gate.grad is not None and torch.isfinite(gate.grad).all()
    assert up.grad is not None and torch.isfinite(up.grad).all()
    if mode_id != MODE_DISABLE:
        assert codes.grad is not None and codes.grad.abs().sum() > 0
        assert gs.grad is not None and gs.grad.abs().sum() > 0
        assert gc.grad is not None and gc.grad.abs().sum() > 0


def test_gear_b_zero_difference_invariant_and_decoupled_gradcheck():
    torch.manual_seed(42)
    model = Kestrel50Transformer(tiny()).eval()
    lanes = torch.randn(2, 6, 4, 64)
    same = lanes[:, :, :1, :].expand_as(lanes).contiguous()

    with torch.no_grad():
        diff, ctx, write, _ = model.compare.prep(same)
        assert diff.abs().max().item() < 1e-5
        codes_b, s_prior_b, _ = model.compare.film.prepare(diff, ctx, torch.cat((ctx, diff), dim=-1))
        upd_b, _, _ = model.compare.film.step(diff, ctx, codes_b, s_prior_b)
        out_same, _ = model.compare.writeback(same, upd_b, write)
        torch.testing.assert_close(out_same, same, rtol=0.0, atol=1e-7)
        # Exact zero diff (zero_diff mode) => bit-exact zero update
        diff0, ctx0, _write0, _ = model.compare.prep(lanes, mode="zero_diff")
        codes0, sp0, _ = model.compare.film.prepare(diff0, ctx0, torch.cat((ctx0, diff0), dim=-1))
        upd0, _, _ = model.compare.film.step(diff0, ctx0, codes0, sp0)
        assert upd0.abs().max().item() == 0.0

    # Zero-difference invariant also holds directly in film_swiglu_ref for all mult modes
    zeros = torch.zeros(4, 32)
    up = torch.randn(4, 32)
    codes = torch.randn(4, 4, 2, 16).tanh()
    s_prior = torch.randn(4, 4)
    gs = torch.full((2,), 0.8)
    gc = torch.full((2,), 0.8)
    for m_id in (MODE_DECOUPLED_MULT, MODE_UNIFORM_MULT, MODE_COUPLED_MULT):
        y = film_swiglu_ref(zeros, up, codes, s_prior, gs, gc, mode_id=m_id)
        assert y.abs().max().item() == 0.0


def test_asymmetric_prefill_cached_decode_and_document_isolation():
    torch.manual_seed(7)
    for mid_refresh in (False, True):
        model = Kestrel50Transformer(tiny(mid_refresh=mid_refresh)).eval()
        ids = torch.randint(2, 64, (1, 14))
        for cyc in (0, 2, 4):
            full = model(ids, cycles=cyc, intra_doc_mask=False)[0]
            kv = model.make_cache(batch_size=1, max_seq_len=32, dtype=torch.float32, device="cpu")
            assert model(ids[:, :-1], cycles=0, cache=kv, prefix_only=True)[0] is None
            last = model(ids[:, -1:], cycles=cyc, cache=kv)[0]
            torch.testing.assert_close(last, full[:, -1:], atol=1e-5, rtol=1e-5)

        gen = model.generate_asymmetric(ids[:, :8], max_new_tokens=4, cycles_answer=4, compare_options=None)
        assert gen.shape[0] == 1 and 1 <= gen.shape[1] <= 4
        assert model(ids[:, :8], cycles=4, compare_options=None)[0] is not None
        with pytest.raises(ValueError, match="compare_options"):
            model.generate_asymmetric(ids[:, :8], max_new_tokens=1, cycles_answer=4, compare_options={"unsupported": True})

    # Packed-document isolation
    model = Kestrel50Transformer(tiny()).eval()
    ids = torch.randint(2, 64, (3, 24))
    ids[0, 9] = 1
    ids[1, 9:] = ids[0, 9:]
    ids[2, :16] = ids[0, :16]
    logits = model(ids, cycles=4, intra_doc_mask=True)[0]
    torch.testing.assert_close(logits[0, 10:], logits[1, 10:], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(logits[0, :16], logits[2, :16], atol=1e-5, rtol=1e-5)


def test_checkpointing_gradient_and_load_count_parity():
    torch.manual_seed(11)
    for mid_refresh in (False, True):
        ref = Kestrel50Transformer(tiny(grad_checkpoint_burrow=False, mid_refresh=mid_refresh)).train()
        ckp = Kestrel50Transformer(tiny(grad_checkpoint_burrow=True, mid_refresh=mid_refresh)).train()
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

        expected_assignments = (2 if mid_refresh else 1) * 2 * 10 * 4
        assert ref.gear_a_film._load_total.item() == ckp.gear_a_film._load_total.item() == expected_assignments
        assert ref.compare.film._load_total.item() == ckp.compare.film._load_total.item() == expected_assignments


def test_zero_centered_load_balance_and_causal_interventions():
    torch.manual_seed(99)
    model = Kestrel50Transformer(tiny(mid_refresh=True)).eval()
    x = torch.randint(2, 64, (2, 8))

    # Zero-centered load balance keeps bias mean near zero
    model.reset_load_stats()
    model(x, cycles=4, track_load=True)
    stats = model.update_load_balance_biases(0.05, zero_center=True)
    assert stats["a_load_entropy"] > 0 and stats["b_load_entropy"] > 0
    assert model.gear_a_film.balance_bias.mean().abs().item() < 1e-6
    assert model.compare.film.balance_bias.mean().abs().item() < 1e-6

    # All causal switches run cleanly and produce distinct outputs
    base_logits, _, diag = model(x, cycles=4, return_diagnostics=True)
    assert diag is not None and len(diag["compare_by_cycle"]) == 4
    assert len(diag["a_switch_rates"]) == 1 and len(diag["b_switch_rates"]) == 1
    assert diag["a_p_gu_abs_diff"] > 0 and diag["b_p_gu_abs_diff"] > 0

    for kw in (
        {"gear": "skip"},
        {"gear": "flip_diff"},
        {"collapse_lanes": True},
        {"disable_conditioning_a": True},
        {"disable_conditioning_b": True},
        {"freeze_p_a": True},
        {"freeze_p_b": True},
        {"uniform_p_a": True},
        {"uniform_p_b": True},
    ):
        alt, _, _ = model(x, cycles=4, **kw)
        assert alt is not None and torch.isfinite(alt).all()
        assert not torch.equal(alt, base_logits)

    # Zero gains in Gear B matches disable_conditioning_b identically
    with torch.no_grad():
        model.compare.film.gain_shift.zero_()
        model.compare.film.gain_scale.zero_()
        normal = model(x, cycles=4)[0]
        disabled = model(x, cycles=4, disable_conditioning_b=True)[0]
        torch.testing.assert_close(normal, disabled, atol=1e-5, rtol=1e-5)


def test_kestrel50_routing_bias_snapshot_and_fp32_recovery_experts():
    from shared.posttrain.sft import (
        _assert_load_balance_unchanged,
        _snapshot_load_balance_buffers,
    )

    torch.manual_seed(123)
    model = Kestrel50Transformer(tiny()).train()

    # Frozen-routing verification must capture BOTH Kestrel-50M specialist banks
    snap = _snapshot_load_balance_buffers(model)
    assert set(snap) == {"gear_a_film.balance_bias", "compare.film.balance_bias"}
    _assert_load_balance_unchanged(model, snap)

    for bank_name, bank in (
        ("gear_a_film.balance_bias", model.gear_a_film),
        ("compare.film.balance_bias", model.compare.film),
    ):
        with torch.no_grad():
            bank.balance_bias[0] += 0.25
        with pytest.raises(RuntimeError, match=bank_name):
            _assert_load_balance_unchanged(model, snap)
        with torch.no_grad():
            bank.balance_bias.copy_(snap[bank_name])

    # Sorted FP32 dense expert fallback matches explicit gather in FP32 (outputs + grads)
    for bank in (model.gear_a_film, model.compare.film):
        b, t, d = 2, 6, bank.d_model
        g = torch.randn(b, t, d, requires_grad=True)
        u = g if not bank.dual_input else torch.randn(b, t, d, requires_grad=True)
        r = torch.randn(b, t, 2 * d)

        codes_ref, _, idx = bank.prepare(g, u, r)
        loss_ref = codes_ref.square().mean()
        grad_inputs = (g, bank.expert_w_gate, bank.expert_w_up, bank.expert_w_down) + (
            (u,) if bank.dual_input else ()
        )
        grads_ref = torch.autograd.grad(loss_ref, grad_inputs, retain_graph=False)

        n_tok = b * t
        k = bank.top_k
        g_flat = g.reshape(n_tok, d)
        u_flat = g_flat if not bank.dual_input else u.reshape(n_tok, d)
        flat_idx = idx.reshape(-1)
        flat_tok = torch.arange(n_tok).repeat_interleave(k)
        order = torch.argsort(flat_idx)
        sorted_exp = flat_idx[order]
        sorted_tok = flat_tok[order]
        counts = torch.bincount(sorted_exp, minlength=bank.n_experts)
        sorted_g = g_flat.index_select(0, sorted_tok).contiguous()
        sorted_u = sorted_g if not bank.dual_input else u_flat.index_select(0, sorted_tok).contiguous()
        sorted_raw = bank._run_sorted_experts_dense(
            sorted_g, sorted_u, counts, torch.float32, lambda a, b_: F.silu(a) * b_
        )
        assert sorted_raw.dtype == torch.float32
        raw_flat = torch.empty_like(sorted_raw)
        raw_flat.index_copy_(0, order, sorted_raw)
        raw = raw_flat.view(n_tok, k, bank.d_ff)
        from models.trapdoor24.model import parameter_free_rms

        codes_fp32 = torch.tanh(parameter_free_rms(raw, bank.rmsnorm_eps)).reshape(
            n_tok, k, bank.n_groups, bank.group_size
        )
        torch.testing.assert_close(codes_fp32, codes_ref, atol=1e-5, rtol=1e-5)
        grads_fp32 = torch.autograd.grad(codes_fp32.square().mean(), grad_inputs)
        for gr, gf in zip(grads_ref, grads_fp32, strict=True):
            torch.testing.assert_close(gf, gr, atol=1e-5, rtol=1e-4)
