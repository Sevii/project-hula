"""Unit tests for Bombardier-30M (`bombardier30`) Test-Time Contrastive Energy-Gradient Loop."""

from __future__ import annotations

import math

import pytest
import torch

from models import load_model_from_ckpt
from models.bombardier30 import (
    BOMBARDIER30_ARCH,
    BOMBARDIER30_EXACT_PARAMS,
    Bombardier30ModelConfig,
    Bombardier30Transformer,
)
from shared.data import ROLE_ANSWER, ROLE_PROMPT
from shared.model_api import (
    MANTIS_ARCHES,
    ZERO_PREFIX_MANTIS_ARCHES,
    asymmetric_gen_kwargs,
    causal_interventions,
    final_hidden,
    hidden_eval_kwargs,
)
from shared.muon import MuonAdamW


def tiny(**overrides) -> Bombardier30ModelConfig:
    kw = dict(
        vocab_size=64,
        d_model=32,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ff_prelude=64,
        d_ff_sync=64,
        d_ff_coda=80,
        r_sync=4,
        k_lanes=4,
        mhc_sig_dim=4,
        mhc_delta_dim=8,
        mhc_hidden_dim=16,
        sinkhorn_iters=6,
        n_routed_experts=4,
        n_shared_experts=1,
        d_expert=16,
        top_k=2,
        r_warm=2,
        n_critic_layers=2,
        d_ff_critic=64,
        d_energy_head=16,
        precond_bottleneck=8,
        max_eta_steps=16,
        n_sup_train=8,
        create_graph_steps=2,
        default_eval_cycles=6,
        max_train_cycles=8,
        max_seq_len=48,
    )
    kw.update(overrides)
    return Bombardier30ModelConfig(**kw)


def test_exact_parameter_count_kv_budget_and_muon_param_groups():
    cfg = Bombardier30ModelConfig()
    assert cfg.arch == BOMBARDIER30_ARCH
    assert cfg.expected_param_count() == BOMBARDIER30_EXACT_PARAMS
    assert cfg.depth_triple == (4, 6, 8)

    model = Bombardier30Transformer(cfg)
    assert model.count_parameters() == BOMBARDIER30_EXACT_PARAMS
    assert BOMBARDIER30_ARCH in ZERO_PREFIX_MANTIS_ARCHES
    assert BOMBARDIER30_ARCH in MANTIS_ARCHES
    assert model.prefix_cycles == 0
    assert model.max_forward_batch_size == 1

    cache = model.make_cache(batch_size=1, max_seq_len=2048, dtype=torch.bfloat16, device="cpu")
    assert cache.persistent_bytes() == 12 * 1024 * 1024

    # Strict spectral normalization at full-width init (||W_sn||_2 <= 1.0 on all 10 critic projections)
    from models.bombardier30.model import _spectral_norm_weight

    for blk in model.critic.blocks:
        for proj, buf in (
            (blk.wq, blk._u_q),
            (blk.wo, blk._u_o),
            (blk.w_gate, blk._u_g),
            (blk.w_up, blk._u_u),
            (blk.w_down, blk._u_d),
        ):
            w_sn = _spectral_norm_weight(proj.weight.float(), buf)
            spec = torch.linalg.matrix_norm(w_sn, ord=2).item()
            assert spec <= 1.0 + 1e-5, f"Spectral norm exceeded 1.0 at init: {spec}"

    groups = model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    grouped = [id(p) for g in groups for p in g["params"]]
    all_params = [id(p) for p in model.parameters()]
    assert len(grouped) == len(set(grouped)) == len(all_params)
    assert set(grouped) == set(all_params)

    critic_ids = {
        id(p)
        for blk in model.critic.blocks
        for p in (blk.wq.weight, blk.wo.weight, blk.w_gate.weight, blk.w_up.weight, blk.w_down.weight)
    }
    for g in groups:
        for p in g["params"]:
            if g["use_muon"]:
                assert p.ndim in (2, 3)
            if p.ndim == 1:
                assert not g["use_muon"] and g["weight_decay"] == 0.0
            if id(p) in critic_ids:
                assert not g["use_muon"] and math.isclose(g["lr_mult"], 0.5) and math.isclose(g["weight_decay"], 0.1)
            if id(p) in (
                id(model.precond.w_p1.weight),
                id(model.precond.w_p2.weight),
                id(model.precond.w_p2.bias),
                id(model.precond.log_eta),
            ):
                assert not g["use_muon"] and g["weight_decay"] == 0.0


def test_double_backward_contrastive_monotone_and_step0_to_step1_gradients():
    torch.manual_seed(7)
    model = Bombardier30Transformer(tiny(n_sup_train=8)).train()
    opt = MuonAdamW(
        model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7),
        muon_lr=3e-3,
        adam_lr=4e-4,
    )
    x = torch.randint(2, 64, (1, 14))  # > n_sup_train=8 -> exercises role-prioritized N_sup capping!
    y = torch.randint(2, 64, (1, 14))
    roles = torch.full((1, 14), ROLE_PROMPT, dtype=torch.uint8)
    roles[:, 9:] = ROLE_ANSWER

    for step_idx in range(2):
        opt.zero_grad(set_to_none=True)
        model.reset_load_stats()
        _, loss, _ = model(x, targets=y, cycles=6, aux_roles=roles, track_load=True)
        assert loss is not None and torch.isfinite(loss)
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
            if name == "precond.log_eta":
                assert p.grad[4:6].abs().sum().item() > 0.0
            elif step_idx == 1 or name.startswith(("critic.", "precond.")):
                assert p.grad.abs().sum().item() > 0.0, f"Zero grad on {name} at step {step_idx}"
        opt.step()
        model.update_load_balance_biases(0.05, zero_center=True)
    assert model.base.burrow_core.moe.load_balance_bias.mean().abs().item() < 1e-6


def test_energy_descent_vs_flip_sign_inference_mode_best_of_k_and_cache_parity():
    torch.manual_seed(17)
    model = Bombardier30Transformer(tiny()).eval()
    seq = torch.randint(2, 64, (1, 16))

    with torch.inference_mode():
        l_norm, _, d_norm = model(seq, cycles=6, return_diagnostics=True, intra_doc_mask=False)
        l_flip, _, d_flip = model(seq, cycles=6, grad_mode="flip_sign", return_diagnostics=True, intra_doc_mask=False)
        l_rand, _, d_rand = model(
            seq, cycles=6, grad_mode="random_direction", return_diagnostics=True, intra_doc_mask=False
        )
        assert l_norm is not None and l_flip is not None and l_rand is not None
        assert d_norm is not None and d_flip is not None and d_rand is not None
        # Analytic descent lowers E_psi; flip_sign raises E_psi!
        assert d_norm["energy_end_mean"] < d_norm["energy_start_mean"]
        assert d_flip["energy_end_mean"] > d_flip["energy_start_mean"]
        assert not torch.allclose(l_norm, l_flip, atol=1e-5)
        assert not torch.allclose(l_norm, l_rand, atol=1e-5)

        # Best-of-4 test-time latent restarts
        best_l, e_k = model.predict_best_of_k(seq, k_restarts=4, cycles=6)
        assert best_l.shape == (1, 64) and e_k.shape == (1, 4)
        assert torch.isfinite(best_l).all() and (e_k >= 0).all()

        # OOD stretch depth R_grad=12 runs cleanly (clamping log_eta at index 15)
        l_ood, _, d_ood = model(seq, cycles=12, return_diagnostics=True, intra_doc_mask=False)
        assert l_ood is not None and torch.isfinite(l_ood).all() and d_ood is not None and d_ood["cycles"] == 12

    # Exact R=0 prompt prefill + cached decode parity
    with torch.no_grad():
        kv = model.make_cache(batch_size=1, max_seq_len=32, dtype=torch.float32, device="cpu")
        model(seq[:, :10], cycles=0, cache=kv, prefix_only=True, intra_doc_mask=False)
        assert kv.seq_len == 10
        outs = []
        for pos in range(10, 16):
            sl, _, _ = model(seq[:, pos : pos + 1], cycles=6, cache=kv, intra_doc_mask=False)
            assert sl is not None
            outs.append(sl)
        assert kv.seq_len == 16
        torch.testing.assert_close(torch.cat(outs, dim=1), l_norm[:, 10:], atol=1e-4, rtol=1e-4)

        gen = model.generate_asymmetric(seq[:, :10], max_new_tokens=5, cycles_answer=6)
        assert gen.shape == (1, 5)


def test_bf16_autocast_packed_doc_isolation_and_active_mask_diagnostics():
    torch.manual_seed(29)
    model = Bombardier30Transformer(tiny()).train()

    for seq_t in (12, 1):
        model.zero_grad(set_to_none=True)
        x = torch.randint(2, 64, (1, seq_t))
        y = torch.randint(2, 64, (1, seq_t))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            l, loss, _ = model(x, targets=y, cycles=4, intra_doc_mask=False)
        assert l is not None and loss is not None and torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    model.eval()
    packed = torch.randint(2, 64, (2, 20))
    packed[:, 9] = 1
    packed[1, 10:] = packed[0, 10:]
    alt = packed.clone()
    alt[1, :9] = torch.randint(2, 64, (9,))
    with torch.no_grad():
        la, _, _ = model(packed, cycles=6, intra_doc_mask=True)
        lb, _, _ = model(alt, cycles=6, intra_doc_mask=True)
        assert la is not None and lb is not None
        torch.testing.assert_close(la[1, 10:], lb[1, 10:], atol=1e-5, rtol=1e-5)

        # Cached single-token decode isolation + parity with full masked forward
        kv_a = model.make_cache(batch_size=2, max_seq_len=32, dtype=torch.float32, device="cpu")
        kv_b = model.make_cache(batch_size=2, max_seq_len=32, dtype=torch.float32, device="cpu")
        model(packed[:, :12], cycles=0, cache=kv_a, prefix_only=True, intra_doc_mask=True)
        model(alt[:, :12], cycles=0, cache=kv_b, prefix_only=True, intra_doc_mask=True)
        ca = torch.cat([model(packed[:, p : p + 1], cycles=6, cache=kv_a, intra_doc_mask=True)[0] for p in range(12, 20)], dim=1)
        cb = torch.cat([model(alt[:, p : p + 1], cycles=6, cache=kv_b, intra_doc_mask=True)[0] for p in range(12, 20)], dim=1)
        torch.testing.assert_close(ca[1], cb[1], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(ca[1], la[1, 12:], atol=1e-4, rtol=1e-4)

        # Cached multi-token decode isolation + parity with full masked forward
        kv_ma = model.make_cache(batch_size=2, max_seq_len=32, dtype=torch.float32, device="cpu")
        kv_mb = model.make_cache(batch_size=2, max_seq_len=32, dtype=torch.float32, device="cpu")
        model(packed[:, :12], cycles=0, cache=kv_ma, prefix_only=True, intra_doc_mask=True)
        model(alt[:, :12], cycles=0, cache=kv_mb, prefix_only=True, intra_doc_mask=True)
        cma = model(packed[:, 12:], cycles=6, cache=kv_ma, intra_doc_mask=True)[0]
        cmb = model(alt[:, 12:], cycles=6, cache=kv_mb, intra_doc_mask=True)[0]
        torch.testing.assert_close(cma[1], cmb[1], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(cma[1], la[1, 12:], atol=1e-4, rtol=1e-4)

        # Best-of-K (K=1) respects intra_doc_mask by default (no leakage from doc 0 into doc 1!)
        bk_a, _ = model.predict_best_of_k(packed, k_restarts=1, cycles=6)
        bk_b, _ = model.predict_best_of_k(alt, k_restarts=1, cycles=6)
        torch.testing.assert_close(bk_a[1], bk_b[1], atol=1e-4, rtol=1e-4)

        lu_a, _, _ = model(packed, cycles=6, intra_doc_mask=False)
        lu_b, _, _ = model(alt, cycles=6, intra_doc_mask=False)
        assert lu_a is not None and lu_b is not None
        assert not torch.allclose(lu_a[1, 10:], lu_b[1, 10:], atol=1e-5)

    x1 = torch.randint(2, 64, (1, 16))
    x2 = x1.clone()
    x2[:, 10:] = torch.randint(2, 64, (1, 6))
    mask = torch.ones((1, 16), dtype=torch.bool)
    mask[:, 10:] = False
    d1 = model.routing_diagnostics(x1, active_mask=mask)
    d2 = model.routing_diagnostics(x2, active_mask=mask)
    for k in d1:
        assert d1[k] == pytest.approx(d2[k], rel=1e-5, abs=1e-5)


def test_checkpoint_roundtrip_and_model_api(tmp_path):
    torch.manual_seed(43)
    cfg = tiny()
    model = Bombardier30Transformer(cfg).eval()
    ckpt_path = tmp_path / "b30.pt"
    torch.save(
        {
            "arch": BOMBARDIER30_ARCH,
            "model_config": cfg.to_dict(),
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    loaded, _ = load_model_from_ckpt(ckpt_path, torch.device("cpu"))
    assert isinstance(loaded, Bombardier30Transformer)
    x = torch.randint(2, 64, (1, 10))
    with torch.no_grad():
        h_a, _ = final_hidden(model, x, **hidden_eval_kwargs(model, cycles=6))
        h_b, _ = final_hidden(loaded, x, **hidden_eval_kwargs(loaded, cycles=6))
        torch.testing.assert_close(h_a, h_b)

    assert asymmetric_gen_kwargs(loaded, cycles=6, grad_mode="flip_sign") == {
        "cycles_answer": 6,
        "grad_mode": "flip_sign",
        "compare_options": None,
    }
    assert hidden_eval_kwargs(loaded, cycles=6, grad_mode="random_direction") == {
        "cycles": 6,
        "intra_doc_mask": False,
        "collapse_lanes": False,
        "grad_mode": "random_direction",
    }
    c_c, intervs = causal_interventions(loaded)
    assert c_c == 6 and intervs == [
        ("flip_sign", {"grad_mode": "flip_sign"}),
        ("random_direction", {"grad_mode": "random_direction"}),
    ]

    # Checkpoint equivalence when critic weights are scaled up (activating spectral norm > 1)
    with torch.no_grad():
        for blk in model.critic.blocks:
            for proj in (blk.wq, blk.wo, blk.w_gate, blk.w_up, blk.w_down):
                proj.weight.mul_(4.0)
    scaled_ckpt = tmp_path / "b30_scaled.pt"
    torch.save(
        {"arch": BOMBARDIER30_ARCH, "model_config": cfg.to_dict(), "model_state_dict": model.state_dict()},
        scaled_ckpt,
    )
    loaded_scaled, _ = load_model_from_ckpt(scaled_ckpt, torch.device("cpu"))
    with torch.no_grad():
        l_orig = model(x, cycles=6, intra_doc_mask=False)[0]
        l_reloaded = loaded_scaled(x, cycles=6, intra_doc_mask=False)[0]
        torch.testing.assert_close(l_orig, l_reloaded, atol=1e-6, rtol=1e-6)

    # Outer @torch.inference_mode() checkpoint loading + eval + Best-of-K + generation MUST NOT crash!
    @torch.inference_mode()
    def _eval_under_inference_mode():
        m_inf, _ = load_model_from_ckpt(scaled_ckpt, torch.device("cpu"))
        l_inf = m_inf(x, cycles=6, intra_doc_mask=False)[0]
        bk_l, bk_e = m_inf.predict_best_of_k(x, k_restarts=2, cycles=6, intra_doc_mask=False)
        gen_inf = m_inf.generate_asymmetric(x[:, :6], max_new_tokens=3, cycles_answer=6)
        return l_inf, bk_l, bk_e, gen_inf

    l_inf, bk_l, bk_e, gen_inf = _eval_under_inference_mode()
    torch.testing.assert_close(l_inf, l_orig, atol=1e-6, rtol=1e-6)
    assert torch.isfinite(bk_l).all() and (bk_e >= 0).all() and gen_inf.shape == (1, 3)


def test_no_supervision_padding_gradient_amplification():
    """Active count < n_sup_train must NOT duplicate index 0 or amplify critic gradients."""
    torch.manual_seed(55)
    base = Bombardier30Transformer(tiny(n_sup_train=2, neg_noise_std=0.0)).train()
    m_cap2 = Bombardier30Transformer(tiny(n_sup_train=2, neg_noise_std=0.0)).train()
    m_cap32 = Bombardier30Transformer(tiny(n_sup_train=32, neg_noise_std=0.0)).train()
    m_cap2.load_state_dict(base.state_dict())
    m_cap32.load_state_dict(base.state_dict())

    x = torch.randint(2, 64, (1, 40))
    y = torch.full((1, 40), -100, dtype=torch.long)
    y[0, 5] = 11
    y[0, 20] = 27
    active = torch.zeros((1, 40), dtype=torch.bool)
    active[0, 5] = True
    active[0, 20] = True

    _, loss2, _ = m_cap2(x, targets=y, cycles=4, active_mask=active, intra_doc_mask=False)
    _, loss32, _ = m_cap32(x, targets=y, cycles=4, active_mask=active, intra_doc_mask=False)
    assert loss2 is not None and loss32 is not None
    loss2.backward()
    loss32.backward()
    torch.testing.assert_close(loss2.detach(), loss32.detach(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        m_cap2.critic.w_energy.weight.grad,
        m_cap32.critic.w_energy.weight.grad,
        atol=1e-5,
        rtol=1e-5,
    )

    # Also test batched B=2 heterogeneous active counts (2 active vs 5 active) with n_sup_train=8
    m_batched = Bombardier30Transformer(tiny(n_sup_train=8, neg_noise_std=0.0)).train()
    m_batched.load_state_dict(base.state_dict())
    xb = torch.randint(2, 64, (2, 16))
    yb = torch.full((2, 16), -100, dtype=torch.long)
    yb[0, [2, 7]] = torch.tensor([11, 19])
    yb[1, [1, 3, 6, 9, 12]] = torch.tensor([5, 8, 13, 21, 34])
    ab = yb != -100
    _, loss_b, _ = m_batched(xb, targets=yb, cycles=4, active_mask=ab, intra_doc_mask=False)
    assert loss_b is not None and torch.isfinite(loss_b)
    loss_b.backward()
    assert torch.isfinite(m_batched.critic.w_energy.weight.grad).all()


def test_full_step_monotonicity_sum_and_activation_checkpointing_parity():
    """Verify prefix steps contribute live monotonicity gradients and grad_checkpoint_burrow recomputes cleanly."""
    torch.manual_seed(71)
    # 1. Monotonicity: at R_grad=8, create_graph_steps=2, early steps (r=0..5) must produce live critic gradients
    m_mono = Bombardier30Transformer(
        tiny(contrast_loss_coeff=0.0, monotone_loss_coeff=0.05, monotone_margin=5.0, create_graph_steps=2)
    ).train()
    x = torch.randint(2, 64, (1, 10))
    y = torch.randint(2, 64, (1, 10))
    m_mono.zero_grad(set_to_none=True)
    m_mono(x, cycles=8, aux_targets=y, intra_doc_mask=False)
    aux_8 = m_mono.consume_microbatch_aux_loss()
    assert aux_8 is not None and aux_8.item() > 0.0
    aux_8.backward()
    g_8 = m_mono.critic.w_energy.weight.grad.detach().clone()
    assert g_8.abs().sum().item() > 0.0

    # Because monotonicity is summed over r=1..R_grad, R_grad=8 with large margin=5.0 exceeds R_grad=2 substantially
    m_mono.zero_grad(set_to_none=True)
    m_mono(x, cycles=2, aux_targets=y, intra_doc_mask=False)
    aux_2 = m_mono.consume_microbatch_aux_loss()
    assert aux_2 is not None and aux_8.item() > 2.5 * aux_2.item()

    # 2. Activation checkpointing actually recomputes proposal steps with exact gradient & MoE load parity
    ref = Bombardier30Transformer(tiny(grad_checkpoint_burrow=False, neg_noise_std=0.0)).train()
    ckp = Bombardier30Transformer(tiny(grad_checkpoint_burrow=True, neg_noise_std=0.0)).train()
    ckp.load_state_dict(ref.state_dict())

    ref_calls = 0
    ckp_calls = 0
    orig_ref_step = ref.base.burrow_core.step_mhc
    orig_ckp_step = ckp.base.burrow_core.step_mhc

    def wrap_ref(*a, **kw):
        nonlocal ref_calls
        ref_calls += 1
        return orig_ref_step(*a, **kw)

    def wrap_ckp(*a, **kw):
        nonlocal ckp_calls
        ckp_calls += 1
        return orig_ckp_step(*a, **kw)

    ref.base.burrow_core.step_mhc = wrap_ref
    ckp.base.burrow_core.step_mhc = wrap_ckp

    for m_cur in (ref, ckp):
        m_cur.reset_load_stats()
        _, loss_c, _ = m_cur(x, targets=y, cycles=6, track_load=True, intra_doc_mask=False)
        assert loss_c is not None
        loss_c.backward()

    assert ref_calls == ref.cfg.r_warm
    assert ckp_calls == 2 * ckp.cfg.r_warm
    assert ref.base.burrow_core.moe._load_total.item() == ckp.base.burrow_core.moe._load_total.item()
    for (n1, p1), (n2, p2) in zip(ref.named_parameters(), ckp.named_parameters(), strict=True):
        assert n1 == n2 and p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-4)
