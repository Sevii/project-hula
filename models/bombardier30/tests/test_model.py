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
