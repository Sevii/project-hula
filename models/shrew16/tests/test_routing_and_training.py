"""Verify Shrew-16M anchor identity, routing diagnostics, kill-switch ablation, load balancing, and training gradients."""

from __future__ import annotations

import random

import torch

from models.shrew16.config import Shrew16ModelConfig, Shrew16TrainConfig
from models.shrew16.model import Shrew16Transformer


def _tiny_cfg() -> Shrew16ModelConfig:
    return Shrew16ModelConfig(
        vocab_size=256,
        d_model=64,
        d_ff=128,
        d_expert=32,
        n_routed_experts=8,
        top_k=2,
        anchor_bottleneck=16,
        n_q_heads=2,
        n_kv_heads=1,
        head_dim=32,
        max_seq_len=32,
    )


def test_anchor_identity_at_loop1_and_bounded_gamma():
    torch.manual_seed(5)
    cfg = _tiny_cfg()
    model = Shrew16Transformer(cfg).eval()
    assert model.anchor_gate is not None

    e = torch.randn(2, 10, cfg.d_model)
    h_in, gamma = model.anchor_gate(e, e)
    torch.testing.assert_close(h_in, e, atol=1e-6, rtol=1e-6)
    # Initial bias = logit(0.10), W_up = 0 -> gamma == 0.10 everywhere
    torch.testing.assert_close(gamma, torch.full_like(gamma, 0.10), atol=1e-5, rtol=1e-5)

    # Perturbed state stays strictly inside convex hull
    h = torch.randn_like(e) * 5.0
    h_in2, gamma2 = model.anchor_gate(h, e)
    assert (gamma2 > 0.0).all() and (gamma2 < 1.0).all()
    assert torch.isfinite(h_in2).all()


def test_dual_exit_backward_and_aux_loss_free_load_balancing():
    torch.manual_seed(13)
    cfg = _tiny_cfg()
    model = Shrew16Transformer(cfg).train()
    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))

    _, loss, diag = model(
        x,
        targets=y,
        n_passes=6,
        aux_mid_pass=2,
        aux_mid_weight=0.15,
        track_load_balance=True,
        collect_diagnostics=True,
    )
    assert loss is not None and torch.isfinite(loss)
    assert diag is not None
    assert "loss_final" in diag and "loss_mid" in diag
    assert "expert_switch_rate" in diag
    assert len(diag["depth_expert_hist"]) == 6
    assert len(diag["depth_expert_hist"][0]) == cfg.n_routed_experts

    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"

    lb = model.update_load_balance_biases(eta=1e-2)
    assert 0.0 <= lb["expert_load_min"] <= lb["expert_load_max"] <= 1.0
    assert 0.0 < lb["expert_load_entropy_norm"] <= 1.0 + 1e-6
    # Bias buffer should have moved from zero and respected clamp
    b0 = model.core_blocks[0].moe.load_balance_bias
    assert b0.abs().max().item() > 0.0
    assert b0.abs().max().item() <= cfg.load_balance_clamp


def test_freeze_loop1_routing_kill_switch_changes_output():
    torch.manual_seed(29)
    cfg = _tiny_cfg()
    model = Shrew16Transformer(cfg).eval()
    # Amplify router weights slightly so state evolution across loops triggers expert switches
    with torch.no_grad():
        for blk in model.core_blocks:
            blk.moe.router.weight.mul_(5.0)
            blk.moe.w_down.mul_(5.0)

    x = torch.randint(0, 256, (2, 16))
    with torch.no_grad():
        l_norm, _, diag = model(x, n_passes=6, collect_diagnostics=True)
        l_frozen, _, diag_f = model(x, n_passes=6, freeze_loop1_routing=True, collect_diagnostics=True)

    assert diag is not None and diag_f is not None
    assert diag["expert_switch_rate"] > 0.0
    assert diag_f["expert_switch_rate"] == 0.0
    assert (l_norm - l_frozen).abs().max().item() > 1e-4


def test_grad_checkpoint_matches_standard_backward():
    torch.manual_seed(31)
    cfg_std = _tiny_cfg()
    cfg_ckpt = _tiny_cfg()
    cfg_ckpt.grad_checkpoint_loops = True

    m_std = Shrew16Transformer(cfg_std).train()
    m_ckpt = Shrew16Transformer(cfg_ckpt).train()
    m_ckpt.load_state_dict(m_std.state_dict())

    x = torch.randint(0, 256, (2, 12))
    y = torch.randint(0, 256, (2, 12))

    _, l1, _ = m_std(x, targets=y, n_passes=4, aux_mid_pass=2)
    _, l2, _ = m_ckpt(x, targets=y, n_passes=4, aux_mid_pass=2)
    assert l1 is not None and l2 is not None
    torch.testing.assert_close(l1, l2, atol=1e-6, rtol=1e-6)

    l1.backward()
    l2.backward()
    for (n1, p1), (_, p2) in zip(m_std.named_parameters(), m_ckpt.named_parameters()):
        assert p1.grad is not None and p2.grad is not None, f"Missing grad for {n1}"
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-5)


def test_stochastic_depth_curriculum_and_eta_decay():
    cfg = Shrew16TrainConfig.for_stage("shrew16", pilot_scale=0.1)
    rng = random.Random(123)

    # First 10% uses warmup_depths {1, 2, 4}
    warm = {cfg.passes_for_step(s, rng) for s in range(min(50, int(cfg.total_steps * 0.09)))}
    assert warm.issubset({1, 2, 4})

    # Main 90% uses main_depths {2, 4, 6, 8}
    start_main = int(cfg.total_steps * 0.15)
    main = {cfg.passes_for_step(start_main + i, rng) for i in range(100)}
    assert main == {2, 4, 6, 8}

    # Load balance eta stays constant until final 10%, then decays to 0
    assert cfg.load_balance_eta_at_step(0) == cfg.load_balance_eta
    assert cfg.load_balance_eta_at_step(int(cfg.total_steps * 0.5)) == cfg.load_balance_eta
    assert 0.0 < cfg.load_balance_eta_at_step(int(cfg.total_steps * 0.95)) < cfg.load_balance_eta
    assert cfg.load_balance_eta_at_step(cfg.total_steps) == 0.0
