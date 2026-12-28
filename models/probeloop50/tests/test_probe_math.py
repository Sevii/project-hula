"""Verify ProbeLoop-50M finite-difference math, JVP parity, RMS clipping, init, grad flow, and controls."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from models.probeloop50.config import ProbeLoop50ModelConfig
from models.probeloop50.kernels.reference import feat_rms, probe_post_ref, probe_pre_ref
from models.probeloop50.model import ProbeLoop50Transformer


def _tiny_cfg(mode: str = "probe", grad_ckpt: bool = False) -> ProbeLoop50ModelConfig:
    return ProbeLoop50ModelConfig(
        vocab_size=256,
        d_model=32,
        d_ff=64,
        n_q_heads=2,
        n_kv_heads=1,
        head_dim=16,
        n_input_blocks=1,
        n_core_blocks=2,
        n_output_blocks=1,
        max_seq_len=128,
        probe_bottleneck=8,
        update_bottleneck=16,
        mode=mode,  # type: ignore[arg-type]
        min_rounds=2,
        max_rounds=3,
        eval_rounds=3,
        strict_fp32_core=True,
        grad_checkpoint_core=grad_ckpt,
    )


def test_finite_difference_removes_identity_skip_and_matches_jvp():
    """Verify d = (F(h+au) - F(h-au) - 2au)/(2a) removes the residual skip and equals exact JVP for linear/smooth F."""
    torch.manual_seed(0)
    b, t, d = 2, 16, 32
    h = torch.randn(b, t, d, dtype=torch.float32)
    v = torch.randn(b, t, d, dtype=torch.float32)
    w = torch.randn(d, d, dtype=torch.float32) * 0.25

    # Pure linear residual map F(x) = x + x @ W^T -> exact directional derivative of (F - I) is u @ W^T
    u, a, h_pos, h_neg = probe_pre_ref(h, v, probe_scale=0.1)
    assert torch.allclose(feat_rms(u), torch.ones(b, t, 1), atol=1e-5)

    y_pos = h_pos + F.linear(h_pos, w)
    y_neg = h_neg + F.linear(h_neg, w)
    resp_d, s_new, midpoint = probe_post_ref(y_pos, y_neg, u, a, response_clip=5.0)

    expected_d = F.linear(u, w)
    expected_mid = h + F.linear(h, w)
    assert (resp_d - expected_d).abs().max().item() < 1e-5
    assert (midpoint - expected_mid).abs().max().item() < 1e-5
    assert feat_rms(s_new).max().item() <= 5.0 + 1e-5

    # Smooth nonlinear map F(x) = x + g(x): central diff matches analytical J_g(h) u as probe_scale -> small
    w1 = torch.randn(64, d) * 0.2
    w2 = torch.randn(d, 64) * 0.2

    def g_fn(x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.gelu(F.linear(x, w1)), w2)

    # Optimal FP32 central-diff step is O(eps^(1/3)) ~ 5e-3
    u_s, a_s, hp_s, hn_s = probe_pre_ref(h, v, probe_scale=5e-3)
    d_fd, _, _ = probe_post_ref(hp_s + g_fn(hp_s), hn_s + g_fn(hn_s), u_s, a_s)
    _, jvp_exact = torch.autograd.functional.jvp(g_fn, (h,), (u_s,))
    assert (d_fd - jvp_exact).abs().max().item() < 3e-4
    cos_sim = F.cosine_similarity(d_fd.reshape(-1, d), jvp_exact.reshape(-1, d), dim=-1).mean().item()
    assert cos_sim > 0.99999


def test_response_rms_clipping_ceiling():
    torch.manual_seed(1)
    h = torch.randn(2, 8, 32)
    u = torch.ones(2, 8, 32)
    a = torch.full((2, 8, 1), 0.1)
    # Huge response magnitude (norm ~ 100) must clip cleanly to RMS == 5.0
    y_pos = h + 2.0 * a * u + 100.0 * a * torch.randn(2, 8, 32)
    y_neg = h
    _, s_new, _ = probe_post_ref(y_pos, y_neg, u, a, response_clip=5.0)
    assert (feat_rms(s_new) <= 5.0 + 1e-5).all()
    assert (feat_rms(s_new) > 4.99).all()


def test_controller_initialization_and_warmstart_load():
    torch.manual_seed(2)
    m_warm = ProbeLoop50Transformer(_tiny_cfg("warmstart")).eval()
    m_probe = ProbeLoop50Transformer(_tiny_cfg("probe")).eval()

    assert m_probe.probe_controller is not None and m_probe.update_controller is not None
    # P nonzero, U.fc1 nonzero, ONLY U.fc2 exact zero
    assert m_probe.probe_controller.fc1.weight.abs().sum().item() > 0.0
    assert m_probe.probe_controller.fc2.weight.abs().sum().item() > 0.0
    assert m_probe.update_controller.fc1.weight.abs().sum().item() > 0.0
    assert m_probe.update_controller.fc2.weight.abs().sum().item() == 0.0

    m_probe.load_from_warmstart_state(m_warm.state_dict())
    x = torch.randint(0, 256, (2, 24))
    with torch.no_grad():
        logits_warm, _, _ = m_warm(x)
        # At R=1 with U.fc2 = 0, midpoint 0.5*(F(h+au)+F(h-au)) stays close to F(h) up to O(a^2)
        logits_probe_r1, _, diag = m_probe(x, n_rounds=1, collect_diagnostics=True)
    assert logits_warm is not None and logits_probe_r1 is not None and diag is not None
    assert (logits_warm - logits_probe_r1).abs().max().item() < 0.05
    assert diag["rounds"][0]["rel_u_update"] == 0.0


@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_full_gradient_flow_through_both_branches_p_u_and_c(grad_ckpt: bool):
    torch.manual_seed(3)
    m = ProbeLoop50Transformer(_tiny_cfg("probe", grad_ckpt=grad_ckpt))
    # Give U.fc2 small nonzero weights so gradients flow through s_new -> d -> (y_pos, y_neg) -> P as well
    with torch.no_grad():
        m.update_controller.fc2.weight.normal_(0.0, 0.05)  # type: ignore[union-attr]
    m.train()
    x = torch.randint(0, 256, (2, 32))
    y = torch.randint(0, 256, (2, 32))
    _, loss, _ = m(x, targets=y, n_rounds=3)
    assert loss is not None
    loss.backward()

    for name, p in m.named_parameters():
        assert p.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"
        assert p.grad.abs().sum().item() > 0.0, f"Zero gradient on {name}"


def test_controls_and_response_scrambling_override():
    torch.manual_seed(4)
    x = torch.randint(0, 256, (2, 24))
    y = torch.randint(0, 256, (2, 24))

    for mode in ("ordinary_recurrence", "random_probe", "mean_only"):
        m = ProbeLoop50Transformer(_tiny_cfg(mode))
        _, loss, _ = m(x, targets=y, n_rounds=2)
        assert loss is not None and torch.isfinite(loss)
        loss.backward()

    # Verify scramble_s and zero_u actually change output when U is active
    m_p = ProbeLoop50Transformer(_tiny_cfg("probe")).eval()
    with torch.no_grad():
        m_p.update_controller.fc2.weight.normal_(0.0, 0.2)  # type: ignore[union-attr]
        l_norm, _, _ = m_p(x, n_rounds=3)
        l_scram, _, _ = m_p(
            x,
            n_rounds=3,
            eval_override={"mode": "scramble_s", "generator": torch.Generator().manual_seed(99)},
        )
        l_zero_u, _, _ = m_p(x, n_rounds=3, eval_override={"mode": "zero_u"})

    assert l_norm is not None and l_scram is not None and l_zero_u is not None
    assert (l_norm - l_scram).abs().max().item() > 1e-4
    assert (l_norm - l_zero_u).abs().max().item() > 1e-4
