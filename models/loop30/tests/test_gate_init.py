"""Verify Stage 1 -> Stage 2A near-identity conversion, full gradient flow, and 4-way gate ablations."""

from __future__ import annotations

import torch

from models.loop30.config import KernelConfig, Loop30ModelConfig
from models.loop30.model import Loop30Transformer


def _test_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_stage2a_step0_near_identity_conversion():
    dev = _test_device()
    torch.manual_seed(0)
    m1 = Loop30Transformer(Loop30ModelConfig(mode="one_pass"), KernelConfig(default="ref")).to(dev).eval()
    m2 = Loop30Transformer(Loop30ModelConfig(mode="two_pass_gated"), KernelConfig(default="ref")).to(dev).eval()
    m2.load_from_one_pass_state(m1.state_dict())

    x = torch.randint(0, 8192, (2, 64), device=dev)
    y = torch.randint(0, 8192, (2, 64), device=dev)
    with torch.no_grad():
        _, loss1, _ = m1(x, targets=y)
        _, loss2, diag2 = m2(x, targets=y, collect_diagnostics=True)
    assert loss1 is not None and loss2 is not None and diag2 is not None
    # Pass-1 gates ~0.99, Pass-2 gates ~0.01 -> step-0 loss must stay very close to Stage 1
    assert abs(loss1.item() - loss2.item()) < 0.05, f"Step-0 conversion drift too large: {loss1.item()} vs {loss2.item()}"
    for k, stats in diag2["gates"].items():
        if "_p1_" in k:
            assert abs(stats["mean"] - 0.99) < 1e-3
        else:
            assert abs(stats["mean"] - 0.01) < 1e-3
            assert "rel_update" in stats and "p1_p2_cos" in stats


def test_full_gradient_flow_to_all_16_gates_and_core():
    dev = _test_device()
    torch.manual_seed(1)
    m2 = Loop30Transformer(Loop30ModelConfig(mode="two_pass_gated"), KernelConfig(default="torch")).to(dev)
    x = torch.randint(0, 8192, (2, 64), device=dev)
    y = torch.randint(0, 8192, (2, 64), device=dev)
    _, loss, _ = m2(x, targets=y)
    assert loss is not None
    loss.backward()

    for name, p in m2.named_parameters():
        assert p.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"
        assert p.grad.abs().sum().item() > 0.0, f"Zero gradient on {name}"


def test_four_way_gate_selectivity_overrides():
    dev = _test_device()
    torch.manual_seed(2)
    m2 = Loop30Transformer(Loop30ModelConfig(mode="two_pass_gated"), KernelConfig(default="ref")).to(dev).eval()
    with torch.no_grad():
        for k, g in m2.core_gates.items():
            g.weight.normal_(0.0, 0.2)
            if "_p2_" in k:
                g.bias.fill_(0.0)

    x = torch.randint(0, 8192, (2, 48), device=dev)
    with torch.no_grad():
        l_norm, _, diag = m2(x, collect_diagnostics=True)
        assert l_norm is not None and diag is not None
        means = {k: v["mean"] for k, v in diag["gates"].items()}
        l_no_p2, _, _ = m2(x, gate_override={"mode": "disable_p2"})
        l_const, _, _ = m2(x, gate_override={"mode": "constant", "values": means})
        l_shuf, _, _ = m2(x, gate_override={"mode": "shuffle", "generator": torch.Generator(device=dev).manual_seed(7)})

    assert l_no_p2 is not None and l_const is not None and l_shuf is not None
    assert (l_norm - l_no_p2).abs().max().item() > 1e-3
    assert (l_norm - l_const).abs().max().item() > 1e-4
    assert (l_norm - l_shuf).abs().max().item() > 1e-4
