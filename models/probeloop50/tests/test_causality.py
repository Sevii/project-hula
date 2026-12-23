"""Verify strict j <= t causality across all probe rounds, branches, and frozen core memory C."""

from __future__ import annotations

import pytest
import torch

from models.probeloop50.config import ProbeLoop50ModelConfig
from models.probeloop50.model import ProbeLoop50Transformer


@pytest.mark.parametrize("mode", ["warmstart", "probe", "ordinary_recurrence", "mean_only"])
def test_strict_causality_no_future_leakage(mode: str):
    """Mutating tokens at positions > t must cause ZERO change in logits at positions 0..t."""
    torch.manual_seed(42)
    cfg = ProbeLoop50ModelConfig(
        vocab_size=256,
        d_model=32,
        d_ff=64,
        n_q_heads=2,
        n_kv_heads=1,
        head_dim=16,
        n_input_blocks=2,
        n_core_blocks=4,
        n_output_blocks=2,
        max_seq_len=128,
        probe_bottleneck=8,
        update_bottleneck=16,
        mode=mode,  # type: ignore[arg-type]
        eval_rounds=4,
        strict_fp32_core=True,
    )
    model = ProbeLoop50Transformer(cfg).eval()
    if model.update_controller is not None:
        with torch.no_grad():
            model.update_controller.fc2.weight.normal_(0.0, 0.2)

    seq_a = torch.randint(0, 256, (2, 48))
    seq_b = seq_a.clone()
    split = 24
    # Completely replace all future tokens [split:]
    seq_b[:, split:] = (seq_b[:, split:] + 137) % 256

    with torch.no_grad():
        logits_a, _, _ = model(seq_a, n_rounds=4)
        logits_b, _, _ = model(seq_b, n_rounds=4)

    assert logits_a is not None and logits_b is not None
    prefix_diff = (logits_a[:, :split] - logits_b[:, :split]).abs().max().item()
    suffix_diff = (logits_a[:, split:] - logits_b[:, split:]).abs().max().item()
    assert prefix_diff < 1e-5, f"Future token leaked into prefix in mode={mode}: diff={prefix_diff}"
    assert suffix_diff > 1e-2, f"Expected suffix logits to differ in mode={mode}"
