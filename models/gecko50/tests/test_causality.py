"""Verify strict j <= t causality across 1-pass, 2-pass, and 3-pass execution in Gecko-50M."""

from __future__ import annotations

import pytest
import torch

from models.gecko50.config import Gecko50ModelConfig
from models.gecko50.model import Gecko50Transformer


@pytest.mark.parametrize("n_passes", [1, 2, 3])
def test_strict_causality_across_passes(n_passes: int):
    torch.manual_seed(42)
    cfg = Gecko50ModelConfig(
        vocab_size=256,
        d_model=64,
        d_ff=128,
        n_q_heads=2,
        n_kv_heads=2,
        head_dim=32,
        n_stem_blocks=1,
        n_core_blocks=3,
        n_output_blocks=1,
        max_seq_len=32,
    )
    model = Gecko50Transformer(cfg).eval()
    x1 = torch.randint(0, 256, (2, 20))
    x2 = x1.clone()
    # Mutate future tokens strictly after position 10
    x2[:, 11:] = (x2[:, 11:] + 7) % 256

    with torch.no_grad():
        logits1, _, _ = model(x1, n_passes=n_passes)
        logits2, _, _ = model(x2, n_passes=n_passes)

    assert logits1 is not None and logits2 is not None
    # Outputs up through position 10 must be strictly identical
    torch.testing.assert_close(logits1[:, :11, :], logits2[:, :11, :], atol=1e-5, rtol=1e-5)
    # Outputs after mutation must differ
    assert (logits1[:, 11:, :] - logits2[:, 11:, :]).abs().max().item() > 1e-3
