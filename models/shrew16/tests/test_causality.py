"""Verify strict j <= t causality across loop counts, KV policies, and control modes in Shrew-16M."""

from __future__ import annotations

import pytest
import torch

from models.shrew16.config import Shrew16KVPolicy, Shrew16ModelConfig
from models.shrew16.model import Shrew16Transformer


@pytest.mark.parametrize("n_passes", [1, 2, 4, 6])
@pytest.mark.parametrize("kv_policy", ["per_loop", "loop1_shared"])
def test_strict_causality_shrew16(n_passes: int, kv_policy: Shrew16KVPolicy):
    torch.manual_seed(42)
    cfg = Shrew16ModelConfig(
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
        kv_policy=kv_policy,
    )
    model = Shrew16Transformer(cfg).eval()
    x1 = torch.randint(0, 256, (2, 20))
    x2 = x1.clone()
    x2[:, 11:] = (x2[:, 11:] + 7) % 256

    with torch.no_grad():
        logits1, _, _ = model(x1, n_passes=n_passes, kv_policy=kv_policy)
        logits2, _, _ = model(x2, n_passes=n_passes, kv_policy=kv_policy)

    assert logits1 is not None and logits2 is not None
    torch.testing.assert_close(logits1[:, :11, :], logits2[:, :11, :], atol=1e-5, rtol=1e-5)
    assert (logits1[:, 11:, :] - logits2[:, 11:, :]).abs().max().item() > 1e-3


def test_strict_causality_dense_loop_control():
    torch.manual_seed(19)
    cfg = Shrew16ModelConfig(
        vocab_size=256,
        d_model=64,
        d_ff=128,
        d_ff_core_dense=256,
        anchor_bottleneck=16,
        n_q_heads=2,
        n_kv_heads=1,
        head_dim=32,
        max_seq_len=32,
        mode="ctrl_dense_loop",
    )
    model = Shrew16Transformer(cfg).eval()
    x1 = torch.randint(0, 256, (2, 16))
    x2 = x1.clone()
    x2[:, 8:] = (x2[:, 8:] + 5) % 256
    with torch.no_grad():
        l1, _, _ = model(x1, n_passes=4)
        l2, _, _ = model(x2, n_passes=4)
    torch.testing.assert_close(l1[:, :8, :], l2[:, :8, :], atol=1e-5, rtol=1e-5)
    assert (l1[:, 8:, :] - l2[:, 8:, :]).abs().max().item() > 1e-3
