"""Unit tests for Shrew-16M micro_moe_decode kernel registration, CPU/CUDA parity, and model integration."""

from __future__ import annotations

import torch

import models.shrew16.kernels  # noqa: F401
from models.shrew16.config import Shrew16ModelConfig
from models.shrew16.kernels.verify import verify_micro_moe_decode
from models.shrew16.model import Shrew16Transformer
from shared.kernels.registry import KernelConfig, list_custom_kernels, list_ops


def test_micro_moe_decode_registered():
    assert "micro_moe_decode" in list_ops()
    assert "micro_moe_decode" in list_custom_kernels()


def test_micro_moe_decode_parity_active_device():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    verify_micro_moe_decode("torch", device)
    verify_micro_moe_decode("custom", device)


def test_shrew16_model_decode_parity_with_custom_backend():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(17)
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
    )
    m_torch = Shrew16Transformer(cfg, KernelConfig(default="torch")).to(device).eval()
    m_custom = Shrew16Transformer(
        cfg, KernelConfig(default="torch", overrides={"micro_moe_decode": "custom"})
    ).to(device).eval()
    m_custom.load_state_dict(m_torch.state_dict())

    x = torch.randint(0, 256, (1, 1), device=device)
    with torch.no_grad():
        l1, _, _ = m_torch(x, n_passes=4)
        l2, _, _ = m_custom(x, n_passes=4)
    torch.testing.assert_close(l1, l2, atol=1e-4, rtol=1e-4)
