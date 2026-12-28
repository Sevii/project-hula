"""Verify Pass-2 hybrid attention: Astra's 2-key grad test, full bwd parity, T=600 prefill+decode parity, and local mass."""

from __future__ import annotations

import math

import torch

from models.loop30.config import KernelConfig, Loop30ModelConfig
from models.loop30.kernels.reference import measure_pass2_local_mass_chunked, pass2_attention_ref
from models.loop30.kernels.torch_ops import pass2_attention_torch
from models.loop30.kernels.verify import verify_two_key_softmax_grad
from models.loop30.model import Loop30KVCache, Loop30Transformer


def _test_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def test_two_key_cross_branch_softmax_gradient():
    """Astra's exact test catching detached LSE merges: out=0.5, dO/ds1=-0.25, dO/ds2=+0.25."""
    dev = _test_device()
    verify_two_key_softmax_grad("ref", dev)
    verify_two_key_softmax_grad("torch", dev)


def test_pass2_attention_fwd_bwd_parity_long():
    """Full forward & backward parity at T=320 (> window=256) across ref and torch/FlexAttention."""
    dev = _test_device()
    torch.manual_seed(7)
    b, hq, hkv, t, d = 2, 8, 4, 320, 64
    q = torch.randn(b, hq, t, d, device=dev, dtype=torch.float32, requires_grad=True)
    k1 = torch.randn(b, hkv, t, d, device=dev, dtype=torch.float32, requires_grad=True)
    v1 = torch.randn(b, hkv, t, d, device=dev, dtype=torch.float32, requires_grad=True)
    k2 = torch.randn(b, hkv, t, d, device=dev, dtype=torch.float32, requires_grad=True)
    v2 = torch.randn(b, hkv, t, d, device=dev, dtype=torch.float32, requires_grad=True)

    qr, k1r, v1r, k2r, v2r = [x.detach().clone().requires_grad_(True) for x in (q, k1, v1, k2, v2)]
    go = torch.randn(b, hq, t, d, device=dev, dtype=torch.float32)

    out_ref = pass2_attention_ref(qr, k1r, v1r, k2r, v2r, window=256)
    out_ref.backward(go)

    out_t = pass2_attention_torch(q, k1, v1, k2, v2, window=256)
    out_t.backward(go)

    assert (out_ref - out_t).abs().max().item() < 1e-4
    for g_r, g_t in ((qr.grad, q.grad), (k1r.grad, k1.grad), (v1r.grad, v1.grad), (k2r.grad, k2.grad), (v2r.grad, v2.grad)):
        assert (g_r - g_t).abs().max().item() < 5e-4


def test_prefill_plus_decode_parity_t600():
    """Assert FP32 logits match (<1e-4) between full T=600 training forward and prefill(300) + decode(300)."""
    dev = torch.device(_test_device())
    torch.manual_seed(123)
    # Use small width/blocks only? No, test real Loop30 dims (with local_window=256) at T=600!
    cfg = Loop30ModelConfig(mode="two_pass_gated", max_seq_len=640)
    # Open pass-2 gates so Pass-2 hybrid attention strongly influences logits!
    model = Loop30Transformer(cfg, KernelConfig(default="torch")).to(dev).eval()
    with torch.no_grad():
        for k, g in model.core_gates.items():
            if "_p2_" in k:
                g.bias.fill_(0.5)
                g.weight.normal_(0.0, 0.05)

    seq = torch.randint(0, cfg.vocab_size, (1, 600), device=dev)

    with torch.no_grad():
        # 1. Full training/reference forward
        logits_full, _, _ = model(seq)
        assert logits_full is not None

        # 2. Prefill 300 tokens + incremental 1-by-1 decode 300 tokens (crossing window=256!)
        cache = Loop30KVCache(cfg, batch_size=1, max_seq_len=600, dtype=torch.float32, device=dev)
        logits_pre, _, _ = model(seq[:, :300], cache=cache)
        assert logits_pre is not None
        decoded = [logits_pre]
        for pos in range(300, 600):
            lg, _, _ = model(seq[:, pos : pos + 1], cache=cache)
            assert lg is not None
            decoded.append(lg)
        logits_inc = torch.cat(decoded, dim=1)

    max_diff = (logits_full - logits_inc).abs().max().item()
    assert max_diff < 1e-4, f"Prefill+decode mismatch at T=600: max_diff={max_diff:.6f}"


def test_local_attention_mass_uniform_curve():
    """Verify uniform scores reproduce Astra's exact local mass curve: 50% @ 256 -> 33.3% @ 512 -> 20% @ 1024."""
    dev = _test_device()
    t = 1024
    q = torch.zeros(1, 8, t, 64, device=dev)
    k1 = torch.zeros(1, 4, t, 64, device=dev)
    k2 = torch.zeros(1, 4, t, 64, device=dev)
    mass = measure_pass2_local_mass_chunked(q, k1, k2, window=256)
    assert abs(mass[:, 255].mean().item() - 0.5) < 1e-5
    assert abs(mass[:, 511].mean().item() - (256.0 / (512.0 + 256.0))) < 1e-5
    assert abs(mass[:, 1023].mean().item() - (256.0 / (1024.0 + 256.0))) < 1e-5
