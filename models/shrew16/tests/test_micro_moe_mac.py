"""Tests for Apple Silicon Mac (Metal GPU + ARM64 Accelerate/NEON CPU) Shrew-16M micro-MoE kernel."""

from __future__ import annotations

import sys

import pytest
import torch

import models.shrew16.kernels  # noqa: F401
from models.shrew16.config import Shrew16ModelConfig
from models.shrew16.model import Shrew16Transformer
from shared.kernels.registry import KernelConfig, get_op, list_custom_kernels, list_ops

_HAS_MPS = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
_SHAPES = (
    (1, 384, 256, 16, 2),
    (2, 384, 256, 16, 2),
    (4, 384, 256, 16, 2),
    (8, 384, 256, 16, 2),
    (1, 64, 32, 8, 2),
    (3, 66, 34, 6, 2),
    (1, 128, 64, 4, 1),
)


def test_micro_moe_decode_mac_registered():
    assert "micro_moe_decode_mac" in list_ops()
    assert "micro_moe_decode_mac" in list_custom_kernels()


@pytest.mark.parametrize("shape", _SHAPES)
def test_mac_cpu_parity_inference_and_autograd(shape: tuple[int, int, int, int, int]):
    n, d, f_e, e_cnt, k = shape
    torch.manual_seed(42 + n * 7 + d + f_e)
    ref_fn = get_op("micro_moe_decode_mac", "ref")
    mac_fn = get_op("micro_moe_decode_mac", "custom")

    z = (torch.randn(n, d) * 0.5).requires_grad_(True)
    idx = torch.randint(0, e_cnt, (n, k), dtype=torch.int64)
    w = torch.softmax(torch.randn(n, k), dim=-1).requires_grad_(True)
    sh_g = (torch.randn(f_e, d) * 0.08).requires_grad_(True)
    sh_u = (torch.randn(f_e, d) * 0.08).requires_grad_(True)
    sh_d = (torch.randn(d, f_e) * 0.08).requires_grad_(True)
    r_g = (torch.randn(e_cnt, f_e, d) * 0.08).requires_grad_(True)
    r_u = (torch.randn(e_cnt, f_e, d) * 0.08).requires_grad_(True)
    r_d = (torch.randn(e_cnt, d, f_e) * 0.08).requires_grad_(True)

    with torch.no_grad():
        yr_ng = ref_fn(z, idx, w, sh_g, sh_u, sh_d, r_g, r_u, r_d)
        yc_ng = mac_fn(z, idx, w, sh_g, sh_u, sh_d, r_g, r_u, r_d)
    torch.testing.assert_close(yr_ng, yc_ng, atol=1e-4, rtol=1e-4)

    clones = [t.detach().clone().requires_grad_(True) for t in (z, w, sh_g, sh_u, sh_d, r_g, r_u, r_d)]
    zr, wr, sh_gr, sh_ur, sh_dr, r_gr, r_ur, r_dr = clones
    dy = torch.randn(n, d) / (d**0.5)

    yr = ref_fn(zr, idx, wr, sh_gr, sh_ur, sh_dr, r_gr, r_ur, r_dr)
    yr.backward(dy)
    yc = mac_fn(z, idx, w, sh_g, sh_u, sh_d, r_g, r_u, r_d)
    yc.backward(dy)

    torch.testing.assert_close(yr, yc, atol=1e-4, rtol=1e-4)
    for gr, gc in zip(
        (zr.grad, wr.grad, sh_gr.grad, sh_ur.grad, sh_dr.grad, r_gr.grad, r_ur.grad, r_dr.grad),
        (z.grad, w.grad, sh_g.grad, sh_u.grad, sh_d.grad, r_g.grad, r_u.grad, r_d.grad),
    ):
        assert gc is not None and torch.isfinite(gc).all()
        torch.testing.assert_close(gr, gc, atol=2e-4, rtol=2e-4)


@pytest.mark.skipif(not _HAS_MPS, reason="Apple Silicon MPS device unavailable")
@pytest.mark.parametrize(
    ("z_dtype", "w_dtype", "atol", "rtol"),
    [
        (torch.float32, torch.float32, 1e-4, 1e-4),
        (torch.float16, torch.float16, 2e-2, 2e-2),
        (torch.float16, torch.float32, 2e-2, 2e-2),
    ],
)
@pytest.mark.parametrize("shape", _SHAPES)
def test_mac_mps_parity(
    shape: tuple[int, int, int, int, int],
    z_dtype: torch.dtype,
    w_dtype: torch.dtype,
    atol: float,
    rtol: float,
):
    n, d, f_e, e_cnt, k = shape
    device = torch.device("mps")
    torch.manual_seed(123 + n * 11 + d + f_e)
    ref_fn = get_op("micro_moe_decode_mac", "ref")
    mac_fn = get_op("micro_moe_decode", "custom")

    z = (torch.randn(n, d, device=device) * 0.5).to(z_dtype)
    idx = torch.randint(0, e_cnt, (n, k), device=device, dtype=torch.int64)
    w = torch.softmax(torch.randn(n, k, device=device, dtype=torch.float32), dim=-1)
    sh_g = (torch.randn(f_e, d, device=device) * 0.08).to(w_dtype)
    sh_u = (torch.randn(f_e, d, device=device) * 0.08).to(w_dtype)
    sh_d = (torch.randn(d, f_e, device=device) * 0.08).to(w_dtype)
    r_g = (torch.randn(e_cnt, f_e, d, device=device) * 0.08).to(w_dtype)
    r_u = (torch.randn(e_cnt, f_e, d, device=device) * 0.08).to(w_dtype)
    r_d = (torch.randn(e_cnt, d, f_e, device=device) * 0.08).to(w_dtype)

    with torch.no_grad():
        yr = ref_fn(
            z.float(), idx, w, sh_g.float(), sh_u.float(), sh_d.float(), r_g.float(), r_u.float(), r_d.float()
        )
        yc = mac_fn(z, idx, w, sh_g, sh_u, sh_d, r_g, r_u, r_d)

    assert yc.dtype == z_dtype
    assert torch.isfinite(yc).all()
    torch.testing.assert_close(yr, yc.float(), atol=atol, rtol=rtol)


@pytest.mark.skipif(not _HAS_MPS, reason="Apple Silicon MPS device unavailable")
def test_shrew16_model_mps_fp16_and_fp32_parity():
    device = torch.device("mps")
    torch.manual_seed(99)
    cfg = Shrew16ModelConfig(mode="shrew16")

    for dtype, atol, rtol in ((torch.float32, 2e-4, 2e-4), (torch.float16, 3e-2, 3e-2)):
        m_torch = Shrew16Transformer(cfg, KernelConfig(default="torch")).to(device=device, dtype=dtype).eval()
        m_custom = (
            Shrew16Transformer(cfg, KernelConfig(default="torch", overrides={"micro_moe_decode": "custom"}))
            .to(device=device, dtype=dtype)
            .eval()
        )
        m_custom.load_state_dict(m_torch.state_dict())

        prompt = torch.randint(0, cfg.vocab_size, (1, 16), device=device)
        c1 = m_torch.make_cache(batch_size=1, max_seq_len=32, dtype=dtype, device=device, n_passes=6)
        c2 = m_custom.make_cache(batch_size=1, max_seq_len=32, dtype=dtype, device=device, n_passes=6)
        with torch.no_grad():
            l1, _, _ = m_torch(prompt, n_passes=6, cache=c1)
            _, _, _ = m_custom(prompt, n_passes=6, cache=c2)
            tok = l1[:, -1:].argmax(dim=-1)
            d1, _, _ = m_torch(tok, n_passes=6, cache=c1)
            d2, _, _ = m_custom(tok, n_passes=6, cache=c2)
        torch.testing.assert_close(d1.float(), d2.float(), atol=atol, rtol=rtol)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Apple Silicon CPU test")
def test_shrew16_model_mac_cpu_decode_parity():
    torch.manual_seed(101)
    cfg = Shrew16ModelConfig(mode="shrew16")
    m_torch = Shrew16Transformer(cfg, KernelConfig(default="torch")).eval()
    m_custom = Shrew16Transformer(
        cfg, KernelConfig(default="torch", overrides={"micro_moe_decode": "custom"})
    ).eval()
    m_custom.load_state_dict(m_torch.state_dict())

    prompt = torch.randint(0, cfg.vocab_size, (1, 16))
    c1 = m_torch.make_cache(batch_size=1, max_seq_len=32, dtype=torch.float32, device="cpu", n_passes=6)
    c2 = m_custom.make_cache(batch_size=1, max_seq_len=32, dtype=torch.float32, device="cpu", n_passes=6)
    with torch.no_grad():
        l1, _, _ = m_torch(prompt, n_passes=6, cache=c1)
        _, _, _ = m_custom(prompt, n_passes=6, cache=c2)
        tok = l1[:, -1:].argmax(dim=-1)
        d1, _, _ = m_torch(tok, n_passes=6, cache=c1)
        d2, _, _ = m_custom(tok, n_passes=6, cache=c2)
    torch.testing.assert_close(d1, d2, atol=2e-4, rtol=2e-4)
