"""Tests for Apple Silicon Mac (Metal 3 GPU + ARM64 NEON/Accelerate CPU) Trapdoor24 kernels."""

from __future__ import annotations

import sys

import pytest
import torch

import models.trapdoor24.kernels  # noqa: F401
from models.trapdoor24.config import Trapdoor24ModelConfig
from models.trapdoor24.model import Trapdoor24Transformer
from shared.kernels.registry import KernelConfig, get_op, list_custom_kernels, list_ops

_HAS_MPS = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
_MOE_SHAPES = (
    (1, 512, 256, 32, 2),
    (2, 512, 256, 32, 2),
    (4, 512, 256, 32, 2),
    (8, 512, 256, 32, 2),
    (1, 64, 32, 8, 2),
    (3, 66, 34, 6, 2),
    (1, 128, 64, 4, 1),
)
_MHC_SHAPES = (
    (1, 1, 512),
    (2, 5, 512),
    (1, 3, 66),
    (2, 2, 64),
)
_CUSTOM_OVERRIDES = {
    "trapdoor_sinkhorn": "custom",
    "trapdoor_mhc_scatter_combine": "custom",
    "trapdoor_mhc_mix_writeback": "custom",
    "trapdoor_moe_decode": "custom",
}


def test_trapdoor24_ops_registered():
    ops = set(list_ops())
    custom = set(list_custom_kernels())
    for name in _CUSTOM_OVERRIDES:
        assert name in ops
        assert name in custom


# =============================================================================
# Op 1: Sinkhorn 4x4
# =============================================================================

@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Apple Silicon CPU test")
@pytest.mark.parametrize(("shape", "iters"), [((1, 1, 4, 4), 12), ((2, 7, 4, 4), 12), ((5, 4, 4), 1), ((3, 4, 4), 20)])
def test_mac_cpu_sinkhorn_parity(shape: tuple[int, ...], iters: int):
    torch.manual_seed(10 + iters + len(shape))
    logits = torch.randn(*shape, dtype=torch.float32) * 2.0
    ref_fn = get_op("trapdoor_sinkhorn", "ref")
    mac_fn = get_op("trapdoor_sinkhorn", "custom")
    with torch.no_grad():
        yr = ref_fn(logits, iters)
        yc = mac_fn(logits, iters)
    torch.testing.assert_close(yr, yc, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not _HAS_MPS, reason="Apple Silicon MPS device unavailable")
@pytest.mark.parametrize(("shape", "iters"), [((1, 1, 4, 4), 12), ((2, 7, 4, 4), 12), ((5, 4, 4), 1), ((3, 4, 4), 20)])
def test_mac_mps_sinkhorn_parity(shape: tuple[int, ...], iters: int):
    device = torch.device("mps")
    torch.manual_seed(20 + iters + len(shape))
    logits = torch.randn(*shape, device=device, dtype=torch.float32) * 2.0
    ref_fn = get_op("trapdoor_sinkhorn", "ref")
    mac_fn = get_op("trapdoor_sinkhorn", "custom")
    with torch.no_grad():
        yr = ref_fn(logits, iters)
        yc = mac_fn(logits, iters)
    assert yc.dtype == torch.float32
    torch.testing.assert_close(yr, yc, atol=1e-5, rtol=1e-5)


# =============================================================================
# Op 2 & 3: mHC Scatter+Combine and Mix+Writeback
# =============================================================================

@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Apple Silicon CPU test")
@pytest.mark.parametrize("shape", _MHC_SHAPES)
def test_mac_cpu_mhc_ops_parity(shape: tuple[int, int, int]):
    b, t, d = shape
    torch.manual_seed(30 + b * 7 + t * 3 + d)
    lanes = torch.randn(b, t, 4, d)
    d_attn = torch.randn(b, t, d)
    beta_a = torch.sigmoid(torch.randn(b, t, 4))
    alpha_m = torch.softmax(torch.randn(b, t, 4), dim=-1)
    m_mat = get_op("trapdoor_sinkhorn", "ref")(torch.randn(b, t, 4, 4), 12)
    h_sync = torch.randn(b, t, d)
    d_moe = torch.randn(b, t, d)
    gamma = torch.sigmoid(torch.randn(b, t, 4))
    beta_m = torch.sigmoid(torch.randn(b, t, 4))

    sc_ref = get_op("trapdoor_mhc_scatter_combine", "ref")
    sc_mac = get_op("trapdoor_mhc_scatter_combine", "custom")
    mw_ref = get_op("trapdoor_mhc_mix_writeback", "ref")
    mw_mac = get_op("trapdoor_mhc_mix_writeback", "custom")

    with torch.no_grad():
        lm_r, um_r = sc_ref(lanes, d_attn, beta_a, alpha_m)
        lm_c, um_c = sc_mac(lanes, d_attn, beta_a, alpha_m)
        ln_r = mw_ref(lm_r, m_mat, h_sync, d_moe, gamma, beta_m)
        ln_c = mw_mac(lm_c, m_mat, h_sync, d_moe, gamma, beta_m)

    torch.testing.assert_close(lm_r, lm_c, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(um_r, um_c, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ln_r, ln_c, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not _HAS_MPS, reason="Apple Silicon MPS device unavailable")
@pytest.mark.parametrize(
    ("dtype", "atol", "rtol"),
    [
        (torch.float32, 1e-5, 1e-5),
        (torch.float16, 1e-2, 1e-2),
        (torch.bfloat16, 2e-2, 2e-2),
    ],
)
@pytest.mark.parametrize("shape", _MHC_SHAPES)
def test_mac_mps_mhc_ops_parity(shape: tuple[int, int, int], dtype: torch.dtype, atol: float, rtol: float):
    b, t, d = shape
    device = torch.device("mps")
    torch.manual_seed(40 + b * 7 + t * 3 + d)
    lanes = torch.randn(b, t, 4, d, device=device).to(dtype)
    d_attn = torch.randn(b, t, d, device=device).to(dtype)
    beta_a = torch.sigmoid(torch.randn(b, t, 4, device=device, dtype=torch.float32))
    alpha_m = torch.softmax(torch.randn(b, t, 4, device=device, dtype=torch.float32), dim=-1)
    m_mat = get_op("trapdoor_sinkhorn", "ref")(torch.randn(b, t, 4, 4, device=device, dtype=torch.float32), 12)
    h_sync = torch.randn(b, t, d, device=device).to(dtype)
    d_moe = torch.randn(b, t, d, device=device).to(dtype)
    gamma = torch.sigmoid(torch.randn(b, t, 4, device=device, dtype=torch.float32))
    beta_m = torch.sigmoid(torch.randn(b, t, 4, device=device, dtype=torch.float32))

    sc_ref = get_op("trapdoor_mhc_scatter_combine", "ref")
    sc_mac = get_op("trapdoor_mhc_scatter_combine", "custom")
    mw_ref = get_op("trapdoor_mhc_mix_writeback", "ref")
    mw_mac = get_op("trapdoor_mhc_mix_writeback", "custom")

    with torch.no_grad():
        lm_r, um_r = sc_ref(lanes, d_attn, beta_a, alpha_m)
        lm_c, um_c = sc_mac(lanes, d_attn, beta_a, alpha_m)
        ln_r = mw_ref(lm_r, m_mat, h_sync, d_moe, gamma, beta_m)
        ln_c = mw_mac(lm_c, m_mat, h_sync, d_moe, gamma, beta_m)

    assert lm_c.dtype == dtype and um_c.dtype == dtype and ln_c.dtype == dtype
    torch.testing.assert_close(lm_r.float(), lm_c.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(um_r.float(), um_c.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(ln_r.float(), ln_c.float(), atol=atol, rtol=rtol)


# =============================================================================
# Op 4: Micro-MoE Decode
# =============================================================================

@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Apple Silicon CPU test")
@pytest.mark.parametrize("shape", _MOE_SHAPES)
def test_mac_cpu_moe_parity_inference_and_autograd(shape: tuple[int, int, int, int, int]):
    n, d, f_e, e_cnt, k = shape
    torch.manual_seed(50 + n * 7 + d + f_e)
    ref_fn = get_op("trapdoor_moe_decode", "ref")
    mac_fn = get_op("trapdoor_moe_decode", "custom")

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
        (torch.bfloat16, torch.bfloat16, 3e-2, 3e-2),
        (torch.float16, torch.float32, 2e-2, 2e-2),
        (torch.bfloat16, torch.float32, 3e-2, 3e-2),
    ],
)
@pytest.mark.parametrize("shape", _MOE_SHAPES)
def test_mac_mps_moe_parity(
    shape: tuple[int, int, int, int, int],
    z_dtype: torch.dtype,
    w_dtype: torch.dtype,
    atol: float,
    rtol: float,
):
    n, d, f_e, e_cnt, k = shape
    device = torch.device("mps")
    torch.manual_seed(123 + n * 11 + d + f_e)
    ref_fn = get_op("trapdoor_moe_decode", "ref")
    mac_fn = get_op("trapdoor_moe_decode", "custom")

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


# =============================================================================
# End-to-End Trapdoor24Transformer Cached Decode Parity
# =============================================================================

@pytest.mark.skipif(not _HAS_MPS, reason="Apple Silicon MPS device unavailable")
@pytest.mark.parametrize(
    ("dtype", "atol", "rtol"),
    [
        (torch.float32, 3e-4, 3e-4),
        (torch.float16, 4e-2, 4e-2),
        (torch.bfloat16, 6e-2, 6e-2),
    ],
)
def test_trapdoor24_model_mps_decode_parity(dtype: torch.dtype, atol: float, rtol: float):
    device = torch.device("mps")
    torch.manual_seed(99)
    cfg = Trapdoor24ModelConfig()

    m_torch = Trapdoor24Transformer(cfg, KernelConfig(default="torch")).to(device=device, dtype=dtype).eval()
    m_custom = (
        Trapdoor24Transformer(cfg, KernelConfig(default="torch", overrides=_CUSTOM_OVERRIDES))
        .to(device=device, dtype=dtype)
        .eval()
    )
    m_custom.load_state_dict(m_torch.state_dict())

    prompt = torch.randint(2, cfg.vocab_size, (1, 16), device=device)
    c1 = m_torch.make_cache(batch_size=1, max_seq_len=32, dtype=dtype, device=device)
    c2 = m_custom.make_cache(batch_size=1, max_seq_len=32, dtype=dtype, device=device)
    with torch.no_grad():
        h1, _, _ = m_torch(prompt, r_burrow=0, cache=c1)
        h2, _, _ = m_custom(prompt, r_burrow=0, cache=c2)
        torch.testing.assert_close(h1.float(), h2.float(), atol=atol, rtol=rtol)
        tok = torch.randint(2, cfg.vocab_size, (1, 1), device=device)
        for _ in range(3):
            d1, _, _ = m_torch(tok, r_burrow=12, cache=c1)
            d2, _, _ = m_custom(tok, r_burrow=12, cache=c2)
            torch.testing.assert_close(d1.float(), d2.float(), atol=atol, rtol=rtol)
            tok = d1[:, -1:].argmax(dim=-1) % cfg.vocab_size


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Apple Silicon CPU test")
def test_trapdoor24_model_mac_cpu_decode_parity():
    torch.manual_seed(101)
    cfg = Trapdoor24ModelConfig()
    m_torch = Trapdoor24Transformer(cfg, KernelConfig(default="torch")).eval()
    m_custom = Trapdoor24Transformer(
        cfg, KernelConfig(default="torch", overrides=_CUSTOM_OVERRIDES)
    ).eval()
    m_custom.load_state_dict(m_torch.state_dict())

    prompt = torch.randint(2, cfg.vocab_size, (1, 16))
    c1 = m_torch.make_cache(batch_size=1, max_seq_len=32, dtype=torch.float32, device="cpu")
    c2 = m_custom.make_cache(batch_size=1, max_seq_len=32, dtype=torch.float32, device="cpu")
    with torch.no_grad():
        h1, _, _ = m_torch(prompt, r_burrow=0, cache=c1)
        h2, _, _ = m_custom(prompt, r_burrow=0, cache=c2)
        torch.testing.assert_close(h1, h2, atol=2e-4, rtol=2e-4)
        tok = torch.randint(2, cfg.vocab_size, (1, 1))
        for _ in range(3):
            d1, _, _ = m_torch(tok, r_burrow=12, cache=c1)
            d2, _, _ = m_custom(tok, r_burrow=12, cache=c2)
            torch.testing.assert_close(d1, d2, atol=3e-4, rtol=3e-4)
            tok = d1[:, -1:].argmax(dim=-1) % cfg.vocab_size
