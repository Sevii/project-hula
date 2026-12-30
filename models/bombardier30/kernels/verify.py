"""Verification & microbenchmark suite for Bombardier-30M (`bombardier30`) Blackwell CUDA kernels.

Usage:
  python -m models.bombardier30.kernels.verify --backend custom --compile
  python -m models.bombardier30.kernels.verify --backend custom --sanitizer
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import time
from typing import Callable

import torch

import models.bombardier30.kernels  # noqa: F401
from shared.kernels.registry import get_op

ALL_OPS = (
    "bombardier_critic_block_sigmas",
    "bombardier_critic_q_norm_rope",
    "bombardier_critic_cross_attn",
    "bombardier_critic_swiglu_scaled",
    "bombardier_precond_gate",
    "bombardier_tangent_sphere_step",
    "bombardier_lane_pool",
    "bombardier_anchor_exit_norm",
    "bombardier_critic_energy_grad_decode",
    "bombardier_riemannian_step_decode",
)


def _max_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def _assert_close(a: torch.Tensor, b: torch.Tensor, dtype: torch.dtype, *, scale: float = 1.0, label: str = "") -> None:
    if dtype == torch.float32:
        atol = 1e-4 * scale
        rtol = 1e-4 * scale
    else:
        atol = 2.5e-2 * scale
        rtol = 2.5e-2
    torch.testing.assert_close(a.float(), b.float(), atol=atol, rtol=rtol, msg=label or None)


def _bench_us(fn: Callable[[], None], warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e6 / iters


def _make_doc_bounds(b: int, n_q: int, k_len: int, device: torch.device, seed: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(seed)
    # Mix full-doc, mid-doc, single-token, and empty (ks > ke) edge cases when n_q >= 8
    pos = torch.linspace(0, k_len - 1, n_q, device=device).long().unsqueeze(0).expand(b, n_q).clone()
    doc_sz = max(1, k_len // 4)
    ks = (pos // doc_sz) * doc_sz
    ke = pos
    if n_q >= 8:
        # Inject one empty interval to exercise NaN-free empty-mask handling
        ks[0, 3] = 10
        ke[0, 3] = 5
    return ks.to(torch.int32).contiguous(), ke.to(torch.int32).contiguous()


def verify_critic_block_sigmas(backend: str, device: torch.device, check_compile: bool, do_bench: bool):
    ref = get_op("bombardier_critic_block_sigmas", "ref")
    tor = get_op("bombardier_critic_block_sigmas", "torch")
    cur = get_op("bombardier_critic_block_sigmas", backend)

    for dtype in (torch.float32, torch.bfloat16):
        tol = 1e-4 if dtype == torch.float32 else 2e-2
        for d, f in ((32, 64), (512, 1024)):
            torch.manual_seed(11)
            # Scale weights up so sigma > 1 is actively tested
            wq = (torch.randn(d, d, device=device, dtype=dtype) * 0.25)
            wo = (torch.randn(d, d, device=device, dtype=dtype) * 0.02)  # sigma == 1 clamp test
            wg = (torch.randn(f, d, device=device, dtype=dtype) * 0.30)
            wu = (torch.randn(f, d, device=device, dtype=dtype) * 0.20)
            wd = (torch.randn(d, f, device=device, dtype=dtype) * 0.25)
            uq = torch.randn(d, device=device, dtype=torch.float32)
            uo = torch.zeros(d, device=device, dtype=torch.float32)  # zero probe edge case!
            ug = torch.randn(f, device=device, dtype=torch.float32)
            uu = torch.randn(f, device=device, dtype=torch.float32)
            ud = torch.randn(d, device=device, dtype=torch.float32)

            r_out = ref(wq, uq, wo, uo, wg, ug, wu, uu, wd, ud, 8)
            c_out = cur(wq, uq, wo, uo, wg, ug, wu, uu, wd, ud, 8)
            err_s = _max_err(r_out[0], c_out[0])
            err_u = max(_max_err(r_out[i], c_out[i]) for i in range(1, 6))
            assert err_s < tol, f"critic_block_sigmas ({dtype}, {d}x{f}) inv_sigma err={err_s}"
            assert err_u < tol * 5, f"critic_block_sigmas ({dtype}, {d}x{f}) u err={err_u}"

    if check_compile:
        wq = torch.randn(512, 512, device=device) * 0.2
        wo = torch.randn(512, 512, device=device) * 0.2
        wg = torch.randn(1024, 512, device=device) * 0.2
        wu = torch.randn(1024, 512, device=device) * 0.2
        wd = torch.randn(512, 1024, device=device) * 0.2
        us = [torch.randn(w.shape[0], device=device) for w in (wq, wo, wg, wu, wd)]
        comp = torch.compile(lambda *a: cur(*a, 8), fullgraph=True)
        out_c = comp(wq, us[0], wo, us[1], wg, us[2], wu, us[3], wd, us[4])
        out_r = ref(wq, us[0], wo, us[1], wg, us[2], wu, us[3], wd, us[4], 8)
        assert _max_err(out_c[0], out_r[0]) < 1e-4

    if do_bench:
        wq = torch.randn(512, 512, device=device) * 0.2
        wo = torch.randn(512, 512, device=device) * 0.2
        wg = torch.randn(1024, 512, device=device) * 0.2
        wu = torch.randn(1024, 512, device=device) * 0.2
        wd = torch.randn(512, 1024, device=device) * 0.2
        us = [torch.randn(w.shape[0], device=device) for w in (wq, wo, wg, wu, wd)]
        t_tor = _bench_us(lambda: tor(wq, us[0], wo, us[1], wg, us[2], wu, us[3], wd, us[4], 8), warmup=3, iters=10)
        t_cur = _bench_us(lambda: cur(wq, us[0], wo, us[1], wg, us[2], wu, us[3], wd, us[4], 8))
        print(f"  bombardier_critic_block_sigmas     | torch={t_tor:8.1f} us | custom={t_cur:7.1f} us | {t_tor/t_cur:6.2f}x")


def verify_critic_res_rms_scale(backend: str, device: torch.device, check_compile: bool, do_bench: bool):
    ref = get_op("bombardier_critic_res_rms_scale", "ref")
    tor = get_op("bombardier_critic_res_rms_scale", "torch")
    cur = get_op("bombardier_critic_res_rms_scale", backend)

    for dtype in (torch.float32, torch.bfloat16):
        tol = 1e-4 if dtype == torch.float32 else 2.5e-2
        for shape in ((1, 1, 32), (1, 512, 512), (2, 128, 512)):
            torch.manual_seed(13)
            h_r = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
            d_r = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
            w_r = torch.randn(shape[-1], device=device, dtype=dtype, requires_grad=True)
            ir = torch.tensor(0.67, device=device, dtype=torch.float32)
            io = torch.tensor(0.43, device=device, dtype=torch.float32)
            h_c, d_c, w_c = [t.detach().clone().requires_grad_(True) for t in (h_r, d_r, w_r)]
            dho = torch.randn(shape, device=device, dtype=dtype)
            dz = torch.randn(shape, device=device, dtype=dtype)

            hor, zr = ref(h_r, d_r, ir, w_r, io, 1e-6)
            hoc, zc = cur(h_c, d_c, ir, w_c, io, 1e-6)
            (hor * dho + zr * dz).sum().backward()
            (hoc * dho + zc * dz).sum().backward()
            _assert_close(hor, hoc, dtype, label="res_rms h_out")
            _assert_close(zr, zc, dtype, label="res_rms z")
            _assert_close(h_r.grad, h_c.grad, dtype, scale=2.0, label="res_rms dh")
            _assert_close(d_r.grad, d_c.grad, dtype, scale=2.0, label="res_rms dd")
            _assert_close(w_r.grad, w_c.grad, dtype, scale=2.0, label="res_rms dw")

    if check_compile:
        h = torch.randn(1, 512, 512, device=device, requires_grad=True)
        d = torch.randn(1, 512, 512, device=device, requires_grad=True)
        w = torch.randn(512, device=device, requires_grad=True)
        ir = torch.tensor(0.67, device=device)
        io = torch.tensor(0.43, device=device)
        comp = torch.compile(lambda a, b, c, dw, e: cur(a, b, c, dw, e, 1e-6), fullgraph=True)
        ho, z = comp(h, d, ir, w, io)
        (ho.sum() + z.sum()).backward()

    if do_bench:
        h = torch.randn(1, 512, 512, device=device, requires_grad=True)
        d = torch.randn(1, 512, 512, device=device, requires_grad=True)
        w = torch.randn(512, device=device, requires_grad=True)
        ir = torch.tensor(0.67, device=device)
        io = torch.tensor(0.43, device=device)
        dho = torch.randn_like(h)
        dz = torch.randn_like(h)
        t_tor = _bench_us(lambda: torch.autograd.backward(tor(h, d, ir, w, io, 1e-6), (dho, dz)))
        t_cur = _bench_us(lambda: torch.autograd.backward(cur(h, d, ir, w, io, 1e-6), (dho, dz)))
        print(f"  bombardier_critic_res_rms_scale    | torch={t_tor:8.1f} us | custom={t_cur:7.1f} us | {t_tor/t_cur:6.2f}x")


def verify_critic_q_norm_rope(backend: str, device: torch.device, check_compile: bool, do_bench: bool):
    ref = get_op("bombardier_critic_q_norm_rope", "ref")
    tor = get_op("bombardier_critic_q_norm_rope", "torch")
    cur = get_op("bombardier_critic_q_norm_rope", backend)

    for dtype in (torch.float32, torch.bfloat16):
        tol = 1e-4 if dtype == torch.float32 else 2e-2
        for b, nq, h, dh, rdim in ((1, 1, 8, 64, 32), (2, 16, 4, 8, 4), (1, 512, 8, 64, 32)):
            torch.manual_seed(17)
            q_r = torch.randn(b, nq, h, dh, device=device, dtype=dtype, requires_grad=True)
            w_r = torch.randn(dh, device=device, dtype=dtype, requires_grad=True)
            ang = torch.randn(b, 1, nq, dh // 2, device=device)
            cos, sin = ang.cos(), ang.sin()
            q_c = q_r.detach().clone().requires_grad_(True)
            w_c = w_r.detach().clone().requires_grad_(True)
            dy = torch.randn(b, h, nq, dh, device=device, dtype=dtype)

            yr = ref(q_r, w_r, cos, sin, rdim, 1e-6)
            yc = cur(q_c, w_c, cos, sin, rdim, 1e-6)
            yr.backward(dy)
            yc.backward(dy)
            assert _max_err(yr, yc) < tol, f"q_norm_rope fwd err={_max_err(yr, yc)}"
            assert _max_err(q_r.grad, q_c.grad) < tol * 2, f"q_norm_rope dq err={_max_err(q_r.grad, q_c.grad)}"
            assert _max_err(w_r.grad, w_c.grad) < tol * 8, f"q_norm_rope dw err={_max_err(w_r.grad, w_c.grad)}"

    if check_compile:
        q = torch.randn(1, 512, 8, 64, device=device, requires_grad=True)
        w = torch.randn(64, device=device, requires_grad=True)
        ang = torch.randn(1, 1, 512, 32, device=device)
        comp = torch.compile(lambda a, b, c, s: cur(a, b, c, s, 32, 1e-6), fullgraph=True)
        comp(q, w, ang.cos(), ang.sin()).sum().backward()

    if do_bench:
        q = torch.randn(1, 512, 8, 64, device=device, requires_grad=True)
        w = torch.randn(64, device=device, requires_grad=True)
        ang = torch.randn(1, 1, 512, 32, device=device)
        c, s = ang.cos(), ang.sin()
        dy = torch.randn(1, 8, 512, 64, device=device)
        t_tor = _bench_us(lambda: tor(q, w, c, s, 32, 1e-6).backward(dy))
        t_cur = _bench_us(lambda: cur(q, w, c, s, 32, 1e-6).backward(dy))
        print(f"  bombardier_critic_q_norm_rope      | torch={t_tor:8.1f} us | custom={t_cur:7.1f} us | {t_tor/t_cur:6.2f}x")


def verify_critic_cross_attn(backend: str, device: torch.device, check_compile: bool, do_bench: bool):
    ref = get_op("bombardier_critic_cross_attn", "ref")
    tor = get_op("bombardier_critic_cross_attn", "torch")
    cur = get_op("bombardier_critic_cross_attn", backend)

    cases = [
        # (B, H_q, H_kv, N_q, K_len, D, q_dtype, kv_dtype)
        (1, 4, 2, 8, 16, 8, torch.float32, torch.float32),          # tiny model D=8
        (1, 8, 4, 1, 512, 64, torch.float32, torch.bfloat16),       # decode Split-KV BF16 KV
        (1, 8, 4, 4, 512, 64, torch.float32, torch.bfloat16),       # Best-of-4 Split-KV BF16 KV
        (2, 8, 4, 32, 128, 64, torch.float32, torch.float32),       # Flash-tiled B=2 GQA + empty row
        (1, 8, 4, 512, 2048, 64, torch.float32, torch.bfloat16),    # Full training shape FP32 Q / BF16 KV
        (1, 8, 8, 64, 256, 64, torch.bfloat16, torch.bfloat16),     # BF16 Q & KV
    ]
    for b, hq, hkv, nq, klen, d, qdt, kvdt in cases:
        torch.manual_seed(23)
        tol = 2e-4 if (qdt == torch.float32 and kvdt == torch.float32) else 2.5e-2
        q_r = torch.randn(b, hq, nq, d, device=device, dtype=qdt, requires_grad=True)
        k_r = torch.randn(b, hkv, klen, d, device=device, dtype=kvdt, requires_grad=True)
        v_r = torch.randn(b, hkv, klen, d, device=device, dtype=kvdt, requires_grad=True)
        ks, ke = _make_doc_bounds(b, nq, klen, device)
        q_c = q_r.detach().clone().requires_grad_(True)
        k_c = k_r.detach().clone().requires_grad_(True)
        v_c = v_r.detach().clone().requires_grad_(True)
        dy = torch.randn(b, hq, nq, d, device=device, dtype=qdt)

        yr = ref(q_r, k_r, v_r, ks, ke)
        yc = cur(q_c, k_c, v_c, ks, ke)
        yr.backward(dy)
        yc.backward(dy)

        assert _max_err(yr, yc) < tol, f"cross_attn fwd ({b},{hq},{hkv},{nq},{klen},{d},{qdt},{kvdt}) err={_max_err(yr, yc)}"
        assert _max_err(q_r.grad, q_c.grad) < tol * 2, f"cross_attn dQ err={_max_err(q_r.grad, q_c.grad)}"
        assert _max_err(k_r.grad, k_c.grad) < tol * 5, f"cross_attn dK err={_max_err(k_r.grad, k_c.grad)}"
        assert _max_err(v_r.grad, v_c.grad) < tol * 5, f"cross_attn dV err={_max_err(v_r.grad, v_c.grad)}"

        # Also test dQ-only path (Bombardier's real path where K/V are detached!)
        q_c2 = q_r.detach().clone().requires_grad_(True)
        yc2 = cur(q_c2, k_r.detach(), v_r.detach(), ks, ke)
        yc2.backward(dy)
        assert _max_err(q_r.grad, q_c2.grad) < tol * 2

    # Broadcast batch test (batched contrastive+monotone: B_q = 4, B_kv = 1, D = 64)
    torch.manual_seed(29)
    qb_r = torch.randn(4, 8, 64, 64, device=device, requires_grad=True)
    kb = torch.randn(1, 4, 256, 64, device=device, dtype=torch.bfloat16)
    vb = torch.randn(1, 4, 256, 64, device=device, dtype=torch.bfloat16)
    ksb, keb = _make_doc_bounds(1, 64, 256, device)
    qb_c = qb_r.detach().clone().requires_grad_(True)
    dyb = torch.randn_like(qb_r)
    ybr = ref(qb_r, kb, vb, ksb, keb)
    ybc = cur(qb_c, kb, vb, ksb, keb)
    ybr.backward(dyb)
    ybc.backward(dyb)
    assert _max_err(ybr, ybc) < 2e-4, f"broadcast cross_attn fwd err={_max_err(ybr, ybc)}"
    assert _max_err(qb_r.grad, qb_c.grad) < 3e-4, f"broadcast cross_attn dQ err={_max_err(qb_r.grad, qb_c.grad)}"

    if check_compile:
        q = torch.randn(1, 8, 512, 64, device=device, requires_grad=True)
        k = torch.randn(1, 4, 2048, 64, device=device, dtype=torch.bfloat16)
        v = torch.randn(1, 4, 2048, 64, device=device, dtype=torch.bfloat16)
        ks, ke = _make_doc_bounds(1, 512, 2048, device)
        comp = torch.compile(cur, fullgraph=True)
        comp(q, k, v, ks, ke).sum().backward()

    if do_bench:
        q = torch.randn(1, 8, 512, 64, device=device, requires_grad=True)
        k = torch.randn(1, 4, 2048, 64, device=device, dtype=torch.bfloat16)
        v = torch.randn(1, 4, 2048, 64, device=device, dtype=torch.bfloat16)
        ks, ke = _make_doc_bounds(1, 512, 2048, device)
        dy = torch.randn_like(q)
        t_tor = _bench_us(lambda: tor(q, k, v, ks, ke).backward(dy), warmup=5, iters=20)
        t_cur = _bench_us(lambda: cur(q, k, v, ks, ke).backward(dy), warmup=5, iters=20)
        print(f"  bombardier_critic_cross_attn(512)  | torch={t_tor:8.1f} us | custom={t_cur:7.1f} us | {t_tor/t_cur:6.2f}x")

        qd = torch.randn(1, 8, 1, 64, device=device, requires_grad=True)
        kd = torch.randn(1, 4, 512, 64, device=device, dtype=torch.bfloat16)
        vd = torch.randn(1, 4, 512, 64, device=device, dtype=torch.bfloat16)
        ksd = torch.zeros((1, 1), dtype=torch.int32, device=device)
        ked = torch.full((1, 1), 511, dtype=torch.int32, device=device)
        dyd = torch.randn_like(qd)
        t_td = _bench_us(lambda: tor(qd, kd, vd, ksd, ked).backward(dyd))
        t_cd = _bench_us(lambda: cur(qd, kd, vd, ksd, ked).backward(dyd))
        print(f"  bombardier_critic_cross_attn(dec)  | torch={t_td:8.1f} us | custom={t_cd:7.1f} us | {t_td/t_cd:6.2f}x")


def verify_critic_swiglu_scaled(backend: str, device: torch.device, check_compile: bool, do_bench: bool):
    ref = get_op("bombardier_critic_swiglu_scaled", "ref")
    tor = get_op("bombardier_critic_swiglu_scaled", "torch")
    cur = get_op("bombardier_critic_swiglu_scaled", backend)

    for dtype in (torch.float32, torch.bfloat16):
        tol = 1e-4 if dtype == torch.float32 else 2e-2
        torch.manual_seed(31)
        g_r = torch.randn(1, 512, 1024, device=device, dtype=dtype, requires_grad=True)
        u_r = torch.randn(1, 512, 1024, device=device, dtype=dtype, requires_grad=True)
        sg, su, sd = (torch.tensor(v, device=device) for v in (0.6, 0.7, 0.5))
        g_c = g_r.detach().clone().requires_grad_(True)
        u_c = u_r.detach().clone().requires_grad_(True)
        dy = torch.randn_like(g_r)

        yr = ref(g_r, u_r, sg, su, sd)
        yc = cur(g_c, u_c, sg, su, sd)
        yr.backward(dy)
        yc.backward(dy)
        assert _max_err(yr, yc) < tol
        assert _max_err(g_r.grad, g_c.grad) < tol * 2
        assert _max_err(u_r.grad, u_c.grad) < tol * 2

    if check_compile:
        g = torch.randn(1, 512, 1024, device=device, requires_grad=True)
        u = torch.randn(1, 512, 1024, device=device, requires_grad=True)
        sg, su, sd = (torch.tensor(v, device=device) for v in (0.6, 0.7, 0.5))
        torch.compile(cur, fullgraph=True)(g, u, sg, su, sd).sum().backward()

    if do_bench:
        g = torch.randn(1, 512, 1024, device=device, requires_grad=True)
        u = torch.randn(1, 512, 1024, device=device, requires_grad=True)
        sg, su, sd = (torch.tensor(v, device=device) for v in (0.6, 0.7, 0.5))
        dy = torch.randn_like(g)
        t_tor = _bench_us(lambda: tor(g, u, sg, su, sd).backward(dy))
        t_cur = _bench_us(lambda: cur(g, u, sg, su, sd).backward(dy))
        print(f"  bombardier_critic_swiglu_scaled    | torch={t_tor:8.1f} us | custom={t_cur:7.1f} us | {t_tor/t_cur:6.2f}x")


def verify_precond_gate(backend: str, device: torch.device, check_compile: bool, do_bench: bool):
    ref = get_op("bombardier_precond_gate", "ref")
    tor = get_op("bombardier_precond_gate", "torch")
    cur = get_op("bombardier_precond_gate", backend)

    for dtype in (torch.float32, torch.bfloat16):
        tol = 1e-4 if dtype == torch.float32 else 2e-2
        torch.manual_seed(37)
        p_r = (torch.randn(1, 512, 512, device=device, dtype=dtype) * 2.5).requires_grad_(True)
        g_r = torch.randn(1, 512, 512, device=device, dtype=dtype, requires_grad=True)
        p_c = p_r.detach().clone().requires_grad_(True)
        g_c = g_r.detach().clone().requires_grad_(True)
        dy = torch.randn_like(g_r)

        yr = ref(p_r, g_r, 2.0)
        yc = cur(p_c, g_c, 2.0)
        yr.backward(dy)
        yc.backward(dy)
        assert _max_err(yr, yc) < tol
        assert _max_err(p_r.grad, p_c.grad) < tol * 2
        assert _max_err(g_r.grad, g_c.grad) < tol * 2

    if check_compile:
        p = torch.randn(1, 512, 512, device=device, requires_grad=True)
        g = torch.randn(1, 512, 512, device=device, requires_grad=True)
        torch.compile(lambda a, b: cur(a, b, 2.0), fullgraph=True)(p, g).sum().backward()

    if do_bench:
        p = torch.randn(1, 512, 512, device=device, requires_grad=True)
        g = torch.randn(1, 512, 512, device=device, requires_grad=True)
        dy = torch.randn_like(g)
        t_tor = _bench_us(lambda: tor(p, g, 2.0).backward(dy))
        t_cur = _bench_us(lambda: cur(p, g, 2.0).backward(dy))
        print(f"  bombardier_precond_gate            | torch={t_tor:8.1f} us | custom={t_cur:7.1f} us | {t_tor/t_cur:6.2f}x")


def verify_tangent_sphere_step(backend: str, device: torch.device, check_compile: bool, do_bench: bool):
    ref = get_op("bombardier_tangent_sphere_step", "ref")
    tor = get_op("bombardier_tangent_sphere_step", "torch")
    cur = get_op("bombardier_tangent_sphere_step", backend)

    for dtype in (torch.float32, torch.bfloat16):
        tol = 1e-4 if dtype == torch.float32 else 2.5e-2
        for shape in ((1, 1, 32), (1, 512, 512), (2, 16, 768)):
            for sign in (-1.0, 1.0):
                torch.manual_seed(41)
                h_r = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
                g_r = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
                le_r = torch.tensor(-1.8, device=device, dtype=torch.float32, requires_grad=True)
                h_c = h_r.detach().clone().requires_grad_(True)
                g_c = g_r.detach().clone().requires_grad_(True)
                le_c = le_r.detach().clone().requires_grad_(True)
                dy = torch.randn(shape, device=device, dtype=dtype)

                yr = ref(h_r, g_r, le_r, 0.1, 1e-6, sign)
                yc = cur(h_c, g_c, le_c, 0.1, 1e-6, sign)
                yr.backward(dy)
                yc.backward(dy)
                assert _max_err(yr, yc) < tol, f"tangent fwd err={_max_err(yr, yc)}"
                assert _max_err(h_r.grad, h_c.grad) < tol * 3, f"tangent dh err={_max_err(h_r.grad, h_c.grad)}"
                assert _max_err(g_r.grad, g_c.grad) < tol * 3, f"tangent dg err={_max_err(g_r.grad, g_c.grad)}"
                assert _max_err(le_r.grad, le_c.grad) < tol * 20, f"tangent dle err={_max_err(le_r.grad, le_c.grad)}"

    if check_compile:
        h = torch.randn(1, 512, 512, device=device, requires_grad=True)
        g = torch.randn(1, 512, 512, device=device, requires_grad=True)
        le = torch.tensor(-1.8, device=device, requires_grad=True)
        torch.compile(lambda a, b, c: cur(a, b, c, 0.1, 1e-6, -1.0), fullgraph=True)(h, g, le).sum().backward()

    if do_bench:
        h = torch.randn(1, 512, 512, device=device, requires_grad=True)
        g = torch.randn(1, 512, 512, device=device, requires_grad=True)
        le = torch.tensor(-1.8, device=device, requires_grad=True)
        dy = torch.randn_like(h)
        t_tor = _bench_us(lambda: tor(h, g, le, 0.1, 1e-6, -1.0).backward(dy))
        t_cur = _bench_us(lambda: cur(h, g, le, 0.1, 1e-6, -1.0).backward(dy))
        print(f"  bombardier_tangent_sphere_step     | torch={t_tor:8.1f} us | custom={t_cur:7.1f} us | {t_tor/t_cur:6.2f}x")


def verify_lane_pool(backend: str, device: torch.device, check_compile: bool, do_bench: bool):
    ref = get_op("bombardier_lane_pool", "ref")
    tor = get_op("bombardier_lane_pool", "torch")
    cur = get_op("bombardier_lane_pool", backend)

    for dtype in (torch.float32, torch.bfloat16):
        tol = 1e-4 if dtype == torch.float32 else 2.5e-2
        torch.manual_seed(43)
        l_r = torch.randn(1, 512, 4, 512, device=device, dtype=dtype, requires_grad=True)
        w_r = (torch.randn(4, 512, device=device, dtype=torch.float32) * 0.1).requires_grad_(True)
        b_r = torch.randn(4, device=device, dtype=torch.float32, requires_grad=True)
        l_c = l_r.detach().clone().requires_grad_(True)
        w_c = w_r.detach().clone().requires_grad_(True)
        b_c = b_r.detach().clone().requires_grad_(True)
        dy = torch.randn(1, 512, 512, device=device, dtype=dtype)

        yr = ref(l_r, w_r, b_r, 1e-6)
        yc = cur(l_c, w_c, b_c, 1e-6)
        yr.backward(dy)
        yc.backward(dy)
        assert _max_err(yr, yc) < tol, f"lane_pool ({dtype}) fwd err={_max_err(yr, yc)}"
        assert _max_err(l_r.grad, l_c.grad) < tol * 3, f"lane_pool ({dtype}) dl err={_max_err(l_r.grad, l_c.grad)}"
        assert _max_err(w_r.grad, w_c.grad) < tol * 15, f"lane_pool ({dtype}) dw err={_max_err(w_r.grad, w_c.grad)}"
        assert _max_err(b_r.grad, b_c.grad) < tol * 15, f"lane_pool ({dtype}) db err={_max_err(b_r.grad, b_c.grad)}"

    if check_compile:
        l = torch.randn(1, 512, 4, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(4, 512, device=device, requires_grad=True)
        b = torch.randn(4, device=device, requires_grad=True)
        torch.compile(lambda a, bw, bb: cur(a, bw, bb, 1e-6), fullgraph=True)(l, w, b).sum().backward()

    if do_bench:
        l = torch.randn(1, 2048, 4, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(4, 512, device=device, requires_grad=True)
        b = torch.randn(4, device=device, requires_grad=True)
        dy = torch.randn(1, 2048, 512, device=device, dtype=torch.bfloat16)
        t_tor = _bench_us(lambda: tor(l, w, b, 1e-6).backward(dy))
        t_cur = _bench_us(lambda: cur(l, w, b, 1e-6).backward(dy))
        print(f"  bombardier_lane_pool               | torch={t_tor:8.1f} us | custom={t_cur:7.1f} us | {t_tor/t_cur:6.2f}x")


def verify_anchor_exit_norm(backend: str, device: torch.device, check_compile: bool, do_bench: bool):
    ref = get_op("bombardier_anchor_exit_norm", "ref")
    tor = get_op("bombardier_anchor_exit_norm", "torch")
    cur = get_op("bombardier_anchor_exit_norm", backend)

    for dtype in (torch.float32, torch.bfloat16):
        tol = 1e-4 if dtype == torch.float32 else 3e-2
        for ex_norm in (True, False):
            torch.manual_seed(47)
            gr = torch.randn(1, 256, 512, device=device, dtype=dtype, requires_grad=True)
            pr = torch.randn(1, 256, 512, device=device, dtype=dtype, requires_grad=True)
            hr = torch.randn(1, 256, 512, device=device, dtype=dtype, requires_grad=True)
            wr = torch.randn(512, device=device, dtype=dtype, requires_grad=True)
            gc = gr.detach().clone().requires_grad_(True)
            pc = pr.detach().clone().requires_grad_(True)
            hc = hr.detach().clone().requires_grad_(True)
            wc = wr.detach().clone().requires_grad_(True)
            dx = torch.randn_like(pr)
            dz = torch.randn_like(pr)

            xr, zr = ref(gr, pr, hr, wr, ex_norm, 0.25, 1e-6)
            xc, zc = cur(gc, pc, hc, wc, ex_norm, 0.25, 1e-6)
            (xr * dx + zr * dz).sum().backward()
            (xc * dx + zc * dz).sum().backward()
            _assert_close(xr, xc, dtype, scale=2.0, label=f"anchor_exit x ({dtype}, {ex_norm})")
            _assert_close(zr, zc, dtype, scale=2.5, label=f"anchor_exit z ({dtype}, {ex_norm})")
            _assert_close(gr.grad, gc.grad, dtype, scale=2.5, label=f"anchor_exit dg ({dtype}, {ex_norm})")
            _assert_close(pr.grad, pc.grad, dtype, scale=2.5, label=f"anchor_exit dp ({dtype}, {ex_norm})")
            _assert_close(hr.grad, hc.grad, dtype, scale=2.5, label=f"anchor_exit dh ({dtype}, {ex_norm})")
            _assert_close(wr.grad, wc.grad, dtype, scale=12.0 if dtype == torch.bfloat16 else 2.5, label=f"anchor_exit dw ({dtype}, {ex_norm})")

    if check_compile:
        g = torch.randn(1, 2048, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
        p = torch.randn(1, 2048, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
        h = torch.randn(1, 2048, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(512, device=device, dtype=torch.bfloat16, requires_grad=True)
        comp = torch.compile(lambda a, b, c, d: cur(a, b, c, d, True, 0.25, 1e-6), fullgraph=True)
        x, z = comp(g, p, h, w)
        (x.sum() + z.sum()).backward()

    if do_bench:
        g = torch.randn(1, 2048, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
        p = torch.randn(1, 2048, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
        h = torch.randn(1, 2048, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(512, device=device, dtype=torch.bfloat16, requires_grad=True)
        dx = torch.randn_like(p)
        dz = torch.randn_like(p)
        t_tor = _bench_us(lambda: torch.autograd.backward(tor(g, p, h, w, True, 0.25, 1e-6), (dx, dz)))
        t_cur = _bench_us(lambda: torch.autograd.backward(cur(g, p, h, w, True, 0.25, 1e-6), (dx, dz)))
        print(f"  bombardier_anchor_exit_norm        | torch={t_tor:8.1f} us | custom={t_cur:7.1f} us | {t_tor/t_cur:6.2f}x")


def verify_decode_ops(backend: str, device: torch.device, check_compile: bool, do_bench: bool):
    eg_ref = get_op("bombardier_critic_energy_grad_decode", "ref")
    eg_tor = get_op("bombardier_critic_energy_grad_decode", "torch")
    eg_cur = get_op("bombardier_critic_energy_grad_decode", backend)
    rm_ref = get_op("bombardier_riemannian_step_decode", "ref")
    rm_tor = get_op("bombardier_riemannian_step_decode", "torch")
    rm_cur = get_op("bombardier_riemannian_step_decode", backend)

    for b, nq, klen, d, f, de, hq, hkv, dh, rdim, kvdt in (
        (1, 1, 512, 512, 1024, 128, 8, 4, 64, 32, torch.bfloat16),
        (1, 4, 512, 512, 1024, 128, 8, 4, 64, 32, torch.bfloat16),
        (2, 2, 64, 32, 64, 16, 4, 2, 8, 4, torch.float32),
    ):
        torch.manual_seed(53)
        h = torch.randn(b, nq, d, device=device)
        k_mem = torch.randn(b, hkv, klen, dh, device=device, dtype=kvdt)
        v_mem = torch.randn(b, hkv, klen, dh, device=device, dtype=kvdt)
        ang = torch.randn(b, 1, nq, dh // 2, device=device)
        qc, qs = ang.cos(), ang.sin()
        ks, ke = _make_doc_bounds(b, nq, klen, device)

        def _blk():
            return (
                torch.randn(d, device=device),
                torch.randn(d, d, device=device) * 0.05,
                torch.randn(dh, device=device),
                torch.randn(d, d, device=device) * 0.05,
                torch.randn(d, device=device),
                torch.randn(f, d, device=device) * 0.05,
                torch.randn(f, d, device=device) * 0.05,
                torch.randn(d, f, device=device) * 0.05,
                torch.tensor([0.8, 0.9, 0.7, 0.85, 0.75], device=device),
            )

        b0 = _blk()
        b1 = _blk()
        we = torch.randn(de, d, device=device) * 0.05

        with torch.inference_mode():
            for comp_g in (True, False):
                er, gr = eg_ref(h, k_mem, v_mem, qc, qs, ks, ke, *b0, *b1, we, rdim, 1e-6, comp_g)
                ec, gc = eg_cur(h, k_mem, v_mem, qc, qs, ks, ke, *b0, *b1, we, rdim, 1e-6, comp_g)
                assert _max_err(er, ec) < 2e-4, f"decode energy ({b},{nq}) err={_max_err(er, ec)}"
                assert _max_err(gr, gc) < 2e-4, f"decode grad_h ({b},{nq}) err={_max_err(gr, gc)}"

        wp1 = torch.randn(d // 8, d, device=device) * 0.05
        wp2 = torch.randn(d, d // 8, device=device) * 0.05
        bp2 = torch.full((d,), 0.54, device=device)
        wt = torch.eye(d, device=device) + 0.01 * torch.randn(d, d, device=device)
        le = torch.tensor(-1.8, device=device)
        gh = torch.randn_like(h)

        with torch.inference_mode():
            for sign in (-1.0, 1.0):
                yr = rm_ref(h, gh, wp1, wp2, bp2, wt, le, 2.0, 0.1, 1e-6, sign)
                yc = rm_cur(h, gh, wp1, wp2, bp2, wt, le, 2.0, 0.1, 1e-6, sign)
                assert _max_err(yr, yc) < 2e-4, f"riem_decode ({b},{nq},sign={sign}) err={_max_err(yr, yc)}"

    if check_compile:
        torch.manual_seed(59)
        h = torch.randn(1, 1, 512, device=device)
        k_mem = torch.randn(1, 4, 512, 64, device=device, dtype=torch.bfloat16)
        v_mem = torch.randn(1, 4, 512, 64, device=device, dtype=torch.bfloat16)
        ang = torch.randn(1, 1, 1, 32, device=device)
        ks = torch.zeros((1, 1), dtype=torch.int32, device=device)
        ke = torch.full((1, 1), 511, dtype=torch.int32, device=device)
        b0 = (
            torch.randn(512, device=device), torch.randn(512, 512, device=device) * 0.05,
            torch.randn(64, device=device), torch.randn(512, 512, device=device) * 0.05,
            torch.randn(512, device=device), torch.randn(1024, 512, device=device) * 0.05,
            torch.randn(1024, 512, device=device) * 0.05, torch.randn(512, 1024, device=device) * 0.05,
            torch.ones(5, device=device),
        )
        we = torch.randn(128, 512, device=device) * 0.05
        with torch.no_grad():
            torch.compile(lambda *a: eg_cur(*a, 32, 1e-6, True), fullgraph=True)(
                h, k_mem, v_mem, ang.cos(), ang.sin(), ks, ke, *b0, *b0, we
            )
            wp1 = torch.randn(64, 512, device=device) * 0.05
            wp2 = torch.randn(512, 64, device=device) * 0.05
            bp2 = torch.full((512,), 0.54, device=device)
            wt = torch.eye(512, device=device)
            le = torch.tensor(-1.8, device=device)
            torch.compile(lambda *a: rm_cur(*a, 2.0, 0.1, 1e-6, -1.0), fullgraph=True)(
                h, h, wp1, wp2, bp2, wt, le
            )

    if do_bench:
        torch.manual_seed(61)
        for label, nq in (("dec1", 1), ("bok4", 4)):
            h = torch.randn(1, nq, 512, device=device)
            k_mem = torch.randn(1, 4, 512, 64, device=device, dtype=torch.bfloat16)
            v_mem = torch.randn(1, 4, 512, 64, device=device, dtype=torch.bfloat16)
            ang = torch.randn(1, 1, nq, 32, device=device)
            qc, qs = ang.cos(), ang.sin()
            ks = torch.zeros((1, nq), dtype=torch.int32, device=device)
            ke = torch.full((1, nq), 511, dtype=torch.int32, device=device)
            b0 = (
                torch.randn(512, device=device), torch.randn(512, 512, device=device) * 0.05,
                torch.randn(64, device=device), torch.randn(512, 512, device=device) * 0.05,
                torch.randn(512, device=device), torch.randn(1024, 512, device=device) * 0.05,
                torch.randn(1024, 512, device=device) * 0.05, torch.randn(512, 1024, device=device) * 0.05,
                torch.ones(5, device=device),
            )
            we = torch.randn(128, 512, device=device) * 0.05
            with torch.no_grad():
                t_tor = _bench_us(lambda: eg_tor(h, k_mem, v_mem, qc, qs, ks, ke, *b0, *b0, we, 32, 1e-6, True), warmup=3, iters=15)
                t_cur = _bench_us(lambda: eg_cur(h, k_mem, v_mem, qc, qs, ks, ke, *b0, *b0, we, 32, 1e-6, True))
                print(f"  bombardier_critic_eg_decode({label})  | torch={t_tor:8.1f} us | custom={t_cur:7.1f} us | {t_tor/t_cur:6.2f}x")

            wp1 = torch.randn(64, 512, device=device) * 0.05
            wp2 = torch.randn(512, 64, device=device) * 0.05
            bp2 = torch.full((512,), 0.54, device=device)
            wt = torch.eye(512, device=device)
            le = torch.tensor(-1.8, device=device)
            gh = torch.randn_like(h)
            with torch.no_grad():
                t_tor = _bench_us(lambda: rm_tor(h, gh, wp1, wp2, bp2, wt, le, 2.0, 0.1, 1e-6, -1.0))
                t_cur = _bench_us(lambda: rm_cur(h, gh, wp1, wp2, bp2, wt, le, 2.0, 0.1, 1e-6, -1.0))
                print(f"  bombardier_riem_step_decode({label})  | torch={t_tor:8.1f} us | custom={t_cur:7.1f} us | {t_tor/t_cur:6.2f}x")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["ref", "torch", "custom"], default="custom")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--sanitizer", action="store_true")
    ap.add_argument("--no-bench", action="store_true")
    args = ap.parse_args()

    if args.sanitizer:
        cmd = [
            "compute-sanitizer",
            "--tool",
            "memcheck",
            "--error-exitcode",
            "1",
            sys.executable,
            "-m",
            "models.bombardier30.kernels.verify",
            "--backend",
            args.backend,
            "--no-bench",
        ]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    do_bench = (not args.no_bench) and device.type == "cuda"
    print(f"Verifying Bombardier-30M kernels | backend={args.backend} | device={device} | compile={args.compile}")

    verify_critic_block_sigmas(args.backend, device, args.compile, do_bench)
    verify_critic_q_norm_rope(args.backend, device, args.compile, do_bench)
    verify_critic_cross_attn(args.backend, device, args.compile, do_bench)
    verify_critic_swiglu_scaled(args.backend, device, args.compile, do_bench)
    verify_precond_gate(args.backend, device, args.compile, do_bench)
    verify_tangent_sphere_step(args.backend, device, args.compile, do_bench)
    verify_lane_pool(args.backend, device, args.compile, do_bench)
    verify_anchor_exit_norm(args.backend, device, args.compile, do_bench)
    verify_decode_ops(args.backend, device, args.compile, do_bench)
    print(f"ALL {len(ALL_OPS)} BOMBARDIER-30M KERNEL CHECKS PASSED!")


if __name__ == "__main__":
    main()
