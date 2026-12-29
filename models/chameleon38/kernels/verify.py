"""5-stage verification & profiling harness for Chameleon-38M Blackwell (sm_120) CUDA kernels.

Usage (on popos):
  python -m models.chameleon38.kernels.verify --op all --backend custom
  python -m models.chameleon38.kernels.verify --op all --backend custom --sanitizer
  python -m models.chameleon38.kernels.verify --op all --backend custom --bench --profile
  python -m models.chameleon38.kernels.verify --e2e
"""

from __future__ import annotations

import argparse
import subprocess
import sys

import torch

import models.chameleon38.kernels  # noqa: F401
from models.chameleon38.config import Chameleon38ModelConfig
from models.chameleon38.model import Chameleon38Transformer
from models.chameleon38.train import chameleon38_custom_kernels
from shared.blocks import build_rope_cache
from shared.kernels.registry import KernelConfig, get_op

ALL_OPS = (
    "chameleon_cheb_synth",
    "chameleon_mhc_prep",
    "chameleon_lane_combine_rmsnorm",
    "chameleon_qnorm_partial_rope",
    "chameleon_swiglu",
    "chameleon_ode_lerp",
    "chameleon_ortho_loss",
)
EDGE_N = (1, 17, 255, 256, 257, 1024)


def _assert_close(a: torch.Tensor, b: torch.Tensor, *, atol: float, rtol: float, label: str) -> None:
    diff = (a.float() - b.float()).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    ref_scale = float(b.float().abs().max().item()) if b.numel() else 0.0
    if not torch.allclose(a.float(), b.float(), atol=atol, rtol=rtol):
        raise AssertionError(
            f"{label} mismatch: max_abs={max_abs:.3e} (ref_max={ref_scale:.3e}, atol={atol}, rtol={rtol})"
        )


def verify_cheb_synth(backend: str, *, quick: bool = False) -> None:
    ref_fn = get_op("chameleon_cheb_synth", "ref")
    tst_fn = get_op("chameleon_cheb_synth", backend)
    shapes = ((1, 6, 17, 13), (9, 6, 64, 64)) if quick else (
        (1, 6, 1, 1),
        (1, 6, 17, 13),
        (4, 6, 255, 31),
        (12, 6, 64, 64),
        (12, 6, 512, 512),
    )

    for out_dtype, f_atol, f_rtol, b_atol, b_rtol in (
        (torch.float32, 1e-4, 1e-4, 2e-4, 2e-4),
        (torch.bfloat16, 2e-2, 2e-2, 3e-2, 3e-2),
    ):
        for l_dim, k_dim, out_d, in_d in shapes:
            torch.manual_seed(101 + l_dim * 7 + out_d)
            coeffs = torch.randn(l_dim, k_dim, device="cuda", dtype=torch.float32)
            coeffs = coeffs / coeffs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            w_basis = torch.randn(k_dim, out_d, in_d, device="cuda", dtype=torch.float32) * 0.02

            for squeeze in (False, True) if l_dim == 1 else (False,):
                c_r = (coeffs.squeeze(0) if squeeze else coeffs).clone().requires_grad_(True)
                w_r = w_basis.clone().requires_grad_(True)
                c_t = c_r.detach().clone().requires_grad_(True)
                w_t = w_r.detach().clone().requires_grad_(True)

                o_r = ref_fn(c_r, w_r, out_dtype=out_dtype)
                o_t = tst_fn(c_t, w_t, out_dtype=out_dtype)
                tag = f"cheb_synth({out_dtype}, L={l_dim}, K={k_dim}, {out_d}x{in_d}, sq={squeeze})"
                _assert_close(o_t, o_r, atol=f_atol, rtol=f_rtol, label=f"{tag} fwd")

                g = torch.randn_like(o_r)
                (o_r * g).sum().backward()
                (o_t * g).sum().backward()
                dc_atol = b_atol if out_dtype == torch.float32 else max(b_atol, 1e-3 * ((out_d * in_d) ** 0.5))
                _assert_close(c_t.grad, c_r.grad, atol=dc_atol, rtol=b_rtol, label=f"{tag} d_coeffs")
                _assert_close(w_t.grad, w_r.grad, atol=b_atol, rtol=b_rtol, label=f"{tag} d_w_basis")

    # torch.compile(fullgraph=True) + autocast
    c = torch.randn(9, 6, device="cuda", dtype=torch.float32, requires_grad=True)
    w = (torch.randn(6, 128, 64, device="cuda", dtype=torch.float32) * 0.02).requires_grad_(True)
    compiled = torch.compile(lambda ci, wi: tst_fn(ci, wi, out_dtype=torch.bfloat16), fullgraph=True)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = compiled(c, w)
    out.float().sum().backward()
    assert c.grad is not None and w.grad is not None and torch.isfinite(c.grad).all() and torch.isfinite(w.grad).all()
    print(f"[PASS] chameleon_cheb_synth ({backend}): FP32, BF16, vec4+scalar, compile(fullgraph=True)")


def verify_mhc_prep(backend: str, *, quick: bool = False) -> None:
    ref_fn = get_op("chameleon_mhc_prep", "ref")
    tst_fn = get_op("chameleon_mhc_prep", backend)
    ns = (1, 17, 257) if quick else EDGE_N

    for dtype, f_atol, f_rtol, b_atol, b_rtol in (
        (torch.float32, 1e-4, 1e-4, 2e-4, 2e-4),
        (torch.bfloat16, 2e-2, 2e-2, 3e-2, 3e-2),
    ):
        for d in (64, 512):
            for n in ns:
                torch.manual_seed(202 + n + d)
                l_r = (torch.randn(1, n, 4, d, device="cuda", dtype=dtype) * 0.5).requires_grad_(True)
                h_r = (torch.randn(1, n, d, device="cuda", dtype=dtype) * 0.5).requires_grad_(True)
                l_t = l_r.detach().clone().requires_grad_(True)
                h_t = h_r.detach().clone().requires_grad_(True)

                rl_r, rd_r = ref_fn(l_r, h_r, 1e-6)
                rl_t, rd_t = tst_fn(l_t, h_t, 1e-6)
                tag = f"mhc_prep({dtype}, N={n}, D={d})"
                _assert_close(rl_t, rl_r, atol=f_atol, rtol=f_rtol, label=f"{tag} rms_l")
                _assert_close(rd_t, rd_r, atol=f_atol, rtol=f_rtol, label=f"{tag} rms_d")

                gl = torch.randn_like(rl_r)
                gd = torch.randn_like(rd_r)
                ((rl_r * gl).sum() + (rd_r * gd).sum()).backward()
                ((rl_t * gl).sum() + (rd_t * gd).sum()).backward()
                _assert_close(l_t.grad, l_r.grad, atol=b_atol, rtol=b_rtol, label=f"{tag} d_lanes")
                _assert_close(h_t.grad, h_r.grad, atol=b_atol, rtol=b_rtol, label=f"{tag} d_h_sync")

    compiled = torch.compile(lambda l, h: tst_fn(l, h, 1e-6), fullgraph=True)
    l = torch.randn(2, 32, 4, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    h = torch.randn(2, 32, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        rl, rd = compiled(l, h)
    (rl.float().sum() + rd.float().sum()).backward()
    assert l.grad is not None and h.grad is not None and torch.isfinite(l.grad).all()
    print(f"[PASS] chameleon_mhc_prep ({backend}): FP32, BF16, D=64/512, compile(fullgraph=True)")


def verify_lane_combine_rmsnorm(backend: str, *, quick: bool = False) -> None:
    ref_fn = get_op("chameleon_lane_combine_rmsnorm", "ref")
    tst_fn = get_op("chameleon_lane_combine_rmsnorm", backend)
    ns = (1, 17, 257) if quick else EDGE_N

    for dtype, f_atol, f_rtol, b_atol, b_rtol in (
        (torch.float32, 1e-4, 1e-4, 3e-4, 3e-4),
        (torch.bfloat16, 2e-2, 2e-2, 4e-2, 4e-2),
    ):
        for d in (64, 512):
            for n in ns:
                torch.manual_seed(303 + n + d)
                l_r = (torch.randn(1, n, 4, d, device="cuda", dtype=dtype) * 0.5).requires_grad_(True)
                a_r = torch.softmax(torch.randn(1, n, 4, device="cuda", dtype=torch.float32), dim=-1).requires_grad_(True)
                w_r = (torch.randn(d, device="cuda", dtype=torch.float32) * 0.1 + 1.0).requires_grad_(True)
                l_t = l_r.detach().clone().requires_grad_(True)
                a_t = a_r.detach().clone().requires_grad_(True)
                w_t = w_r.detach().clone().requires_grad_(True)

                z_r = ref_fn(l_r, a_r, w_r, 1e-6)
                z_t = tst_fn(l_t, a_t, w_t, 1e-6)
                tag = f"lane_combine_rmsnorm({dtype}, N={n}, D={d})"
                _assert_close(z_t, z_r, atol=f_atol, rtol=f_rtol, label=f"{tag} fwd")

                gz = torch.randn_like(z_r)
                (z_r * gz).sum().backward()
                (z_t * gz).sum().backward()
                _assert_close(l_t.grad, l_r.grad, atol=b_atol, rtol=b_rtol, label=f"{tag} d_lanes")
                da_atol = b_atol if dtype == torch.float32 else max(b_atol, 0.01 * (d ** 0.5))
                dw_atol = b_atol if dtype == torch.float32 else max(b_atol, 0.015 * (n ** 0.5))
                _assert_close(a_t.grad, a_r.grad, atol=da_atol, rtol=b_rtol, label=f"{tag} d_alpha")
                _assert_close(w_t.grad, w_r.grad, atol=dw_atol, rtol=b_rtol, label=f"{tag} d_weight")

    compiled = torch.compile(lambda l, a, w: tst_fn(l, a, w, 1e-6), fullgraph=True)
    l = torch.randn(2, 32, 4, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    a = torch.softmax(torch.randn(2, 32, 4, device="cuda", dtype=torch.float32), dim=-1).requires_grad_(True)
    w = torch.ones(512, device="cuda", dtype=torch.float32, requires_grad=True)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        z = compiled(l, a, w)
    z.float().sum().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (l, a, w))
    print(f"[PASS] chameleon_lane_combine_rmsnorm ({backend}): FP32, BF16, D=64/512, compile(fullgraph=True)")


def verify_qnorm_partial_rope(backend: str, *, quick: bool = False) -> None:
    ref_fn = get_op("chameleon_qnorm_partial_rope", "ref")
    tst_fn = get_op("chameleon_qnorm_partial_rope", backend)
    ts = (1, 17, 129) if quick else (1, 17, 64, 255, 257)

    for dtype, f_atol, f_rtol, b_atol, b_rtol in (
        (torch.float32, 1e-4, 1e-4, 3e-4, 3e-4),
        (torch.bfloat16, 2e-2, 2e-2, 4e-2, 4e-2),
    ):
        for d, rot in ((16, 8), (64, 32), (64, 0), (64, 64)):
            cos_full, sin_full = build_rope_cache(300, d, 10000.0, torch.device("cuda"))
            for t_len in ts:
                torch.manual_seed(404 + t_len + d + rot)
                q_r = (torch.randn(2, 8, t_len, d, device="cuda", dtype=dtype) * 0.5).requires_grad_(True)
                w_r = (torch.randn(d, device="cuda", dtype=torch.float32) * 0.1 + 1.0).requires_grad_(True)
                q_t = q_r.detach().clone().requires_grad_(True)
                w_t = w_r.detach().clone().requires_grad_(True)
                cos = cos_full[:, :, :t_len, :]
                sin = sin_full[:, :, :t_len, :]

                o_r = ref_fn(q_r, w_r, cos, sin, rot, 1e-6)
                o_t = tst_fn(q_t, w_t, cos, sin, rot, 1e-6)
                tag = f"qnorm_rope({dtype}, T={t_len}, D={d}, rot={rot})"
                _assert_close(o_t, o_r, atol=f_atol, rtol=f_rtol, label=f"{tag} fwd")

                go = torch.randn_like(o_r)
                (o_r * go).sum().backward()
                (o_t * go).sum().backward()
                _assert_close(q_t.grad, q_r.grad, atol=b_atol, rtol=b_rtol, label=f"{tag} d_q")
                dw_atol = b_atol if dtype == torch.float32 else max(b_atol, 0.02 * ((2 * 8 * t_len) ** 0.5))
                _assert_close(w_t.grad, w_r.grad, atol=dw_atol, rtol=b_rtol, label=f"{tag} d_weight")

    cos_full, sin_full = build_rope_cache(64, 64, 10000.0, torch.device("cuda"))
    compiled = torch.compile(lambda q, w, c, s: tst_fn(q, w, c, s, 32, 1e-6), fullgraph=True)
    q = torch.randn(2, 8, 32, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.ones(64, device="cuda", dtype=torch.float32, requires_grad=True)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = compiled(q, w, cos_full[:, :, :32, :], sin_full[:, :, :32, :])
    out.float().sum().backward()
    assert q.grad is not None and w.grad is not None and torch.isfinite(q.grad).all()
    print(f"[PASS] chameleon_qnorm_partial_rope ({backend}): FP32, BF16, rot=0/8/32/64, compile(fullgraph=True)")


def verify_swiglu(backend: str, *, quick: bool = False) -> None:
    ref_fn = get_op("chameleon_swiglu", "ref")
    tst_fn = get_op("chameleon_swiglu", backend)
    shapes = ((1, 17), (64, 1728)) if quick else ((1, 1), (1, 17), (17, 255), (256, 256), (257, 1728))

    for dtype, atol, rtol in ((torch.float32, 1e-5, 1e-5), (torch.bfloat16, 2e-2, 2e-2)):
        for s0, s1 in shapes:
            torch.manual_seed(505 + s0 + s1)
            g_r = torch.randn(s0, s1, device="cuda", dtype=dtype, requires_grad=True)
            u_r = torch.randn(s0, s1, device="cuda", dtype=dtype, requires_grad=True)
            g_t = g_r.detach().clone().requires_grad_(True)
            u_t = u_r.detach().clone().requires_grad_(True)

            o_r = ref_fn(g_r, u_r)
            o_t = tst_fn(g_t, u_t)
            _assert_close(o_t, o_r, atol=atol, rtol=rtol, label=f"swiglu({dtype}, {s0}x{s1}) fwd")

            dy = torch.randn_like(o_r)
            (o_r * dy).sum().backward()
            (o_t * dy).sum().backward()
            _assert_close(g_t.grad, g_r.grad, atol=atol, rtol=rtol, label=f"swiglu({dtype}, {s0}x{s1}) d_gate")
            _assert_close(u_t.grad, u_r.grad, atol=atol, rtol=rtol, label=f"swiglu({dtype}, {s0}x{s1}) d_up")

    compiled = torch.compile(tst_fn, fullgraph=True)
    g = torch.randn(32, 1728, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    u = torch.randn(32, 1728, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        compiled(g, u).float().sum().backward()
    assert g.grad is not None and u.grad is not None
    print(f"[PASS] chameleon_swiglu ({backend}): FP32, BF16, vec4+scalar, compile(fullgraph=True)")


def verify_ode_lerp(backend: str, *, quick: bool = False) -> None:
    ref_fn = get_op("chameleon_ode_lerp", "ref")
    tst_fn = get_op("chameleon_ode_lerp", backend)
    shapes = ((1, 17), (32, 512)) if quick else ((1, 1), (1, 17), (17, 255), (256, 512), (257, 512))

    for dtype, atol, rtol in ((torch.float32, 1e-5, 1e-5), (torch.bfloat16, 2e-2, 2e-2)):
        for dt in (0.0, 0.375, 0.75, 1.0):
            for s0, s1 in shapes:
                torch.manual_seed(606 + s0 + s1)
                a_r = torch.randn(s0, s1, device="cuda", dtype=dtype, requires_grad=True)
                b_r = torch.randn(s0, s1, device="cuda", dtype=dtype, requires_grad=True)
                a_t = a_r.detach().clone().requires_grad_(True)
                b_t = b_r.detach().clone().requires_grad_(True)

                o_r = ref_fn(a_r, b_r, dt)
                o_t = tst_fn(a_t, b_t, dt)
                _assert_close(o_t, o_r, atol=atol, rtol=rtol, label=f"ode_lerp({dtype}, dt={dt}, {s0}x{s1}) fwd")

                dy = torch.randn_like(o_r)
                (o_r * dy).sum().backward()
                (o_t * dy).sum().backward()
                if a_r.grad is not None:
                    _assert_close(a_t.grad, a_r.grad, atol=atol, rtol=rtol, label=f"ode_lerp d_a")
                if b_r.grad is not None:
                    _assert_close(b_t.grad, b_r.grad, atol=atol, rtol=rtol, label=f"ode_lerp d_b")

    compiled = torch.compile(lambda a, b: tst_fn(a, b, 0.75), fullgraph=True)
    a = torch.randn(32, 4, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(32, 4, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        compiled(a, b).float().sum().backward()
    assert a.grad is not None and b.grad is not None
    print(f"[PASS] chameleon_ode_lerp ({backend}): FP32, BF16, zero-saved-activation bwd, compile(fullgraph=True)")


def verify_ortho_loss(backend: str, *, quick: bool = False) -> None:
    ref_fn = get_op("chameleon_ortho_loss", "ref")
    tst_fn = get_op("chameleon_ortho_loss", backend)
    shapes = ((6, 17, 13), (6, 64, 128)) if quick else ((1, 8, 8), (6, 17, 13), (6, 64, 128), (6, 512, 1728))

    for dtype, atol, rtol in ((torch.float32, 1e-4, 1e-4), (torch.bfloat16, 2e-2, 2e-2)):
        for k, out_d, in_d in shapes:
            torch.manual_seed(707 + k + out_d)
            w_r = (torch.randn(k, out_d, in_d, device="cuda", dtype=dtype) * 0.02 + 0.005).requires_grad_(True)
            w_t = w_r.detach().clone().requires_grad_(True)

            l_r = ref_fn(w_r, 1e-8)
            l_t = tst_fn(w_t, 1e-8)
            tag = f"ortho_loss({dtype}, {k}x{out_d}x{in_d})"
            _assert_close(l_t, l_r, atol=atol, rtol=rtol, label=f"{tag} fwd")
            if k > 1:
                l_r.backward()
                l_t.backward()
                _assert_close(w_t.grad, w_r.grad, atol=atol, rtol=rtol, label=f"{tag} d_w")

    compiled = torch.compile(lambda w: tst_fn(w, 1e-8), fullgraph=True)
    w = (torch.randn(6, 128, 256, device="cuda", dtype=torch.float32) * 0.02).requires_grad_(True)
    compiled(w).backward()
    assert w.grad is not None and torch.isfinite(w.grad).all()
    print(f"[PASS] chameleon_ortho_loss ({backend}): FP32, BF16, analytical bwd, compile(fullgraph=True)")


VERIFIERS = {
    "chameleon_cheb_synth": verify_cheb_synth,
    "chameleon_mhc_prep": verify_mhc_prep,
    "chameleon_lane_combine_rmsnorm": verify_lane_combine_rmsnorm,
    "chameleon_qnorm_partial_rope": verify_qnorm_partial_rope,
    "chameleon_swiglu": verify_swiglu,
    "chameleon_ode_lerp": verify_ode_lerp,
    "chameleon_ortho_loss": verify_ortho_loss,
}


def _time_ms(fn, *, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def benchmark_ops(profile: bool = False) -> None:
    print("\n=== MICROBENCHMARK: Chameleon-38M Production Shape (B=4, T=2048, BF16 fwd+bwd) ===")
    B, T, K, D = 4, 2048, 4, 512
    device = torch.device("cuda")
    cos, sin = build_rope_cache(T, 64, 10000.0, device)

    cases = [
        (
            "chameleon_cheb_synth",
            lambda: (
                torch.randn(12, 6, device=device, dtype=torch.float32, requires_grad=True),
                (torch.randn(6, 1728, 512, device=device, dtype=torch.float32) * 0.02).requires_grad_(True),
            ),
            lambda fn, inps: fn(inps[0], inps[1], out_dtype=torch.bfloat16).float().sum(),
        ),
        (
            "chameleon_mhc_prep",
            lambda: (
                torch.randn(B, T, K, D, device=device, dtype=torch.bfloat16, requires_grad=True),
                torch.randn(B, T, D, device=device, dtype=torch.bfloat16, requires_grad=True),
            ),
            lambda fn, inps: sum(t.float().sum() for t in fn(inps[0], inps[1], 1e-6)),
        ),
        (
            "chameleon_lane_combine_rmsnorm",
            lambda: (
                torch.randn(B, T, K, D, device=device, dtype=torch.bfloat16, requires_grad=True),
                torch.softmax(torch.randn(B, T, K, device=device, dtype=torch.float32), dim=-1).requires_grad_(True),
                torch.ones(D, device=device, dtype=torch.float32, requires_grad=True),
            ),
            lambda fn, inps: fn(inps[0], inps[1], inps[2], 1e-6).float().sum(),
        ),
        (
            "chameleon_qnorm_partial_rope",
            lambda: (
                torch.randn(B, 8, T, 64, device=device, dtype=torch.bfloat16, requires_grad=True),
                torch.ones(64, device=device, dtype=torch.float32, requires_grad=True),
            ),
            lambda fn, inps: fn(inps[0], inps[1], cos, sin, 32, 1e-6).float().sum(),
        ),
        (
            "chameleon_swiglu",
            lambda: (
                torch.randn(B, T, 1728, device=device, dtype=torch.bfloat16, requires_grad=True),
                torch.randn(B, T, 1728, device=device, dtype=torch.bfloat16, requires_grad=True),
            ),
            lambda fn, inps: fn(inps[0], inps[1]).float().sum(),
        ),
        (
            "chameleon_ode_lerp",
            lambda: (
                torch.randn(B, T, K, D, device=device, dtype=torch.bfloat16, requires_grad=True),
                torch.randn(B, T, K, D, device=device, dtype=torch.bfloat16, requires_grad=True),
            ),
            lambda fn, inps: fn(inps[0], inps[1], 0.75).float().sum(),
        ),
        (
            "chameleon_ortho_loss",
            lambda: ((torch.randn(6, 512, 1728, device=device, dtype=torch.float32) * 0.02).requires_grad_(True),),
            lambda fn, inps: fn(inps[0], 1e-8),
        ),
    ]

    for op_name, make_fn, loss_fn in cases:
        t_fn = get_op(op_name, "torch")
        c_fn = get_op(op_name, "custom")

        def _make_runner(fn, inps):
            def _run():
                loss = loss_fn(fn, inps)
                loss.backward()
                for t in inps:
                    if t.grad is not None:
                        t.grad = None
            return _run

        t_eager = _time_ms(_make_runner(t_fn, make_fn()))
        t_cust = _time_ms(_make_runner(c_fn, make_fn()))
        print(f"  {op_name:32s}: torch={t_eager:6.3f} ms | custom={t_cust:6.3f} ms ({t_eager/t_cust:5.2f}x faster)")
        if profile:
            runner = _make_runner(c_fn, make_fn())
            runner()
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                runner()
                torch.cuda.synchronize()
            print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=6))


def benchmark_e2e() -> None:
    print("\n=== END-TO-END Chameleon-38M (B=4, T=2048, L=9 & L=12 Train + B=1, ctx=1024, L=9 Decode) ===")
    device = "cuda"
    cfg = Chameleon38ModelConfig(intra_doc_mask=True, grad_checkpoint_burrow=False)
    torch.manual_seed(1729)
    x = torch.randint(2, cfg.vocab_size, (4, 2048), device=device)
    y = torch.randint(2, cfg.vocab_size, (4, 2048), device=device)

    donor_only = KernelConfig(
        overrides={
            op: "custom"
            for op in (
                "trapdoor_sinkhorn",
                "trapdoor_mhc_scatter_combine",
                "trapdoor_mhc_mix_writeback",
                "mantis_compare_prep",
                "mantis_compare_writeback",
                "mantis_compare_decode",
            )
        }
    )

    configs = (
        ("torch", KernelConfig(default="torch")),
        ("donor_only", donor_only),
        ("full_custom", chameleon38_custom_kernels()),
    )

    results: dict[str, dict[str, float]] = {}
    for label, kcfg in configs:
        torch.manual_seed(1729)
        model = Chameleon38Transformer(cfg, kcfg).to(device).train()
        rec: dict[str, float] = {}
        for cyc in (9, 12):
            torch.cuda.reset_peak_memory_stats()

            def _step():
                model.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss, _ = model(x, y, cycles=cyc)
                    aux = model.auxiliary_loss()
                    if aux is not None:
                        loss = loss + aux
                loss.backward()
                return float(loss.item())

            val = _step()
            ms = _time_ms(_step, warmup=3, iters=8)
            peak_gib = torch.cuda.max_memory_reserved() / (1024**3)
            rec[f"ms_l{cyc}"] = ms
            rec[f"gib_l{cyc}"] = peak_gib
            rec[f"loss_l{cyc}"] = val

        # B=1 decode benchmark (ctx=1024, L=9, materialized)
        model.eval()
        prompt = torch.randint(2, cfg.vocab_size, (1, 1024), device=device)
        tok = torch.randint(2, cfg.vocab_size, (1, 1), device=device)
        cache = model.make_cache(batch_size=1, max_seq_len=1100, dtype=torch.bfloat16, device=device)
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            model(prompt, cycles=0, cache=cache, prefix_only=True)

            def _dec():
                cache.seq_len = 1024
                model(tok, cycles=9, cache=cache)

            dec_ms = _time_ms(_dec, warmup=10, iters=50)
        rec["dec_ms"] = dec_ms
        results[label] = rec
        print(
            f"  {label:11s} | L9={rec['ms_l9']:6.2f} ms ({8192/(rec['ms_l9']/1000):7,.0f} tok/s, {rec['gib_l9']:.2f} GiB) | "
            f"L12={rec['ms_l12']:6.2f} ms ({8192/(rec['ms_l12']/1000):7,.0f} tok/s, {rec['gib_l12']:.2f} GiB) | "
            f"dec9={dec_ms:.3f} ms ({1000/dec_ms:5.1f} tok/s) | loss12={rec['loss_l12']:.6f}"
        )
        del model
        torch.cuda.empty_cache()

    for base_label in ("torch", "donor_only"):
        b = results[base_label]
        c = results["full_custom"]
        print(
            f"  vs {base_label:10s}: L9={b['ms_l9']/c['ms_l9']:.2f}x | L12={b['ms_l12']/c['ms_l12']:.2f}x "
            f"(VRAM {c['gib_l12']-b['gib_l12']:+.2f} GiB) | dec9={b['dec_ms']/c['dec_ms']:.2f}x | "
            f"|dloss12|={abs(b['loss_l12']-c['loss_l12']):.2e}"
        )
    assert abs(results["torch"]["loss_l12"] - results["full_custom"]["loss_l12"]) < 2e-2


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--op", choices=("all", *ALL_OPS), default="all")
    p.add_argument("--backend", choices=("ref", "torch", "custom"), default="custom")
    p.add_argument("--sanitizer", action="store_true")
    p.add_argument("--sanitizer-inner", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--bench", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--e2e", action="store_true")
    args = p.parse_args(argv)

    if args.sanitizer:
        cmd = [
            "/usr/local/cuda/bin/compute-sanitizer",
            "--tool",
            "memcheck",
            "--error-exitcode",
            "1",
            sys.executable,
            "-m",
            "models.chameleon38.kernels.verify",
            "--op",
            args.op,
            "--backend",
            args.backend,
            "--sanitizer-inner",
        ]
        subprocess.run(cmd, check=True)
        return

    ops = ALL_OPS if args.op == "all" else (args.op,)
    for op in ops:
        VERIFIERS[op](args.backend, quick=args.sanitizer_inner)

    if args.sanitizer_inner:
        return
    if args.bench or args.profile:
        benchmark_ops(profile=args.profile)
    if args.e2e:
        benchmark_e2e()


if __name__ == "__main__":
    main()
