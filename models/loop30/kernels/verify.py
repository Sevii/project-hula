"""Automated Kernel Gatekeeper for Loop30 operators (pass2_attn, rmsnorm_gate)."""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import time

import torch

import models.loop30.kernels  # noqa: F401
from shared.kernels.registry import get_op


def verify_two_key_softmax_grad(backend: str, device: str) -> None:
    """2-key cross-branch softmax gradient test (catches detached LSE bugs)."""
    fn = get_op("pass2_attn", backend)  # type: ignore[arg-type]
    d = 64
    scale = math.sqrt(d)
    q = torch.zeros(1, 1, 1, d, device=device, dtype=torch.float32, requires_grad=True)
    with torch.no_grad():
        q[..., 0] = scale
    k1 = torch.zeros(1, 1, 1, d, device=device, dtype=torch.float32, requires_grad=True)
    k2 = torch.zeros(1, 1, 1, d, device=device, dtype=torch.float32, requires_grad=True)
    v1 = torch.zeros(1, 1, 1, d, device=device, dtype=torch.float32, requires_grad=True)
    v2 = torch.ones(1, 1, 1, d, device=device, dtype=torch.float32, requires_grad=True)

    out = fn(q, k1, v1, k2, v2, window=256)
    loss = out[0, 0, 0, 0]
    loss.backward()

    out_val = float(loss.item())
    ds1 = float(k1.grad[0, 0, 0, 0].item())
    ds2 = float(k2.grad[0, 0, 0, 0].item())
    assert abs(out_val - 0.5) < 1e-5, f"2-key output expected 0.5, got {out_val}"
    assert abs(ds1 - (-0.25)) < 1e-5, f"2-key dO/ds1 expected -0.25, got {ds1} (detached LSE bug?)"
    assert abs(ds2 - 0.25) < 1e-5, f"2-key dO/ds2 expected +0.25, got {ds2} (detached LSE bug?)"
    print(f"[PASS] 2-key cross-branch gradient test ({backend}): out={out_val:.4f}, dO/ds1={ds1:.4f}, dO/ds2={ds2:.4f}")


def verify_pass2_attn(backend: str, device: str) -> None:
    verify_two_key_softmax_grad(backend, device)
    ref_fn = get_op("pass2_attn", "ref")
    cand_fn = get_op("pass2_attn", backend)  # type: ignore[arg-type]

    for t in (1, 17, 255, 256, 257, 600):
        for dtype, atol in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2)):
            if dtype == torch.bfloat16 and device == "cpu":
                continue
            torch.manual_seed(42 + t)
            b, hq, hkv, d = 2, 8, 4, 64
            q = torch.randn(b, hq, t, d, device=device, dtype=dtype, requires_grad=True)
            k1 = torch.randn(b, hkv, t, d, device=device, dtype=dtype, requires_grad=True)
            v1 = torch.randn(b, hkv, t, d, device=device, dtype=dtype, requires_grad=True)
            k2 = torch.randn(b, hkv, t, d, device=device, dtype=dtype, requires_grad=True)
            v2 = torch.randn(b, hkv, t, d, device=device, dtype=dtype, requires_grad=True)

            q_r, k1_r, v1_r, k2_r, v2_r = [x.detach().clone().requires_grad_(True) for x in (q, k1, v1, k2, v2)]
            grad_out = torch.randn(b, hq, t, d, device=device, dtype=dtype)

            out_ref = ref_fn(q_r, k1_r, v1_r, k2_r, v2_r, window=256)
            out_ref.backward(grad_out)

            out_cand = cand_fn(q, k1, v1, k2, v2, window=256)
            out_cand.backward(grad_out)

            assert torch.isfinite(out_cand).all(), f"Non-finite forward output at T={t}"
            fwd_diff = (out_ref.float() - out_cand.float()).abs().max().item()
            assert fwd_diff < atol, f"pass2_attn fwd diff {fwd_diff:.5f} > {atol} at T={t}, {dtype}"
            for name, g_r, g_c in (
                ("dQ", q_r.grad, q.grad),
                ("dK1", k1_r.grad, k1.grad),
                ("dV1", v1_r.grad, v1.grad),
                ("dK2", k2_r.grad, k2.grad),
                ("dV2", v2_r.grad, v2.grad),
            ):
                assert g_c is not None and torch.isfinite(g_c).all(), f"Invalid {name} at T={t}"
                g_diff = (g_r.float() - g_c.float()).abs().max().item()
                assert g_diff < atol * 4, f"pass2_attn {name} diff {g_diff:.5f} at T={t}, {dtype}"
    print(f"[PASS] pass2_attn fwd+bwd parity across all edge shapes ({backend})")


def verify_rmsnorm_gate(backend: str, device: str) -> None:
    ref_fn = get_op("rmsnorm_gate", "ref")
    cand_fn = get_op("rmsnorm_gate", backend)  # type: ignore[arg-type]
    for t in (1, 17, 256, 1024):
        for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
            if dtype == torch.bfloat16 and device == "cpu":
                continue
            torch.manual_seed(10 + t)
            x = torch.randn(2, t, 512, device=device, dtype=dtype, requires_grad=True)
            nw = torch.ones(512, device=device, dtype=dtype, requires_grad=True)
            gw = (torch.randn(512, device=device, dtype=dtype) * 0.05).requires_grad_(True)
            gb = torch.tensor([-4.59512], device=device, dtype=dtype, requires_grad=True)

            xr, nwr, gwr, gbr = [p.detach().clone().requires_grad_(True) for p in (x, nw, gw, gb)]
            gz = torch.randn_like(x)
            gg = torch.randn(2, t, 1, device=device, dtype=dtype)

            zr, gr = ref_fn(xr, nwr, gwr, gbr, 1e-6)
            ((zr * gz).mean() + (gr * gg).mean()).backward()

            zc, gc = cand_fn(x, nw, gw, gb, 1e-6)
            ((zc * gz).mean() + (gc * gg).mean()).backward()

            torch.testing.assert_close(zr.float(), zc.float(), atol=atol, rtol=atol)
            torch.testing.assert_close(gr.float(), gc.float(), atol=atol, rtol=atol)
            grad_rtol = 1e-4 if dtype == torch.float32 else 3e-2
            grad_atol = 1e-4 if dtype == torch.float32 else 2e-2
            for name, a, b_ in (("dx", xr.grad, x.grad), ("dnw", nwr.grad, nw.grad), ("dgw", gwr.grad, gw.grad), ("dgb", gbr.grad, gb.grad)):
                assert b_ is not None and torch.isfinite(b_).all(), f"Invalid {name}"
                torch.testing.assert_close(a.float(), b_.float(), atol=grad_atol, rtol=grad_rtol)

    # Also verify BF16 autocast with FP32 master weights + torch.compile(fullgraph=True) on CUDA
    if device == "cuda":
        torch.manual_seed(99)
        x = torch.randn(2, 128, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
        nw = torch.ones(512, device=device, dtype=torch.float32, requires_grad=True)
        gw = (torch.randn(512, device=device, dtype=torch.float32) * 0.05).requires_grad_(True)
        gb = torch.tensor([-2.1972], device=device, dtype=torch.float32, requires_grad=True)
        xr, nwr, gwr, gbr = [p.detach().clone().requires_grad_(True) for p in (x, nw, gw, gb)]
        gz = torch.randn_like(x)
        gg = torch.randn(2, 128, 1, device=device, dtype=torch.bfloat16)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            zr, gr = ref_fn(xr, nwr, gwr, gbr, 1e-6)
            ((zr * gz).mean() + (gr * gg).mean()).backward()

            compiled_cand = torch.compile(cand_fn, fullgraph=True)
            zc, gc = compiled_cand(x, nw, gw, gb, 1e-6)
            ((zc * gz).mean() + (gc * gg).mean()).backward()

        torch.testing.assert_close(zr.float(), zc.float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(gr.float(), gc.float(), atol=2e-2, rtol=2e-2)
        for name, a, b_ in (("dx", xr.grad, x.grad), ("dnw", nwr.grad, nw.grad), ("dgw", gwr.grad, gw.grad), ("dgb", gbr.grad, gb.grad)):
            assert b_ is not None and torch.isfinite(b_).all(), f"Invalid autocast+compile {name}"
            torch.testing.assert_close(a.float(), b_.float(), atol=2e-2, rtol=3e-2)
    print(f"[PASS] rmsnorm_gate fwd+bwd parity + autocast + fullgraph compile ({backend})")


def benchmark_op(
    op: str,
    backend: str,
    device: str,
    iters: int = 50,
    compiled: bool = False,
    profile_run: bool = False,
) -> tuple[float, float]:
    """Return (median_fwd_us, median_fwd_bwd_us) using CUDA events (zero host dispatch jitter)."""
    raw_fn = get_op(op, backend)  # type: ignore[arg-type]
    fn = torch.compile(raw_fn) if (compiled and device == "cuda") else raw_fn
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    if op == "pass2_attn":
        b, hq, hkv, t, d = 4, 8, 4, 4096, 64
        q = torch.randn(b, hq, t, d, device=device, dtype=dtype, requires_grad=True)
        k1 = torch.randn(b, hkv, t, d, device=device, dtype=dtype, requires_grad=True)
        v1 = torch.randn(b, hkv, t, d, device=device, dtype=dtype, requires_grad=True)
        k2 = torch.randn(b, hkv, t, d, device=device, dtype=dtype, requires_grad=True)
        v2 = torch.randn(b, hkv, t, d, device=device, dtype=dtype, requires_grad=True)
        go = torch.randn(b, hq, t, d, device=device, dtype=dtype)

        def fwd_only():
            with torch.no_grad():
                fn(q, k1, v1, k2, v2, window=256)

        def fwd_bwd():
            out = fn(q, k1, v1, k2, v2, window=256)
            out.backward(go)
            q.grad = k1.grad = v1.grad = k2.grad = v2.grad = None
    elif op == "rmsnorm_gate":
        x = torch.randn(4, 4096, 512, device=device, dtype=dtype, requires_grad=True)
        nw = torch.ones(512, device=device, dtype=dtype, requires_grad=True)
        gw = (torch.randn(512, device=device, dtype=dtype) * 0.05).requires_grad_(True)
        gb = torch.tensor([-4.595], device=device, dtype=dtype, requires_grad=True)
        gz = torch.randn_like(x)
        gg = torch.randn(4, 4096, 1, device=device, dtype=dtype)

        def fwd_only():
            with torch.no_grad():
                fn(x, nw, gw, gb, 1e-6)

        def fwd_bwd():
            z, g = fn(x, nw, gw, gb, 1e-6)
            torch.autograd.backward((z, g), (gz, gg))
            x.grad = nw.grad = gw.grad = gb.grad = None
    else:
        raise ValueError(f"Benchmark not implemented for {op}")

    def _measure(call) -> float:
        for _ in range(10):
            call()
        if device == "cuda":
            torch.cuda.synchronize()
            times_us = []
            for _ in range(iters):
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                call()
                ev1.record()
                torch.cuda.synchronize()
                times_us.append(ev0.elapsed_time(ev1) * 1000.0)
            times_us.sort()
            return times_us[len(times_us) // 2]
        times_us = []
        for _ in range(iters):
            t0 = time.perf_counter()
            call()
            times_us.append((time.perf_counter() - t0) * 1e6)
        times_us.sort()
        return times_us[len(times_us) // 2]

    fwd_us = _measure(fwd_only)
    fb_us = _measure(fwd_bwd)

    if profile_run and device == "cuda":
        from torch.profiler import ProfilerActivity, profile

        tag = f"{op} ({backend}{'+compile' if compiled else ''})"
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fwd_bwd()
            torch.cuda.synchronize()
        print(f"\n=== torch.profiler: {tag} (fwd+bwd) ===")
        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=10))

    return fwd_us, fb_us


def main() -> None:
    parser = argparse.ArgumentParser(description="Loop30 Automated Kernel Gatekeeper")
    parser.add_argument("--op", required=True, choices=["pass2_attn", "rmsnorm_gate"])
    parser.add_argument("--backend", default="torch", choices=["ref", "torch", "custom"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--sanitizer", action="store_true")
    args = parser.parse_args()

    if args.sanitizer:
        sanitizer_bin = "/usr/local/cuda/bin/compute-sanitizer"
        if not os.path.exists(sanitizer_bin):
            sanitizer_bin = shutil.which("compute-sanitizer") or "compute-sanitizer"
        cmd = [
            sanitizer_bin,
            "--tool",
            "memcheck",
            sys.executable,
            "-m",
            "models.loop30.kernels.verify",
            "--op",
            args.op,
            "--backend",
            args.backend,
            "--device",
            args.device,
        ]
        print(f"[SANITIZER] Running: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        return

    if args.op == "pass2_attn":
        verify_pass2_attn(args.backend, args.device)
    elif args.op == "rmsnorm_gate":
        verify_rmsnorm_gate(args.backend, args.device)

    if args.bench or args.profile:
        cand_fwd, cand_fb = benchmark_op(args.op, args.backend, args.device, profile_run=args.profile)
        eager_fwd, eager_fb = benchmark_op(args.op, "torch", args.device, compiled=False, profile_run=args.profile and args.backend != "torch")
        comp_fwd, comp_fb = benchmark_op(args.op, "torch", args.device, compiled=True, profile_run=args.profile and args.backend != "torch")
        print(
            f"[BENCH] {args.op} ({args.backend}): "
            f"fwd={cand_fwd:.1f} us (vs eager {eager_fwd:.1f} us [{eager_fwd/cand_fwd:.2f}x], vs compile {comp_fwd:.1f} us [{comp_fwd/cand_fwd:.2f}x]) | "
            f"fwd+bwd={cand_fb:.1f} us (vs eager {eager_fb:.1f} us [{eager_fb/cand_fb:.2f}x], vs compile {comp_fb:.1f} us [{comp_fb/cand_fb:.2f}x])"
        )
        if args.op == "rmsnorm_gate":
            # Exact minimum HBM bytes: fwd = read x + write z = 33.55 MB; bwd = read x + read dz + write dx = 50.33 MB
            fwd_gbps = (33.554432e6 / (cand_fwd * 1e-6)) / 1e9
            fb_gbps = (83.886080e6 / (cand_fb * 1e-6)) / 1e9
            print(f"[BW]    {args.op} ({args.backend}): fwd={fwd_gbps:.1f} GB/s | fwd+bwd={fb_gbps:.1f} GB/s (RTX 5070 Ti peak ~896 GB/s)")


if __name__ == "__main__":
    main()
