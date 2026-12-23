"""Automated Kernel Gatekeeper (parity, 2-key LSE grad check, compute-sanitizer & benchmark).

Usage:
    uv run python -m hula.kernels.verify --op pass2_attn --backend torch
    uv run python -m hula.kernels.verify --op rmsnorm_gate --backend custom --sanitizer
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import time

import torch

from hula.kernels.registry import get_op


def verify_two_key_softmax_grad(backend: str, device: str) -> None:
    """Astra's 2-key cross-branch softmax gradient test.

    Branch 1 has 1 key (score s1, v1=0); branch 2 has 1 key (score s2=s1, v2=1).
    True single-softmax output is 0.5, dO/ds1 = -0.25, dO/ds2 = +0.25.
    A detached LSE merge silently yields dO/ds1 = dO/ds2 = 0.0!
    """
    fn = get_op("pass2_attn", backend)  # type: ignore[arg-type]
    d = 64
    scale = math.sqrt(d)
    # Construct q, k1, k2 so q·k1 / sqrt(d) == q·k2 / sqrt(d) == 0.0
    q = torch.zeros(1, 1, 1, d, device=device, dtype=torch.float32, requires_grad=True)
    with torch.no_grad():
        q[..., 0] = scale  # so q·k / sqrt(d) == k[..., 0]
    k1 = torch.zeros(1, 1, 1, d, device=device, dtype=torch.float32, requires_grad=True)
    k2 = torch.zeros(1, 1, 1, d, device=device, dtype=torch.float32, requires_grad=True)
    v1 = torch.zeros(1, 1, 1, d, device=device, dtype=torch.float32, requires_grad=True)
    v2 = torch.ones(1, 1, 1, d, device=device, dtype=torch.float32, requires_grad=True)

    out = fn(q, k1, v1, k2, v2, window=256)
    loss = out[0, 0, 0, 0]
    loss.backward()

    out_val = float(loss.item())
    # Since s1 = k1[0,0,0,0] and s2 = k2[0,0,0,0], d(loss)/d(s1) == k1.grad[0,0,0,0]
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
    print(f"[PASS] rmsnorm_gate fwd+bwd parity ({backend})")


def benchmark_op(op: str, backend: str, device: str, iters: int = 30) -> float:
    fn = get_op(op, backend)  # type: ignore[arg-type]
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    if op == "pass2_attn":
        b, hq, hkv, t, d = 4, 8, 4, 4096, 64
        q = torch.randn(b, hq, t, d, device=device, dtype=dtype, requires_grad=True)
        k1 = torch.randn(b, hkv, t, d, device=device, dtype=dtype, requires_grad=True)
        v1 = torch.randn(b, hkv, t, d, device=device, dtype=dtype, requires_grad=True)
        k2 = torch.randn(b, hkv, t, d, device=device, dtype=dtype, requires_grad=True)
        v2 = torch.randn(b, hkv, t, d, device=device, dtype=dtype, requires_grad=True)
        go = torch.randn(b, hq, t, d, device=device, dtype=dtype)

        def step():
            out = fn(q, k1, v1, k2, v2, window=256)
            out.backward(go)
            q.grad = k1.grad = v1.grad = k2.grad = v2.grad = None
    elif op == "rmsnorm_gate":
        x = torch.randn(4, 4096, 512, device=device, dtype=dtype, requires_grad=True)
        nw = torch.ones(512, device=device, dtype=dtype, requires_grad=True)
        gw = (torch.randn(512, device=device, dtype=dtype) * 0.05).requires_grad_(True)
        gb = torch.tensor([-4.595], device=device, dtype=dtype, requires_grad=True)

        def step():
            z, g = fn(x, nw, gw, gb, 1e-6)
            (z.sum() + g.sum()).backward()
            x.grad = nw.grad = gw.grad = gb.grad = None
    else:
        raise ValueError(f"Benchmark not implemented for {op}")

    for _ in range(5):
        step()
    if device == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        step()
        if device == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e6)
    times.sort()
    return times[len(times) // 2]


def main() -> None:
    parser = argparse.ArgumentParser(description="Loop30 Automated Kernel Gatekeeper")
    parser.add_argument("--op", required=True, choices=["pass2_attn", "rmsnorm_gate"])
    parser.add_argument("--backend", default="torch", choices=["ref", "torch", "custom"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--sanitizer", action="store_true")
    args = parser.parse_args()

    if args.sanitizer:
        cmd = [
            "compute-sanitizer",
            "--tool",
            "memcheck",
            sys.executable,
            "-m",
            "hula.kernels.verify",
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

    if args.bench:
        med_us = benchmark_op(args.op, args.backend, args.device)
        base_us = benchmark_op(args.op, "torch", args.device) if args.backend != "torch" else med_us
        speedup = base_us / med_us if med_us > 0 else 1.0
        print(f"[BENCH] {args.op} ({args.backend}): median={med_us:.1f} us vs torch={base_us:.1f} us ({speedup:.2f}x)")


if __name__ == "__main__":
    main()
