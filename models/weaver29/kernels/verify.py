"""Verification & micro-benchmark harness for Weaver-29M (`weaver29`) custom Blackwell CUDA ops."""

from __future__ import annotations

import argparse
import time

import torch

import models.weaver29.kernels  # noqa: F401
from shared.kernels.registry import get_op


def _check_close(name: str, a: torch.Tensor, b: torch.Tensor, atol: float, rtol: float) -> float:
    err = (a.float() - b.float()).abs().max().item()
    if not torch.allclose(a.float(), b.float(), atol=atol, rtol=rtol):
        raise AssertionError(f"{name}: max_err={err:.6g} exceeded atol={atol}, rtol={rtol}")
    return err


def _bench(fn, iters: int = 15, warmup: int = 5) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def verify_tape_attn(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("weaver_tape_attn", "ref")
    cand_fn = get_op("weaver_tape_attn", backend)  # type: ignore[arg-type]
    torch.manual_seed(17)
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        for c_len in (1, 4, 9, 12):
            b, t, h, dh = 2, 32, 4, 64
            q = torch.randn(b, t, h, dh, device="cuda", dtype=dtype)
            k = torch.randn(b, t, h, c_len, dh, device="cuda", dtype=dtype)
            v = torch.randn(b, t, h, c_len, dh, device="cuda", dtype=dtype)
            r_in = [x.clone().detach().requires_grad_(True) for x in (q, k, v)]
            c_in = [x.clone().detach().requires_grad_(True) for x in (q, k, v)]
            ry, cy = ref_fn(*r_in), cand_fn(*c_in)
            tag = f"[{dtype},C={c_len}]"
            _check_close(f"tape_attn.out{tag}", cy, ry, atol, 1e-2)
            g = torch.randn_like(ry)
            (ry.float() * g.float()).sum().backward()
            (cy.float() * g.float()).sum().backward()
            for nm, ri, ci in zip(("q", "k", "v"), r_in, c_in):
                _check_close(f"tape_attn.d{nm}{tag}", ci.grad, ri.grad, atol * 1.5, 2e-2)

    if not bench:
        print(f"PASS weaver_tape_attn       ({backend}, parity only)")
        return
    q = torch.randn(2, 2048, 4, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(2, 2048, 4, 9, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(2, 2048, 4, 9, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def run(fn):
        q.grad = k.grad = v.grad = None
        fn(q, k, v).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS weaver_tape_attn       : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_fsq_quant(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("weaver_fsq_quant", "ref")
    cand_fn = get_op("weaver_fsq_quant", backend)  # type: ignore[arg-type]
    torch.manual_seed(19)
    for out_dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        for mode_id in (0, 1, 2):
            # Stay clear of exact half-integer tie points to avoid 1-ULP round-boundary flips
            z_lin = torch.randn(2, 64, 32, device="cuda", dtype=torch.float32) * 1.3
            scale = torch.ones(32, device="cuda", dtype=torch.float32) + 0.1 * torch.randn(32, device="cuda")
            shift = 0.1 * torch.randn(32, device="cuda", dtype=torch.float32)
            r_in = [x.clone().detach().requires_grad_(True) for x in (z_lin, scale, shift)]
            c_in = [x.clone().detach().requires_grad_(True) for x in (z_lin, scale, shift)]
            rz, rs = ref_fn(*r_in, mode_id=mode_id, out_dtype=out_dtype)
            cz, cs = cand_fn(*c_in, mode_id=mode_id, out_dtype=out_dtype)
            tag = f"[{out_dtype},m={mode_id}]"
            _check_close(f"fsq_quant.z{tag}", cz, rz, atol, 1e-2)
            _check_close(f"fsq_quant.snap{tag}", cs, rs, 1e-6, 0.0)
            assert not cs.requires_grad
            g = torch.randn_like(rz)
            (rz.float() * g.float()).sum().backward()
            (cz.float() * g.float()).sum().backward()
            for nm, ri, ci, mul in zip(("z_lin", "scale", "shift"), r_in, c_in, (1.0, 4.0, 4.0)):
                _check_close(f"fsq_quant.d{nm}{tag}", ci.grad, ri.grad, atol * mul, 2e-2)

    if not bench:
        print(f"PASS weaver_fsq_quant       ({backend}, parity only)")
        return
    z_lin = torch.randn(2, 2048, 32, device="cuda", dtype=torch.float32, requires_grad=True)
    scale = torch.ones(32, device="cuda", dtype=torch.float32, requires_grad=True)
    shift = torch.zeros(32, device="cuda", dtype=torch.float32, requires_grad=True)

    def run(fn):
        z_lin.grad = scale.grad = shift.grad = None
        zf, _ = fn(z_lin, scale, shift, mode_id=0, out_dtype=torch.bfloat16)
        zf.float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS weaver_fsq_quant       : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_lane_pool(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("weaver_lane_pool", "ref")
    cand_fn = get_op("weaver_lane_pool", backend)  # type: ignore[arg-type]
    torch.manual_seed(23)
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        lanes = torch.randn(2, 64, 4, 512, device="cuda", dtype=dtype)
        w = torch.randn(4, 512, device="cuda", dtype=torch.float32) * 0.1
        b = torch.randn(4, device="cuda", dtype=torch.float32) * 0.1
        r_in = [x.clone().requires_grad_(True) for x in (lanes, w, b)]
        c_in = [x.clone().requires_grad_(True) for x in (lanes, w, b)]
        ry, cy = ref_fn(*r_in, 1e-6), cand_fn(*c_in, 1e-6)
        _check_close(f"lane_pool.out[{dtype}]", cy, ry, atol, 1e-2)
        g = torch.randn_like(ry)
        (ry.float() * g.float()).sum().backward()
        (cy.float() * g.float()).sum().backward()
        for nm, ri, ci, mul in zip(("lanes", "w_ro", "b_ro"), r_in, c_in, (1.0, 4.0, 4.0)):
            _check_close(f"lane_pool.d{nm}[{dtype}]", ci.grad, ri.grad, atol * mul, 2e-2)

    if not bench:
        print(f"PASS weaver_lane_pool       ({backend}, parity only)")
        return
    lanes = torch.randn(2, 2048, 4, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(4, 512, device="cuda", dtype=torch.float32, requires_grad=True)
    b = torch.randn(4, device="cuda", dtype=torch.float32, requires_grad=True)

    def run(fn):
        lanes.grad = w.grad = b.grad = None
        fn(lanes, w, b, 1e-6).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS weaver_lane_pool       : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_lane_scatter_add(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("weaver_lane_scatter_add", "ref")
    cand_fn = get_op("weaver_lane_scatter_add", backend)  # type: ignore[arg-type]
    torch.manual_seed(29)
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        lanes = torch.randn(2, 64, 4, 512, device="cuda", dtype=dtype)
        ctx_sym = torch.randn(2, 64, 512, device="cuda", dtype=dtype)
        u_sym = torch.randn(2, 64, 512, device="cuda", dtype=dtype)
        w = torch.randn(4, 512, device="cuda", dtype=torch.float32) * 0.1
        b = torch.randn(4, device="cuda", dtype=torch.float32) * 0.1
        r_in = [x.clone().requires_grad_(True) for x in (lanes, ctx_sym, u_sym, w, b)]
        c_in = [x.clone().requires_grad_(True) for x in (lanes, ctx_sym, u_sym, w, b)]
        ry, cy = ref_fn(*r_in, 1e-6), cand_fn(*c_in, 1e-6)
        _check_close(f"lane_scatter.out[{dtype}]", cy, ry, atol, 1e-2)
        g = torch.randn_like(ry)
        (ry.float() * g.float()).sum().backward()
        (cy.float() * g.float()).sum().backward()
        for nm, ri, ci, mul in zip(("lanes", "ctx_sym", "u_sym", "w", "b"), r_in, c_in, (1.0, 2.0, 2.0, 4.0, 4.0)):
            _check_close(f"lane_scatter.d{nm}[{dtype}]", ci.grad, ri.grad, atol * mul, 2e-2)

    if not bench:
        print(f"PASS weaver_lane_scatter_add({backend}, parity only)")
        return
    lanes = torch.randn(2, 2048, 4, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ctx_sym = torch.randn(2, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    u_sym = torch.randn(2, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(4, 512, device="cuda", dtype=torch.float32, requires_grad=True)
    b = torch.randn(4, device="cuda", dtype=torch.float32, requires_grad=True)

    def run(fn):
        lanes.grad = ctx_sym.grad = u_sym.grad = w.grad = b.grad = None
        fn(lanes, ctx_sym, u_sym, w, b, 1e-6).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS weaver_lane_scatter_add: torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_rms_free(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("weaver_rms_free", "ref")
    cand_fn = get_op("weaver_rms_free", backend)  # type: ignore[arg-type]
    torch.manual_seed(31)
    for di, do, atol in ((torch.bfloat16, torch.float32, 2e-2), (torch.float32, torch.float32, 1e-5)):
        x = torch.randn(2, 64, 512, device="cuda", dtype=di)
        rx, cx = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
        ry, cy = ref_fn(rx, 1e-6, out_dtype=do), cand_fn(cx, 1e-6, out_dtype=do)
        _check_close(f"rms_free.out[{di}->{do}]", cy, ry, atol, 1e-2)
        g = torch.randn_like(ry)
        (ry.float() * g.float()).sum().backward()
        (cy.float() * g.float()).sum().backward()
        _check_close(f"rms_free.dx[{di}->{do}]", cx.grad, rx.grad, atol, 2e-2)

    if not bench:
        print(f"PASS weaver_rms_free        ({backend}, parity only)")
        return
    x = torch.randn(2, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def run(fn):
        x.grad = None
        fn(x, 1e-6, out_dtype=torch.float32).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS weaver_rms_free        : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_swiglu(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("weaver_swiglu", "torch")
    cand_fn = get_op("weaver_swiglu", backend)  # type: ignore[arg-type]
    torch.manual_seed(37)
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        g = torch.randn(2, 64, 1920, device="cuda", dtype=dtype)
        u = torch.randn(2, 64, 1920, device="cuda", dtype=dtype)
        rg, ru = g.clone().requires_grad_(True), u.clone().requires_grad_(True)
        cg, cu = g.clone().requires_grad_(True), u.clone().requires_grad_(True)
        ry, cy = ref_fn(rg, ru), cand_fn(cg, cu)
        _check_close(f"swiglu.out[{dtype}]", cy, ry, atol, 1e-2)
        dy = torch.randn_like(ry)
        (ry.float() * dy.float()).sum().backward()
        (cy.float() * dy.float()).sum().backward()
        _check_close(f"swiglu.dg[{dtype}]", cg.grad, rg.grad, atol, 1e-2)
        _check_close(f"swiglu.du[{dtype}]", cu.grad, ru.grad, atol, 1e-2)

    if not bench:
        print(f"PASS weaver_swiglu          ({backend}, parity only)")
        return
    g = torch.randn(2, 2048, 1920, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    u = torch.randn(2, 2048, 1920, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def run(fn):
        g.grad = u.grad = None
        fn(g, u).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS weaver_swiglu          : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


OPS = {
    "tape_attn": verify_tape_attn,
    "fsq_quant": verify_fsq_quant,
    "lane_pool": verify_lane_pool,
    "lane_scatter_add": verify_lane_scatter_add,
    "rms_free": verify_rms_free,
    "swiglu": verify_swiglu,
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--op", default="all", choices=["all", *OPS.keys()])
    p.add_argument("--backend", default="custom", choices=["torch", "custom"])
    p.add_argument("--no-bench", action="store_true")
    args = p.parse_args()
    targets = list(OPS.keys()) if args.op == "all" else [args.op]
    for name in targets:
        OPS[name](args.backend, bench=not args.no_bench)


if __name__ == "__main__":
    main()
