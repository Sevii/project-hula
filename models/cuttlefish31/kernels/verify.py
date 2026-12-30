"""Verification & micro-benchmark harness for Cuttlefish-31M (`cuttlefish31`) custom Blackwell CUDA ops."""

from __future__ import annotations

import argparse
import time

import torch

import models.cuttlefish31.kernels  # noqa: F401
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


def verify_householder_step(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("cuttlefish_householder_step", "ref")
    cand_fn = get_op("cuttlefish_householder_step", backend)  # type: ignore[arg-type]
    torch.manual_seed(17)
    for dtype, atol_f, atol_g in ((torch.float32, 1e-4, 5e-4), (torch.bfloat16, 2e-2, 5e-2)):
        for mode_id in (0, 1, 2, 3):
            b, t, g = 1, 16, 4
            eye = torch.eye(64, device="cuda", dtype=torch.float32)
            # Start from a contractive non-identity matrix so off-diagonals are non-trivial
            m_ops = (eye + 0.05 * torch.randn(b, t, g, 64, 64, device="cuda", dtype=torch.float32))
            raw_comp = torch.randn(b, t, g, 258, device="cuda", dtype=dtype) * 0.5
            z0 = torch.randn(b, t, g, 64, device="cuda", dtype=dtype)

            r_in = [x.clone().detach().requires_grad_(True) for x in (m_ops, raw_comp, z0)]
            c_in = [x.clone().detach().requires_grad_(True) for x in (m_ops, raw_comp, z0)]

            rm, rz, rb = ref_fn(*r_in, op_rank=2, mode_id=mode_id)
            cm, cz, cb = cand_fn(*c_in, op_rank=2, mode_id=mode_id)

            tag = f"[{dtype},m={mode_id}]"
            _check_close(f"householder.m{tag}", cm, rm, atol_f, 1e-2)
            _check_close(f"householder.z{tag}", cz, rz, atol_f, 1e-2)
            _check_close(f"householder.b{tag}", cb, rb, 1e-4, 1e-3)

            gm = torch.randn_like(rm) * 0.1
            gz = torch.randn_like(rz)
            gb = torch.randn_like(rb)
            # Also exercise g_m_next=None, g_beta=None on mode_id==3
            if mode_id == 3:
                (rz * gz).sum().backward()
                (cz * gz).sum().backward()
            else:
                ((rm * gm).sum() + (rz * gz).sum() + (rb * gb).sum()).backward()
                ((cm * gm).sum() + (cz * gz).sum() + (cb * gb).sum()).backward()

            for nm, ri, ci in zip(("m_ops", "raw_comp", "z0"), r_in, c_in):
                if mode_id == 2 and nm == "raw_comp":
                    if ci.grad is not None:
                        _check_close(f"householder.zero_raw{tag}", ci.grad, torch.zeros_like(ci), 1e-6, 0.0)
                    continue
                assert ri.grad is not None and ci.grad is not None
                _check_close(f"householder.d{nm}{tag}", ci.grad, ri.grad, atol_g, 2e-2)

    if not bench:
        print(f"PASS cuttlefish_householder_step ({backend}, parity only)")
        return
    m_ops = torch.eye(64, device="cuda", dtype=torch.float32).view(1, 1, 1, 64, 64).expand(2, 2048, 4, 64, 64).clone().requires_grad_(True)
    raw = torch.randn(2, 2048, 4, 258, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    z0 = torch.randn(2, 2048, 4, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def run(fn):
        m_ops.grad = raw.grad = z0.grad = None
        mn, ze, _ = fn(m_ops, raw, z0, op_rank=2, mode_id=0)
        (mn.sum() * 1e-3 + ze.sum()).backward()

    t_ref = _bench(lambda: run(ref_fn), iters=8, warmup=3)
    t_cand = _bench(lambda: run(cand_fn), iters=15, warmup=5)
    print(f"PASS cuttlefish_householder_step: torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_lane_pool(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("cuttlefish_lane_pool", "ref")
    cand_fn = get_op("cuttlefish_lane_pool", backend)  # type: ignore[arg-type]
    torch.manual_seed(19)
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
        print(f"PASS cuttlefish_lane_pool       ({backend}, parity only)")
        return
    lanes = torch.randn(2, 2048, 4, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(4, 512, device="cuda", dtype=torch.float32, requires_grad=True)
    b = torch.randn(4, device="cuda", dtype=torch.float32, requires_grad=True)

    def run(fn):
        lanes.grad = w.grad = b.grad = None
        fn(lanes, w, b, 1e-6).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS cuttlefish_lane_pool       : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_lane_scatter_add(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("cuttlefish_lane_scatter_add", "ref")
    cand_fn = get_op("cuttlefish_lane_scatter_add", backend)  # type: ignore[arg-type]
    torch.manual_seed(23)
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        lanes = torch.randn(2, 64, 4, 512, device="cuda", dtype=dtype)
        h_op = torch.randn(2, 64, 512, device="cuda", dtype=dtype)
        u_op = torch.randn(2, 64, 512, device="cuda", dtype=dtype)
        w = torch.randn(4, 512, device="cuda", dtype=torch.float32) * 0.1
        b = torch.randn(4, device="cuda", dtype=torch.float32) * 0.1
        r_in = [x.clone().requires_grad_(True) for x in (lanes, h_op, u_op, w, b)]
        c_in = [x.clone().requires_grad_(True) for x in (lanes, h_op, u_op, w, b)]
        ry, cy = ref_fn(*r_in, 1e-6), cand_fn(*c_in, 1e-6)
        _check_close(f"lane_scatter.out[{dtype}]", cy, ry, atol, 1e-2)
        g = torch.randn_like(ry)
        (ry.float() * g.float()).sum().backward()
        (cy.float() * g.float()).sum().backward()
        for nm, ri, ci, mul in zip(("lanes", "h_op", "u_op", "w", "b"), r_in, c_in, (1.0, 2.0, 2.0, 4.0, 4.0)):
            _check_close(f"lane_scatter.d{nm}[{dtype}]", ci.grad, ri.grad, atol * mul, 2e-2)

    if not bench:
        print(f"PASS cuttlefish_lane_scatter_add({backend}, parity only)")
        return
    lanes = torch.randn(2, 2048, 4, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    h_op = torch.randn(2, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    u_op = torch.randn(2, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(4, 512, device="cuda", dtype=torch.float32, requires_grad=True)
    b = torch.randn(4, device="cuda", dtype=torch.float32, requires_grad=True)

    def run(fn):
        lanes.grad = h_op.grad = u_op.grad = w.grad = b.grad = None
        fn(lanes, h_op, u_op, w, b, 1e-6).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS cuttlefish_lane_scatter_add: torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_comp_rms_cat(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("cuttlefish_comp_rms_cat", "ref")
    cand_fn = get_op("cuttlefish_comp_rms_cat", backend)  # type: ignore[arg-type]
    torch.manual_seed(29)
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        p_a = torch.randn(2, 64, 512, device="cuda", dtype=dtype)
        hs = torch.randn(2, 64, 512, device="cuda", dtype=dtype)
        rp, rh = p_a.clone().requires_grad_(True), hs.clone().requires_grad_(True)
        cp, ch = p_a.clone().requires_grad_(True), hs.clone().requires_grad_(True)
        ry, cy = ref_fn(rp, rh, 1e-6), cand_fn(cp, ch, 1e-6)
        _check_close(f"comp_rms_cat.out[{dtype}]", cy, ry, atol, 1e-2)
        g = torch.randn_like(ry)
        (ry.float() * g.float()).sum().backward()
        (cy.float() * g.float()).sum().backward()
        _check_close(f"comp_rms_cat.dp[{dtype}]", cp.grad, rp.grad, atol, 2e-2)
        _check_close(f"comp_rms_cat.dh[{dtype}]", ch.grad, rh.grad, atol, 2e-2)

    if not bench:
        print(f"PASS cuttlefish_comp_rms_cat    ({backend}, parity only)")
        return
    p_a = torch.randn(2, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    hs = torch.randn(2, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def run(fn):
        p_a.grad = hs.grad = None
        fn(p_a, hs, 1e-6).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS cuttlefish_comp_rms_cat    : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_rms_free(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("cuttlefish_rms_free", "ref")
    cand_fn = get_op("cuttlefish_rms_free", backend)  # type: ignore[arg-type]
    torch.manual_seed(31)
    for di, do, atol in ((torch.float32, torch.bfloat16, 2e-2), (torch.float32, torch.float32, 1e-5)):
        x = torch.randn(2, 64, 256, device="cuda", dtype=di)
        rx, cx = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
        ry, cy = ref_fn(rx, 1e-6, out_dtype=do), cand_fn(cx, 1e-6, out_dtype=do)
        _check_close(f"rms_free.out[{di}->{do}]", cy, ry, atol, 1e-2)
        g = torch.randn_like(ry)
        (ry.float() * g.float()).sum().backward()
        (cy.float() * g.float()).sum().backward()
        _check_close(f"rms_free.dx[{di}->{do}]", cx.grad, rx.grad, atol, 2e-2)

    if not bench:
        print(f"PASS cuttlefish_rms_free        ({backend}, parity only)")
        return
    x = torch.randn(2, 2048, 256, device="cuda", dtype=torch.float32, requires_grad=True)

    def run(fn):
        x.grad = None
        fn(x, 1e-6, out_dtype=torch.bfloat16).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS cuttlefish_rms_free        : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_swiglu(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("cuttlefish_swiglu", "torch")
    cand_fn = get_op("cuttlefish_swiglu", backend)  # type: ignore[arg-type]
    torch.manual_seed(37)
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        g = torch.randn(2, 64, 2048, device="cuda", dtype=dtype)
        u = torch.randn(2, 64, 2048, device="cuda", dtype=dtype)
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
        print(f"PASS cuttlefish_swiglu          ({backend}, parity only)")
        return
    g = torch.randn(2, 2048, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    u = torch.randn(2, 2048, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def run(fn):
        g.grad = u.grad = None
        fn(g, u).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS cuttlefish_swiglu          : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


OPS = {
    "householder_step": verify_householder_step,
    "lane_pool": verify_lane_pool,
    "lane_scatter_add": verify_lane_scatter_add,
    "comp_rms_cat": verify_comp_rms_cat,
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
