"""Verification & micro-benchmark harness for Portia-28M (`portia28`) custom Blackwell CUDA ops."""

from __future__ import annotations

import argparse
import time

import torch

import models.portia28.kernels  # noqa: F401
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


def verify_canvas_attn(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("portia_canvas_attn", "ref")
    cand_fn = get_op("portia_canvas_attn", backend)  # type: ignore[arg-type]
    torch.manual_seed(17)
    for dtype, atol in ((torch.float32, 1e-4), (torch.bfloat16, 2.5e-2)):
        for mode_id in (0, 1, 2):
            m, w, h, dh = 16, 8, 8, 64
            q = torch.randn(m, w, h, dh, device="cuda", dtype=dtype)
            k = torch.randn(m, w, h, dh, device="cuda", dtype=dtype)
            v = torch.randn(m, w, h, dh, device="cuda", dtype=dtype)
            qw = torch.ones(dh, device="cuda", dtype=torch.float32) + 0.1 * torch.randn(dh, device="cuda")
            kw = torch.ones(dh, device="cuda", dtype=torch.float32) + 0.1 * torch.randn(dh, device="cuda")
            br = 0.2 * torch.randn(w, w, device="cuda", dtype=torch.float32)
            r_in = [x.clone().detach().requires_grad_(True) for x in (q, k, v, qw, kw, br)]
            c_in = [x.clone().detach().requires_grad_(True) for x in (q, k, v, qw, kw, br)]
            ry = ref_fn(*r_in, eps=1e-6, mode_id=mode_id)
            cy = cand_fn(*c_in, eps=1e-6, mode_id=mode_id)
            tag = f"[{dtype},m={mode_id}]"
            _check_close(f"canvas_attn.out{tag}", cy, ry, atol, 1e-2)
            g = torch.randn_like(ry)
            (ry.float() * g.float()).sum().backward()
            (cy.float() * g.float()).sum().backward()
            for nm, ri, ci, mul in zip(("q", "k", "v", "qw", "kw", "b_rel"), r_in, c_in, (2.0, 2.0, 1.5, 4.0, 4.0, 4.0)):
                _check_close(f"canvas_attn.d{nm}{tag}", ci.grad, ri.grad, atol * mul, 2e-2)

    if not bench:
        print(f"PASS portia_canvas_attn         ({backend}, parity only)")
        return
    q = torch.randn(1024, 8, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1024, 8, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1024, 8, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    qw = torch.ones(64, device="cuda", dtype=torch.float32, requires_grad=True)
    kw = torch.ones(64, device="cuda", dtype=torch.float32, requires_grad=True)
    br = torch.zeros(8, 8, device="cuda", dtype=torch.float32, requires_grad=True)

    def run(fn):
        for t in (q, k, v, qw, kw, br):
            t.grad = None
        fn(q, k, v, qw, kw, br, 1e-6, 0).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS portia_canvas_attn         : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_canvas_norm_diff_cat(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("portia_canvas_norm_diff_cat", "ref")
    cand_fn = get_op("portia_canvas_norm_diff_cat", backend)  # type: ignore[arg-type]
    torch.manual_seed(19)
    for dtype, atol in ((torch.float32, 1e-4), (torch.bfloat16, 2.5e-2)):
        for mode_id in (0, 1, 2):
            pb = torch.randn(16, 8, 512, device="cuda", dtype=dtype)
            wo = torch.randn(16, 8, 512, device="cuda", dtype=dtype)
            wf = torch.ones(512, device="cuda", dtype=torch.float32) + 0.1 * torch.randn(512, device="cuda")
            r_in = [x.clone().detach().requires_grad_(True) for x in (pb, wo, wf)]
            c_in = [x.clone().detach().requires_grad_(True) for x in (pb, wo, wf)]
            rz, rg = ref_fn(*r_in, eps=1e-6, mode_id=mode_id)
            cz, cg = cand_fn(*c_in, eps=1e-6, mode_id=mode_id)
            tag = f"[{dtype},m={mode_id}]"
            _check_close(f"norm_diff_cat.z{tag}", cz, rz, atol, 1e-2)
            _check_close(f"norm_diff_cat.g{tag}", cg, rg, atol, 1e-2)
            gz = torch.randn_like(rz)
            gg = torch.randn_like(rg)
            ((rz.float() * gz.float()).sum() + (rg.float() * gg.float()).sum()).backward()
            ((cz.float() * gz.float()).sum() + (cg.float() * gg.float()).sum()).backward()
            for nm, ri, ci, mul in zip(("p_blk", "wo_out", "w_ffn"), r_in, c_in, (2.5, 2.5, 4.0)):
                _check_close(f"norm_diff_cat.d{nm}{tag}", ci.grad, ri.grad, atol * mul, 2e-2)

    if not bench:
        print(f"PASS portia_canvas_norm_diff_cat({backend}, parity only)")
        return
    pb = torch.randn(1024, 8, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wo = torch.randn(1024, 8, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wf = torch.ones(512, device="cuda", dtype=torch.float32, requires_grad=True)

    def run(fn):
        pb.grad = wo.grad = wf.grad = None
        z, g = fn(pb, wo, wf, 1e-6, 0)
        (z.float().sum() + g.float().sum()).backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS portia_canvas_norm_diff_cat: torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_lane_pool(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("portia_lane_pool", "ref")
    cand_fn = get_op("portia_lane_pool", backend)  # type: ignore[arg-type]
    torch.manual_seed(23)
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        lanes = torch.randn(16, 8, 4, 512, device="cuda", dtype=dtype)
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
        print(f"PASS portia_lane_pool           ({backend}, parity only)")
        return
    lanes = torch.randn(1024, 8, 4, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(4, 512, device="cuda", dtype=torch.float32, requires_grad=True)
    b = torch.randn(4, device="cuda", dtype=torch.float32, requires_grad=True)

    def run(fn):
        lanes.grad = w.grad = b.grad = None
        fn(lanes, w, b, 1e-6).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS portia_lane_pool           : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_mhc_read_norm(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("portia_mhc_read_norm", "ref")
    cand_fn = get_op("portia_mhc_read_norm", backend)  # type: ignore[arg-type]
    torch.manual_seed(29)
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2.5e-2)):
        lanes = torch.randn(2, 64, 4, 512, device="cuda", dtype=dtype)
        alpha = torch.softmax(torch.randn(2, 64, 4, device="cuda", dtype=torch.float32), dim=-1)
        wn = torch.ones(512, device="cuda", dtype=torch.float32) + 0.1 * torch.randn(512, device="cuda")
        r_in = [x.clone().detach().requires_grad_(True) for x in (lanes, alpha, wn)]
        c_in = [x.clone().detach().requires_grad_(True) for x in (lanes, alpha, wn)]
        ry, cy = ref_fn(*r_in, 1e-6), cand_fn(*c_in, 1e-6)
        _check_close(f"mhc_read_norm.out[{dtype}]", cy, ry, atol, 1e-2)
        g = torch.randn_like(ry)
        (ry.float() * g.float()).sum().backward()
        (cy.float() * g.float()).sum().backward()
        for nm, ri, ci, mul in zip(("lanes", "alpha", "w_norm"), r_in, c_in, (1.5, 4.0, 4.0)):
            _check_close(f"mhc_read_norm.d{nm}[{dtype}]", ci.grad, ri.grad, atol * mul, 2e-2)

    if not bench:
        print(f"PASS portia_mhc_read_norm       ({backend}, parity only)")
        return
    lanes = torch.randn(4, 2048, 4, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    alpha = torch.softmax(torch.randn(4, 2048, 4, device="cuda", dtype=torch.float32), dim=-1).requires_grad_(True)
    wn = torch.ones(512, device="cuda", dtype=torch.float32, requires_grad=True)

    def run(fn):
        lanes.grad = alpha.grad = wn.grad = None
        fn(lanes, alpha, wn, 1e-6).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS portia_mhc_read_norm       : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_q_norm_rope(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("portia_q_norm_rope", "ref")
    cand_fn = get_op("portia_q_norm_rope", backend)  # type: ignore[arg-type]
    torch.manual_seed(31)
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2.5e-2)):
        q = torch.randn(2, 64, 8, 64, device="cuda", dtype=dtype)
        qw = torch.ones(64, device="cuda", dtype=torch.float32) + 0.1 * torch.randn(64, device="cuda")
        ang = torch.randn(2, 1, 64, 16, device="cuda", dtype=torch.float32)
        c, s = ang.cos(), ang.sin()
        rq, rqw = q.clone().requires_grad_(True), qw.clone().requires_grad_(True)
        cq, cqw = q.clone().requires_grad_(True), qw.clone().requires_grad_(True)
        ry = ref_fn(rq, rqw, c, s, 32, 1e-6)
        cy = cand_fn(cq, cqw, c, s, 32, 1e-6)
        _check_close(f"q_norm_rope.out[{dtype}]", cy, ry, atol, 1e-2)
        g = torch.randn_like(ry)
        (ry.float() * g.float()).sum().backward()
        (cy.float() * g.float()).sum().backward()
        _check_close(f"q_norm_rope.dq[{dtype}]", cq.grad, rq.grad, atol * 1.5, 2e-2)
        _check_close(f"q_norm_rope.dqw[{dtype}]", cqw.grad, rqw.grad, atol * 4.0, 2e-2)

    if not bench:
        print(f"PASS portia_q_norm_rope         ({backend}, parity only)")
        return
    q = torch.randn(4, 2048, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    qw = torch.ones(64, device="cuda", dtype=torch.float32, requires_grad=True)
    ang = torch.randn(4, 1, 2048, 16, device="cuda", dtype=torch.float32)
    c, s = ang.cos(), ang.sin()

    def run(fn):
        q.grad = qw.grad = None
        fn(q, qw, c, s, 32, 1e-6).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS portia_q_norm_rope         : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_lane_broadcast_add(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("portia_lane_broadcast_add", "ref")
    cand_fn = get_op("portia_lane_broadcast_add", backend)  # type: ignore[arg-type]
    torch.manual_seed(37)
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        lanes = torch.randn(16, 8, 4, 512, device="cuda", dtype=dtype)
        upd = torch.randn(16, 8, 512, device="cuda", dtype=dtype)
        rl, ru = lanes.clone().requires_grad_(True), upd.clone().requires_grad_(True)
        cl, cu = lanes.clone().requires_grad_(True), upd.clone().requires_grad_(True)
        ry, cy = ref_fn(rl, ru), cand_fn(cl, cu)
        _check_close(f"lane_bcast.out[{dtype}]", cy, ry, atol, 1e-2)
        g = torch.randn_like(ry)
        (ry.float() * g.float()).sum().backward()
        (cy.float() * g.float()).sum().backward()
        _check_close(f"lane_bcast.dl[{dtype}]", cl.grad, rl.grad, atol, 1e-2)
        _check_close(f"lane_bcast.du[{dtype}]", cu.grad, ru.grad, atol * 2.0, 2e-2)

    if not bench:
        print(f"PASS portia_lane_broadcast_add  ({backend}, parity only)")
        return
    lanes = torch.randn(1024, 8, 4, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    upd = torch.randn(1024, 8, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def run(fn):
        lanes.grad = upd.grad = None
        fn(lanes, upd).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS portia_lane_broadcast_add  : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_swiglu(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("portia_swiglu", "torch")
    cand_fn = get_op("portia_swiglu", backend)  # type: ignore[arg-type]
    torch.manual_seed(41)
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        g = torch.randn(16, 8, 1024, device="cuda", dtype=dtype)
        u = torch.randn(16, 8, 1024, device="cuda", dtype=dtype)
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
        print(f"PASS portia_swiglu              ({backend}, parity only)")
        return
    g = torch.randn(1024, 8, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    u = torch.randn(1024, 8, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def run(fn):
        g.grad = u.grad = None
        fn(g, u).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS portia_swiglu              : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


OPS = {
    "canvas_attn": verify_canvas_attn,
    "canvas_norm_diff_cat": verify_canvas_norm_diff_cat,
    "lane_pool": verify_lane_pool,
    "mhc_read_norm": verify_mhc_read_norm,
    "q_norm_rope": verify_q_norm_rope,
    "lane_broadcast_add": verify_lane_broadcast_add,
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
