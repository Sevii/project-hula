"""Verification, compute-sanitizer, torch.compile & micro-benchmark harness for Sidewinder-36M CUDA ops."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

import models.sidewinder36.kernels  # noqa: F401
from shared.kernels.registry import get_op


def _check_close(name: str, a: torch.Tensor, b: torch.Tensor, atol: float, rtol: float) -> float:
    err = (a.float() - b.float()).abs().max().item()
    if not torch.allclose(a.float(), b.float(), atol=atol, rtol=rtol):
        raise AssertionError(f"{name}: max_err={err:.6g} exceeded atol={atol}, rtol={rtol}")
    return err


def _bench(fn, iters: int = 20, warmup: int = 5) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def verify_rmsnorm(backend: str, bench: bool = True, compile_check: bool = False) -> None:
    ref_fn = get_op("sidewinder_rmsnorm", "ref")
    torch_fn = get_op("sidewinder_rmsnorm", "torch")
    cand_fn = get_op("sidewinder_rmsnorm", backend)  # type: ignore[arg-type]
    torch.manual_seed(11)
    for shape in ((1, 1, 512), (2, 17, 512), (4, 255, 512), (2, 33, 64)):
        for dtype, atol, b_atol in ((torch.float32, 1e-5, 1e-4), (torch.bfloat16, 2e-2, 2e-2)):
            x = torch.randn(*shape, device="cuda", dtype=dtype)
            w = torch.ones(shape[-1], device="cuda", dtype=torch.float32) + 0.1 * torch.randn(shape[-1], device="cuda")
            rx, rw = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
            cx, cw = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
            ry, cy = ref_fn(rx, rw, 1e-6), cand_fn(cx, cw, 1e-6)
            _check_close(f"rmsnorm.out{shape}[{dtype}]", cy, ry, atol, 1e-2)
            g = torch.randn_like(ry)
            (ry.float() * g.float()).sum().backward()
            (cy.float() * g.float()).sum().backward()
            _check_close(f"rmsnorm.dx{shape}[{dtype}]", cx.grad, rx.grad, b_atol, 3e-2)
            _check_close(f"rmsnorm.dw{shape}[{dtype}]", cw.grad, rw.grad, b_atol * 2.0, 3e-2)

    if compile_check:
        fn_c = torch.compile(lambda a, b: cand_fn(a, b, 1e-6), fullgraph=True)
        x = torch.randn(2, 64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = torch.ones(512, device="cuda", dtype=torch.float32, requires_grad=True)
        y = fn_c(x, w)
        y.float().sum().backward()

    if not bench:
        print(f"PASS sidewinder_rmsnorm             ({backend}, parity only)")
        return
    x = torch.randn(4, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.ones(512, device="cuda", dtype=torch.float32, requires_grad=True)
    g = torch.randn_like(x)

    def run(fn):
        x.grad = w.grad = None
        fn(x, w, 1e-6).backward(g)

    t_ref = _bench(lambda: run(torch_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS sidewinder_rmsnorm             : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_swiglu(backend: str, bench: bool = True, compile_check: bool = False) -> None:
    ref_fn = get_op("sidewinder_swiglu", "ref")
    torch_fn = get_op("sidewinder_swiglu", "torch")
    cand_fn = get_op("sidewinder_swiglu", backend)  # type: ignore[arg-type]
    torch.manual_seed(13)
    for shape in ((1, 1, 256), (2, 17, 1024), (2, 33, 1280), (3, 7, 18)):
        for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
            a = torch.randn(*shape, device="cuda", dtype=dtype)
            b = torch.randn(*shape, device="cuda", dtype=dtype)
            ra, rb = a.clone().requires_grad_(True), b.clone().requires_grad_(True)
            ca, cb = a.clone().requires_grad_(True), b.clone().requires_grad_(True)
            ry, cy = ref_fn(ra, rb), cand_fn(ca, cb)
            _check_close(f"swiglu.out{shape}[{dtype}]", cy, ry, atol, 1e-2)
            g = torch.randn_like(ry)
            (ry.float() * g.float()).sum().backward()
            (cy.float() * g.float()).sum().backward()
            _check_close(f"swiglu.dg{shape}[{dtype}]", ca.grad, ra.grad, atol, 2e-2)
            _check_close(f"swiglu.du{shape}[{dtype}]", cb.grad, rb.grad, atol, 2e-2)

    if compile_check:
        fn_c = torch.compile(cand_fn, fullgraph=True)
        a = torch.randn(2, 64, 1280, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        b = torch.randn(2, 64, 1280, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        fn_c(a, b).float().sum().backward()

    if not bench:
        print(f"PASS sidewinder_swiglu              ({backend}, parity only)")
        return
    a = torch.randn(4, 2048, 1280, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(4, 2048, 1280, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn_like(a)

    def run(fn):
        a.grad = b.grad = None
        fn(a, b).backward(g)

    t_ref = _bench(lambda: run(torch_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS sidewinder_swiglu              : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_swiglu_interleaved(backend: str, bench: bool = True, compile_check: bool = False) -> None:
    ref_fn = get_op("sidewinder_swiglu_interleaved", "ref")
    torch_fn = get_op("sidewinder_swiglu_interleaved", "torch")
    cand_fn = get_op("sidewinder_swiglu_interleaved", backend)  # type: ignore[arg-type]
    torch.manual_seed(17)
    for shape in ((1, 512), (17, 512), (257, 512)):
        for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
            gu = torch.randn(*shape, device="cuda", dtype=dtype)
            rg, cg = gu.clone().requires_grad_(True), gu.clone().requires_grad_(True)
            ry, cy = ref_fn(rg), cand_fn(cg)
            _check_close(f"swiglu_int.out{shape}[{dtype}]", cy, ry, atol, 1e-2)
            g = torch.randn_like(ry)
            (ry.float() * g.float()).sum().backward()
            (cy.float() * g.float()).sum().backward()
            _check_close(f"swiglu_int.dgu{shape}[{dtype}]", cg.grad, rg.grad, atol, 2e-2)

    if compile_check:
        fn_c = torch.compile(cand_fn, fullgraph=True)
        gu = torch.randn(128, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        fn_c(gu).float().sum().backward()

    if not bench:
        print(f"PASS sidewinder_swiglu_interleaved  ({backend}, parity only)")
        return
    gu = torch.randn(16384, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(16384, 256, device="cuda", dtype=torch.bfloat16)

    def run(fn):
        gu.grad = None
        fn(gu).backward(g)

    t_ref = _bench(lambda: run(torch_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS sidewinder_swiglu_interleaved  : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_qk_norm_rope(backend: str, bench: bool = True, compile_check: bool = False) -> None:
    ref_fn = get_op("sidewinder_qk_norm_rope", "ref")
    torch_fn = get_op("sidewinder_qk_norm_rope", "torch")
    cand_fn = get_op("sidewinder_qk_norm_rope", backend)  # type: ignore[arg-type]
    torch.manual_seed(19)
    for b, t in ((1, 1), (2, 17), (4, 257)):
        for dtype, atol, b_atol in ((torch.float32, 1e-5, 1e-4), (torch.bfloat16, 2e-2, 3e-2)):
            q = torch.randn(b, t, 8, 64, device="cuda", dtype=dtype)
            k = torch.randn(b, t, 4, 64, device="cuda", dtype=dtype)
            qw = torch.ones(64, device="cuda", dtype=torch.float32) + 0.1 * torch.randn(64, device="cuda")
            kw = torch.ones(64, device="cuda", dtype=torch.float32) + 0.1 * torch.randn(64, device="cuda")
            ang = torch.randn(1, 1, t, 32, device="cuda", dtype=torch.float32)
            cos, sin = ang.cos(), ang.sin()
            r_in = [x.clone().detach().requires_grad_(True) for x in (q, k, qw, kw)]
            c_in = [x.clone().detach().requires_grad_(True) for x in (q, k, qw, kw)]
            rqo, rko = ref_fn(*r_in, cos, sin, 32, 1e-6)
            cqo, cko = cand_fn(*c_in, cos, sin, 32, 1e-6)
            _check_close(f"qk_rope.qo({b},{t})[{dtype}]", cqo, rqo, atol, 1e-2)
            _check_close(f"qk_rope.ko({b},{t})[{dtype}]", cko, rko, atol, 1e-2)
            gq, gk = torch.randn_like(rqo), torch.randn_like(rko)
            ((rqo.float() * gq.float()).sum() + (rko.float() * gk.float()).sum()).backward()
            ((cqo.float() * gq.float()).sum() + (cko.float() * gk.float()).sum()).backward()
            for nm, ri, ci, mul in zip(("q", "k", "qw", "kw"), r_in, c_in, (1.0, 1.0, 3.0, 3.0)):
                _check_close(f"qk_rope.d{nm}({b},{t})[{dtype}]", ci.grad, ri.grad, b_atol * mul, 3e-2)

    if compile_check:
        fn_c = torch.compile(lambda q, k, qw, kw, c, s: cand_fn(q, k, qw, kw, c, s, 32, 1e-6), fullgraph=True)
        q = torch.randn(2, 64, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(2, 64, 4, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        qw = torch.ones(64, device="cuda", dtype=torch.float32, requires_grad=True)
        kw = torch.ones(64, device="cuda", dtype=torch.float32, requires_grad=True)
        ang = torch.randn(1, 1, 64, 32, device="cuda")
        qo, ko = fn_c(q, k, qw, kw, ang.cos(), ang.sin())
        (qo.float().sum() + ko.float().sum()).backward()

    if not bench:
        print(f"PASS sidewinder_qk_norm_rope        ({backend}, parity only)")
        return
    q = torch.randn(4, 2048, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(4, 2048, 4, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    qw = torch.ones(64, device="cuda", dtype=torch.float32, requires_grad=True)
    kw = torch.ones(64, device="cuda", dtype=torch.float32, requires_grad=True)
    ang = torch.randn(1, 1, 2048, 32, device="cuda")
    cos, sin = ang.cos(), ang.sin()
    gq = torch.randn(4, 8, 2048, 64, device="cuda", dtype=torch.bfloat16)
    gk = torch.randn(4, 4, 2048, 64, device="cuda", dtype=torch.bfloat16)

    def run(fn):
        for t in (q, k, qw, kw):
            t.grad = None
        qo, ko = fn(q, k, qw, kw, cos, sin, 32, 1e-6)
        torch.autograd.backward((qo, ko), (gq, gk))

    t_ref = _bench(lambda: run(torch_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS sidewinder_qk_norm_rope        : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_stage_rms_pair_cat(backend: str, bench: bool = True, compile_check: bool = False) -> None:
    ref_fn = get_op("sidewinder_stage_rms_pair_cat", "ref")
    torch_fn = get_op("sidewinder_stage_rms_pair_cat", "torch")
    cand_fn = get_op("sidewinder_stage_rms_pair_cat", backend)  # type: ignore[arg-type]
    torch.manual_seed(23)
    for shape in ((1, 1, 512), (2, 17, 512), (4, 65, 512)):
        for dtype, atol, b_atol in ((torch.float32, 1e-5, 1e-4), (torch.bfloat16, 2e-2, 2e-2)):
            h = torch.randn(*shape, device="cuda", dtype=dtype)
            sv = torch.randn(512, device="cuda", dtype=torch.float32) * 0.05
            a = torch.randn(*shape, device="cuda", dtype=dtype)
            r_in = [x.clone().detach().requires_grad_(True) for x in (h, sv, a)]
            c_in = [x.clone().detach().requires_grad_(True) for x in (h, sv, a)]
            rhs, rgi = ref_fn(*r_in, 1e-6)
            chs, cgi = cand_fn(*c_in, 1e-6)
            _check_close(f"stage_rms.hs{shape}[{dtype}]", chs, rhs, atol, 1e-2)
            _check_close(f"stage_rms.gi{shape}[{dtype}]", cgi, rgi, atol, 1e-2)
            ghs, ggi = torch.randn_like(rhs), torch.randn_like(rgi)
            ((rhs.float() * ghs.float()).sum() + (rgi.float() * ggi.float()).sum()).backward()
            ((chs.float() * ghs.float()).sum() + (cgi.float() * ggi.float()).sum()).backward()
            for nm, ri, ci, mul in zip(("h", "sv", "a"), r_in, c_in, (1.0, 10.0 if dtype == torch.bfloat16 else 3.0, 1.0)):
                _check_close(f"stage_rms.d{nm}{shape}[{dtype}]", ci.grad, ri.grad, b_atol * mul, 3e-2)

    if compile_check:
        fn_c = torch.compile(lambda h, sv, a: cand_fn(h, sv, a, 1e-6), fullgraph=True)
        h = torch.randn(2, 64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        sv = torch.randn(512, device="cuda", dtype=torch.float32, requires_grad=True)
        a = torch.randn(2, 64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        hs, gi = fn_c(h, sv, a)
        (hs.float().sum() + gi.float().sum()).backward()

    if not bench:
        print(f"PASS sidewinder_stage_rms_pair_cat  ({backend}, parity only)")
        return
    h = torch.randn(4, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    sv = torch.randn(512, device="cuda", dtype=torch.float32, requires_grad=True)
    a = torch.randn(4, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ghs = torch.randn_like(h)
    ggi = torch.randn(4, 2048, 1024, device="cuda", dtype=torch.bfloat16)

    def run(fn):
        h.grad = sv.grad = a.grad = None
        hs, gi = fn(h, sv, a, 1e-6)
        torch.autograd.backward((hs, gi), (ghs, ggi))

    t_ref = _bench(lambda: run(torch_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS sidewinder_stage_rms_pair_cat  : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_sigmoid_blend(backend: str, bench: bool = True, compile_check: bool = False) -> None:
    ref_fn = get_op("sidewinder_sigmoid_blend", "ref")
    torch_fn = get_op("sidewinder_sigmoid_blend", "torch")
    cand_fn = get_op("sidewinder_sigmoid_blend", backend)  # type: ignore[arg-type]
    torch.manual_seed(29)
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        g = torch.randn(2, 33, 512, device="cuda", dtype=dtype)
        h = torch.randn(2, 33, 512, device="cuda", dtype=dtype)
        a = torch.randn(2, 33, 512, device="cuda", dtype=dtype)
        r_in = [x.clone().requires_grad_(True) for x in (g, h, a)]
        c_in = [x.clone().requires_grad_(True) for x in (g, h, a)]
        ry, cy = ref_fn(*r_in), cand_fn(*c_in)
        _check_close(f"sigmoid_blend.out[{dtype}]", cy, ry, atol, 1e-2)
        do = torch.randn_like(ry)
        (ry.float() * do.float()).sum().backward()
        (cy.float() * do.float()).sum().backward()
        for nm, ri, ci in zip(("g", "h", "a"), r_in, c_in):
            _check_close(f"sigmoid_blend.d{nm}[{dtype}]", ci.grad, ri.grad, atol, 2e-2)

    if compile_check:
        fn_c = torch.compile(cand_fn, fullgraph=True)
        g = torch.randn(2, 64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        h = torch.randn(2, 64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        a = torch.randn(2, 64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        fn_c(g, h, a).float().sum().backward()

    if not bench:
        print(f"PASS sidewinder_sigmoid_blend       ({backend}, parity only)")
        return
    g = torch.randn(4, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    h = torch.randn(4, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    a = torch.randn(4, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    do = torch.randn_like(h)

    def run(fn):
        g.grad = h.grad = a.grad = None
        fn(g, h, a).backward(do)

    t_ref = _bench(lambda: run(torch_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS sidewinder_sigmoid_blend       : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_mlp_norm_delta_cat(backend: str, bench: bool = True, compile_check: bool = False) -> None:
    ref_fn = get_op("sidewinder_mlp_norm_delta_cat", "ref")
    torch_fn = get_op("sidewinder_mlp_norm_delta_cat", "torch")
    cand_fn = get_op("sidewinder_mlp_norm_delta_cat", backend)  # type: ignore[arg-type]
    torch.manual_seed(31)
    for shape in ((1, 1, 512), (2, 17, 512), (4, 65, 512)):
        for dtype, atol, b_atol in ((torch.float32, 1e-5, 1e-4), (torch.bfloat16, 2e-2, 3e-2)):
            h = torch.randn(*shape, device="cuda", dtype=dtype)
            a = torch.randn(*shape, device="cuda", dtype=dtype)
            w = torch.ones(512, device="cuda", dtype=torch.float32) + 0.1 * torch.randn(512, device="cuda")
            r_in = [x.clone().detach().requires_grad_(True) for x in (h, a, w)]
            c_in = [x.clone().detach().requires_grad_(True) for x in (h, a, w)]
            rzm, rri = ref_fn(*r_in, 1e-6)
            czm, cri = cand_fn(*c_in, 1e-6)
            _check_close(f"mlp_ndc.zm{shape}[{dtype}]", czm, rzm, atol, 1e-2)
            _check_close(f"mlp_ndc.ri{shape}[{dtype}]", cri, rri, atol, 1e-2)
            gzm, gri = torch.randn_like(rzm), torch.randn_like(rri)
            ((rzm.float() * gzm.float()).sum() + (rri.float() * gri.float()).sum()).backward()
            ((czm.float() * gzm.float()).sum() + (cri.float() * gri.float()).sum()).backward()
            for nm, ri, ci, mul in zip(("h", "a", "w"), r_in, c_in, (1.5, 1.5, 3.0)):
                _check_close(f"mlp_ndc.d{nm}{shape}[{dtype}]", ci.grad, ri.grad, b_atol * mul, 3e-2)

    if compile_check:
        fn_c = torch.compile(lambda h, a, w: cand_fn(h, a, w, 1e-6), fullgraph=True)
        h = torch.randn(2, 64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        a = torch.randn(2, 64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = torch.ones(512, device="cuda", dtype=torch.float32, requires_grad=True)
        zm, ri = fn_c(h, a, w)
        (zm.float().sum() + ri.float().sum()).backward()

    if not bench:
        print(f"PASS sidewinder_mlp_norm_delta_cat  ({backend}, parity only)")
        return
    h = torch.randn(4, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    a = torch.randn(4, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.ones(512, device="cuda", dtype=torch.float32, requires_grad=True)
    gzm = torch.randn_like(h)
    gri = torch.randn(4, 2048, 1024, device="cuda", dtype=torch.bfloat16)

    def run(fn):
        h.grad = a.grad = w.grad = None
        zm, ri = fn(h, a, w, 1e-6)
        torch.autograd.backward((zm, ri), (gzm, gri))

    t_ref = _bench(lambda: run(torch_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS sidewinder_mlp_norm_delta_cat  : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_moe_permute_unpermute(backend: str, bench: bool = True, compile_check: bool = False) -> None:
    p_ref = get_op("sidewinder_moe_permute", "ref")
    p_cand = get_op("sidewinder_moe_permute", backend)  # type: ignore[arg-type]
    u_ref = get_op("sidewinder_moe_unpermute_add", "ref")
    u_cand = get_op("sidewinder_moe_unpermute_add", backend)  # type: ignore[arg-type]
    torch.manual_seed(37)
    for n in (1, 17, 64, 257, 1024):
        for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
            z = torch.randn(n, 512, device="cuda", dtype=dtype)
            idx = torch.randint(0, 32, (n, 2), device="cuda", dtype=torch.long)
            w = torch.softmax(torch.randn(n, 2, device="cuda", dtype=torch.float32), dim=-1)
            hr = torch.randn(n, 512, device="cuda", dtype=dtype)
            ys = torch.randn(n, 512, device="cuda", dtype=dtype)

            rz = z.clone().requires_grad_(True)
            cz = z.clone().requires_grad_(True)
            rsz, roffs, rst, rt2s = p_ref(rz, idx, 32)
            csz, coffs, cst, ct2s = p_cand(cz, idx, 32)
            assert torch.equal(coffs, roffs), f"offs mismatch at N={n}"
            assert torch.equal(cst, rst), f"sorted_tok mismatch at N={n}"
            assert torch.equal(ct2s, rt2s), f"tok_to_sorted mismatch at N={n}"
            _check_close(f"moe_perm.sz({n})[{dtype}]", csz, rsz, atol, 1e-2)

            rw, rhr, rys = [t.clone().requires_grad_(True) for t in (w, hr, ys)]
            cw, chr_, cys = [t.clone().requires_grad_(True) for t in (w, hr, ys)]
            ry = u_ref(rsz, rw, rt2s, rst, rhr, rys)
            cy = u_cand(csz, cw, ct2s, cst, chr_, cys)
            _check_close(f"moe_unperm.out({n})[{dtype}]", cy, ry, atol, 1e-2)
            g = torch.randn_like(ry)
            (ry.float() * g.float()).sum().backward()
            (cy.float() * g.float()).sum().backward()
            _check_close(f"moe_perm.dz({n})[{dtype}]", cz.grad, rz.grad, atol, 2e-2)
            _check_close(f"moe_unperm.dw({n})[{dtype}]", cw.grad, rw.grad, atol * 3.0, 3e-2)
            _check_close(f"moe_unperm.dhr({n})[{dtype}]", chr_.grad, rhr.grad, atol, 1e-2)
            _check_close(f"moe_unperm.dys({n})[{dtype}]", cys.grad, rys.grad, atol, 1e-2)

    if compile_check:
        def chain(z, idx, w, hr, ys):
            sz, _offs, st, t2s = p_cand(z, idx, 32)
            return u_cand(sz, w, t2s, st, hr, ys)

        fn_c = torch.compile(chain, fullgraph=True)
        z = torch.randn(128, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        idx = torch.randint(0, 32, (128, 2), device="cuda")
        w = torch.softmax(torch.randn(128, 2, device="cuda"), dim=-1).requires_grad_(True)
        hr = torch.randn(128, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        ys = torch.randn(128, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        fn_c(z, idx, w, hr, ys).float().sum().backward()

    if not bench:
        print(f"PASS sidewinder_moe_perm_unperm     ({backend}, parity only)")
        return
    n = 8192
    z = torch.randn(n, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    idx = torch.randint(0, 32, (n, 2), device="cuda")
    w = torch.softmax(torch.randn(n, 2, device="cuda"), dim=-1).requires_grad_(True)
    hr = torch.randn(n, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ys = torch.randn(n, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn_like(z)

    def run_torch():
        z.grad = w.grad = hr.grad = ys.grad = None
        flat_idx = idx.reshape(-1)
        order = torch.argsort(flat_idx)
        sorted_exp = flat_idx[order]
        sorted_tok = torch.div(order, 2, rounding_mode="floor")
        sorted_w = w.reshape(-1, 1).to(z.dtype)[order]
        sorted_z = z.index_select(0, sorted_tok).contiguous()
        _offs = torch.cumsum(torch.bincount(sorted_exp, minlength=32), dim=0, dtype=torch.int32)
        y_rt = torch.zeros_like(z).index_add(0, sorted_tok, sorted_z * sorted_w)
        (hr + ys + y_rt).backward(g)

    def run_cand():
        z.grad = w.grad = hr.grad = ys.grad = None
        sz, _offs, st, t2s = p_cand(z, idx, 32)
        u_cand(sz, w, t2s, st, hr, ys).backward(g)

    t_ref = _bench(run_torch)
    t_cand = _bench(run_cand)
    print(f"PASS sidewinder_moe_perm_unperm     : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_dual_ce_kl_loss(backend: str, bench: bool = True, compile_check: bool = False) -> None:
    ref_fn = get_op("sidewinder_dual_ce_kl_loss", "ref")
    torch_fn = get_op("sidewinder_dual_ce_kl_loss", "torch")
    cand_fn = get_op("sidewinder_dual_ce_kl_loss", backend)  # type: ignore[arg-type]
    torch.manual_seed(41)
    for n, v in ((1, 64), (17, 257), (64, 8192)):
        for dtype, atol, g_atol in ((torch.float32, 1e-5, 1e-5), (torch.bfloat16, 2e-2, 5e-3)):
            for zero_mask in (False, True):
                z1 = torch.randn(n, v, device="cuda", dtype=dtype)
                z4 = torch.randn(n, v, device="cuda", dtype=dtype)
                tgt = torch.randint(0, v, (n,), device="cuda", dtype=torch.long)
                tw = torch.rand(n, device="cuda", dtype=torch.float32) + 0.1
                if zero_mask:
                    tw.zero_()
                    tgt.fill_(-100)
                elif n > 4:
                    tw[0] = 0.0
                    tgt[0] = -100
                denom = float(max(1.0, tw.sum().item()))
                rz1 = z1.clone().requires_grad_(True)
                cz1 = z1.clone().requires_grad_(True)
                rl, rce, rkl, rag = ref_fn(rz1, z4, tgt, tw, denom, 0.15, 0.10, 2.0)
                cl, cce, ckl, cag = cand_fn(cz1, z4, tgt, tw, denom, 0.15, 0.10, 2.0)
                tag = f"({n},{v})[{dtype},zm={zero_mask}]"
                _check_close(f"dual_loss.loss{tag}", cl, rl, atol, 1e-2)
                _check_close(f"dual_loss.ce1{tag}", cce, rce, atol, 1e-2)
                _check_close(f"dual_loss.kl{tag}", ckl, rkl, atol, 1e-2)
                _check_close(f"dual_loss.agree{tag}", cag, rag, 1e-5, 1e-5)
                (rl * 2.5).backward()
                (cl * 2.5).backward()
                _check_close(f"dual_loss.dz1{tag}", cz1.grad, rz1.grad, g_atol, 3e-2)

    if compile_check:
        fn_c = torch.compile(lambda a, b, t, w: cand_fn(a, b, t, w, 64.0, 0.15, 0.10, 2.0)[0], fullgraph=True)
        z1 = torch.randn(64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        z4 = torch.randn(64, 512, device="cuda", dtype=torch.bfloat16)
        tgt = torch.randint(0, 512, (64,), device="cuda")
        tw = torch.ones(64, device="cuda")
        fn_c(z1, z4, tgt, tw).backward()

    if not bench:
        print(f"PASS sidewinder_dual_ce_kl_loss     ({backend}, parity only)")
        return
    z1 = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    z4 = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    tgt = torch.randint(0, 8192, (8192,), device="cuda")
    tw = torch.ones(8192, device="cuda")

    def run(fn):
        z1.grad = None
        loss, _, _, _ = fn(z1, z4, tgt, tw, 8192.0, 0.15, 0.10, 2.0)
        loss.backward()

    t_ref = _bench(lambda: run(torch_fn), iters=12, warmup=3)
    t_cand = _bench(lambda: run(cand_fn), iters=12, warmup=3)
    print(f"PASS sidewinder_dual_ce_kl_loss     : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


@torch.no_grad()
def verify_wavefront_decode_ops(backend: str, bench: bool = True, compile_check: bool = False) -> None:
    del compile_check
    torch.manual_seed(43)
    # 1. wavefront_sync_anchor_decode (BF16xBF16, BF16xFP32, FP32xFP32 + bit-exact M=4 == M=1!)
    sa_ref = get_op("sidewinder_wavefront_sync_anchor_decode", "ref")
    sa_cand = get_op("sidewinder_wavefront_sync_anchor_decode", backend)  # type: ignore[arg-type]
    for a_dt, w_dt, atol in (
        (torch.float32, torch.float32, 1e-4),
        (torch.bfloat16, torch.bfloat16, 2.5e-2),
        (torch.bfloat16, torch.float32, 2.5e-2),
    ):
        h = torch.randn(4, 512, device="cuda", dtype=a_dt)
        an = torch.randn(4, 512, device="cuda", dtype=a_dt)
        es = torch.randn(4, 512, device="cuda", dtype=w_dt) * 0.05
        wd = torch.randn(64, 1024, device="cuda", dtype=w_dt) * 0.02
        wu = torch.randn(512, 64, device="cuda", dtype=w_dt) * 0.02
        bu = torch.full((512,), -2.2, device="cuda", dtype=w_dt)
        stages = [0, 1, 2, 3]
        yr = sa_ref(h, an, es, wd, wu, bu, stages, 1e-6)
        yc = sa_cand(h, an, es, wd, wu, bu, stages, 1e-6)
        _check_close(f"wf_sync_anchor[{a_dt}x{w_dt}]", yc, yr, atol, 2e-2)
        for r in range(4):
            y1 = sa_cand(h[r : r + 1], an[r : r + 1], es, wd, wu, bu, [stages[r]], 1e-6)
            assert torch.equal(yc[r : r + 1], y1), f"wf_sync_anchor M=4 != M=1 bit-exact at row {r} [{a_dt}x{w_dt}]"

    # 2. wavefront_attn_decode (BF16xBF16, BF16xFP32, FP32xFP32 + bit-exact M=4 == M=1 across split-KV boundary!)
    at_ref = get_op("sidewinder_wavefront_attn_decode", "ref")
    at_cand = get_op("sidewinder_wavefront_attn_decode", backend)  # type: ignore[arg-type]
    for a_dt, w_dt, atol in (
        (torch.float32, torch.float32, 1e-4),
        (torch.bfloat16, torch.bfloat16, 3e-2),
        (torch.bfloat16, torch.float32, 3e-2),
    ):
        h = torch.randn(4, 512, device="cuda", dtype=a_dt)
        nw = (torch.ones(512, device="cuda") + 0.1 * torch.randn(512, device="cuda")).to(w_dt)
        wq = torch.randn(512, 512, device="cuda", dtype=w_dt) * 0.02
        wk = torch.randn(256, 512, device="cuda", dtype=w_dt) * 0.02
        wv = torch.randn(256, 512, device="cuda", dtype=w_dt) * 0.02
        wo = torch.randn(512, 512, device="cuda", dtype=w_dt) * 0.02
        qw = (torch.ones(64, device="cuda") + 0.1 * torch.randn(64, device="cuda")).to(w_dt)
        kw = (torch.ones(64, device="cuda") + 0.1 * torch.randn(64, device="cuda")).to(w_dt)
        ang = torch.randn(1, 1, 600, 32, device="cuda", dtype=torch.float32)
        cos, sin = ang.cos().to(w_dt), ang.sin().to(w_dt)
        kb0 = torch.randn(9, 1, 4, 600, 64, device="cuda", dtype=a_dt) * 0.2
        vb0 = torch.randn(9, 1, 4, 600, 64, device="cuda", dtype=a_dt) * 0.2
        # Positions straddle multiple GQA_SPLIT_KV=128 boundaries (e.g. 257, 256, 255, 254)!
        banks = [1, 3, 5, 7]
        positions = [257, 256, 255, 254]
        kb_r, vb_r = kb0.clone(), vb0.clone()
        kb_c, vb_c = kb0.clone(), vb0.clone()
        yr = at_ref(h, nw, wq, wk, wv, wo, qw, kw, cos, sin, kb_r, vb_r, banks, positions, 8, 4, 32, 1e-6)
        yc = at_cand(h, nw, wq, wk, wv, wo, qw, kw, cos, sin, kb_c, vb_c, banks, positions, 8, 4, 32, 1e-6)
        _check_close(f"wf_attn.out[{a_dt}x{w_dt}]", yc, yr, atol, 2e-2)
        _check_close(f"wf_attn.kb[{a_dt}x{w_dt}]", kb_c, kb_r, atol, 2e-2)
        _check_close(f"wf_attn.vb[{a_dt}x{w_dt}]", vb_c, vb_r, atol, 2e-2)
        # Bit-exact M=4 vs M=1 check!
        for r in range(4):
            kb1, vb1 = kb0.clone(), vb0.clone()
            y1 = at_cand(
                h[r : r + 1], nw, wq, wk, wv, wo, qw, kw, cos, sin, kb1, vb1, [banks[r]], [positions[r]], 8, 4, 32, 1e-6
            )
            assert torch.equal(yc[r : r + 1], y1), f"wf_attn M=4 != M=1 bit-exact at row {r} [{a_dt}x{w_dt}]"
            assert torch.equal(kb_c[banks[r], 0, :, positions[r]], kb1[banks[r], 0, :, positions[r]])
            assert torch.equal(vb_c[banks[r], 0, :, positions[r]], vb1[banks[r], 0, :, positions[r]])

    # 3. wavefront_moe_decode (BF16xBF16, BF16xFP32, FP32xFP32 + bit-exact M=4 == M=1!)
    mo_ref = get_op("sidewinder_wavefront_moe_decode", "ref")
    mo_cand = get_op("sidewinder_wavefront_moe_decode", backend)  # type: ignore[arg-type]
    for a_dt, w_dt, atol in (
        (torch.float32, torch.float32, 1e-4),
        (torch.bfloat16, torch.bfloat16, 4e-2),
        (torch.bfloat16, torch.float32, 4e-2),
    ):
        h = torch.randn(4, 512, device="cuda", dtype=a_dt)
        an = torch.randn(4, 512, device="cuda", dtype=a_dt)
        nw = (torch.ones(512, device="cuda") + 0.1 * torch.randn(512, device="cuda")).to(w_dt)
        rw = torch.randn(32, 1024, device="cuda", dtype=w_dt) * 0.05
        lb = (torch.randn(32, device="cuda") * 0.1).to(w_dt)
        shg = torch.randn(256, 512, device="cuda", dtype=w_dt) * 0.02
        shu = torch.randn(256, 512, device="cuda", dtype=w_dt) * 0.02
        shd = torch.randn(512, 256, device="cuda", dtype=w_dt) * 0.02
        rg = torch.randn(32, 256, 512, device="cuda", dtype=w_dt) * 0.02
        ru = torch.randn(32, 256, 512, device="cuda", dtype=w_dt) * 0.02
        rd = torch.randn(32, 512, 256, device="cuda", dtype=w_dt) * 0.02
        yr, ir = mo_ref(h, an, nw, rw, lb, shg, shu, shd, rg, ru, rd, 1e-6)
        yc, ic = mo_cand(h, an, nw, rw, lb, shg, shu, shd, rg, ru, rd, 1e-6)
        assert torch.equal(ic, ir), f"wf_moe idx mismatch [{a_dt}x{w_dt}]: {ic} vs {ir}"
        _check_close(f"wf_moe.out[{a_dt}x{w_dt}]", yc, yr, atol, 3e-2)
        for r in range(4):
            y1, i1 = mo_cand(h[r : r + 1], an[r : r + 1], nw, rw, lb, shg, shu, shd, rg, ru, rd, 1e-6)
            assert torch.equal(yc[r : r + 1], y1), f"wf_moe M=4 != M=1 bit-exact at row {r} [{a_dt}x{w_dt}]"
            assert torch.equal(ic[r : r + 1], i1)

    # 4. lm_head_argmax_decode (BF16xBF16, BF16xFP32, FP32xFP32 + bit-exact M=2 == M=1!)
    lm_ref = get_op("sidewinder_lm_head_argmax_decode", "ref")
    lm_cand = get_op("sidewinder_lm_head_argmax_decode", backend)  # type: ignore[arg-type]
    for a_dt, w_dt in ((torch.float32, torch.float32), (torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32)):
        h = torch.randn(2, 512, device="cuda", dtype=a_dt)
        emb = torch.randn(8192, 512, device="cuda", dtype=w_dt) * 0.05
        ir = lm_ref(h, emb)
        ic = lm_cand(h, emb)
        assert torch.equal(ic, ir), f"lm_head_argmax mismatch [{a_dt}x{w_dt}]: {ic} vs {ir}"
        for r in range(2):
            i1 = lm_cand(h[r : r + 1], emb)
            assert torch.equal(ic[r : r + 1], i1), f"lm_head_argmax M=2 != M=1 bit-exact at row {r}"

    # 5. dense_swiglu_decode (Prelude F=1024 & Coda F=1280 + DraftAdapter + FinalNorm; bit-exact M=2 == M=1!)
    ds_ref = get_op("sidewinder_dense_swiglu_decode", "ref")
    ds_cand = get_op("sidewinder_dense_swiglu_decode", backend)  # type: ignore[arg-type]
    for f_dim, use_final, use_draft in ((1024, False, False), (1280, True, False), (1280, True, True)):
        for a_dt, w_dt, atol in (
            (torch.float32, torch.float32, 1e-4),
            (torch.bfloat16, torch.bfloat16, 4e-2),
            (torch.bfloat16, torch.float32, 4e-2),
        ):
            h = torch.randn(2, 512, device="cuda", dtype=a_dt)
            inw = (torch.ones(512, device="cuda") + 0.1 * torch.randn(512, device="cuda")).to(w_dt)
            wg = torch.randn(f_dim, 512, device="cuda", dtype=w_dt) * 0.02
            wu = torch.randn(f_dim, 512, device="cuda", dtype=w_dt) * 0.02
            wd = torch.randn(512, f_dim, device="cuda", dtype=w_dt) * 0.02
            fnw = (torch.ones(512, device="cuda") + 0.1 * torch.randn(512, device="cuda")).to(w_dt) if use_final else None
            dw1 = torch.randn(64, 512, device="cuda", dtype=w_dt) * 0.02 if use_draft else None
            dw2 = torch.randn(512, 64, device="cuda", dtype=w_dt) * 0.02 if use_draft else None
            dr = 1 if use_draft else -1
            yr = ds_ref(h, inw, wg, wu, wd, fnw, dw1, dw2, dr, 1e-6)
            yc = ds_cand(h, inw, wg, wu, wd, fnw, dw1, dw2, dr, 1e-6)
            _check_close(f"dense_swiglu(F={f_dim},fn={use_final},dr={use_draft})[{a_dt}x{w_dt}]", yc, yr, atol, 3e-2)
            # Bit-exact M=2 == M=1 check!
            y0 = ds_cand(h[0:1], inw, wg, wu, wd, fnw, None, None, -1, 1e-6)
            y1 = ds_cand(h[1:2], inw, wg, wu, wd, fnw, dw1, dw2, 0 if use_draft else -1, 1e-6)
            assert torch.equal(yc[0:1], y0), f"dense_swiglu M=2 != M=1 row 0 (F={f_dim}, dr={use_draft})"
            assert torch.equal(yc[1:2], y1), f"dense_swiglu M=2 != M=1 row 1 (F={f_dim}, dr={use_draft})"

    if not bench:
        print(f"PASS sidewinder_wavefront_decode    ({backend}, parity + bit-exact M=4==M=1)")
        return

    # Micro-benchmark the 4 decode ops at M=4, plen=1024, BF16xBF16
    h = torch.randn(4, 512, device="cuda", dtype=torch.bfloat16)
    an = torch.randn(4, 512, device="cuda", dtype=torch.bfloat16)
    nw = torch.ones(512, device="cuda", dtype=torch.bfloat16)
    es = torch.randn(4, 512, device="cuda", dtype=torch.bfloat16) * 0.02
    wd = torch.randn(64, 1024, device="cuda", dtype=torch.bfloat16) * 0.02
    wu = torch.randn(512, 64, device="cuda", dtype=torch.bfloat16) * 0.02
    bu = torch.full((512,), -2.2, device="cuda", dtype=torch.bfloat16)
    t_sa_r = _bench(lambda: sa_ref(h, an, es, wd, wu, bu, [0, 1, 2, 3], 1e-6), iters=40)
    t_sa_c = _bench(lambda: sa_cand(h, an, es, wd, wu, bu, [0, 1, 2, 3], 1e-6), iters=40)
    print(f"PASS sidewinder_wf_sync_anchor (M=4): torch={t_sa_r:6.3f} ms  {backend}={t_sa_c:6.3f} ms  ({t_sa_r/t_sa_c:5.2f}x)")

    wq = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16) * 0.02
    wk = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16) * 0.02
    wv = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16) * 0.02
    wo = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16) * 0.02
    qw = torch.ones(64, device="cuda", dtype=torch.bfloat16)
    kw = torch.ones(64, device="cuda", dtype=torch.bfloat16)
    ang = torch.randn(1, 1, 2048, 32, device="cuda", dtype=torch.float32)
    cos, sin = ang.cos().to(torch.bfloat16), ang.sin().to(torch.bfloat16)
    kb = torch.randn(9, 1, 4, 2048, 64, device="cuda", dtype=torch.bfloat16)
    vb = torch.randn(9, 1, 4, 2048, 64, device="cuda", dtype=torch.bfloat16)
    t_at_r = _bench(lambda: at_ref(h, nw, wq, wk, wv, wo, qw, kw, cos, sin, kb, vb, [1, 3, 5, 7], [1024, 1023, 1022, 1021], 8, 4, 32, 1e-6), iters=40)
    t_at_c = _bench(lambda: at_cand(h, nw, wq, wk, wv, wo, qw, kw, cos, sin, kb, vb, [1, 3, 5, 7], [1024, 1023, 1022, 1021], 8, 4, 32, 1e-6), iters=40)
    print(f"PASS sidewinder_wf_attn (M=4,L=1024): torch={t_at_r:6.3f} ms  {backend}={t_at_c:6.3f} ms  ({t_at_r/t_at_c:5.2f}x)")

    rw = torch.randn(32, 1024, device="cuda", dtype=torch.bfloat16) * 0.02
    lb = torch.zeros(32, device="cuda", dtype=torch.bfloat16)
    shg = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16) * 0.02
    shu = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16) * 0.02
    shd = torch.randn(512, 256, device="cuda", dtype=torch.bfloat16) * 0.02
    rg = torch.randn(32, 256, 512, device="cuda", dtype=torch.bfloat16) * 0.02
    ru = torch.randn(32, 256, 512, device="cuda", dtype=torch.bfloat16) * 0.02
    rd = torch.randn(32, 512, 256, device="cuda", dtype=torch.bfloat16) * 0.02
    t_mo_r = _bench(lambda: mo_ref(h, an, nw, rw, lb, shg, shu, shd, rg, ru, rd, 1e-6), iters=40)
    t_mo_c = _bench(lambda: mo_cand(h, an, nw, rw, lb, shg, shu, shd, rg, ru, rd, 1e-6), iters=40)
    print(f"PASS sidewinder_wf_moe (M=4,1-wave) : torch={t_mo_r:6.3f} ms  {backend}={t_mo_c:6.3f} ms  ({t_mo_r/t_mo_c:5.2f}x)")

    h2 = torch.randn(2, 512, device="cuda", dtype=torch.bfloat16)
    emb = torch.randn(8192, 512, device="cuda", dtype=torch.bfloat16) * 0.02
    t_lm_r = _bench(lambda: F.linear(h2, emb).argmax(dim=-1), iters=40)
    t_lm_c = _bench(lambda: lm_cand(h2, emb), iters=40)
    print(f"PASS sidewinder_lm_head_argmax (M=2): torch={t_lm_r:6.3f} ms  {backend}={t_lm_c:6.3f} ms  ({t_lm_r/t_lm_c:5.2f}x)")

    ds_torch = get_op("sidewinder_dense_swiglu_decode", "torch")
    inw_b = torch.ones(512, device="cuda", dtype=torch.bfloat16)
    fnw_b = torch.ones(512, device="cuda", dtype=torch.bfloat16)
    wg_c = torch.randn(1280, 512, device="cuda", dtype=torch.bfloat16) * 0.02
    wu_c = torch.randn(1280, 512, device="cuda", dtype=torch.bfloat16) * 0.02
    wd_c = torch.randn(512, 1280, device="cuda", dtype=torch.bfloat16) * 0.02
    dw1_b = torch.randn(64, 512, device="cuda", dtype=torch.bfloat16) * 0.02
    dw2_b = torch.randn(512, 64, device="cuda", dtype=torch.bfloat16) * 0.02
    t_ds_r = _bench(lambda: ds_torch(h2, inw_b, wg_c, wu_c, wd_c, fnw_b, dw1_b, dw2_b, 1, 1e-6), iters=40)
    t_ds_c = _bench(lambda: ds_cand(h2, inw_b, wg_c, wu_c, wd_c, fnw_b, dw1_b, dw2_b, 1, 1e-6), iters=40)
    print(f"PASS sidewinder_dense_swiglu (Coda2): torch={t_ds_r:6.3f} ms  {backend}={t_ds_c:6.3f} ms  ({t_ds_r/t_ds_c:5.2f}x)")


OPS = {
    "rmsnorm": verify_rmsnorm,
    "swiglu": verify_swiglu,
    "swiglu_interleaved": verify_swiglu_interleaved,
    "qk_norm_rope": verify_qk_norm_rope,
    "stage_rms_pair_cat": verify_stage_rms_pair_cat,
    "sigmoid_blend": verify_sigmoid_blend,
    "mlp_norm_delta_cat": verify_mlp_norm_delta_cat,
    "moe_permute_unpermute": verify_moe_permute_unpermute,
    "dual_ce_kl_loss": verify_dual_ce_kl_loss,
    "wavefront_decode": verify_wavefront_decode_ops,
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--op", default="all", choices=["all", *OPS.keys()])
    p.add_argument("--backend", default="custom", choices=["torch", "custom"])
    p.add_argument("--no-bench", action="store_true")
    p.add_argument("--compile", action="store_true", help="Verify torch.compile(fullgraph=True) with 0 graph breaks")
    p.add_argument("--sanitizer", action="store_true", help="Re-run parity check under compute-sanitizer --tool memcheck")
    args = p.parse_args()

    if args.sanitizer:
        san = "/usr/local/cuda/bin/compute-sanitizer"
        if not os.path.exists(san):
            san = "compute-sanitizer"
        cmd = [
            san,
            "--tool",
            "memcheck",
            "--error-exitcode",
            "1",
            sys.executable,
            "-m",
            "models.sidewinder36.kernels.verify",
            "--op",
            args.op,
            "--backend",
            args.backend,
            "--no-bench",
        ]
        subprocess.run(cmd, check=True)
        return

    targets = list(OPS.keys()) if args.op == "all" else [args.op]
    t0 = time.perf_counter()
    for name in targets:
        OPS[name](args.backend, bench=not args.no_bench, compile_check=args.compile)
    print(f"All {len(targets)} Sidewinder-36M kernel checks passed in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
