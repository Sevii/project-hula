"""Verification, compute-sanitizer, torch.compile & micro-benchmark harness for Scorpion-32M CUDA ops."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

import torch

import models.scorpion32.kernels  # noqa: F401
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
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def verify_mhc_read_norm(backend: str, bench: bool = True, compile_check: bool = False) -> None:
    ref = get_op("scorpion_mhc_read_norm", "ref")
    tfn = get_op("scorpion_mhc_read_norm", "torch")
    cand = get_op("scorpion_mhc_read_norm", backend)  # type: ignore[arg-type]
    torch.manual_seed(11)
    for shape in ((1, 1, 4, 512), (2, 33, 4, 512)):
        for dtype, atol, b_atol in ((torch.float32, 1e-5, 1e-4), (torch.bfloat16, 2.5e-2, 3e-2)):
            l = torch.randn(*shape, device="cuda", dtype=dtype)
            a = torch.softmax(torch.randn(*shape[:-1], device="cuda"), dim=-1)
            w = torch.ones(512, device="cuda") + 0.1 * torch.randn(512, device="cuda")
            ri = [x.clone().detach().requires_grad_(True) for x in (l, a, w)]
            ci = [x.clone().detach().requires_grad_(True) for x in (l, a, w)]
            ry, cy = ref(*ri, 1e-6), cand(*ci, 1e-6)
            _check_close(f"mhc_rn.out{shape}[{dtype}]", cy, ry, atol, 2e-2)
            g = torch.randn_like(ry)
            (ry.float() * g.float()).sum().backward()
            (cy.float() * g.float()).sum().backward()
            for nm, rx, cx, mul in zip(("l", "a", "w"), ri, ci, (1.5, 4.0, 4.0)):
                _check_close(f"mhc_rn.d{nm}{shape}[{dtype}]", cx.grad, rx.grad, b_atol * mul, 3e-2)

    if compile_check:
        fc = torch.compile(lambda l, a, w: cand(l, a, w, 1e-6), fullgraph=True)
        l = torch.randn(2, 64, 4, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        a = torch.softmax(torch.randn(2, 64, 4, device="cuda"), dim=-1).requires_grad_(True)
        w = torch.ones(512, device="cuda", requires_grad=True)
        fc(l, a, w).float().sum().backward()

    if not bench:
        print(f"PASS scorpion_mhc_read_norm         ({backend}, parity only)")
        return
    l = torch.randn(2, 2048, 4, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    a = torch.softmax(torch.randn(2, 2048, 4, device="cuda"), dim=-1).requires_grad_(True)
    w = torch.ones(512, device="cuda", requires_grad=True)
    g = torch.randn(2, 2048, 512, device="cuda", dtype=torch.bfloat16)

    def run(fn):
        l.grad = a.grad = w.grad = None
        fn(l, a, w, 1e-6).backward(g)

    tr, tc = _bench(lambda: run(tfn)), _bench(lambda: run(cand))
    print(f"PASS scorpion_mhc_read_norm         : torch={tr:6.3f} ms  {backend}={tc:6.3f} ms  ({tr/tc:5.2f}x)")


def verify_q_norm_rope(backend: str, bench: bool = True, compile_check: bool = False) -> None:
    ref = get_op("scorpion_q_norm_rope", "ref")
    tfn = get_op("scorpion_q_norm_rope", "torch")
    cand = get_op("scorpion_q_norm_rope", backend)  # type: ignore[arg-type]
    torch.manual_seed(13)
    for b, t in ((1, 1), (2, 33), (2, 129)):
        for dtype, atol, b_atol in ((torch.float32, 1e-5, 1e-4), (torch.bfloat16, 2e-2, 3e-2)):
            q = torch.randn(b, t, 8, 64, device="cuda", dtype=dtype)
            qw = torch.ones(64, device="cuda") + 0.1 * torch.randn(64, device="cuda")
            ang = torch.randn(1, 1, t, 32, device="cuda")
            cos, sin = ang.cos(), ang.sin()
            ri = [x.clone().detach().requires_grad_(True) for x in (q, qw)]
            ci = [x.clone().detach().requires_grad_(True) for x in (q, qw)]
            ry, cy = ref(*ri, cos, sin, 32, 1e-6), cand(*ci, cos, sin, 32, 1e-6)
            _check_close(f"q_rope.out({b},{t})[{dtype}]", cy, ry, atol, 2e-2)
            g = torch.randn_like(ry)
            (ry.float() * g.float()).sum().backward()
            (cy.float() * g.float()).sum().backward()
            _check_close(f"q_rope.dq({b},{t})[{dtype}]", ci[0].grad, ri[0].grad, b_atol, 3e-2)
            _check_close(f"q_rope.dqw({b},{t})[{dtype}]", ci[1].grad, ri[1].grad, b_atol * 3.0, 3e-2)

    if compile_check:
        fc = torch.compile(lambda q, qw, c, s: cand(q, qw, c, s, 32, 1e-6), fullgraph=True)
        q = torch.randn(2, 64, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        qw = torch.ones(64, device="cuda", requires_grad=True)
        ang = torch.randn(1, 1, 64, 32, device="cuda")
        fc(q, qw, ang.cos(), ang.sin()).float().sum().backward()

    if not bench:
        print(f"PASS scorpion_q_norm_rope           ({backend}, parity only)")
        return
    q = torch.randn(2, 2048, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    qw = torch.ones(64, device="cuda", requires_grad=True)
    ang = torch.randn(1, 1, 2048, 32, device="cuda")
    cos, sin = ang.cos(), ang.sin()
    g = torch.randn(2, 8, 2048, 64, device="cuda", dtype=torch.bfloat16)

    def run(fn):
        q.grad = qw.grad = None
        fn(q, qw, cos, sin, 32, 1e-6).backward(g)

    tr, tc = _bench(lambda: run(tfn)), _bench(lambda: run(cand))
    print(f"PASS scorpion_q_norm_rope           : torch={tr:6.3f} ms  {backend}={tc:6.3f} ms  ({tr/tc:5.2f}x)")


def verify_belief_orth_norm(backend: str, bench: bool = True, compile_check: bool = False) -> None:
    ref = get_op("scorpion_belief_orth_norm", "ref")
    tfn = get_op("scorpion_belief_orth_norm", "torch")
    cand = get_op("scorpion_belief_orth_norm", backend)  # type: ignore[arg-type]
    torch.manual_seed(17)
    emb_f32 = torch.randn(512, 512, device="cuda", dtype=torch.float32) * 0.05
    emb_f32[0].zero_()  # test near-zero embedding clamp!
    for mode_id in (0, 1):
        for dtype, atol, b_atol in ((torch.float32, 1e-5, 1e-4), (torch.bfloat16, 2.5e-2, 3e-2)):
            emb = emb_f32.to(dtype) if dtype == torch.bfloat16 else emb_f32
            for emb_cur in (emb_f32, emb):
                u = torch.randn(2, 33, 512, device="cuda", dtype=dtype)
                ids = torch.randint(0, 512, (2, 33), device="cuda")
                ids[0, 0] = 0
                w = torch.ones(512, device="cuda") + 0.1 * torch.randn(512, device="cuda")
                ru, rw = u.clone().requires_grad_(True), w.clone().requires_grad_(True)
                cu, cw = u.clone().requires_grad_(True), w.clone().requires_grad_(True)
                ruo, rza = ref(ru, emb_cur, ids, rw, mode_id, 1e-6)
                cuo, cza = cand(cu, emb_cur, ids, cw, mode_id, 1e-6)
                _check_close(f"belief_orth.uo(m={mode_id})[{dtype}]", cuo, ruo, atol, 2e-2)
                _check_close(f"belief_orth.za(m={mode_id})[{dtype}]", cza, rza, atol, 2e-2)
                go, gz = torch.randn_like(ruo), torch.randn_like(rza)
                ((ruo.float() * go.float()).sum() + (rza.float() * gz.float()).sum()).backward()
                ((cuo.float() * go.float()).sum() + (cza.float() * gz.float()).sum()).backward()
                du_mul = 8.0 if (mode_id == 1 and dtype == torch.bfloat16) else 2.0
                _check_close(f"belief_orth.du(m={mode_id})[{dtype}]", cu.grad, ru.grad, b_atol * du_mul, 5e-2)
                _check_close(f"belief_orth.dw(m={mode_id})[{dtype}]", cw.grad, rw.grad, b_atol * 4.0, 3e-2)

    if compile_check:
        fc = torch.compile(lambda u, e, i, w: cand(u, e, i, w, 0, 1e-6), fullgraph=True)
        u = torch.randn(2, 64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        ids = torch.randint(0, 512, (2, 64), device="cuda")
        w = torch.ones(512, device="cuda", requires_grad=True)
        uo, za = fc(u, emb_f32, ids, w)
        (uo.float().sum() + za.float().sum()).backward()

    if not bench:
        print(f"PASS scorpion_belief_orth_norm      ({backend}, parity only)")
        return
    u = torch.randn(2, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    emb = torch.randn(8192, 512, device="cuda", dtype=torch.float32) * 0.02
    ids = torch.randint(0, 8192, (2, 2048), device="cuda")
    w = torch.ones(512, device="cuda", requires_grad=True)
    go, gz = torch.randn_like(u), torch.randn_like(u)

    def run(fn):
        u.grad = w.grad = None
        uo, za = fn(u, emb, ids, w, 0, 1e-6)
        torch.autograd.backward((uo, za), (go, gz))

    tr, tc = _bench(lambda: run(tfn)), _bench(lambda: run(cand))
    print(f"PASS scorpion_belief_orth_norm      : torch={tr:6.3f} ms  {backend}={tc:6.3f} ms  ({tr/tc:5.2f}x)")


def verify_mlp_norm_delta_cat(backend: str, bench: bool = True, compile_check: bool = False) -> None:
    ref = get_op("scorpion_mlp_norm_delta_cat", "ref")
    tfn = get_op("scorpion_mlp_norm_delta_cat", "torch")
    cand = get_op("scorpion_mlp_norm_delta_cat", backend)  # type: ignore[arg-type]
    torch.manual_seed(19)
    for dtype, atol, b_atol in ((torch.float32, 1e-5, 1e-4), (torch.bfloat16, 2e-2, 3e-2)):
        h = torch.randn(2, 33, 512, device="cuda", dtype=dtype)
        s = torch.randn(2, 33, 512, device="cuda", dtype=dtype)
        w = torch.ones(512, device="cuda") + 0.1 * torch.randn(512, device="cuda")
        ri = [x.clone().detach().requires_grad_(True) for x in (h, s, w)]
        ci = [x.clone().detach().requires_grad_(True) for x in (h, s, w)]
        rz, rr = ref(*ri, 1e-6)
        cz, cr = cand(*ci, 1e-6)
        _check_close(f"mlp_ndc.zm[{dtype}]", cz, rz, atol, 2e-2)
        _check_close(f"mlp_ndc.ri[{dtype}]", cr, rr, atol, 2e-2)
        gz, gr = torch.randn_like(rz), torch.randn_like(rr)
        ((rz.float() * gz.float()).sum() + (rr.float() * gr.float()).sum()).backward()
        ((cz.float() * gz.float()).sum() + (cr.float() * gr.float()).sum()).backward()
        for nm, rx, cx, mul in zip(("h", "s", "w"), ri, ci, (1.5, 1.5, 3.0)):
            _check_close(f"mlp_ndc.d{nm}[{dtype}]", cx.grad, rx.grad, b_atol * mul, 3e-2)

    if compile_check:
        fc = torch.compile(lambda h, s, w: cand(h, s, w, 1e-6), fullgraph=True)
        h = torch.randn(2, 64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        s = torch.randn(2, 64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = torch.ones(512, device="cuda", requires_grad=True)
        z, r = fc(h, s, w)
        (z.float().sum() + r.float().sum()).backward()

    if not bench:
        print(f"PASS scorpion_mlp_norm_delta_cat    ({backend}, parity only)")
        return
    h = torch.randn(2, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    s = torch.randn(2, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.ones(512, device="cuda", requires_grad=True)
    gz, gr = torch.randn_like(h), torch.randn(2, 2048, 1024, device="cuda", dtype=torch.bfloat16)

    def run(fn):
        h.grad = s.grad = w.grad = None
        z, r = fn(h, s, w, 1e-6)
        torch.autograd.backward((z, r), (gz, gr))

    tr, tc = _bench(lambda: run(tfn)), _bench(lambda: run(cand))
    print(f"PASS scorpion_mlp_norm_delta_cat    : torch={tr:6.3f} ms  {backend}={tc:6.3f} ms  ({tr/tc:5.2f}x)")


def verify_moe_ops(backend: str, bench: bool = True, compile_check: bool = False) -> None:
    p_ref, p_cand = get_op("scorpion_moe_permute", "ref"), get_op("scorpion_moe_permute", backend)  # type: ignore[arg-type]
    s_ref, s_cand = get_op("scorpion_swiglu_interleaved", "ref"), get_op("scorpion_swiglu_interleaved", backend)  # type: ignore[arg-type]
    u_ref, u_cand = get_op("scorpion_moe_unpermute_add", "ref"), get_op("scorpion_moe_unpermute_add", backend)  # type: ignore[arg-type]
    torch.manual_seed(23)
    for k, ne, use_sh in ((1, 16, False), (2, 32, True)):
        for n in (1, 17, 129):
            for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2.5e-2)):
                z = torch.randn(n, 512, device="cuda", dtype=dtype)
                idx = torch.randint(0, ne, (n, k), device="cuda")
                w = torch.softmax(torch.randn(n, k, device="cuda"), dim=-1) if k > 1 else torch.rand(n, 1, device="cuda")
                hr = torch.randn(n, 512, device="cuda", dtype=dtype)
                ys = torch.randn(n, 512, device="cuda", dtype=dtype) if use_sh else None

                rz, cz = z.clone().requires_grad_(True), z.clone().requires_grad_(True)
                rsz, ro, rst, rt2s = p_ref(rz, idx, ne)
                csz, co, cst, ct2s = p_cand(cz, idx, ne)
                assert torch.equal(co, ro) and torch.equal(cst, rst) and torch.equal(ct2s, rt2s)
                _check_close(f"moe_perm(k={k},n={n})[{dtype}]", csz, rsz, atol, 2e-2)

                rw, rhr = w.clone().requires_grad_(True), hr.clone().requires_grad_(True)
                cw, chr_ = w.clone().requires_grad_(True), hr.clone().requires_grad_(True)
                rys = ys.clone().requires_grad_(True) if ys is not None else None
                cys = ys.clone().requires_grad_(True) if ys is not None else None
                ry = u_ref(rsz, rw, rt2s, rst, rhr, rys)
                cy = u_cand(csz, cw, ct2s, cst, chr_, cys)
                _check_close(f"moe_unperm(k={k},n={n})[{dtype}]", cy, ry, atol, 2e-2)
                g = torch.randn_like(ry)
                (ry.float() * g.float()).sum().backward()
                (cy.float() * g.float()).sum().backward()
                _check_close(f"moe_perm.dz(k={k},n={n})[{dtype}]", cz.grad, rz.grad, atol, 2e-2)
                _check_close(f"moe_unperm.dw(k={k},n={n})[{dtype}]", cw.grad, rw.grad, atol * 3.0, 3e-2)
                _check_close(f"moe_unperm.dhr(k={k},n={n})[{dtype}]", chr_.grad, rhr.grad, atol, 2e-2)
                if ys is not None:
                    _check_close(f"moe_unperm.dys(k={k},n={n})[{dtype}]", cys.grad, rys.grad, atol, 2e-2)

    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        gu = torch.randn(129, 512, device="cuda", dtype=dtype)
        rg, cg = gu.clone().requires_grad_(True), gu.clone().requires_grad_(True)
        ry, cy = s_ref(rg), s_cand(cg)
        _check_close(f"swiglu_int.out[{dtype}]", cy, ry, atol, 2e-2)
        g = torch.randn_like(ry)
        (ry.float() * g.float()).sum().backward()
        (cy.float() * g.float()).sum().backward()
        _check_close(f"swiglu_int.dgu[{dtype}]", cg.grad, rg.grad, atol, 2e-2)

    if compile_check:
        def chain(z, idx, w, hr):
            sz, _o, st, t2s = p_cand(z, idx, 16)
            return u_cand(sz, w, t2s, st, hr, None)

        fc = torch.compile(chain, fullgraph=True)
        z = torch.randn(64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        idx = torch.randint(0, 16, (64, 1), device="cuda")
        w = torch.rand(64, 1, device="cuda", requires_grad=True)
        hr = torch.randn(64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        fc(z, idx, w, hr).float().sum().backward()
        fs = torch.compile(s_cand, fullgraph=True)
        gu = torch.randn(64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        fs(gu).float().sum().backward()

    if not bench:
        print(f"PASS scorpion_moe_ops (K=1 & K=2)   ({backend}, parity only)")
        return
    n = 4096
    z = torch.randn(n, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    idx = torch.randint(0, 16, (n, 1), device="cuda")
    w = torch.rand(n, 1, device="cuda", requires_grad=True)
    hr = torch.randn(n, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn_like(z)

    def run_t():
        z.grad = w.grad = hr.grad = None
        flat = idx.reshape(-1)
        order = torch.argsort(flat)
        st = order
        sz = z.index_select(0, st).contiguous()
        _o = torch.cumsum(torch.bincount(flat[order], minlength=16), dim=0, dtype=torch.int32)
        y = torch.zeros_like(z).index_add(0, st, sz * w.to(z.dtype)[order])
        (hr + y).backward(g)

    def run_c():
        z.grad = w.grad = hr.grad = None
        sz, _o, st, t2s = p_cand(z, idx, 16)
        u_cand(sz, w, t2s, st, hr, None).backward(g)

    tr, tc = _bench(run_t), _bench(run_c)
    print(f"PASS scorpion_moe_perm_unperm (K=1) : torch={tr:6.3f} ms  {backend}={tc:6.3f} ms  ({tr/tc:5.2f}x)")

    gu = torch.randn(8192, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gs = torch.randn(8192, 256, device="cuda", dtype=torch.bfloat16)
    s_t = get_op("scorpion_swiglu_interleaved", "torch")
    tr, tc = _bench(lambda: (setattr(gu, "grad", None), s_t(gu).backward(gs))), _bench(lambda: (setattr(gu, "grad", None), s_cand(gu).backward(gs)))
    print(f"PASS scorpion_swiglu_interleaved    : torch={tr:6.3f} ms  {backend}={tc:6.3f} ms  ({tr/tc:5.2f}x)")


def verify_referee_ops(backend: str, bench: bool = True, compile_check: bool = False) -> None:
    rc_ref, rc_t, rc_c = (get_op("scorpion_referee_rms_cat", b) for b in ("ref", "torch", backend))  # type: ignore[arg-type]
    rm_ref, rm_t, rm_c = (get_op("scorpion_referee_merge_delta", b) for b in ("ref", "torch", backend))  # type: ignore[arg-type]
    torch.manual_seed(29)
    for dtype, atol, b_atol in ((torch.float32, 1e-5, 1e-4), (torch.bfloat16, 2.5e-2, 3e-2)):
        up = torch.randn(2, 33, 512, device="cuda", dtype=dtype)
        un = torch.randn(2, 33, 512, device="cuda", dtype=dtype)
        rp, rn = up.clone().requires_grad_(True), un.clone().requires_grad_(True)
        cp, cn = up.clone().requires_grad_(True), un.clone().requires_grad_(True)
        ry, cy = rc_ref(rp, rn, 1e-6), rc_c(cp, cn, 1e-6)
        _check_close(f"ref_rms.out[{dtype}]", cy, ry, atol, 2e-2)
        g = torch.randn_like(ry)
        (ry.float() * g.float()).sum().backward()
        (cy.float() * g.float()).sum().backward()
        _check_close(f"ref_rms.dp[{dtype}]", cp.grad, rp.grad, b_atol * 2.0, 3e-2)
        _check_close(f"ref_rms.dn[{dtype}]", cn.grad, rn.grad, b_atol * 2.0, 3e-2)

        for veto in (False, True):
            gr = torch.randn(2, 33, 512, device="cuda", dtype=dtype)
            um = torch.randn(2, 33, 512, device="cuda", dtype=dtype)
            ri = [x.clone().requires_grad_(True) for x in (gr, up, un, um)]
            ci = [x.clone().requires_grad_(True) for x in (gr, up, un, um)]
            ry, cy = rm_ref(*ri, veto), rm_c(*ci, veto)
            _check_close(f"ref_merge.out(veto={veto})[{dtype}]", cy, ry, atol, 2e-2)
            gd = torch.randn_like(ry)
            (ry.float() * gd.float()).sum().backward()
            (cy.float() * gd.float()).sum().backward()
            for nm, rx, cx in zip(("g", "p", "n", "m"), ri, ci):
                if rx.grad is None:
                    assert cx.grad is None or cx.grad.abs().max().item() == 0.0
                else:
                    _check_close(f"ref_merge.d{nm}(veto={veto})[{dtype}]", cx.grad, rx.grad, b_atol, 3e-2)

    if compile_check:
        f1 = torch.compile(lambda a, b: rc_c(a, b, 1e-6), fullgraph=True)
        f2 = torch.compile(lambda g, a, b, m: rm_c(g, a, b, m, False), fullgraph=True)
        a = torch.randn(2, 64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        b = torch.randn(2, 64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        g = torch.randn(2, 64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        m = torch.randn(2, 64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        (f1(a, b).float().sum() + f2(g, a, b, m).float().sum()).backward()

    if not bench:
        print(f"PASS scorpion_referee_ops           ({backend}, parity only)")
        return
    up = torch.randn(2, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    un = torch.randn(2, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gr = torch.randn(2, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    um = torch.randn(2, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g1 = torch.randn(2, 2048, 1536, device="cuda", dtype=torch.bfloat16)
    g2 = torch.randn_like(up)
    tr = _bench(lambda: (setattr(up, "grad", None), setattr(un, "grad", None), rc_t(up, un, 1e-6).backward(g1)))
    tc = _bench(lambda: (setattr(up, "grad", None), setattr(un, "grad", None), rc_c(up, un, 1e-6).backward(g1)))
    print(f"PASS scorpion_referee_rms_cat       : torch={tr:6.3f} ms  {backend}={tc:6.3f} ms  ({tr/tc:5.2f}x)")
    tr = _bench(lambda: (setattr(gr, "grad", None), setattr(up, "grad", None), setattr(un, "grad", None), setattr(um, "grad", None), rm_t(gr, up, un, um, False).backward(g2)))
    tc = _bench(lambda: (setattr(gr, "grad", None), setattr(up, "grad", None), setattr(un, "grad", None), setattr(um, "grad", None), rm_c(gr, up, un, um, False).backward(g2)))
    print(f"PASS scorpion_referee_merge_delta   : torch={tr:6.3f} ms  {backend}={tc:6.3f} ms  ({tr/tc:5.2f}x)")


def verify_lane_pool(backend: str, bench: bool = True, compile_check: bool = False) -> None:
    ref, tfn, cand = (get_op("scorpion_lane_pool", b) for b in ("ref", "torch", backend))  # type: ignore[arg-type]
    torch.manual_seed(31)
    for dtype, atol, b_atol in ((torch.float32, 1e-5, 1e-4), (torch.bfloat16, 2.5e-2, 3e-2)):
        l = torch.randn(2, 33, 4, 512, device="cuda", dtype=dtype)
        w = torch.randn(4, 512, device="cuda") * 0.05
        b = torch.randn(4, device="cuda") * 0.1
        ri = [x.clone().detach().requires_grad_(True) for x in (l, w, b)]
        ci = [x.clone().detach().requires_grad_(True) for x in (l, w, b)]
        ry, cy = ref(*ri, 1e-6), cand(*ci, 1e-6)
        _check_close(f"lane_pool.out[{dtype}]", cy, ry, atol, 2e-2)
        g = torch.randn_like(ry)
        (ry.float() * g.float()).sum().backward()
        (cy.float() * g.float()).sum().backward()
        for nm, rx, cx, mul in zip(("l", "w", "b"), ri, ci, (1.5, 4.0, 5.0)):
            _check_close(f"lane_pool.d{nm}[{dtype}]", cx.grad, rx.grad, b_atol * mul, 3e-2)

    if compile_check:
        fc = torch.compile(lambda l, w, b: cand(l, w, b, 1e-6), fullgraph=True)
        l = torch.randn(2, 64, 4, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(4, 512, device="cuda", requires_grad=True)
        b = torch.zeros(4, device="cuda", requires_grad=True)
        fc(l, w, b).float().sum().backward()

    if not bench:
        print(f"PASS scorpion_lane_pool             ({backend}, parity only)")
        return
    l = torch.randn(2, 2048, 4, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(4, 512, device="cuda", requires_grad=True)
    b = torch.zeros(4, device="cuda", requires_grad=True)
    g = torch.randn(2, 2048, 512, device="cuda", dtype=torch.bfloat16)

    def run(fn):
        l.grad = w.grad = b.grad = None
        fn(l, w, b, 1e-6).backward(g)

    tr, tc = _bench(lambda: run(tfn)), _bench(lambda: run(cand))
    print(f"PASS scorpion_lane_pool             : torch={tr:6.3f} ms  {backend}={tc:6.3f} ms  ({tr/tc:5.2f}x)")


@torch.no_grad()
def verify_decode_ops(backend: str, bench: bool = True, compile_check: bool = False) -> None:
    del compile_check
    torch.manual_seed(37)
    bp_ref, bp_c = get_op("scorpion_belief_probe_orth_decode", "ref"), get_op("scorpion_belief_probe_orth_decode", backend)  # type: ignore[arg-type]
    sm_ref, sm_c = get_op("scorpion_skeptic_moe_decode", "ref"), get_op("scorpion_skeptic_moe_decode", backend)  # type: ignore[arg-type]
    rf_ref, rf_c = get_op("scorpion_referee_decode", "ref"), get_op("scorpion_referee_decode", backend)  # type: ignore[arg-type]

    for a_dt, w_dt, atol in (
        (torch.float32, torch.float32, 1e-4),
        (torch.bfloat16, torch.bfloat16, 4e-2),
        (torch.bfloat16, torch.float32, 4e-2),
    ):
        # 1. belief_probe_orth_decode
        up = torch.randn(1, 512, device="cuda", dtype=a_dt)
        fnw = (torch.ones(512, device="cuda") + 0.1 * torch.randn(512, device="cuda")).to(w_dt)
        emb = torch.randn(8192, 512, device="cuda", dtype=w_dt) * 0.05
        skw = (torch.ones(512, device="cuda") + 0.1 * torch.randn(512, device="cuda")).to(w_dt)
        for mid in (0, 1):
            ruo, rza, rt = bp_ref(up, fnw, emb, skw, mid, 1e-6)
            cuo, cza, ct = bp_c(up, fnw, emb, skw, mid, 1e-6)
            assert torch.equal(ct, rt), f"belief_probe top1 mismatch [{a_dt}x{w_dt}]"
            _check_close(f"belief_probe.uo(m={mid})[{a_dt}x{w_dt}]", cuo, ruo, atol, 3e-2)
            _check_close(f"belief_probe.za(m={mid})[{a_dt}x{w_dt}]", cza, rza, atol, 3e-2)

        # 2. skeptic_moe_decode
        en = torch.randn(1, 512, device="cuda", dtype=a_dt)
        hs = torch.randn(1, 512, device="cuda", dtype=a_dt)
        nw = (torch.ones(512, device="cuda") + 0.1 * torch.randn(512, device="cuda")).to(w_dt)
        rw = torch.randn(16, 1024, device="cuda", dtype=w_dt) * 0.05
        lb = (torch.randn(16, device="cuda") * 0.1).to(w_dt)
        rg = torch.randn(16, 256, 512, device="cuda", dtype=w_dt) * 0.02
        ru = torch.randn(16, 256, 512, device="cuda", dtype=w_dt) * 0.02
        rd = torch.randn(16, 512, 256, device="cuda", dtype=w_dt) * 0.02
        for fe in (-1, 5):
            ry, ri = sm_ref(en, hs, nw, rw, lb, rg, ru, rd, fe, 1e-6)
            cy, ci = sm_c(en, hs, nw, rw, lb, rg, ru, rd, fe, 1e-6)
            assert torch.equal(ci, ri), f"skeptic_moe idx mismatch [{a_dt}x{w_dt}]"
            _check_close(f"skeptic_moe.out(fe={fe})[{a_dt}x{w_dt}]", cy, ry, atol, 3e-2)

        # 3. referee_decode
        un = torch.randn(1, 512, device="cuda", dtype=a_dt)
        um = torch.randn(1, 512, device="cuda", dtype=a_dt)
        wd = torch.randn(256, 1536, device="cuda", dtype=w_dt) * 0.02
        wu = torch.randn(512, 256, device="cuda", dtype=w_dt) * 0.02
        bu = torch.full((512,), 1.0, device="cuda", dtype=w_dt)
        for veto in (False, True):
            ry = rf_ref(up, un, um, wd, wu, bu, veto, 1e-6)
            cy = rf_c(up, un, um, wd, wu, bu, veto, 1e-6)
            _check_close(f"referee_decode(veto={veto})[{a_dt}x{w_dt}]", cy, ry, atol, 3e-2)

    if not bench:
        print(f"PASS scorpion_decode_ops (1-wave)   ({backend}, parity only)")
        return
    up = torch.randn(1, 512, device="cuda", dtype=torch.bfloat16)
    un = torch.randn(1, 512, device="cuda", dtype=torch.bfloat16)
    um = torch.randn(1, 512, device="cuda", dtype=torch.bfloat16)
    fnw = torch.ones(512, device="cuda", dtype=torch.bfloat16)
    emb = torch.randn(8192, 512, device="cuda", dtype=torch.bfloat16) * 0.02
    tr = _bench(lambda: bp_ref(up, fnw, emb, fnw, 0, 1e-6), iters=40)
    tc = _bench(lambda: bp_c(up, fnw, emb, fnw, 0, 1e-6), iters=40)
    print(f"PASS scorpion_belief_probe_dec (1w) : torch={tr:6.3f} ms  {backend}={tc:6.3f} ms  ({tr/tc:5.2f}x)")

    rw = torch.randn(16, 1024, device="cuda", dtype=torch.bfloat16) * 0.02
    lb = torch.zeros(16, device="cuda", dtype=torch.bfloat16)
    rg = torch.randn(16, 256, 512, device="cuda", dtype=torch.bfloat16) * 0.02
    ru = torch.randn(16, 256, 512, device="cuda", dtype=torch.bfloat16) * 0.02
    rd = torch.randn(16, 512, 256, device="cuda", dtype=torch.bfloat16) * 0.02
    tr = _bench(lambda: sm_ref(up, un, fnw, rw, lb, rg, ru, rd, -1, 1e-6), iters=40)
    tc = _bench(lambda: sm_c(up, un, fnw, rw, lb, rg, ru, rd, -1, 1e-6), iters=40)
    print(f"PASS scorpion_skeptic_moe_dec (1w)  : torch={tr:6.3f} ms  {backend}={tc:6.3f} ms  ({tr/tc:5.2f}x)")

    wd = torch.randn(256, 1536, device="cuda", dtype=torch.bfloat16) * 0.02
    wu = torch.randn(512, 256, device="cuda", dtype=torch.bfloat16) * 0.02
    bu = torch.ones(512, device="cuda", dtype=torch.bfloat16)
    tr = _bench(lambda: rf_ref(up, un, um, wd, wu, bu, False, 1e-6), iters=40)
    tc = _bench(lambda: rf_c(up, un, um, wd, wu, bu, False, 1e-6), iters=40)
    print(f"PASS scorpion_referee_decode (1w)   : torch={tr:6.3f} ms  {backend}={tc:6.3f} ms  ({tr/tc:5.2f}x)")


OPS = {
    "mhc_read_norm": verify_mhc_read_norm,
    "q_norm_rope": verify_q_norm_rope,
    "belief_orth_norm": verify_belief_orth_norm,
    "mlp_norm_delta_cat": verify_mlp_norm_delta_cat,
    "moe_ops": verify_moe_ops,
    "referee_ops": verify_referee_ops,
    "lane_pool": verify_lane_pool,
    "decode_ops": verify_decode_ops,
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--op", default="all", choices=["all", *OPS.keys()])
    p.add_argument("--backend", default="custom", choices=["torch", "custom"])
    p.add_argument("--no-bench", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--sanitizer", action="store_true")
    args = p.parse_args()

    if args.sanitizer:
        san = "/usr/local/cuda/bin/compute-sanitizer"
        if not os.path.exists(san):
            san = "compute-sanitizer"
        cmd = [
            san, "--tool", "memcheck", "--error-exitcode", "1",
            sys.executable, "-m", "models.scorpion32.kernels.verify",
            "--op", args.op, "--backend", args.backend, "--no-bench",
        ]
        subprocess.run(cmd, check=True)
        return

    targets = list(OPS.keys()) if args.op == "all" else [args.op]
    t0 = time.perf_counter()
    for name in targets:
        OPS[name](args.backend, bench=not args.no_bench, compile_check=args.compile)
    print(f"All {len(targets)} Scorpion-32M kernel checks passed in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
