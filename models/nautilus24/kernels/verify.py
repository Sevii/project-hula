"""Verification & micro-benchmark harness for Nautilus-24M (`nautilus24`) custom Blackwell CUDA ops."""

from __future__ import annotations

import argparse
import time

import torch

import models.nautilus24.kernels  # noqa: F401
from shared.kernels.registry import get_op


def _check_close(name: str, a: torch.Tensor, b: torch.Tensor, atol: float, rtol: float) -> float:
    err = (a.float() - b.float()).abs().max().item()
    if not torch.allclose(a.float(), b.float(), atol=atol, rtol=rtol):
        raise AssertionError(f"{name}: max_err={err:.6g} exceeded atol={atol}, rtol={rtol}")
    return err


def _bench(fn, iters: int = 25, warmup: int = 6) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def verify_stack_read_top(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("nautilus_stack_read_top", "ref")
    cand_fn = get_op("nautilus_stack_read_top", backend)  # type: ignore[arg-type]
    torch.manual_seed(11)
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        for shape in ((1, 1), (2, 64)):
            b, t = shape
            ch = torch.randn(b, t, 2, 12, 256, device="cuda", dtype=dtype)
            al = torch.softmax(torch.randn(b, t, 2, 12, device="cuda", dtype=torch.float32), dim=-1)
            rc, ra = ch.clone().requires_grad_(True), al.clone().requires_grad_(True)
            cc, ca = ch.clone().requires_grad_(True), al.clone().requires_grad_(True)
            ry, cy = ref_fn(rc, ra), cand_fn(cc, ca)
            _check_close(f"stack_read_top.out[{dtype},{shape}]", cy, ry, atol, 1e-2)
            g = torch.randn_like(ry)
            (ry * g).sum().backward()
            (cy * g).sum().backward()
            _check_close(f"stack_read_top.dch[{dtype},{shape}]", cc.grad, rc.grad, atol, 1e-2)
            _check_close(f"stack_read_top.dal[{dtype},{shape}]", ca.grad, ra.grad, atol * 4, 2e-2)

    if not bench:
        print(f"PASS nautilus_stack_read_top    ({backend}, parity only)")
        return
    ch = torch.randn(2, 2048, 2, 12, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    al = torch.softmax(torch.randn(2, 2048, 2, 12, device="cuda", dtype=torch.float32), dim=-1).requires_grad_(True)

    def run(fn):
        ch.grad = al.grad = None
        fn(ch, al).sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS nautilus_stack_read_top    : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_stack_update(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("nautilus_stack_update", "ref")
    cand_fn = get_op("nautilus_stack_update", backend)  # type: ignore[arg-type]
    torch.manual_seed(13)
    tau = torch.tensor(0.5, device="cuda", dtype=torch.float32)
    for dtype, atol_f, atol_g in ((torch.float32, 1e-5, 2e-4), (torch.bfloat16, 2e-2, 5e-2)):
        for mode_id in (0, 1, 2, 3):
            for use_ste in (False, True):
                b, t = 2, 32
                ch = torch.randn(b, t, 2, 12, 256, device="cuda", dtype=dtype)
                al = torch.softmax(torch.randn(b, t, 2, 12, device="cuda", dtype=torch.float32), dim=-1)
                # Also inject sparse step-0 boundary alpha=[1,0,...] on half the tokens
                al[:, :8, :, :] = 0.0
                al[:, :8, :, 0] = 1.0
                lg = torch.randn(b, t, 2, 4, device="cuda", dtype=torch.float32)
                vn = torch.randn(b, t, 2, 256, device="cuda", dtype=dtype)

                r_in = [x.clone().detach().requires_grad_(True) for x in (ch, al, lg, vn)]
                c_in = [x.clone().detach().requires_grad_(True) for x in (ch, al, lg, vn)]

                r_ch, r_al, r_pr = ref_fn(*r_in, tau, mode_id=mode_id, use_ste=use_ste)
                c_ch, c_al, c_pr = cand_fn(*c_in, tau, mode_id=mode_id, use_ste=use_ste)

                tag = f"[{dtype},m={mode_id},ste={use_ste}]"
                _check_close(f"stack_update.ch{tag}", c_ch, r_ch, atol_f, 1e-2)
                _check_close(f"stack_update.al{tag}", c_al, r_al, 1e-5, 1e-3)
                _check_close(f"stack_update.pr{tag}", c_pr, r_pr, 1e-5, 1e-3)

                g1, g2, g3 = torch.randn_like(r_ch), torch.randn_like(r_al), torch.randn_like(r_pr)
                # Also test None g_probs when mode_id == 0 and use_ste == False
                if mode_id == 0 and not use_ste:
                    ((r_ch.float() * g1.float()).sum() + (r_al * g2).sum()).backward()
                    ((c_ch.float() * g1.float()).sum() + (c_al * g2).sum()).backward()
                else:
                    ((r_ch.float() * g1.float()).sum() + (r_al * g2).sum() + (r_pr * g3).sum()).backward()
                    ((c_ch.float() * g1.float()).sum() + (c_al * g2).sum() + (c_pr * g3).sum()).backward()

                for nm, ri, ci, mul in zip(("chambers", "alpha", "logits", "v_new"), r_in, c_in, (1.0, 4.0, 4.0, 2.0)):
                    _check_close(f"stack_update.d{nm}{tag}", ci.grad, ri.grad, atol_g * mul, 2e-2)

    if not bench:
        print(f"PASS nautilus_stack_update      ({backend}, parity only)")
        return
    ch = torch.randn(2, 2048, 2, 12, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    al = torch.softmax(torch.randn(2, 2048, 2, 12, device="cuda", dtype=torch.float32), dim=-1).requires_grad_(True)
    lg = torch.randn(2, 2048, 2, 4, device="cuda", dtype=torch.float32, requires_grad=True)
    vn = torch.randn(2, 2048, 2, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def run(fn):
        ch.grad = al.grad = lg.grad = vn.grad = None
        c_n, a_n, _ = fn(ch, al, lg, vn, tau, mode_id=0, use_ste=False)
        (c_n.float().sum() + a_n.sum()).backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS nautilus_stack_update      : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_moe_decode(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("nautilus_moe_decode", "ref")
    torch_fn = get_op("nautilus_moe_decode", "torch")
    cand_fn = get_op("nautilus_moe_decode", backend)  # type: ignore[arg-type]
    torch.manual_seed(17)
    with torch.no_grad():
        for z_dt, w_dt, atol in (
            (torch.float32, torch.float32, 1e-4),
            (torch.bfloat16, torch.float32, 2e-2),
            (torch.bfloat16, torch.bfloat16, 2e-2),
        ):
            for m_tok in (1, 4, 8):
                z = torch.randn(m_tok, 512, device="cuda", dtype=z_dt)
                idx = torch.randint(0, 32, (m_tok, 3), device="cuda", dtype=torch.int64)
                wts = torch.softmax(torch.randn(m_tok, 3, device="cuda", dtype=torch.float32), dim=-1)
                rg = torch.randn(32, 240, 512, device="cuda", dtype=w_dt) * 0.04
                ru = torch.randn(32, 240, 512, device="cuda", dtype=w_dt) * 0.04
                rd = torch.randn(32, 512, 240, device="cuda", dtype=w_dt) * 0.04
                ry = ref_fn(z, idx, wts, rg, ru, rd)
                cy = cand_fn(z, idx, wts, rg, ru, rd)
                _check_close(f"moe_decode[{z_dt},{w_dt},M={m_tok}]", cy, ry, atol, 2e-2)

    if not bench:
        print(f"PASS nautilus_moe_decode        ({backend}, parity only)")
        return
    with torch.no_grad():
        z = torch.randn(1, 512, device="cuda", dtype=torch.bfloat16)
        idx = torch.tensor([[3, 14, 27]], device="cuda", dtype=torch.int64)
        wts = torch.softmax(torch.randn(1, 3, device="cuda", dtype=torch.float32), dim=-1)
        rg = torch.randn(32, 240, 512, device="cuda", dtype=torch.float32) * 0.04
        ru = torch.randn(32, 240, 512, device="cuda", dtype=torch.float32) * 0.04
        rd = torch.randn(32, 512, 240, device="cuda", dtype=torch.float32) * 0.04
        t_ref = _bench(lambda: torch_fn(z, idx, wts, rg, ru, rd), iters=100, warmup=20)
        t_cand = _bench(lambda: cand_fn(z, idx, wts, rg, ru, rd), iters=100, warmup=20)
    print(f"PASS nautilus_moe_decode        : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_qnorm_rope(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("nautilus_qnorm_partial_rope_pack", "ref")
    cand_fn = get_op("nautilus_qnorm_partial_rope_pack", backend)  # type: ignore[arg-type]
    torch.manual_seed(19)
    for dtype, atol in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2)):
        q = torch.randn(2, 64, 8, 64, device="cuda", dtype=dtype)
        w = torch.randn(64, device="cuda", dtype=torch.float32)
        ang = torch.randn(1, 1, 64, 32, device="cuda", dtype=torch.float32)
        c, s = torch.cos(ang), torch.sin(ang)
        rq, rw = q.clone().requires_grad_(True), w.clone().requires_grad_(True)
        cq, cw = q.clone().requires_grad_(True), w.clone().requires_grad_(True)
        ry, cy = ref_fn(rq, rw, c, s, 32, 1e-6), cand_fn(cq, cw, c, s, 32, 1e-6)
        _check_close(f"qnorm_rope.out[{dtype}]", cy, ry, atol, 1e-2)
        g = torch.randn_like(ry)
        (ry.float() * g.float()).sum().backward()
        (cy.float() * g.float()).sum().backward()
        _check_close(f"qnorm_rope.dq[{dtype}]", cq.grad, rq.grad, atol, 2e-2)
        _check_close(f"qnorm_rope.dw[{dtype}]", cw.grad, rw.grad, atol * 4, 2e-2)

    if not bench:
        print(f"PASS nautilus_qnorm_rope_pack   ({backend}, parity only)")
        return
    q = torch.randn(2, 2048, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(64, device="cuda", dtype=torch.float32, requires_grad=True)
    ang = torch.randn(1, 1, 2048, 32, device="cuda", dtype=torch.float32)
    c, s = torch.cos(ang), torch.sin(ang)

    def run(fn):
        q.grad = w.grad = None
        fn(q, w, c, s, 32, 1e-6).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS nautilus_qnorm_rope_pack   : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_dual_rms_cat(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("nautilus_dual_rms_cat", "ref")
    cand_fn = get_op("nautilus_dual_rms_cat", backend)  # type: ignore[arg-type]
    torch.manual_seed(23)
    for da, db, do, atol in (
        (torch.float32, torch.float32, torch.float32, 1e-5),
        (torch.bfloat16, torch.float32, torch.float32, 2e-2),
        (torch.bfloat16, torch.bfloat16, torch.bfloat16, 2e-2),
    ):
        a = torch.randn(2, 64, 512, device="cuda", dtype=da)
        b = torch.randn(2, 64, 512, device="cuda", dtype=db)
        ra, rb = a.clone().requires_grad_(True), b.clone().requires_grad_(True)
        ca, cb = a.clone().requires_grad_(True), b.clone().requires_grad_(True)
        ry, cy = ref_fn(ra, rb, 1e-6, out_dtype=do), cand_fn(ca, cb, 1e-6, out_dtype=do)
        _check_close(f"dual_rms_cat.out[{da},{db}->{do}]", cy, ry, atol, 1e-2)
        g = torch.randn_like(ry)
        (ry.float() * g.float()).sum().backward()
        (cy.float() * g.float()).sum().backward()
        _check_close(f"dual_rms_cat.da[{da},{db}->{do}]", ca.grad, ra.grad, atol, 2e-2)
        _check_close(f"dual_rms_cat.db[{da},{db}->{do}]", cb.grad, rb.grad, atol, 2e-2)

    if not bench:
        print(f"PASS nautilus_dual_rms_cat      ({backend}, parity only)")
        return
    a = torch.randn(2, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(2, 2048, 512, device="cuda", dtype=torch.float32, requires_grad=True)

    def run(fn):
        a.grad = b.grad = None
        fn(a, b, 1e-6, out_dtype=torch.float32).sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS nautilus_dual_rms_cat      : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_convex_anchor(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("nautilus_convex_anchor_blend", "ref")
    cand_fn = get_op("nautilus_convex_anchor_blend", backend)  # type: ignore[arg-type]
    torch.manual_seed(29)
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        h = torch.randn(2, 64, 512, device="cuda", dtype=dtype)
        a = torch.randn(2, 64, 512, device="cuda", dtype=dtype)
        g = torch.randn(2, 64, 512, device="cuda", dtype=dtype)
        r_in = [x.clone().requires_grad_(True) for x in (h, a, g)]
        c_in = [x.clone().requires_grad_(True) for x in (h, a, g)]
        ry, cy = ref_fn(*r_in), cand_fn(*c_in)
        _check_close(f"convex_anchor.out[{dtype}]", cy, ry, atol, 1e-2)
        dy = torch.randn_like(ry)
        (ry.float() * dy.float()).sum().backward()
        (cy.float() * dy.float()).sum().backward()
        for nm, ri, ci in zip(("h", "anchor", "g"), r_in, c_in):
            _check_close(f"convex_anchor.d{nm}[{dtype}]", ci.grad, ri.grad, atol, 2e-2)

    if not bench:
        print(f"PASS nautilus_convex_anchor     ({backend}, parity only)")
        return
    h = torch.randn(2, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    a = torch.randn(2, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(2, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def run(fn):
        h.grad = a.grad = g.grad = None
        fn(h, a, g).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS nautilus_convex_anchor     : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_rms_free(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("nautilus_rms_free", "ref")
    cand_fn = get_op("nautilus_rms_free", backend)  # type: ignore[arg-type]
    torch.manual_seed(31)
    for di, do, atol in (
        (torch.float32, torch.float32, 1e-5),
        (torch.float32, torch.bfloat16, 2e-2),
        (torch.bfloat16, torch.bfloat16, 2e-2),
    ):
        x = torch.randn(2, 64, 512, device="cuda", dtype=di)
        rx, cx = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
        ry, cy = ref_fn(rx, 1e-6, out_dtype=do), cand_fn(cx, 1e-6, out_dtype=do)
        _check_close(f"rms_free.out[{di}->{do}]", cy, ry, atol, 1e-2)
        dy = torch.randn_like(ry)
        (ry.float() * dy.float()).sum().backward()
        (cy.float() * dy.float()).sum().backward()
        _check_close(f"rms_free.dx[{di}->{do}]", cx.grad, rx.grad, atol, 2e-2)

    if not bench:
        print(f"PASS nautilus_rms_free          ({backend}, parity only)")
        return
    x = torch.randn(2, 2048, 512, device="cuda", dtype=torch.float32, requires_grad=True)

    def run(fn):
        x.grad = None
        fn(x, 1e-6, out_dtype=torch.bfloat16).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS nautilus_rms_free          : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


OPS = {
    "stack_read_top": verify_stack_read_top,
    "stack_update": verify_stack_update,
    "moe_decode": verify_moe_decode,
    "qnorm_rope": verify_qnorm_rope,
    "dual_rms_cat": verify_dual_rms_cat,
    "convex_anchor": verify_convex_anchor,
    "rms_free": verify_rms_free,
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
