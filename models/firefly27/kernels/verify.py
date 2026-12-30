"""Verification & micro-benchmark harness for Firefly-27M (`firefly27`) custom Blackwell CUDA ops."""

from __future__ import annotations

import argparse
import time

import torch

import models.firefly27.kernels  # noqa: F401
from shared.kernels.registry import get_op


def _check_close(name: str, a: torch.Tensor, b: torch.Tensor, atol: float, rtol: float) -> float:
    err = (a.float() - b.float()).abs().max().item()
    if not torch.allclose(a.float(), b.float(), atol=atol, rtol=rtol):
        raise AssertionError(f"{name}: max_err={err:.6g} exceeded atol={atol}, rtol={rtol}")
    return err


def _bench(fn, iters: int = 40, warmup: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def verify_kuramoto_step(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("firefly_kuramoto_step", "ref")
    cand_fn = get_op("firefly_kuramoto_step", backend)  # type: ignore[arg-type]
    torch.manual_seed(17)
    for dtype, atol_f, atol_g in ((torch.float32, 1e-4, 2e-3), (torch.bfloat16, 2e-2, 5e-2)):
        for uncoupled in (False, True):
            for shape in ((1, 1), (1, 32), (2, 128)):
                b, t = shape
                lanes = torch.randn(b, t, 4, 512, device="cuda", dtype=dtype)
                theta = (torch.rand(b, t, 4, 256, device="cuda", dtype=torch.float32) * 2 - 1) * 3.0
                omega_raw = torch.randn(b, t, 4, 256, device="cuda", dtype=dtype)
                b_omega = torch.randn(4, 256, device="cuda", dtype=torch.float32) * 0.15
                a_osc = torch.randn(256, 32, device="cuda", dtype=torch.float32) * 0.05
                b_osc = torch.randn(256, 32, device="cuda", dtype=torch.float32) * 0.05
                g_lane = torch.randn(4, 4, device="cuda", dtype=torch.float32) * 0.1

                ref_in = [x.clone().detach().requires_grad_(True) for x in (lanes, theta, omega_raw, b_omega, a_osc, b_osc, g_lane)]
                cand_in = [x.clone().detach().requires_grad_(True) for x in (lanes, theta, omega_raw, b_omega, a_osc, b_osc, g_lane)]

                r_th, r_dth, r_u = ref_fn(*ref_in, eps=1e-6, uncoupled=uncoupled)
                c_th, c_dth, c_u = cand_fn(*cand_in, eps=1e-6, uncoupled=uncoupled)

                _check_close(f"kuramoto.th[{dtype},u={uncoupled},{shape}]", c_th, r_th, atol_f, 1e-2)
                _check_close(f"kuramoto.dth[{dtype},u={uncoupled},{shape}]", c_dth, r_dth, atol_f, 1e-2)
                _check_close(f"kuramoto.u[{dtype},u={uncoupled},{shape}]", c_u, r_u, atol_f, 1e-2)

                g1 = torch.randn_like(r_th)
                g2 = torch.randn_like(r_dth)
                g3 = torch.randn_like(r_u)
                # Also test None g_th_next on (1, 32)
                if shape == (1, 32):
                    (r_dth * g2).sum().add((r_u.float() * g3.float()).sum()).backward()
                    (c_dth * g2).sum().add((c_u.float() * g3.float()).sum()).backward()
                else:
                    ((r_th * g1).sum() + (r_dth * g2).sum() + (r_u.float() * g3.float()).sum()).backward()
                    ((c_th * g1).sum() + (c_dth * g2).sum() + (c_u.float() * g3.float()).sum()).backward()

                names = ("lanes", "theta", "omega_raw", "b_omega", "a_osc", "b_osc", "g_lane")
                for nm, ri, ci in zip(names, ref_in, cand_in):
                    if uncoupled and nm in ("a_osc", "b_osc", "g_lane"):
                        if ci.grad is not None:
                            _check_close(f"kuramoto.zero_{nm}[{dtype},{shape}]", ci.grad, torch.zeros_like(ci), 1e-6, 0.0)
                        continue
                    if uncoupled and shape == (1, 32) and nm == "theta":
                        assert ri.grad is None
                        if ci.grad is not None:
                            _check_close(f"kuramoto.zero_theta[{dtype},{shape}]", ci.grad, torch.zeros_like(ci), 1e-6, 0.0)
                        continue
                    assert ri.grad is not None and ci.grad is not None, f"Missing grad for {nm} (u={uncoupled}, shape={shape})"
                    # Normalize tolerance for parameter sums over N
                    tol = atol_g * max(1.0, (b * t / 32.0) ** 0.5) if nm in ("b_omega", "a_osc", "b_osc", "g_lane") else atol_g
                    _check_close(f"kuramoto.grad_{nm}[{dtype},u={uncoupled},{shape}]", ci.grad, ri.grad, tol, 2e-2)

    if not bench:
        print(f"PASS firefly_kuramoto_step      ({backend}, parity only)")
        return
    # Benchmark full pilot shape (B=2, T=2048) fwd+bwd
    lanes = torch.randn(2, 2048, 4, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    theta = torch.randn(2, 2048, 4, 256, device="cuda", dtype=torch.float32, requires_grad=True)
    omega_raw = torch.randn(2, 2048, 4, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    b_omega = torch.randn(4, 256, device="cuda", dtype=torch.float32, requires_grad=True)
    a_osc = torch.randn(256, 32, device="cuda", dtype=torch.float32, requires_grad=True)
    b_osc = torch.randn(256, 32, device="cuda", dtype=torch.float32, requires_grad=True)
    g_lane = torch.randn(4, 4, device="cuda", dtype=torch.float32, requires_grad=True)
    ins = (lanes, theta, omega_raw, b_omega, a_osc, b_osc, g_lane)

    def run(fn):
        for x in ins:
            x.grad = None
        th_n, dth, ur = fn(*ins, eps=1e-6, uncoupled=False)
        (th_n.sum() + dth.sum() + ur.float().sum()).backward()

    t_ref = _bench(lambda: run(ref_fn), iters=20, warmup=5)
    t_cand = _bench(lambda: run(cand_fn), iters=20, warmup=5)
    print(f"PASS firefly_kuramoto_step      : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_unitary_rot_add(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("firefly_unitary_rot_add", "ref")
    cand_fn = get_op("firefly_unitary_rot_add", backend)  # type: ignore[arg-type]
    torch.manual_seed(19)
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        lanes = torch.randn(2, 64, 4, 512, device="cuda", dtype=dtype)
        dth = torch.randn(2, 64, 4, 256, device="cuda", dtype=torch.float32) * 0.5
        delta = torch.randn(2, 64, 4, 512, device="cuda", dtype=dtype)
        r_in = [x.clone().requires_grad_(True) for x in (lanes, dth, delta)]
        c_in = [x.clone().requires_grad_(True) for x in (lanes, dth, delta)]
        ry = ref_fn(*r_in)
        cy = cand_fn(*c_in)
        _check_close(f"unitary_rot_add.out[{dtype}]", cy, ry, atol, 1e-2)
        g = torch.randn_like(ry)
        (ry.float() * g.float()).sum().backward()
        (cy.float() * g.float()).sum().backward()
        for nm, ri, ci in zip(("lanes", "d_theta", "delta"), r_in, c_in):
            _check_close(f"unitary_rot_add.grad_{nm}[{dtype}]", ci.grad, ri.grad, atol, 1e-2)

    if not bench:
        print(f"PASS firefly_unitary_rot_add    ({backend}, parity only)")
        return
    lanes = torch.randn(2, 2048, 4, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dth = torch.randn(2, 2048, 4, 256, device="cuda", dtype=torch.float32, requires_grad=True)
    delta = torch.randn(2, 2048, 4, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def run(fn):
        lanes.grad = dth.grad = delta.grad = None
        fn(lanes, dth, delta).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn), iters=20, warmup=5)
    t_cand = _bench(lambda: run(cand_fn), iters=20, warmup=5)
    print(f"PASS firefly_unitary_rot_add    : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_qnorm_rope_phase(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("firefly_qnorm_rope_phase", "ref")
    cand_fn = get_op("firefly_qnorm_rope_phase", backend)  # type: ignore[arg-type]
    torch.manual_seed(23)
    for dtype, atol in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2)):
        for apply_pi_tanh in (False, True):
            for with_phi in (True, False):
                b, t, h = 2, 64, (4 if apply_pi_tanh else 8)
                x = torch.randn(b, t, h, 64, device="cuda", dtype=dtype)
                w = torch.randn(64, device="cuda", dtype=torch.float32)
                ang = torch.randn(t, 16, device="cuda", dtype=torch.float32)
                cos_p, sin_p = torch.cos(ang), torch.sin(ang)
                phi = torch.randn(b, t, h, 16, device="cuda", dtype=dtype) if with_phi else None

                rx, rw = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
                cx, cw = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
                rp = phi.clone().requires_grad_(True) if phi is not None else None
                cp = phi.clone().requires_grad_(True) if phi is not None else None

                ry = ref_fn(rx, rw, cos_p, sin_p, rp, 32, eps=1e-6, apply_pi_tanh=apply_pi_tanh)
                cy = cand_fn(cx, cw, cos_p, sin_p, cp, 32, eps=1e-6, apply_pi_tanh=apply_pi_tanh)
                _check_close(f"qnorm_rope_phase.out[{dtype},pt={apply_pi_tanh},phi={with_phi}]", cy, ry, atol, 1e-2)

                g = torch.randn_like(ry)
                (ry.float() * g.float()).sum().backward()
                (cy.float() * g.float()).sum().backward()
                _check_close(f"qnorm_rope_phase.dx[{dtype}]", cx.grad, rx.grad, atol, 2e-2)
                _check_close(f"qnorm_rope_phase.dw[{dtype}]", cw.grad, rw.grad, atol * 4, 2e-2)
                if with_phi:
                    assert cp is not None and rp is not None
                    _check_close(f"qnorm_rope_phase.dphi[{dtype}]", cp.grad, rp.grad, atol * 2, 2e-2)

    if not bench:
        print(f"PASS firefly_qnorm_rope_phase   ({backend}, parity only)")
        return
    x = torch.randn(2, 2048, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(64, device="cuda", dtype=torch.float32, requires_grad=True)
    ang = torch.randn(2048, 16, device="cuda", dtype=torch.float32)
    cos_p, sin_p = torch.cos(ang), torch.sin(ang)
    phi = torch.randn(2, 2048, 8, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def run(fn):
        x.grad = w.grad = phi.grad = None
        fn(x, w, cos_p, sin_p, phi, 32, eps=1e-6, apply_pi_tanh=False).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn), iters=20, warmup=5)
    t_cand = _bench(lambda: run(cand_fn), iters=20, warmup=5)
    print(f"PASS firefly_qnorm_rope_phase   : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_theta_sin_mean(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("firefly_theta_sin_mean", "ref")
    cand_fn = get_op("firefly_theta_sin_mean", backend)  # type: ignore[arg-type]
    torch.manual_seed(29)
    for out_dt, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        th = torch.randn(2, 64, 4, 256, device="cuda", dtype=torch.float32)
        rt, ct = th.clone().requires_grad_(True), th.clone().requires_grad_(True)
        ry = ref_fn(rt, out_dt)
        cy = cand_fn(ct, out_dt)
        _check_close(f"theta_sin_mean.out[{out_dt}]", cy, ry, atol, 1e-2)
        g = torch.randn_like(ry)
        (ry.float() * g.float()).sum().backward()
        (cy.float() * g.float()).sum().backward()
        _check_close(f"theta_sin_mean.dth[{out_dt}]", ct.grad, rt.grad, atol, 1e-2)

    if not bench:
        print(f"PASS firefly_theta_sin_mean     ({backend}, parity only)")
        return
    th = torch.randn(2, 2048, 4, 256, device="cuda", dtype=torch.float32, requires_grad=True)

    def run(fn):
        th.grad = None
        fn(th, torch.bfloat16).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn), iters=20, warmup=5)
    t_cand = _bench(lambda: run(cand_fn), iters=20, warmup=5)
    print(f"PASS firefly_theta_sin_mean     : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_rms_free(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("firefly_rms_free", "ref")
    cand_fn = get_op("firefly_rms_free", backend)  # type: ignore[arg-type]
    torch.manual_seed(31)
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        x = torch.randn(2, 64, 4, 512, device="cuda", dtype=dtype)
        rx, cx = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
        ry, cy = ref_fn(rx, 1e-6), cand_fn(cx, 1e-6)
        _check_close(f"rms_free.out[{dtype}]", cy, ry, atol, 1e-2)
        g = torch.randn_like(ry)
        (ry.float() * g.float()).sum().backward()
        (cy.float() * g.float()).sum().backward()
        _check_close(f"rms_free.dx[{dtype}]", cx.grad, rx.grad, atol, 1e-2)

    if not bench:
        print(f"PASS firefly_rms_free           ({backend}, parity only)")
        return
    x = torch.randn(2, 2048, 4, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def run(fn):
        x.grad = None
        fn(x, 1e-6).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn), iters=20, warmup=5)
    t_cand = _bench(lambda: run(cand_fn), iters=20, warmup=5)
    print(f"PASS firefly_rms_free           : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_mhc_prep(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("firefly_mhc_prep", "ref")
    cand_fn = get_op("firefly_mhc_prep", backend)  # type: ignore[arg-type]
    torch.manual_seed(37)
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        lanes = torch.randn(2, 64, 4, 512, device="cuda", dtype=dtype)
        hs = torch.randn(2, 64, 512, device="cuda", dtype=dtype)
        rl, rh = lanes.clone().requires_grad_(True), hs.clone().requires_grad_(True)
        cl, ch = lanes.clone().requires_grad_(True), hs.clone().requires_grad_(True)
        r1, r2 = ref_fn(rl, rh, 1e-6)
        c1, c2 = cand_fn(cl, ch, 1e-6)
        _check_close(f"mhc_prep.l[{dtype}]", c1, r1, atol, 1e-2)
        _check_close(f"mhc_prep.d[{dtype}]", c2, r2, atol, 1e-2)
        g1, g2 = torch.randn_like(r1), torch.randn_like(r2)
        ((r1.float() * g1.float()).sum() + (r2.float() * g2.float()).sum()).backward()
        ((c1.float() * g1.float()).sum() + (c2.float() * g2.float()).sum()).backward()
        _check_close(f"mhc_prep.dl[{dtype}]", cl.grad, rl.grad, atol, 2e-2)
        _check_close(f"mhc_prep.dh[{dtype}]", ch.grad, rh.grad, atol, 2e-2)

    if not bench:
        print(f"PASS firefly_mhc_prep           ({backend}, parity only)")
        return
    lanes = torch.randn(2, 2048, 4, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    hs = torch.randn(2, 2048, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def run(fn):
        lanes.grad = hs.grad = None
        a, b = fn(lanes, hs, 1e-6)
        (a.float().sum() + b.float().sum()).backward()

    t_ref = _bench(lambda: run(ref_fn), iters=20, warmup=5)
    t_cand = _bench(lambda: run(cand_fn), iters=20, warmup=5)
    print(f"PASS firefly_mhc_prep           : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_lane_combine_rmsnorm(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("firefly_lane_combine_rmsnorm", "ref")
    cand_fn = get_op("firefly_lane_combine_rmsnorm", backend)  # type: ignore[arg-type]
    torch.manual_seed(41)
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        lanes = torch.randn(2, 64, 4, 512, device="cuda", dtype=dtype)
        alpha = torch.softmax(torch.randn(2, 64, 4, device="cuda", dtype=torch.float32), dim=-1)
        w = torch.randn(512, device="cuda", dtype=torch.float32)
        r_in = [x.clone().requires_grad_(True) for x in (lanes, alpha, w)]
        c_in = [x.clone().requires_grad_(True) for x in (lanes, alpha, w)]
        ry, cy = ref_fn(*r_in, 1e-6), cand_fn(*c_in, 1e-6)
        _check_close(f"lane_combine_rmsnorm.out[{dtype}]", cy, ry, atol, 1e-2)
        g = torch.randn_like(ry)
        (ry.float() * g.float()).sum().backward()
        (cy.float() * g.float()).sum().backward()
        for nm, ri, ci, mul in zip(("lanes", "alpha", "weight"), r_in, c_in, (1.0, 2.0, 4.0)):
            _check_close(f"lane_combine_rmsnorm.d{nm}[{dtype}]", ci.grad, ri.grad, atol * mul, 2e-2)

    if not bench:
        print(f"PASS firefly_lane_combine_rms   ({backend}, parity only)")
        return
    lanes = torch.randn(2, 2048, 4, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    alpha = torch.softmax(torch.randn(2, 2048, 4, device="cuda", dtype=torch.float32), dim=-1).requires_grad_(True)
    w = torch.randn(512, device="cuda", dtype=torch.float32, requires_grad=True)

    def run(fn):
        lanes.grad = alpha.grad = w.grad = None
        fn(lanes, alpha, w, 1e-6).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn), iters=20, warmup=5)
    t_cand = _bench(lambda: run(cand_fn), iters=20, warmup=5)
    print(f"PASS firefly_lane_combine_rms   : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_swiglu(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("firefly_swiglu", "torch")
    cand_fn = get_op("firefly_swiglu", backend)  # type: ignore[arg-type]
    torch.manual_seed(43)
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        g = torch.randn(2, 64, 4, 1024, device="cuda", dtype=dtype)
        u = torch.randn(2, 64, 4, 1024, device="cuda", dtype=dtype)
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
        print(f"PASS firefly_swiglu             ({backend}, parity only)")
        return
    g = torch.randn(2, 2048, 4, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    u = torch.randn(2, 2048, 4, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def run(fn):
        g.grad = u.grad = None
        fn(g, u).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn), iters=20, warmup=5)
    t_cand = _bench(lambda: run(cand_fn), iters=20, warmup=5)
    print(f"PASS firefly_swiglu             : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


OPS = {
    "kuramoto_step": verify_kuramoto_step,
    "unitary_rot_add": verify_unitary_rot_add,
    "qnorm_rope_phase": verify_qnorm_rope_phase,
    "theta_sin_mean": verify_theta_sin_mean,
    "rms_free": verify_rms_free,
    "mhc_prep": verify_mhc_prep,
    "lane_combine_rmsnorm": verify_lane_combine_rmsnorm,
    "swiglu": verify_swiglu,
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--op", default="all", choices=["all", *OPS.keys()])
    p.add_argument("--backend", default="custom", choices=["torch", "custom"])
    p.add_argument("--no-bench", action="store_true", help="Skip timing benchmarks (fast parity / memcheck mode)")
    args = p.parse_args()
    targets = list(OPS.keys()) if args.op == "all" else [args.op]
    for name in targets:
        OPS[name](args.backend, bench=not args.no_bench)


if __name__ == "__main__":
    main()
