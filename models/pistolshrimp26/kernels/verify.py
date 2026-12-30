"""Verification & micro-benchmark harness for PistolShrimp-26M (`pistolshrimp26`) custom Blackwell CUDA ops."""

from __future__ import annotations

import argparse
import time

import torch

import models.pistolshrimp26.kernels  # noqa: F401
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
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def verify_rms_pair_cat(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("pistol_rms_pair_cat", "ref")
    cand_fn = get_op("pistol_rms_pair_cat", backend)  # type: ignore[arg-type]
    torch.manual_seed(17)
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        h = torch.randn(4, 32, 512, device="cuda", dtype=dtype)
        a = torch.randn(4, 32, 512, device="cuda", dtype=dtype)
        rh, ra = h.clone().requires_grad_(True), a.clone().requires_grad_(True)
        ch, ca = h.clone().requires_grad_(True), a.clone().requires_grad_(True)
        ry, cy = ref_fn(rh, ra, 1e-6), cand_fn(ch, ca, 1e-6)
        _check_close(f"rms_pair_cat.out[{dtype}]", cy, ry, atol, 1e-2)
        g = torch.randn_like(ry)
        (ry.float() * g.float()).sum().backward()
        (cy.float() * g.float()).sum().backward()
        _check_close(f"rms_pair_cat.dh[{dtype}]", ch.grad, rh.grad, atol, 2e-2)
        _check_close(f"rms_pair_cat.da[{dtype}]", ca.grad, ra.grad, atol, 2e-2)

    if not bench:
        print(f"PASS pistol_rms_pair_cat    ({backend}, parity only)")
        return
    h = torch.randn(4, 32, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    a = torch.randn(4, 32, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def run(fn):
        h.grad = a.grad = None
        fn(h, a, 1e-6).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS pistol_rms_pair_cat    : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_sigmoid_blend(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("pistol_sigmoid_blend", "ref")
    cand_fn = get_op("pistol_sigmoid_blend", backend)  # type: ignore[arg-type]
    torch.manual_seed(19)
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        g = torch.randn(4, 32, 512, device="cuda", dtype=dtype)
        h = torch.randn(4, 32, 512, device="cuda", dtype=dtype)
        a = torch.randn(4, 32, 512, device="cuda", dtype=dtype)
        r_in = [x.clone().requires_grad_(True) for x in (g, h, a)]
        c_in = [x.clone().requires_grad_(True) for x in (g, h, a)]
        ry, cy = ref_fn(*r_in), cand_fn(*c_in)
        _check_close(f"sigmoid_blend.out[{dtype}]", cy, ry, atol, 1e-2)
        dout = torch.randn_like(ry)
        (ry.float() * dout.float()).sum().backward()
        (cy.float() * dout.float()).sum().backward()
        for nm, ri, ci in zip(("g", "h", "a"), r_in, c_in):
            _check_close(f"sigmoid_blend.d{nm}[{dtype}]", ci.grad, ri.grad, atol, 2e-2)

    if not bench:
        print(f"PASS pistol_sigmoid_blend   ({backend}, parity only)")
        return
    g = torch.randn(4, 32, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    h = torch.randn(4, 32, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    a = torch.randn(4, 32, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def run(fn):
        g.grad = h.grad = a.grad = None
        fn(g, h, a).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS pistol_sigmoid_blend   : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_piston_self_attn(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("pistol_piston_self_attn", "ref")
    cand_fn = get_op("pistol_piston_self_attn", backend)  # type: ignore[arg-type]
    torch.manual_seed(23)
    for dtype, atol in ((torch.float32, 1e-4), (torch.bfloat16, 2.5e-2)):
        q = torch.randn(4, 32, 8, 64, device="cuda", dtype=dtype)
        k = torch.randn(4, 32, 8, 64, device="cuda", dtype=dtype)
        v = torch.randn(4, 32, 8, 64, device="cuda", dtype=dtype)
        qw = torch.ones(64, device="cuda", dtype=torch.float32) + 0.1 * torch.randn(64, device="cuda")
        kw = torch.ones(64, device="cuda", dtype=torch.float32) + 0.1 * torch.randn(64, device="cuda")
        r_in = [x.clone().detach().requires_grad_(True) for x in (q, k, v, qw, kw)]
        c_in = [x.clone().detach().requires_grad_(True) for x in (q, k, v, qw, kw)]
        ry, cy = ref_fn(*r_in, 1e-6), cand_fn(*c_in, 1e-6)
        _check_close(f"piston_sa.out[{dtype}]", cy, ry, atol, 1e-2)
        g = torch.randn_like(ry)
        (ry.float() * g.float()).sum().backward()
        (cy.float() * g.float()).sum().backward()
        for nm, ri, ci, mul in zip(("q", "k", "v", "qw", "kw"), r_in, c_in, (2.0, 2.0, 1.5, 4.0, 4.0)):
            _check_close(f"piston_sa.d{nm}[{dtype}]", ci.grad, ri.grad, atol * mul, 2e-2)

    if not bench:
        print(f"PASS pistol_piston_self_attn({backend}, parity only)")
        return
    q = torch.randn(4, 32, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(4, 32, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(4, 32, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    qw = torch.ones(64, device="cuda", dtype=torch.float32, requires_grad=True)
    kw = torch.ones(64, device="cuda", dtype=torch.float32, requires_grad=True)

    def run(fn):
        for t in (q, k, v, qw, kw):
            t.grad = None
        fn(q, k, v, qw, kw, 1e-6).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS pistol_piston_self_attn: torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_q_norm_xattn(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("pistol_q_norm_xattn", "ref")
    cand_fn = get_op("pistol_q_norm_xattn", backend)  # type: ignore[arg-type]
    torch.manual_seed(29)
    for dtype, atol in ((torch.float32, 1e-4), (torch.bfloat16, 2.5e-2)):
        for use_mask in (False, True):
            n, m, hq, hkv, l_len, dh = 4, 32, 8, 4, 64, 64
            q = torch.randn(n, m, hq, dh, device="cuda", dtype=dtype)
            qw = torch.ones(dh, device="cuda", dtype=torch.float32) + 0.1 * torch.randn(dh, device="cuda")
            k = torch.randn(n, hkv, l_len, dh, device="cuda", dtype=dtype)
            v = torch.randn(n, hkv, l_len, dh, device="cuda", dtype=dtype)
            k_valid = None
            if use_mask:
                k_valid = torch.ones((n, l_len), device="cuda", dtype=torch.bool)
                k_valid[1, 40:] = False
                k_valid[3, 25:] = False
            r_in = [x.clone().detach().requires_grad_(True) for x in (q, qw, k, v)]
            c_in = [x.clone().detach().requires_grad_(True) for x in (q, qw, k, v)]
            ry = ref_fn(*r_in, k_valid=k_valid, eps=1e-6)
            cy = cand_fn(*c_in, k_valid=k_valid, eps=1e-6)
            tag = f"[{dtype},mask={use_mask}]"
            _check_close(f"q_norm_xattn.out{tag}", cy, ry, atol, 1e-2)
            g = torch.randn_like(ry)
            (ry.float() * g.float()).sum().backward()
            (cy.float() * g.float()).sum().backward()
            for nm, ri, ci, mul in zip(("q", "qw", "k", "v"), r_in, c_in, (2.0, 4.0, 2.5, 2.0)):
                _check_close(f"q_norm_xattn.d{nm}{tag}", ci.grad, ri.grad, atol * mul, 2e-2)

    if not bench:
        print(f"PASS pistol_q_norm_xattn    ({backend}, parity only)")
        return
    q = torch.randn(4, 32, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    qw = torch.ones(64, device="cuda", dtype=torch.float32, requires_grad=True)
    k = torch.randn(4, 4, 256, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(4, 4, 256, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def run(fn):
        for t in (q, qw, k, v):
            t.grad = None
        fn(q, qw, k, v, None, 1e-6).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS pistol_q_norm_xattn    : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_world_cross_attn(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("pistol_world_cross_attn", "ref")
    cand_fn = get_op("pistol_world_cross_attn", backend)  # type: ignore[arg-type]
    torch.manual_seed(31)
    for dtype, atol in ((torch.float32, 1e-4), (torch.bfloat16, 2.5e-2)):
        b, t, hq, hkv, m, dh = 2, 128, 8, 4, 32, 64
        # 4 segments across B=2: chunk 0 uncovered (-1), chunk 1 -> seg, plus an overlap overwrite on last tok
        sb_l = [0, 0, 1, 1, 1]
        sc0_l = [32, 64, 32, 64, 127]
        sc1_l = [64, 128, 64, 128, 128]
        seg_b = torch.tensor(sb_l, dtype=torch.int32, device="cuda")
        seg_c0 = torch.tensor(sc0_l, dtype=torch.int32, device="cuda")
        seg_c1 = torch.tensor(sc1_l, dtype=torch.int32, device="cuda")
        seg_of_tok = torch.full((b, t), -1, dtype=torch.int32, device="cuda")
        for s_i, (bi, c0, c1) in enumerate(zip(sb_l, sc0_l, sc1_l)):
            seg_of_tok[bi, c0:c1] = s_i

        qw_p = torch.randn(b, t, hq, dh, device="cuda", dtype=dtype)
        qw = torch.ones(dh, device="cuda", dtype=torch.float32) + 0.1 * torch.randn(dh, device="cuda")
        kp = torch.randn(len(seg_b), hkv, m, dh, device="cuda", dtype=dtype)
        vp = torch.randn(len(seg_b), hkv, m, dh, device="cuda", dtype=dtype)
        r_in = [x.clone().detach().requires_grad_(True) for x in (qw_p, qw, kp, vp)]
        c_in = [x.clone().detach().requires_grad_(True) for x in (qw_p, qw, kp, vp)]
        ry = ref_fn(*r_in, seg_of_tok, seg_b, seg_c0, seg_c1, 1e-6)
        cy = cand_fn(*c_in, seg_of_tok, seg_b, seg_c0, seg_c1, 1e-6)
        _check_close(f"world_xattn.out[{dtype}]", cy, ry, atol, 1e-2)
        g = torch.randn_like(ry)
        (ry.float() * g.float()).sum().backward()
        (cy.float() * g.float()).sum().backward()
        for nm, ri, ci, mul in zip(("q", "qw", "kp", "vp"), r_in, c_in, (2.0, 4.0, 3.0, 2.5)):
            _check_close(f"world_xattn.d{nm}[{dtype}]", ci.grad, ri.grad, atol * mul, 2e-2)

    if not bench:
        print(f"PASS pistol_world_cross_attn({backend}, parity only)")
        return
    b, t, hq, hkv, m, dh = 4, 2048, 8, 4, 32, 64
    seg_b_l, seg_c0_l, seg_c1_l = [], [], []
    seg_of_tok = torch.full((b, t), -1, dtype=torch.int32, device="cuda")
    sid = 0
    for bi in range(b):
        for c0 in range(256, 2048, 256):
            seg_b_l.append(bi); seg_c0_l.append(c0); seg_c1_l.append(c0 + 256)
            seg_of_tok[bi, c0 : c0 + 256] = sid
            sid += 1
    seg_b = torch.tensor(seg_b_l, dtype=torch.int32, device="cuda")
    seg_c0 = torch.tensor(seg_c0_l, dtype=torch.int32, device="cuda")
    seg_c1 = torch.tensor(seg_c1_l, dtype=torch.int32, device="cuda")
    qw_p = torch.randn(b, t, hq, dh, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    qw = torch.ones(dh, device="cuda", dtype=torch.float32, requires_grad=True)
    kp = torch.randn(sid, hkv, m, dh, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    vp = torch.randn(sid, hkv, m, dh, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    # Compare against the actual 28-segment SDPA loop in PistolShrimp26
    def run_loop():
        for x in (qw_p, qw, kp, vp):
            x.grad = None
        qf = qw_p.transpose(1, 2).float()
        qn = (qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + 1e-6) * qw).to(qw_p.dtype)
        ke = kp.repeat_interleave(2, dim=1)
        ve = vp.repeat_interleave(2, dim=1)
        ctx = torch.zeros(b, t, 512, device="cuda", dtype=qw_p.dtype)
        for i in range(sid):
            bi, c0, c1 = seg_b_l[i], seg_c0_l[i], seg_c1_l[i]
            o = torch.nn.functional.scaled_dot_product_attention(
                qn[bi : bi + 1, :, c0:c1, :], ke[i : i + 1], ve[i : i + 1], is_causal=False
            )
            ctx[bi : bi + 1, c0:c1, :] = o.transpose(1, 2).contiguous().view(1, c1 - c0, 512)
        ctx.float().sum().backward()

    def run_cand():
        for x in (qw_p, qw, kp, vp):
            x.grad = None
        cand_fn(qw_p, qw, kp, vp, seg_of_tok, seg_b, seg_c0, seg_c1, 1e-6).float().sum().backward()

    t_ref = _bench(run_loop, iters=12, warmup=4)
    t_cand = _bench(run_cand, iters=15, warmup=5)
    print(f"PASS pistol_world_cross_attn: torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_swiglu(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("pistol_swiglu", "torch")
    cand_fn = get_op("pistol_swiglu", backend)  # type: ignore[arg-type]
    torch.manual_seed(37)
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        g = torch.randn(4, 64, 1280, device="cuda", dtype=dtype)
        u = torch.randn(4, 64, 1280, device="cuda", dtype=dtype)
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
        print(f"PASS pistol_swiglu          ({backend}, parity only)")
        return
    g = torch.randn(4, 2048, 1280, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    u = torch.randn(4, 2048, 1280, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def run(fn):
        g.grad = u.grad = None
        fn(g, u).float().sum().backward()

    t_ref = _bench(lambda: run(ref_fn))
    t_cand = _bench(lambda: run(cand_fn))
    print(f"PASS pistol_swiglu          : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


def verify_small_moe(backend: str, bench: bool = True) -> None:
    ref_fn = get_op("pistol_small_moe", "ref")
    cand_fn = get_op("pistol_small_moe", backend)  # type: ignore[arg-type]
    torch.manual_seed(43)
    for dtype, atol in ((torch.float32, 1e-4), (torch.bfloat16, 4e-2)):
        n, d, e, h = 64, 512, 16, 256
        z = torch.randn(n, d, device="cuda", dtype=dtype) * 0.5
        logits = torch.randn(n, e, device="cuda", dtype=torch.float32)
        vals, idx = torch.topk(logits, 2, dim=-1)
        weights = torch.softmax(vals, dim=-1)
        wg = torch.randn(e, h, d, device="cuda", dtype=dtype) * 0.05
        wu = torch.randn(e, h, d, device="cuda", dtype=dtype) * 0.05
        wd = torch.randn(e, d, h, device="cuda", dtype=dtype) * 0.05
        r_in = [x.clone().detach().requires_grad_(True) for x in (z, weights, wg, wu, wd)]
        c_in = [x.clone().detach().requires_grad_(True) for x in (z, weights, wg, wu, wd)]
        ry = ref_fn(r_in[0], idx, r_in[1], r_in[2], r_in[3], r_in[4])
        cy = cand_fn(c_in[0], idx, c_in[1], c_in[2], c_in[3], c_in[4])
        _check_close(f"small_moe.out[{dtype}]", cy, ry, atol, 2e-2)
        g = torch.randn_like(ry)
        (ry.float() * g.float()).sum().backward()
        (cy.float() * g.float()).sum().backward()
        for nm, ri, ci, mul in zip(("z", "weights", "wg", "wu", "wd"), r_in, c_in, (2.0, 2.0, 2.5, 2.5, 2.5)):
            _check_close(f"small_moe.d{nm}[{dtype}]", ci.grad, ri.grad, atol * mul, 3e-2)

    if not bench:
        print(f"PASS pistol_small_moe       ({backend}, parity only)")
        return
    n, d, e, h = 128, 512, 16, 256
    z = torch.randn(n, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    logits = torch.randn(n, e, device="cuda", dtype=torch.float32)
    vals, idx = torch.topk(logits, 2, dim=-1)
    weights = torch.softmax(vals, dim=-1).requires_grad_(True)
    wg = torch.randn(e, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wu = torch.randn(e, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wd = torch.randn(e, d, h, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    # Compare against PyTorch's grouped_mm dispatch path used by BurrowMicroMoEFFN
    w_gu_t = torch.cat((wg, wu), dim=1).transpose(-2, -1).detach().clone().requires_grad_(True)
    w_d_t = wd.transpose(-2, -1).detach().clone().requires_grad_(True)

    def run_grouped():
        z.grad = weights.grad = w_gu_t.grad = w_d_t.grad = None
        flat_idx = idx.reshape(-1)
        flat_w = weights.reshape(-1, 1).to(z.dtype)
        order = torch.argsort(flat_idx)
        sorted_exp = flat_idx[order]
        sorted_tok = torch.div(order, 2, rounding_mode="floor")
        sorted_w = flat_w[order]
        sorted_z = z.index_select(0, sorted_tok).contiguous()
        offs = torch.cumsum(torch.bincount(sorted_exp, minlength=e), dim=0, dtype=torch.int32)
        g_a, u_a = torch.nn.functional.grouped_mm(sorted_z, w_gu_t, offs=offs).chunk(2, dim=-1)
        act_a = (torch.nn.functional.silu(g_a) * u_a).contiguous()
        s_out = torch.nn.functional.grouped_mm(act_a, w_d_t, offs=offs)
        y_rt = torch.zeros_like(z).index_add(0, sorted_tok, s_out * sorted_w)
        y_rt.float().sum().backward()

    def run_cand():
        for t in (z, weights, wg, wu, wd):
            t.grad = None
        cand_fn(z, idx, weights, wg, wu, wd).float().sum().backward()

    t_ref = _bench(run_grouped, iters=25, warmup=8)
    t_cand = _bench(run_cand, iters=25, warmup=8)
    print(f"PASS pistol_small_moe       : torch={t_ref:6.3f} ms  {backend}={t_cand:6.3f} ms  ({t_ref/t_cand:5.2f}x)")


OPS = {
    "rms_pair_cat": verify_rms_pair_cat,
    "sigmoid_blend": verify_sigmoid_blend,
    "piston_self_attn": verify_piston_self_attn,
    "q_norm_xattn": verify_q_norm_xattn,
    "world_cross_attn": verify_world_cross_attn,
    "swiglu": verify_swiglu,
    "small_moe": verify_small_moe,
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
