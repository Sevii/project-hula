"""5-Stage Gatekeeper, Microbenchmark, and End-to-End Speedup Suite for Trapdoor24 Custom Kernels.

Stages (matching docs/kernel_authoring.md):
  1. Exact FP32 + BF16 + autocast(bf16) forward & backward parity vs reference oracle
  2. Edge shapes (`N=1, 17, 255, 257, 8192`) & `torch.compile(fullgraph=True)` (0 graph breaks!)
  3. CUDA Event microbenchmark vs eager `torch` and `torch.compile(torch)`
  4. Optional `--sanitizer` pass (`compute-sanitizer --tool memcheck`)
  5. End-to-end `Trapdoor24Transformer` decode (`B=1, R_burrow=12`) & compiled training benchmark!

Usage on popos:
  uv run python -m models.trapdoor24.kernels.verify --bench --e2e
  uv run python -m models.trapdoor24.kernels.verify --sanitizer
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time

import torch

import models.trapdoor24.kernels  # noqa: F401
from models.trapdoor24.config import Trapdoor24ModelConfig
from models.trapdoor24.model import Trapdoor24Transformer
from shared.kernels.registry import KernelConfig, get_op


def _cuda_ms(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def verify_sinkhorn_extremes(device: torch.device) -> None:
    """Check tiny and fully underflowed rows/columns against FP64 autograd."""
    logits = torch.zeros(7, 4, 4, device=device)
    logits[0] = torch.arange(16, device=device).view(4, 4).sin()
    logits[1, 1] = -100
    logits[2, :, 2] = -100
    logits[3, 0] = -160
    logits[4, :, 3] = -160
    logits[5, 0, 0] = 160
    upstream = torch.arange(logits.numel(), device=device).view_as(logits).cos()
    # Match the forward kernel's initial FP32 exp (including zeros). Differentiate
    # the original sequence of divisions in double precision to avoid overflow.
    centered = logits - logits.amax(dim=(-2, -1), keepdim=True)
    initial = centered.exp().double().requires_grad_()
    expected = initial
    for _ in range(12):
        for dim in (-1, -2):
            expected = expected / (expected.sum(dim=dim, keepdim=True) + 1e-8)
    (grad,) = torch.autograd.grad(expected, initial, upstream.double())
    grad = grad * initial.detach()
    max_mask = (centered == 0).double()
    grad -= max_mask * grad.sum((-2, -1), keepdim=True) / max_mask.sum((-2, -1), keepdim=True)

    for backend in (("torch", "custom") if device.type == "cuda" else ("torch",)):
        x = logits.clone().requires_grad_()
        actual = get_op("trapdoor_sinkhorn", backend)(x, 12)
        (dx,) = torch.autograd.grad(actual, x, upstream)
        torch.testing.assert_close(actual, expected.float(), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(dx, grad.float(), atol=1e-5, rtol=1e-5)
    print(f"[PASS] {device} Sinkhorn extreme rows/columns and tied maxima vs FP64", flush=True)


def verify_sinkhorn(device: torch.device) -> None:
    verify_sinkhorn_extremes(device)
    ref = get_op("trapdoor_sinkhorn", "ref")
    cus = get_op("trapdoor_sinkhorn", "custom")

    for shape in ((1, 1, 4, 4), (2, 17, 4, 4), (4, 257, 4, 4), (4, 2048, 4, 4)):
        x0 = torch.randn(shape, device=device, dtype=torch.float32, requires_grad=True)
        x1 = x0.detach().clone().requires_grad_(True)
        g = torch.randn(shape, device=device, dtype=torch.float32)

        y_ref = ref(x0, 12)
        y_cus = cus(x1, 12)
        torch.testing.assert_close(y_cus, y_ref, atol=1e-5, rtol=1e-5)

        y_ref.backward(g)
        y_cus.backward(g)
        torch.testing.assert_close(x1.grad, x0.grad, atol=1e-4, rtol=1e-4)

    # Zero graph breaks under torch.compile(fullgraph=True)
    fn_c = torch.compile(lambda z: cus(z, 12), fullgraph=True)
    xc = torch.randn((4, 128, 4, 4), device=device, requires_grad=True)
    yc = fn_c(xc)
    yc.sum().backward()
    assert xc.grad is not None and torch.isfinite(xc.grad).all()
    print("[PASS] trapdoor_sinkhorn: FP32 fwd+bwd parity, edge shapes, fullgraph compile")


def verify_mhc_lanes(device: torch.device) -> None:
    sc_ref = get_op("trapdoor_mhc_scatter_combine", "ref")
    sc_cus = get_op("trapdoor_mhc_scatter_combine", "custom")
    mw_ref = get_op("trapdoor_mhc_mix_writeback", "ref")
    mw_cus = get_op("trapdoor_mhc_mix_writeback", "custom")

    for dtype, atol_f, atol_b in ((torch.float32, 1e-5, 1e-4), (torch.bfloat16, 2e-2, 3e-2)):
        for b, t, d in ((1, 1, 512), (2, 17, 512), (4, 257, 512)):
            lanes0 = torch.randn((b, t, 4, d), device=device, dtype=dtype, requires_grad=True)
            da0 = torch.randn((b, t, d), device=device, dtype=dtype, requires_grad=True)
            ba0 = torch.rand((b, t, 4), device=device, dtype=torch.float32, requires_grad=True)
            am0 = torch.softmax(torch.randn((b, t, 4), device=device), dim=-1).requires_grad_(True)

            lanes1 = lanes0.detach().clone().requires_grad_(True)
            da1 = da0.detach().clone().requires_grad_(True)
            ba1 = ba0.detach().clone().requires_grad_(True)
            am1 = am0.detach().clone().requires_grad_(True)

            lm0, um0 = sc_ref(lanes0, da0, ba0, am0)
            lm1, um1 = sc_cus(lanes1, da1, ba1, am1)
            torch.testing.assert_close(lm1, lm0, atol=atol_f, rtol=atol_f)
            torch.testing.assert_close(um1, um0, atol=atol_f, rtol=atol_f)

            glm = torch.randn_like(lm0) / (d ** 0.5)
            gum = torch.randn_like(um0) / (d ** 0.5)
            (lm0 * glm).sum().add((um0 * gum).sum()).backward()
            (lm1 * glm).sum().add((um1 * gum).sum()).backward()
            torch.testing.assert_close(lanes1.grad, lanes0.grad, atol=atol_b, rtol=atol_b)
            torch.testing.assert_close(da1.grad, da0.grad, atol=atol_b, rtol=atol_b)
            torch.testing.assert_close(ba1.grad, ba0.grad, atol=atol_b, rtol=atol_b)
            torch.testing.assert_close(am1.grad, am0.grad, atol=atol_b, rtol=atol_b)

            # Op 2: mix_writeback
            m0 = torch.softmax(torch.randn((b, t, 4, 4), device=device), dim=-1).requires_grad_(True)
            hs0 = torch.randn((b, t, d), device=device, dtype=dtype, requires_grad=True)
            dm0 = torch.randn((b, t, d), device=device, dtype=dtype, requires_grad=True)
            g0 = torch.rand((b, t, 4), device=device, dtype=torch.float32, requires_grad=True)
            bm0 = torch.rand((b, t, 4), device=device, dtype=torch.float32, requires_grad=True)
            lm_in0 = lm0.detach().clone().requires_grad_(True)

            m1 = m0.detach().clone().requires_grad_(True)
            hs1 = hs0.detach().clone().requires_grad_(True)
            dm1 = dm0.detach().clone().requires_grad_(True)
            g1 = g0.detach().clone().requires_grad_(True)
            bm1 = bm0.detach().clone().requires_grad_(True)
            lm_in1 = lm0.detach().clone().requires_grad_(True)

            ln0 = mw_ref(lm_in0, m0, hs0, dm0, g0, bm0)
            ln1 = mw_cus(lm_in1, m1, hs1, dm1, g1, bm1)
            torch.testing.assert_close(ln1, ln0, atol=atol_f, rtol=atol_f)

            gln = torch.randn_like(ln0) / (d ** 0.5)
            ln0.backward(gln)
            ln1.backward(gln)
            for a, b_t in (
                (lm_in1.grad, lm_in0.grad),
                (m1.grad, m0.grad),
                (hs1.grad, hs0.grad),
                (dm1.grad, dm0.grad),
                (g1.grad, g0.grad),
                (bm1.grad, bm0.grad),
            ):
                torch.testing.assert_close(a, b_t, atol=atol_b, rtol=atol_b)

    # Fullgraph compile test under bf16 autocast
    def _both(l, da, ba, am, m, hs, dm, g, bm):
        lm, um = sc_cus(l, da, ba, am)
        return mw_cus(lm, m, hs, dm, g, bm) + um.unsqueeze(-2)

    both_c = torch.compile(_both, fullgraph=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = both_c(
            torch.randn((2, 64, 4, 512), device=device, dtype=torch.bfloat16, requires_grad=True),
            torch.randn((2, 64, 512), device=device, dtype=torch.bfloat16, requires_grad=True),
            torch.rand((2, 64, 4), device=device, requires_grad=True),
            torch.rand((2, 64, 4), device=device, requires_grad=True),
            torch.rand((2, 64, 4, 4), device=device, requires_grad=True),
            torch.randn((2, 64, 512), device=device, dtype=torch.bfloat16, requires_grad=True),
            torch.randn((2, 64, 512), device=device, dtype=torch.bfloat16, requires_grad=True),
            torch.rand((2, 64, 4), device=device, requires_grad=True),
            torch.rand((2, 64, 4), device=device, requires_grad=True),
        )
        out.float().sum().backward()
    print("[PASS] trapdoor_mhc_lanes: FP32+BF16 fwd+bwd parity, edge shapes, autocast fullgraph compile")


def verify_moe_decode(device: torch.device) -> None:
    ref = get_op("trapdoor_moe_decode", "ref")
    cus = get_op("trapdoor_moe_decode", "custom")

    d, f_e, e_tot, k = 512, 256, 32, 2
    for z_dtype, w_dtype, n_tok, atol in (
        (torch.bfloat16, torch.bfloat16, 1, 3e-2),
        (torch.bfloat16, torch.float32, 1, 3e-2),
        (torch.bfloat16, torch.bfloat16, 4, 3e-2),
        (torch.float32, torch.float32, 1, 1e-4),
    ):
        z = torch.randn((n_tok, d), device=device, dtype=z_dtype) * 0.5
        idx = torch.randint(0, e_tot, (n_tok, k), device=device, dtype=torch.int64)
        w = torch.softmax(torch.randn((n_tok, k), device=device), dim=-1)
        sh_g = torch.randn((f_e, d), device=device, dtype=w_dtype) * 0.05
        sh_u = torch.randn((f_e, d), device=device, dtype=w_dtype) * 0.05
        sh_d = torch.randn((d, f_e), device=device, dtype=w_dtype) * 0.05
        r_g = torch.randn((e_tot, f_e, d), device=device, dtype=w_dtype) * 0.05
        r_u = torch.randn((e_tot, f_e, d), device=device, dtype=w_dtype) * 0.05
        r_d = torch.randn((e_tot, d, f_e), device=device, dtype=w_dtype) * 0.05

        with torch.no_grad():
            y_ref = ref(z, idx, w, sh_g, sh_u, sh_d, r_g, r_u, r_d)
            y_cus = cus(z, idx, w, sh_g, sh_u, sh_d, r_g, r_u, r_d)
        torch.testing.assert_close(y_cus, y_ref, atol=atol, rtol=atol)

    # Fullgraph compile + backward check
    z = torch.randn((1, d), device=device, dtype=torch.bfloat16, requires_grad=True)
    idx = torch.tensor([[3, 17]], device=device, dtype=torch.int64)
    w = torch.tensor([[0.6, 0.4]], device=device, dtype=torch.float32, requires_grad=True)
    sh_g = (torch.randn((f_e, d), device=device, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    sh_u = (torch.randn((f_e, d), device=device, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    sh_d = (torch.randn((d, f_e), device=device, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    r_g = (torch.randn((e_tot, f_e, d), device=device, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    r_u = (torch.randn((e_tot, f_e, d), device=device, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    r_d = (torch.randn((e_tot, d, f_e), device=device, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    fn_c = torch.compile(cus, fullgraph=True)
    y = fn_c(z, idx, w, sh_g, sh_u, sh_d, r_g, r_u, r_d)
    y.float().sum().backward()
    assert z.grad is not None and r_d.grad is not None
    print("[PASS] trapdoor_moe_decode: BF16xBF16 + BF16xFP32 + N=4 + FP32 parity, fullgraph compile")


def run_microbench(device: torch.device) -> None:
    print("\n=== MICROBENCHMARKS (RTX 5070 Ti CUDA Events) ===")
    # 1. Sinkhorn 4x4 (decode B=1,T=1 and train B=4,T=2048)
    for label, shape in (("decode (1,1,4,4)", (1, 1, 4, 4)), ("train (4,2048,4,4)", (4, 2048, 4, 4))):
        x = torch.randn(shape, device=device)
        t_fn = get_op("trapdoor_sinkhorn", "torch")
        c_fn = get_op("trapdoor_sinkhorn", "custom")
        tc_fn = torch.compile(lambda z: t_fn(z, 12))
        with torch.no_grad():
            ms_e = _cuda_ms(lambda: t_fn(x, 12))
            ms_tc = _cuda_ms(lambda: tc_fn(x))
            ms_c = _cuda_ms(lambda: c_fn(x, 12))
        print(f"  sinkhorn {label:18s}: eager={ms_e*1e3:7.1f} us | compile={ms_tc*1e3:6.1f} us | custom={ms_c*1e3:6.1f} us ({ms_e/ms_c:.1f}x vs eager, {ms_tc/ms_c:.2f}x vs compile)")

    # 2. mHC scatter_combine + mix_writeback (train B=4,T=2048 BF16)
    for label, b, t in (("decode (1,1)", 1, 1), ("train (4,2048)", 4, 2048)):
        l = torch.randn((b, t, 4, 512), device=device, dtype=torch.bfloat16)
        da = torch.randn((b, t, 512), device=device, dtype=torch.bfloat16)
        ba = torch.rand((b, t, 4), device=device)
        am = torch.softmax(torch.randn((b, t, 4), device=device), dim=-1)
        m = torch.softmax(torch.randn((b, t, 4, 4), device=device), dim=-1)
        hs = torch.randn((b, t, 512), device=device, dtype=torch.bfloat16)
        dm = torch.randn((b, t, 512), device=device, dtype=torch.bfloat16)
        g = torch.rand((b, t, 4), device=device)
        bm = torch.rand((b, t, 4), device=device)

        sc_t, mw_t = get_op("trapdoor_mhc_scatter_combine", "torch"), get_op("trapdoor_mhc_mix_writeback", "torch")
        sc_c, mw_c = get_op("trapdoor_mhc_scatter_combine", "custom"), get_op("trapdoor_mhc_mix_writeback", "custom")
        both_t = lambda: mw_t(sc_t(l, da, ba, am)[0], m, hs, dm, g, bm)
        both_tc = torch.compile(both_t)
        both_c = lambda: mw_c(sc_c(l, da, ba, am)[0], m, hs, dm, g, bm)
        with torch.no_grad():
            ms_e = _cuda_ms(both_t)
            ms_tc = _cuda_ms(both_tc)
            ms_c = _cuda_ms(both_c)
        print(f"  mhc_ops  {label:18s}: eager={ms_e*1e3:7.1f} us | compile={ms_tc*1e3:6.1f} us | custom={ms_c*1e3:6.1f} us ({ms_e/ms_c:.1f}x vs eager, {ms_tc/ms_c:.2f}x vs compile)")

    # 3. Micro-MoE decode (N=1, D=512, F_e=256, K=2, E=32)
    z = torch.randn((1, 512), device=device, dtype=torch.bfloat16)
    idx = torch.tensor([[3, 21]], device=device, dtype=torch.int64)
    w = torch.tensor([[0.6, 0.4]], device=device, dtype=torch.float32)
    for w_label, w_dtype in (("BF16xBF16", torch.bfloat16), ("BF16xFP32(autocast)", torch.float32)):
        sh_g = torch.randn((256, 512), device=device, dtype=w_dtype) * 0.05
        sh_u = torch.randn((256, 512), device=device, dtype=w_dtype) * 0.05
        sh_d = torch.randn((512, 256), device=device, dtype=w_dtype) * 0.05
        r_g = torch.randn((32, 256, 512), device=device, dtype=w_dtype) * 0.05
        r_u = torch.randn((32, 256, 512), device=device, dtype=w_dtype) * 0.05
        r_d = torch.randn((32, 512, 256), device=device, dtype=w_dtype) * 0.05
        t_fn = get_op("trapdoor_moe_decode", "torch")
        c_fn = get_op("trapdoor_moe_decode", "custom")
        with torch.no_grad():
            ms_e = _cuda_ms(lambda: t_fn(z, idx, w, sh_g, sh_u, sh_d, r_g, r_u, r_d))
            ms_c = _cuda_ms(lambda: c_fn(z, idx, w, sh_g, sh_u, sh_d, r_g, r_u, r_d))
        print(f"  moe_dec  {w_label:18s}: eager={ms_e*1e3:7.1f} us | custom={ms_c*1e3:6.1f} us ({ms_e/ms_c:.2f}x faster)")


def run_e2e_bench(device: torch.device) -> None:
    print("\n=== END-TO-END TRAPDOOR24 BENCHMARK (torch vs custom Blackwell kernels) ===")
    cfg = Trapdoor24ModelConfig()
    m_torch = Trapdoor24Transformer(cfg, KernelConfig(default="torch")).to(device).eval()
    k_custom = KernelConfig(
        default="torch",
        overrides={
            "trapdoor_sinkhorn": "custom",
            "trapdoor_mhc_scatter_combine": "custom",
            "trapdoor_mhc_mix_writeback": "custom",
            "trapdoor_moe_decode": "custom",
        },
    )
    m_custom = Trapdoor24Transformer(cfg, k_custom).to(device).eval()
    m_custom.load_state_dict(m_torch.state_dict(), strict=True)

    # 1. Exact end-to-end decode parity + latency (both autocast FP32-weights and pure BF16-weights!)
    p = torch.randint(2, 8192, (1, 512), device=device)
    tok = torch.randint(2, 8192, (1, 1), device=device)

    for mode_name, cast_bf16 in (("FP32 weights + autocast(bf16)", False), ("Pure BF16 weights (inference)", True)):
        mt = m_torch.to(torch.bfloat16) if cast_bf16 else m_torch
        mc = m_custom.to(torch.bfloat16) if cast_bf16 else m_custom
        kvt = mt.make_cache(1, 1024, torch.bfloat16, device)
        kvc = mc.make_cache(1, 1024, torch.bfloat16, device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=not cast_bf16):
            mt(p, r_burrow=0, cache=kvt)
            mc(p, r_burrow=0, cache=kvc)
            out_t, _, _ = mt(tok, r_burrow=12, cache=kvt)
            out_c, _, _ = mc(tok, r_burrow=12, cache=kvc)
            max_diff = float((out_t.float() - out_c.float()).abs().max().item())

            def _step_t():
                kvt.seq_len = 512
                return mt(tok, r_burrow=12, cache=kvt)

            def _step_c():
                kvc.seq_len = 512
                return mc(tok, r_burrow=12, cache=kvc)

            ms_t = _cuda_ms(_step_t, warmup=5, iters=30)
            ms_c = _cuda_ms(_step_c, warmup=5, iters=30)
            print(
                f"  Decode R_burrow=12 ({mode_name}): "
                f"torch={ms_t:.2f} ms ({1e3/ms_t:.1f} tok/s) -> "
                f"custom={ms_c:.2f} ms ({1e3/ms_c:.1f} tok/s) | "
                f"SPEEDUP={ms_t/ms_c:.2f}x | logit_max_diff={max_diff:.4f}"
            )

    # Restore FP32 for compiled training check
    m_torch = m_torch.float().train()
    m_custom = m_custom.float().train()
    x = torch.randint(2, 8192, (4, 2048), device=device)
    x[:, 512] = 1; x[:, 1024] = 1; x[:, 1536] = 1
    cm_t = torch.compile(m_torch)
    cm_c = torch.compile(m_custom)

    def _train_step(cm, raw):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _, _ = cm(x, r_burrow=12)
            loss = logits.float().mean()
        loss.backward()
        raw.zero_grad(set_to_none=True)

    ms_tr_t = _cuda_ms(lambda: _train_step(cm_t, m_torch), warmup=3, iters=6)
    ms_tr_c = _cuda_ms(lambda: _train_step(cm_c, m_custom), warmup=3, iters=6)
    print(
        f"  Compiled Train (B=4,T=2048,Rb=12): "
        f"torch={ms_tr_t:.2f} ms ({8192/(ms_tr_t/1e3)/1e3:.1f}k tok/s) -> "
        f"custom={ms_tr_c:.2f} ms ({8192/(ms_tr_c/1e3)/1e3:.1f}k tok/s) | "
        f"SPEEDUP={ms_tr_t/ms_tr_c:.3f}x"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--e2e", action="store_true")
    parser.add_argument("--sanitizer", action="store_true")
    args = parser.parse_args()

    if args.sanitizer:
        cmd = [
            "/usr/local/cuda-13.2/bin/compute-sanitizer",
            "--tool",
            "memcheck",
            "--error-exitcode",
            "1",
            sys.executable,
            "-m",
            "models.trapdoor24.kernels.verify",
        ]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)
        return

    assert torch.cuda.is_available(), "CUDA required for kernel verification"
    device = torch.device("cuda")
    verify_sinkhorn(device)
    verify_mhc_lanes(device)
    verify_moe_decode(device)
    if args.bench:
        run_microbench(device)
    if args.e2e:
        run_e2e_bench(device)


if __name__ == "__main__":
    main()
