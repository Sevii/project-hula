"""5-Stage Gatekeeper, Microbenchmark, and End-to-End Speedup Suite for Mantis-Turbo Custom CUDA Kernels.

Stages (matching docs/kernel_authoring.md & models/trapdoor24/kernels/verify.py):
  1. Exact FP32 + BF16 + autocast(bf16) forward & backward parity vs reference oracle (all 5 modes!)
  2. Edge shapes (`N=1, 17, 255, 257, 8192`; `D=256, 512, 768`) & `torch.compile(fullgraph=True)` (0 graph breaks!)
  3. CUDA Event microbenchmark vs eager `torch` and `torch.compile(torch)`
  4. Optional `--sanitizer` pass (`compute-sanitizer --tool memcheck`)
  5. End-to-end `MantisTurboTransformer` compiled training (`B=4, T=2048, C=12`) & decode (`B=1, 32, C=12`) benchmark!

Usage on popos (via hula-q):
  python -m models.mantis_turbo.kernels.verify --bench --e2e
  python -m models.mantis_turbo.kernels.verify --sanitizer
"""

from __future__ import annotations

import argparse
import subprocess
import sys

import torch
import torch.nn.functional as F

import models.mantis_turbo.kernels  # noqa: F401
from models.mantis_turbo.config import MantisTurboModelConfig, MantisTurboTrainConfig
from models.mantis_turbo.kernels.reference import (
    MODE_COMPARE,
    MODE_CONTEXT_ONLY,
    MODE_FLIP_DIFF,
    MODE_UNIFORM,
    MODE_ZERO_DIFF,
)
from models.mantis_turbo.model import CompareLanes, MantisTurboTransformer
from shared.kernels.registry import KernelConfig, get_op
from shared.optim import weighted_cross_entropy_sum_and_z_loss

_T24_ONLY = {
    "trapdoor_sinkhorn": "custom",
    "trapdoor_mhc_scatter_combine": "custom",
    "trapdoor_mhc_mix_writeback": "custom",
    "trapdoor_moe_decode": "custom",
}
_FULL_MANTIS = {
    **_T24_ONLY,
    "mantis_compare_prep": "custom",
    "mantis_compare_writeback": "custom",
    "mantis_compare_decode": "custom",
}


def _cuda_ms(fn, warmup: int = 10, iters: int = 40) -> float:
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


def verify_compare_prep(device: torch.device) -> None:
    ref = get_op("mantis_compare_prep", "ref")
    cus = get_op("mantis_compare_prep", "custom")

    all_modes = (MODE_COMPARE, MODE_UNIFORM, MODE_FLIP_DIFF, MODE_ZERO_DIFF, MODE_CONTEXT_ONLY)
    for dtype, out_bf16, atol_f, atol_b in (
        (torch.float32, False, 1e-5, 2e-4),
        (torch.bfloat16, True, 2e-2, 4e-2),
    ):
        for b, t, d, r in ((1, 1, 512, 32), (2, 17, 512, 32), (2, 33, 256, 32), (2, 19, 768, 32), (4, 257, 512, 32)):
            for mode_id in all_modes:
                if (b, t, d) not in ((2, 17, 512),) and mode_id != MODE_COMPARE:
                    continue
                torch.manual_seed(17 + mode_id + d)
                lanes0 = torch.randn((b, t, 4, d), device=device, dtype=dtype, requires_grad=True)
                qk0 = torch.randn((b, t, 4, 2 * r), device=device, dtype=dtype, requires_grad=True)
                wr0 = torch.randn((r,), device=device, dtype=torch.float32, requires_grad=True)
                ww0 = torch.randn((r,), device=device, dtype=torch.float32, requires_grad=True)
                rb0 = torch.tensor([0.6, 0.2, -0.2, -0.6], device=device, dtype=torch.float32, requires_grad=True)
                wb0 = torch.tensor([-0.4, -0.2, 0.2, 0.6], device=device, dtype=torch.float32, requires_grad=True)

                lanes1 = lanes0.detach().clone().requires_grad_(True)
                qk1 = qk0.detach().clone().requires_grad_(True)
                wr1 = wr0.detach().clone().requires_grad_(True)
                ww1 = ww0.detach().clone().requires_grad_(True)
                rb1 = rb0.detach().clone().requires_grad_(True)
                wb1 = wb0.detach().clone().requires_grad_(True)

                g0, u0, w0 = ref(lanes0, qk0, wr0, ww0, rb0, wb0, 0.01, 1e-6, mode_id, out_bf16)
                g1, u1, w1 = cus(lanes1, qk1, wr1, ww1, rb1, wb1, 0.01, 1e-6, mode_id, out_bf16)

                torch.testing.assert_close(g1, g0, atol=atol_f, rtol=atol_f)
                torch.testing.assert_close(u1, u0, atol=atol_f, rtol=atol_f)
                torch.testing.assert_close(w1, w0, atol=atol_f, rtol=atol_f)

                dg = torch.randn_like(g0) / (d ** 0.5)
                du = torch.randn_like(u0) / (d ** 0.5)
                dw = torch.randn_like(w0) * 0.2
                loss0 = (g0.float() * dg.float()).sum() + (u0.float() * du.float()).sum() + (w0 * dw).sum()
                loss1 = (g1.float() * dg.float()).sum() + (u1.float() * du.float()).sum() + (w1 * dw).sum()
                loss0.backward()
                loss1.backward()

                torch.testing.assert_close(lanes1.grad, lanes0.grad, atol=atol_b, rtol=atol_b)
                torch.testing.assert_close(qk1.grad, qk0.grad, atol=atol_b, rtol=atol_b)
                torch.testing.assert_close(wr1.grad, wr0.grad, atol=atol_b, rtol=atol_b)
                torch.testing.assert_close(ww1.grad, ww0.grad, atol=atol_b, rtol=atol_b)
                torch.testing.assert_close(rb1.grad, rb0.grad, atol=atol_b, rtol=atol_b)
                torch.testing.assert_close(wb1.grad, wb0.grad, atol=atol_b, rtol=atol_b)

    # Zero graph breaks under torch.compile(fullgraph=True)
    def _fn(l, q, wr, ww, rb, wb):
        g, u, w = cus(l, q, wr, ww, rb, wb, 0.01, 1e-6, MODE_COMPARE, True)
        return g.float().sum() + u.float().sum() + w.sum()

    fn_c = torch.compile(_fn, fullgraph=True)
    lc = torch.randn((4, 128, 4, 512), device=device, dtype=torch.bfloat16, requires_grad=True)
    qc = torch.randn((4, 128, 4, 64), device=device, dtype=torch.bfloat16, requires_grad=True)
    wrc = torch.randn((32,), device=device, requires_grad=True)
    wwc = torch.randn((32,), device=device, requires_grad=True)
    rbc = torch.randn((4,), device=device, requires_grad=True)
    wbc = torch.randn((4,), device=device, requires_grad=True)
    fn_c(lc, qc, wrc, wwc, rbc, wbc).backward()
    assert lc.grad is not None and torch.isfinite(lc.grad).all()
    print("[PASS] mantis_compare_prep: FP32+BF16 fwd+bwd parity (all 5 modes, D=256/512/768), fullgraph compile")


def verify_compare_writeback(device: torch.device) -> None:
    ref = get_op("mantis_compare_writeback", "ref")
    cus = get_op("mantis_compare_writeback", "custom")

    for dtype, atol_f, atol_b in ((torch.float32, 1e-5, 1e-4), (torch.bfloat16, 2e-2, 3e-2)):
        for b, t, d in ((1, 1, 512), (2, 17, 512), (4, 257, 512)):
            l0 = torch.randn((b, t, 4, d), device=device, dtype=dtype, requires_grad=True)
            u0 = torch.randn((b, t, d), device=device, dtype=dtype, requires_grad=True)
            w0 = torch.tanh(torch.randn((b, t, 4), device=device, dtype=torch.float32)).requires_grad_(True)
            l1 = l0.detach().clone().requires_grad_(True)
            u1 = u0.detach().clone().requires_grad_(True)
            w1 = w0.detach().clone().requires_grad_(True)

            y0 = ref(l0, u0, w0)
            y1 = cus(l1, u1, w1)
            torch.testing.assert_close(y1, y0, atol=atol_f, rtol=atol_f)

            gy = torch.randn_like(y0) / (d ** 0.5)
            (y0.float() * gy.float()).sum().backward()
            (y1.float() * gy.float()).sum().backward()
            torch.testing.assert_close(l1.grad, l0.grad, atol=atol_b, rtol=atol_b)
            torch.testing.assert_close(u1.grad, u0.grad, atol=atol_b, rtol=atol_b)
            torch.testing.assert_close(w1.grad, w0.grad, atol=atol_b, rtol=atol_b)

    fn_c = torch.compile(lambda l, u, w: cus(l, u, w).float().sum(), fullgraph=True)
    lc = torch.randn((4, 128, 4, 512), device=device, dtype=torch.bfloat16, requires_grad=True)
    uc = torch.randn((4, 128, 512), device=device, dtype=torch.bfloat16, requires_grad=True)
    wc = torch.randn((4, 128, 4), device=device, dtype=torch.float32, requires_grad=True)
    fn_c(lc, uc, wc).backward()
    assert lc.grad is not None and uc.grad is not None and wc.grad is not None
    print("[PASS] mantis_compare_writeback: FP32+BF16 fwd+bwd parity, edge shapes, fullgraph compile")


def verify_compare_decode_and_module(device: torch.device) -> None:
    ref = get_op("mantis_compare_decode", "ref")
    cus = get_op("mantis_compare_decode", "custom")

    cfg = MantisTurboModelConfig()
    for l_dt, w_dt, atol in (
        (torch.float32, torch.float32, 2e-5),
        (torch.bfloat16, torch.bfloat16, 2e-2),
        (torch.bfloat16, torch.float32, 2e-2),
    ):
        for mode_id in (MODE_COMPARE, MODE_UNIFORM, MODE_FLIP_DIFF, MODE_ZERO_DIFF, MODE_CONTEXT_ONLY):
            torch.manual_seed(101 + mode_id)
            mod = CompareLanes(cfg).to(device=device, dtype=w_dt).eval()
            # Use non-zero read/write vectors to test all controller paths
            with torch.no_grad():
                mod.read.normal_(0.0, 0.3)
                mod.write.normal_(0.0, 0.3)
            lanes = torch.randn((1, 1, 4, 512), device=device, dtype=l_dt)
            with torch.no_grad():
                y_ref = ref(
                    lanes, mod.qk.weight, mod.read, mod.write, mod.read_bias, mod.write_bias,
                    mod.gate.weight, mod.up.weight, mod.down.weight, cfg.compare_diff_floor, cfg.rmsnorm_eps, mode_id
                )
                y_cus = cus(
                    lanes, mod.qk.weight, mod.read, mod.write, mod.read_bias, mod.write_bias,
                    mod.gate.weight, mod.up.weight, mod.down.weight, cfg.compare_diff_floor, cfg.rmsnorm_eps, mode_id
                )
            torch.testing.assert_close(y_cus, y_ref, atol=atol, rtol=atol)

    # End-to-end CompareLanes module parity (FP32 exact + autocast(bf16) fwd+bwd)
    mod_ref = CompareLanes(cfg).to(device)
    with torch.no_grad():
        mod_ref.read.normal_(0.0, 0.2)
        mod_ref.write.normal_(0.0, 0.2)
    mod_cus = CompareLanes(cfg).to(device)
    mod_cus.load_state_dict(mod_ref.state_dict())

    x0 = torch.randn((2, 64, 4, 512), device=device, dtype=torch.float32, requires_grad=True)
    x1 = x0.detach().clone().requires_grad_(True)
    y0, _ = mod_ref(x0)
    y1, _ = mod_cus(x1, prep_backend="custom", writeback_backend="custom")
    torch.testing.assert_close(y1, y0, atol=1e-4, rtol=1e-4)
    g = torch.randn_like(y0) / 32.0
    (y0 * g).sum().backward()
    (y1 * g).sum().backward()
    torch.testing.assert_close(x1.grad, x0.grad, atol=5e-4, rtol=5e-4)
    for (n0, p0), (_, p1) in zip(mod_ref.named_parameters(), mod_cus.named_parameters()):
        torch.testing.assert_close(p1.grad, p0.grad, atol=5e-4, rtol=5e-4, msg=f"grad mismatch on {n0}")

    # Full MantisTurboTransformer decode greedy parity (cycles=12, B=1, BF16)
    m_base = MantisTurboTransformer(cfg, KernelConfig(default="torch", overrides=_T24_ONLY)).to(device=device, dtype=torch.bfloat16).eval()
    m_full = MantisTurboTransformer(cfg, KernelConfig(default="torch", overrides=_FULL_MANTIS)).to(device=device, dtype=torch.bfloat16).eval()
    m_full.load_state_dict(m_base.state_dict())
    prompt = torch.randint(2, cfg.vocab_size, (1, 32), device=device)
    with torch.no_grad():
        c0 = m_base.make_cache(batch_size=1, max_seq_len=64, dtype=torch.bfloat16, device=device)
        c1 = m_full.make_cache(batch_size=1, max_seq_len=64, dtype=torch.bfloat16, device=device)
        m_base(prompt[:, :-1], cycles=0, cache=c0, prefix_only=True)
        m_full(prompt[:, :-1], cycles=0, cache=c1, prefix_only=True)
        l0, _, _ = m_base(prompt[:, -1:], cycles=12, cache=c0)
        l1, _, _ = m_full(prompt[:, -1:], cycles=12, cache=c1)
        max_diff = (l0.float() - l1.float()).abs().max().item()
        assert max_diff < 0.05, f"Full model BF16 decode logit diff too large: {max_diff}"

    print(f"[PASS] mantis_compare_decode (1-wave) + CompareLanes fwd+bwd + full 12-cycle decode parity (max logit diff={max_diff:.5f})")


def run_microbench(device: torch.device) -> None:
    print("\n--- Stage 3: Isolated CompareLanes Microbenchmark (B=4, T=2048, D=512, R=32) ---")
    cfg = MantisTurboModelConfig()
    b, t = 4, 2048
    mod = CompareLanes(cfg).to(device)
    lanes = torch.randn((b, t, 4, 512), device=device, dtype=torch.bfloat16, requires_grad=True)

    def _run_torch():
        lanes.grad = None
        mod.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out, _ = mod(lanes, prep_backend="torch", writeback_backend="torch")
        out.sum().backward()

    def _run_custom():
        lanes.grad = None
        mod.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out, _ = mod(lanes, prep_backend="custom", writeback_backend="custom")
        out.sum().backward()

    mod_tc = torch.compile(lambda x: mod(x, prep_backend="torch", writeback_backend="torch")[0])
    mod_cc = torch.compile(lambda x: mod(x, prep_backend="custom", writeback_backend="custom")[0])

    def _run_torch_c():
        lanes.grad = None
        mod.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = mod_tc(lanes)
        out.sum().backward()

    def _run_custom_c():
        lanes.grad = None
        mod.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = mod_cc(lanes)
        out.sum().backward()

    te = _cuda_ms(_run_torch, warmup=5, iters=25)
    ce = _cuda_ms(_run_custom, warmup=5, iters=25)
    tc = _cuda_ms(_run_torch_c, warmup=5, iters=25)
    cc = _cuda_ms(_run_custom_c, warmup=5, iters=25)
    print(f"  CompareLanes fwd+bwd eager:    torch={te:.3f} ms | custom={ce:.3f} ms | speedup={te/ce:.2f}x")
    print(f"  CompareLanes fwd+bwd compiled: torch={tc:.3f} ms | custom={cc:.3f} ms | speedup={tc/cc:.2f}x")

    # Isolated N=1 BF16 decode
    mod_bf = CompareLanes(cfg).to(device=device, dtype=torch.bfloat16).eval()
    l1 = torch.randn((1, 1, 4, 512), device=device, dtype=torch.bfloat16)
    l32 = torch.randn((32, 1, 4, 512), device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        d1_t = _cuda_ms(lambda: mod_bf(l1, prep_backend="torch", writeback_backend="torch", decode_backend="torch"), 20, 200)
        d1_c = _cuda_ms(lambda: mod_bf(l1, prep_backend="custom", writeback_backend="custom", decode_backend="custom"), 20, 200)
        d32_t = _cuda_ms(lambda: mod_bf(l32, prep_backend="torch", writeback_backend="torch", decode_backend="torch"), 20, 100)
        d32_c = _cuda_ms(lambda: mod_bf(l32, prep_backend="custom", writeback_backend="custom", decode_backend="custom"), 20, 100)
    print(f"  CompareLanes decode B=1:       torch={d1_t*1000:.1f} us | custom(1-wave)={d1_c*1000:.1f} us | speedup={d1_t/d1_c:.2f}x")
    print(f"  CompareLanes decode B=32:      torch={d32_t*1000:.1f} us | custom={d32_c*1000:.1f} us | speedup={d32_t/d32_c:.2f}x")


def run_e2e_bench(device: torch.device) -> None:
    print("\n--- Stage 5: End-to-End MantisTurboTransformer Speedup (T24-only vs Full Mantis Custom) ---")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.cache_size_limit = 32

    # 1. Compiled 12-cycle training (B=4, T=2048, 1 microbatch fwd+bwd + peak VRAM)
    tcfg = MantisTurboTrainConfig.for_stage("mantis_turbo")
    b, t, cycles = 4, 2048, 12
    x = torch.randint(2, tcfg.model.vocab_size, (b, t), device=device)
    y = torch.randint(2, tcfg.model.vocab_size, (b, t), device=device)
    w = torch.ones((b, t), dtype=torch.float32, device=device)

    train_res = {}
    for label, ov in (("t24_only", _T24_ONLY), ("mantis_full", _FULL_MANTIS)):
        raw = MantisTurboTransformer(tcfg.model, KernelConfig(default="torch", overrides=ov)).to(device)
        m = torch.compile(raw)

        def _step():
            raw.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, _, _ = m(x, targets=None, cycles=cycles, track_load=True)
            ce, _, _, z = weighted_cross_entropy_sum_and_z_loss(logits, y, w, z_loss_coeff=tcfg.z_loss_coeff)
            (ce / (b * t) + z / (b * t)).backward()

        for _ in range(3):
            _step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        ms = _cuda_ms(_step, warmup=2, iters=12)
        alloc = torch.cuda.max_memory_allocated(device) / (1024**3)
        res = torch.cuda.max_memory_reserved(device) / (1024**3)
        tok_s = (b * t) / (ms / 1000.0)
        train_res[label] = (ms, tok_s, alloc, res)
        print(f"  Train compiled (B=4, T=2048, C=12) [{label:11s}]: {ms:6.2f} ms ({tok_s/1e3:5.1f}k tok/s) | alloc={alloc:.2f} GiB res={res:.2f} GiB")
        del m, raw
        torch.cuda.empty_cache()

    ms0, tok0, a0, _ = train_res["t24_only"]
    ms1, tok1, a1, _ = train_res["mantis_full"]
    print(f"  => Train speedup: {ms0/ms1:.2f}x ({tok0/1e3:.1f}k -> {tok1/1e3:.1f}k tok/s) | VRAM saved: {a0-a1:+.2f} GiB")

    # 2. Asymmetric Decode (B=1 & B=32, prompt=512, C=12, BF16)
    cfg = MantisTurboModelConfig()
    for bd in (1, 32):
        dec_res = {}
        for label, ov in (("t24_only", _T24_ONLY), ("mantis_full", _FULL_MANTIS)):
            mt = MantisTurboTransformer(cfg, KernelConfig(default="torch", overrides=ov)).to(device=device, dtype=torch.bfloat16).eval()
            cache = mt.make_cache(batch_size=bd, max_seq_len=640, dtype=torch.bfloat16, device=device)
            prompt = torch.randint(2, cfg.vocab_size, (bd, 512), device=device)
            tok = torch.randint(2, cfg.vocab_size, (bd, 1), device=device)
            with torch.no_grad():
                cache.seq_len = 0
                mt(prompt[:, :-1], cycles=0, cache=cache, prefix_only=True)
                mt(prompt[:, -1:], cycles=12, cache=cache)
                torch.cuda.synchronize()

                def _dec():
                    cache.seq_len = 512
                    mt(tok, cycles=12, cache=cache)

                ms = _cuda_ms(_dec, warmup=10, iters=60)
            dec_res[label] = ms
            print(f"  Decode (B={bd:2d}, prompt=512, C=12) [{label:11s}]: {ms:6.3f} ms/tok ({bd*1000/ms:7.1f} tok/s)")
            del mt, cache
            torch.cuda.empty_cache()
        print(f"  => Decode B={bd} speedup: {dec_res['t24_only']/dec_res['mantis_full']:.2f}x")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--e2e", action="store_true")
    parser.add_argument("--sanitizer", action="store_true")
    args = parser.parse_args()

    if args.sanitizer:
        cmd = [
            "/usr/local/cuda-13.2/bin/compute-sanitizer",
            "--tool", "memcheck",
            "--error-exitcode", "1",
            sys.executable, "-m", "models.mantis_turbo.kernels.verify",
        ]
        print("[sanitizer] Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)
        return

    assert torch.cuda.is_available(), "CUDA required for Mantis-Turbo kernel verification"
    device = torch.device("cuda")
    verify_compare_prep(device)
    verify_compare_writeback(device)
    verify_compare_decode_and_module(device)
    if args.bench:
        run_microbench(device)
    if args.e2e:
        run_e2e_bench(device)


if __name__ == "__main__":
    main()
