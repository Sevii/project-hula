"""Automated 5-Stage Kernel Gatekeeper for Shrew-16M (`micro_moe_decode`).

Usage on popos:
  uv run python -m models.shrew16.kernels.verify --backend custom
  uv run python -m models.shrew16.kernels.verify --backend custom --sanitizer
  uv run python -m models.shrew16.kernels.verify --backend custom --bench --profile
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time

import torch

import models.shrew16.kernels  # noqa: F401
from models.shrew16.config import Shrew16ModelConfig
from models.shrew16.model import Shrew16Transformer
from shared.kernels.registry import KernelConfig, get_op


def verify_micro_moe_decode(backend: str, device: str) -> None:
    ref_fn = get_op("micro_moe_decode", "ref")
    cand_fn = get_op("micro_moe_decode", backend)  # type: ignore[arg-type]

    # Production Shrew-16M shape + small/non-multiple-of-8 edge shapes
    cases = (
        (1, 384, 256, 16, 2),
        (2, 384, 256, 16, 2),
        (4, 384, 256, 16, 2),
        (1, 64, 32, 8, 2),
        (3, 66, 34, 6, 2),  # exercises scalar non-multiple-of-8 fallback
        (1, 128, 64, 4, 1),
    )

    for n, d, f_e, e_cnt, k in cases:
        for dtype, atol, rtol in (
            (torch.float32, 1e-4, 1e-4),
            (torch.bfloat16, 2e-2, 2e-2),
        ):
            if dtype == torch.bfloat16 and device == "cpu":
                continue
            torch.manual_seed(100 + n * 13 + d + f_e)
            z = (torch.randn(n, d, device=device, dtype=dtype) * 0.5).requires_grad_(True)
            idx = torch.randint(0, e_cnt, (n, k), device=device, dtype=torch.int64)
            w = torch.softmax(torch.randn(n, k, device=device, dtype=torch.float32), dim=-1).requires_grad_(True)
            scale = 0.08
            sh_g = (torch.randn(f_e, d, device=device, dtype=dtype) * scale).requires_grad_(True)
            sh_u = (torch.randn(f_e, d, device=device, dtype=dtype) * scale).requires_grad_(True)
            sh_d = (torch.randn(d, f_e, device=device, dtype=dtype) * scale).requires_grad_(True)
            r_g = (torch.randn(e_cnt, f_e, d, device=device, dtype=dtype) * scale).requires_grad_(True)
            r_u = (torch.randn(e_cnt, f_e, d, device=device, dtype=dtype) * scale).requires_grad_(True)
            r_d = (torch.randn(e_cnt, d, f_e, device=device, dtype=dtype) * scale).requires_grad_(True)

            clones = [t.detach().clone().requires_grad_(True) for t in (z, w, sh_g, sh_u, sh_d, r_g, r_u, r_d)]
            zr, wr, sh_gr, sh_ur, sh_dr, r_gr, r_ur, r_dr = clones
            dy = torch.randn(n, d, device=device, dtype=dtype) / (d**0.5)

            yr = ref_fn(zr, idx, wr, sh_gr, sh_ur, sh_dr, r_gr, r_ur, r_dr)
            yr.backward(dy)

            yc = cand_fn(z, idx, w, sh_g, sh_u, sh_d, r_g, r_u, r_d)
            yc.backward(dy)

            assert torch.isfinite(yc).all(), f"Non-finite output for N={n}, D={d}, F={f_e}"
            torch.testing.assert_close(yr.float(), yc.float(), atol=atol, rtol=rtol)

            g_atol = 2e-4 if dtype == torch.float32 else 2e-2
            g_rtol = 2e-4 if dtype == torch.float32 else 3e-2
            for name, gr, gc in zip(
                ("dz", "dw", "dsh_g", "dsh_u", "dsh_d", "dr_g", "dr_u", "dr_d"),
                (zr.grad, wr.grad, sh_gr.grad, sh_ur.grad, sh_dr.grad, r_gr.grad, r_ur.grad, r_dr.grad),
                (z.grad, w.grad, sh_g.grad, sh_u.grad, sh_d.grad, r_g.grad, r_u.grad, r_d.grad),
            ):
                assert gc is not None and torch.isfinite(gc).all(), f"Invalid grad {name}"
                torch.testing.assert_close(gr.float(), gc.float(), atol=g_atol, rtol=g_rtol)

    # Verify BF16 autocast with FP32 master weights + torch.compile(fullgraph=True) on CUDA
    if device == "cuda":
        torch.manual_seed(999)
        n, d, f_e, e_cnt, k = 1, 384, 256, 16, 2
        z = (torch.randn(n, d, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        idx = torch.randint(0, e_cnt, (n, k), device=device, dtype=torch.int64)
        w = torch.softmax(torch.randn(n, k, device=device, dtype=torch.float32), dim=-1).requires_grad_(True)
        sh_g = (torch.randn(f_e, d, device=device, dtype=torch.float32) * 0.08).requires_grad_(True)
        sh_u = (torch.randn(f_e, d, device=device, dtype=torch.float32) * 0.08).requires_grad_(True)
        sh_d = (torch.randn(d, f_e, device=device, dtype=torch.float32) * 0.08).requires_grad_(True)
        r_g = (torch.randn(e_cnt, f_e, d, device=device, dtype=torch.float32) * 0.08).requires_grad_(True)
        r_u = (torch.randn(e_cnt, f_e, d, device=device, dtype=torch.float32) * 0.08).requires_grad_(True)
        r_d = (torch.randn(e_cnt, d, f_e, device=device, dtype=torch.float32) * 0.08).requires_grad_(True)

        clones = [t.detach().clone().requires_grad_(True) for t in (z, w, sh_g, sh_u, sh_d, r_g, r_u, r_d)]
        zr, wr, sh_gr, sh_ur, sh_dr, r_gr, r_ur, r_dr = clones
        dy = torch.randn(n, d, device=device, dtype=torch.bfloat16) / (d**0.5)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            yr = ref_fn(zr, idx, wr, sh_gr, sh_ur, sh_dr, r_gr, r_ur, r_dr)
            yr.backward(dy)

            compiled_cand = torch.compile(cand_fn, fullgraph=True)
            yc = compiled_cand(z, idx, w, sh_g, sh_u, sh_d, r_g, r_u, r_d)
            yc.backward(dy)

        torch.testing.assert_close(yr.float(), yc.float(), atol=2e-2, rtol=2e-2)
        for name, gr, gc in zip(
            ("dz", "dw", "dsh_g", "dsh_u", "dsh_d", "dr_g", "dr_u", "dr_d"),
            (zr.grad, wr.grad, sh_gr.grad, sh_ur.grad, sh_dr.grad, r_gr.grad, r_ur.grad, r_dr.grad),
            (z.grad, w.grad, sh_g.grad, sh_u.grad, sh_d.grad, r_g.grad, r_u.grad, r_d.grad),
        ):
            assert gc is not None and torch.isfinite(gc).all(), f"Invalid autocast+compile grad {name}"
            torch.testing.assert_close(gr.float(), gc.float(), atol=2e-2, rtol=3e-2)

    print(f"[PASS] micro_moe_decode fwd+bwd parity + autocast + fullgraph compile ({backend})")


def run_sanitizer(backend: str) -> None:
    san = shutil.which("compute-sanitizer") or "/usr/local/cuda/bin/compute-sanitizer"
    if not os.path.exists(san):
        raise RuntimeError("compute-sanitizer not found")
    # Pre-compile extension before launching under compute-sanitizer
    verify_micro_moe_decode(backend, "cuda")
    cmd = [
        san,
        "--tool",
        "memcheck",
        sys.executable,
        "-m",
        "models.shrew16.kernels.verify",
        "--backend",
        backend,
        "--device",
        "cuda",
    ]
    print(f"[SANITIZER] Running: {' '.join(cmd)}")
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"compute-sanitizer failed with exit code {res.returncode}")
    print("[PASS] compute-sanitizer memcheck: 0 errors")


@torch.no_grad()
def bench_micro_moe_decode(backend: str, do_profile: bool = False) -> None:
    device = torch.device("cuda")
    torch.manual_seed(0)
    n, d, f_e, e_cnt, k = 1, 384, 256, 16, 2
    z = torch.randn(n, d, device=device, dtype=torch.bfloat16)
    idx = torch.tensor([[3, 11]], device=device, dtype=torch.int64)
    w = torch.tensor([[0.62, 0.38]], device=device, dtype=torch.float32)
    sh_g = torch.randn(f_e, d, device=device, dtype=torch.bfloat16) * 0.05
    sh_u = torch.randn(f_e, d, device=device, dtype=torch.bfloat16) * 0.05
    sh_d = torch.randn(d, f_e, device=device, dtype=torch.bfloat16) * 0.05
    r_g = torch.randn(e_cnt, f_e, d, device=device, dtype=torch.bfloat16) * 0.05
    r_u = torch.randn(e_cnt, f_e, d, device=device, dtype=torch.bfloat16) * 0.05
    r_d = torch.randn(e_cnt, d, f_e, device=device, dtype=torch.bfloat16) * 0.05

    eager_fn = get_op("micro_moe_decode", "torch")
    comp_fn = torch.compile(eager_fn, fullgraph=True)
    cand_fn = get_op("micro_moe_decode", backend)  # type: ignore[arg-type]

    # Minimum HBM bytes read: 3 experts * 3 matrices * 384 * 256 * 2 bytes = 1,769,472 bytes (1.69 MiB)
    min_bytes = (1 + k) * 3 * d * f_e * 2 + 2 * n * d * 2

    def _time_us(fn, iters: int = 1000) -> float:
        for _ in range(50):
            fn(z, idx, w, sh_g, sh_u, sh_d, r_g, r_u, r_d)
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn(z, idx, w, sh_g, sh_u, sh_d, r_g, r_u, r_d)
        e.record()
        torch.cuda.synchronize()
        return (s.elapsed_time(e) * 1000.0) / iters

    t_eager = _time_us(eager_fn)
    t_comp = _time_us(comp_fn)
    t_cand = _time_us(cand_fn)

    print(f"\n=== Microbenchmark: micro_moe_decode (N=1, D={d}, F_e={f_e}, E={e_cnt}, K={k}, BF16) ===")
    print(f"  Min weight+IO traffic: {min_bytes / 1e6:.3f} MB (HBM floor @ 896 GB/s = {min_bytes / 896e9 * 1e6:.2f} us)")
    for label, us in (("torch (eager)", t_eager), ("torch.compile", t_comp), (f"{backend} (CUDA)", t_cand)):
        gb_s = (min_bytes / (us * 1e-6)) / 1e9
        print(f"  {label:16s}: {us:7.2f} us/call | eff. BW = {gb_s:6.1f} GB/s")
    print(f"  Speedup vs eager:   {t_eager / t_cand:.2f}x")
    print(f"  Speedup vs compile: {t_comp / t_cand:.2f}x")

    if do_profile:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True,
        ) as prof:
            for _ in range(50):
                cand_fn(z, idx, w, sh_g, sh_u, sh_d, r_g, r_u, r_d)
            torch.cuda.synchronize()
        print("\n=== torch.profiler (50 calls, custom CUDA) ===")
        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=10))

    # End-to-end Shrew-16M batch-1 decode speedup (torch vs custom micro_moe_decode)
    print("\n=== End-to-End Shrew-16M Batch-1 Decode (prompt=512, gen=64, BF16, per_loop KV) ===")
    cfg = Shrew16ModelConfig(mode="shrew16")
    m_torch = Shrew16Transformer(cfg, KernelConfig(default="torch")).to(device).eval()
    m_custom = Shrew16Transformer(cfg, KernelConfig(default="torch", overrides={"micro_moe_decode": "custom"})).to(device).eval()
    m_custom.load_state_dict(m_torch.state_dict())
    prompt = torch.randint(0, cfg.vocab_size, (1, 512), device=device)

    for r in (1, 2, 4, 6, 8, 12):
        res_ms = {}
        outs = {}
        for tag, mod in (("torch", m_torch), ("custom", m_custom)):
            cache = mod.make_cache(batch_size=1, max_seq_len=cfg.max_seq_len, dtype=torch.bfloat16, device=device, n_passes=r)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, _, _ = mod(prompt, n_passes=r, cache=cache)
            torch.cuda.synchronize()
            tok = logits[:, -1:].argmax(dim=-1)
            gen = []
            t0 = time.perf_counter()
            for _ in range(64):
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits, _, _ = mod(tok, n_passes=r, cache=cache)
                tok = logits[:, -1:].argmax(dim=-1)
                gen.append(int(tok.item()))
            torch.cuda.synchronize()
            res_ms[tag] = ((time.perf_counter() - t0) * 1000.0) / 64.0
            outs[tag] = gen
        match = outs["torch"] == outs["custom"]
        print(
            f"  R={r:2d}: torch={res_ms['torch']:5.2f} ms/tok ({1000/res_ms['torch']:5.1f} tok/s) | "
            f"custom={res_ms['custom']:5.2f} ms/tok ({1000/res_ms['custom']:5.1f} tok/s) | "
            f"{res_ms['torch']/res_ms['custom']:.2f}x | exact_tok_match={match}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Shrew-16M Kernel Gatekeeper (micro_moe_decode)")
    parser.add_argument("--backend", default="custom", choices=["ref", "torch", "custom"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--sanitizer", action="store_true")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()

    if args.sanitizer:
        run_sanitizer(args.backend)
        return

    verify_micro_moe_decode(args.backend, args.device)
    if args.bench:
        bench_micro_moe_decode(args.backend, do_profile=args.profile)


if __name__ == "__main__":
    main()
