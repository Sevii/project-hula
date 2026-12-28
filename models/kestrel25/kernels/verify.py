"""5-stage Blackwell (sm_120) verification, memcheck & benchmark harness for Kestrel-25M's fused FiLM + SwiGLU kernel."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

import models.kestrel25.kernels  # noqa: F401
from models.kestrel25.config import Kestrel25ModelConfig
from models.kestrel25.kernels.custom.film_swiglu import film_swiglu_custom
from models.kestrel25.kernels.reference import (
    MODE_DISABLE,
    MODE_NORMAL,
    MODE_UNIFORM_P,
    film_swiglu_ref,
)
from models.kestrel25.model import Kestrel25Transformer
from shared.kernels.registry import KernelConfig


def verify_parity(device: torch.device) -> dict:
    torch.manual_seed(1729)
    max_fwd_fp32 = 0.0
    max_bwd_fp32 = 0.0
    max_fwd_bf16 = 0.0
    max_bwd_bf16 = 0.0

    for n in (1, 7, 32, 1024, 8192):
        for mode_id in (MODE_NORMAL, MODE_UNIFORM_P, MODE_DISABLE):
            for dt in (torch.float32, torch.bfloat16):
                gu_r = torch.randn(n, 1024, device=device, dtype=dt, requires_grad=True)
                g_r, u_r = gu_r.chunk(2, dim=-1)
                c_r = (
                    torch.tanh(torch.randn(n, 4, 8, 64, device=device, dtype=dt))
                    .detach()
                    .requires_grad_(True)
                )
                sp_r = torch.randn(
                    n, 4, device=device, dtype=torch.float32, requires_grad=True
                )
                gs_r = torch.full(
                    (8,), 0.65, device=device, dtype=torch.float32, requires_grad=True
                )
                gc_r = torch.full(
                    (8,), 0.55, device=device, dtype=torch.float32, requires_grad=True
                )

                gu_c = gu_r.detach().clone().requires_grad_(True)
                g_c, u_c = gu_c.chunk(2, dim=-1)
                c_c = c_r.detach().clone().requires_grad_(True)
                sp_c = sp_r.detach().clone().requires_grad_(True)
                gs_c = gs_r.detach().clone().requires_grad_(True)
                gc_c = gc_r.detach().clone().requires_grad_(True)

                y_r = film_swiglu_ref(g_r, u_r, c_r, sp_r, gs_r, gc_r, mode_id=mode_id)
                y_c = film_swiglu_custom(
                    g_c, u_c, c_c, sp_c, gs_c, gc_c, mode_id=mode_id
                )

                fwd_err = float((y_r.float() - y_c.float()).abs().max().item())
                grad_out = torch.randn_like(y_r)
                y_r.backward(grad_out)
                y_c.backward(grad_out)

                bwd_errs = []
                for name, ref, custom in (
                    ("gate_up", gu_r, gu_c),
                    ("codes", c_r, c_c),
                    ("prior", sp_r, sp_c),
                    ("gain_shift", gs_r, gs_c),
                    ("gain_scale", gc_r, gc_c),
                ):
                    context = f"{name} (N={n}, mode={mode_id}, dtype={dt})"
                    unused = (mode_id == MODE_DISABLE and name != "gate_up") or (
                        mode_id == MODE_UNIFORM_P and name == "prior"
                    )
                    if unused:
                        assert ref.grad is None
                        if custom.grad is not None:
                            assert not custom.grad.count_nonzero(), context
                        continue
                    assert ref.grad is not None and custom.grad is not None, context
                    # BF16 output grads can differ by a rounding unit. Keep the
                    # FP32 priors and reduced gains on tighter tolerances.
                    if ref.dtype == torch.bfloat16:
                        atol, rtol = 2e-5, 0.01
                    elif name.startswith("gain_"):
                        atol, rtol = 2e-3, 1e-5
                    else:
                        atol, rtol = 2e-5, 1e-5
                    torch.testing.assert_close(
                        custom.grad.float(),
                        ref.grad.float(),
                        atol=atol,
                        rtol=rtol,
                        msg=lambda msg, context=context: f"{context}: {msg}",
                    )
                    bwd_errs.append(
                        float((ref.grad.float() - custom.grad.float()).abs().max())
                    )
                bwd_err = max(bwd_errs)
                if dt == torch.float32:
                    max_fwd_fp32 = max(max_fwd_fp32, fwd_err)
                    max_bwd_fp32 = max(max_bwd_fp32, bwd_err)
                    assert fwd_err < 1e-4, (
                        f"FP32 fwd err {fwd_err} (N={n}, mode={mode_id})"
                    )
                    assert bwd_err < 2e-2, (
                        f"FP32 bwd err {bwd_err} (N={n}, mode={mode_id})"
                    )
                else:
                    max_fwd_bf16 = max(max_fwd_bf16, fwd_err)
                    max_bwd_bf16 = max(max_bwd_bf16, bwd_err)
                    assert fwd_err < 5e-2, (
                        f"BF16 fwd err {fwd_err} (N={n}, mode={mode_id})"
                    )

    # Fullgraph torch.compile check (zero graph breaks)
    def fn(g, u, c, sp, gs, gc):
        return film_swiglu_custom(g, u, c, sp, gs, gc)

    cfn = torch.compile(fn, fullgraph=True)
    g = torch.randn(128, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
    u = torch.randn(128, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
    c = (
        torch.tanh(torch.randn(128, 4, 8, 64, device=device, dtype=torch.bfloat16))
        .detach()
        .requires_grad_(True)
    )
    sp = torch.randn(128, 4, device=device, dtype=torch.float32, requires_grad=True)
    gs = torch.full((8,), 0.6, device=device, dtype=torch.float32, requires_grad=True)
    gc = torch.full((8,), 0.5, device=device, dtype=torch.float32, requires_grad=True)
    out = cfn(g, u, c, sp, gs, gc)
    out.float().square().mean().backward()
    assert g.grad is not None and g.grad.isfinite().all()

    # Full-model logit parity (torch vs custom at R=12)
    cfg = Kestrel25ModelConfig()
    m_ref = Kestrel25Transformer(cfg, KernelConfig(default="torch")).to(device).eval()
    m_cus = (
        Kestrel25Transformer(
            cfg,
            KernelConfig(
                default="torch",
                overrides={
                    "trapdoor_sinkhorn": "custom",
                    "trapdoor_mhc_scatter_combine": "custom",
                    "trapdoor_mhc_mix_writeback": "custom",
                    "kestrel_film_swiglu": "custom",
                },
            ),
        )
        .to(device)
        .eval()
    )
    m_cus.load_state_dict(m_ref.state_dict(), strict=True)
    x = torch.randint(2, cfg.vocab_size, (2, 32), device=device)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        l_ref, _, _ = m_ref(x, r_burrow=12, intra_doc_mask=False)
        l_cus, _, _ = m_cus(x, r_burrow=12, intra_doc_mask=False)
    full_logit_diff = float((l_ref.float() - l_cus.float()).abs().max().item())
    greedy_match = bool(torch.equal(l_ref.argmax(-1), l_cus.argmax(-1)))
    assert full_logit_diff < 0.05, f"Full model logit diff too large: {full_logit_diff}"

    return {
        "max_fwd_fp32": max_fwd_fp32,
        "max_bwd_fp32": max_bwd_fp32,
        "max_fwd_bf16": max_fwd_bf16,
        "max_bwd_bf16": max_bwd_bf16,
        "fullgraph_compile": True,
        "full_model_bf16_max_logit_diff": full_logit_diff,
        "full_model_greedy_exact": greedy_match,
    }


def bench_isolated(device: torch.device) -> dict:
    out = {}
    for n in (1, 32, 8192):
        g, u = torch.randn(n, 1024, device=device, dtype=torch.bfloat16).chunk(
            2, dim=-1
        )
        c = torch.tanh(torch.randn(n, 4, 8, 64, device=device, dtype=torch.bfloat16))
        sp = torch.randn(n, 4, device=device, dtype=torch.float32)
        gs = torch.full((8,), 0.65, device=device, dtype=torch.float32)
        gc = torch.full((8,), 0.55, device=device, dtype=torch.float32)

        with torch.inference_mode():
            for label, fn in (
                ("ref_eager", film_swiglu_ref),
                ("custom", film_swiglu_custom),
            ):
                for _ in range(15):
                    fn(g, u, c, sp, gs, gc)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                n_rep = 200 if n <= 32 else 100
                for _ in range(n_rep):
                    fn(g, u, c, sp, gs, gc)
                torch.cuda.synchronize()
                out[f"n{n}_{label}_us"] = round(
                    (time.perf_counter() - t0) * 1e6 / n_rep, 2
                )
        out[f"n{n}_speedup"] = round(
            out[f"n{n}_ref_eager_us"] / max(1e-6, out[f"n{n}_custom_us"]), 2
        )

    # Fwd+Bwd compiled N=8192
    for label, fn in (
        ("ref_compiled", torch.compile(film_swiglu_ref)),
        ("custom_compiled", torch.compile(film_swiglu_custom)),
    ):
        gu = torch.randn(
            8192, 1024, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        g, u = gu.chunk(2, dim=-1)
        c = (
            torch.tanh(torch.randn(8192, 4, 8, 64, device=device, dtype=torch.bfloat16))
            .detach()
            .requires_grad_(True)
        )
        sp = torch.randn(
            8192, 4, device=device, dtype=torch.float32, requires_grad=True
        )
        gs = torch.full(
            (8,), 0.65, device=device, dtype=torch.float32, requires_grad=True
        )
        gc = torch.full(
            (8,), 0.55, device=device, dtype=torch.float32, requires_grad=True
        )
        for _ in range(5):
            y = fn(g, u, c, sp, gs, gc)
            y.float().square().mean().backward()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(40):
            y = fn(g, u, c, sp, gs, gc)
            y.float().square().mean().backward()
        torch.cuda.synchronize()
        out[f"n8192_fwdbwd_{label}_us"] = round(
            (time.perf_counter() - t0) * 1e6 / 40.0, 1
        )
    out["n8192_fwdbwd_speedup"] = round(
        out["n8192_fwdbwd_ref_compiled_us"]
        / max(1e-6, out["n8192_fwdbwd_custom_compiled_us"]),
        2,
    )
    return out


def run_memcheck_workload(device: torch.device) -> None:
    """Minimal workload launched under `compute-sanitizer --tool memcheck` covering fwd + bwd for N=1, 32, 1024."""
    for n in (1, 32, 1024):
        for mode_id in (MODE_NORMAL, MODE_UNIFORM_P, MODE_DISABLE):
            gu = torch.randn(
                n, 1024, device=device, dtype=torch.bfloat16, requires_grad=True
            )
            g, u = gu.chunk(2, dim=-1)
            c = (
                torch.tanh(
                    torch.randn(n, 4, 8, 64, device=device, dtype=torch.bfloat16)
                )
                .detach()
                .requires_grad_(True)
            )
            sp = torch.randn(
                n, 4, device=device, dtype=torch.float32, requires_grad=True
            )
            gs = torch.full(
                (8,), 0.65, device=device, dtype=torch.float32, requires_grad=True
            )
            gc = torch.full(
                (8,), 0.55, device=device, dtype=torch.float32, requires_grad=True
            )
            y = film_swiglu_custom(g, u, c, sp, gs, gc, mode_id=mode_id)
            y.float().square().mean().backward()
    torch.cuda.synchronize()
    print("MEMCHECK_WORKLOAD_OK", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--sanitizer",
        action="store_true",
        help="Invoke compute-sanitizer --tool memcheck",
    )
    p.add_argument("--memcheck-inner", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    device = torch.device("cuda")
    if args.memcheck_inner:
        run_memcheck_workload(device)
        return

    if args.sanitizer:
        # First warm up JIT build outside sanitizer so nvcc isn't traced
        run_memcheck_workload(device)
        cmd = [
            "compute-sanitizer",
            "--tool",
            "memcheck",
            "--error-exitcode",
            "1",
            sys.executable,
            "-m",
            "models.kestrel25.kernels.verify",
            "--memcheck-inner",
        ]
        print("Running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        print("compute-sanitizer memcheck PASSED (0 errors)!", flush=True)
        return

    parity = verify_parity(device)
    bench = bench_isolated(device)
    res = {"parity": parity, "bench": bench}
    print(json.dumps(res, indent=2), flush=True)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
