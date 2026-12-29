"""5-stage verification & profiling harness for Termite-35M Blackwell (sm_120) CUDA kernels.

Usage (on popos):
  python -m models.termite35.kernels.verify --op all --backend custom
  python -m models.termite35.kernels.verify --op all --backend custom --sanitizer
  python -m models.termite35.kernels.verify --op all --backend custom --bench --profile
  python -m models.termite35.kernels.verify --e2e
"""

from __future__ import annotations

import argparse
import subprocess
import sys

import torch

import models.termite35.kernels  # noqa: F401
from models.termite35.config import Termite35ModelConfig
from models.termite35.kernels.reference import (
    MODE_MEAN_FIELD,
    MODE_NORMAL,
    MODE_SEVER,
)
from models.termite35.model import Termite35Transformer, build_torus_layout
from models.termite35.train import termite35_custom_kernels
from shared.kernels.registry import KernelConfig, get_op

EDGE_SHAPES = (1, 17, 255, 256, 257, 1024)


def _assert_close(a: torch.Tensor, b: torch.Tensor, *, atol: float, rtol: float, label: str) -> None:
    diff = (a.float() - b.float()).abs()
    max_abs = float(diff.max().item())
    ref_scale = float(b.float().abs().max().item())
    if not torch.allclose(a.float(), b.float(), atol=atol, rtol=rtol):
        raise AssertionError(
            f"{label} mismatch: max_abs={max_abs:.3e} (ref_max={ref_scale:.3e}, atol={atol}, rtol={rtol})"
        )


def _make_wave_inputs(
    n: int,
    *,
    nc: int = 16,
    ns: int = 8,
    dc: int = 128,
    dtype: torch.dtype = torch.float32,
    device: str = "cuda",
    layout: str = "half_rows",
    requires_grad: bool = True,
):
    torch.manual_seed(1729 + n)
    rc = dc // 4
    c_state = (torch.randn(n, nc, dc, device=device, dtype=dtype) * 0.5).requires_grad_(requires_grad)
    sense_upd = (torch.randn(n, ns, dc, device=device, dtype=dtype) * 0.2).requires_grad_(requires_grad)
    c_seed = (torch.randn(n, nc, dc, device=device, dtype=dtype) * 0.5).requires_grad_(requires_grad)
    w_send = (torch.randn(nc, 4, rc, dc, device=device, dtype=torch.float32) * 0.05).requires_grad_(requires_grad)
    w_recv = (torch.randn(nc, dc, dc, device=device, dtype=torch.float32) * 0.05).requires_grad_(requires_grad)
    g_self = (torch.randn(nc, dc, device=device, dtype=torch.float32) * 0.5 + 1.0).requires_grad_(requires_grad)
    g_seed = (torch.randn(nc, dc, device=device, dtype=torch.float32) * 0.5 - 2.2).requires_grad_(requires_grad)
    cell_norm2 = (torch.randn(nc, dc, device=device, dtype=torch.float32) * 0.1 + 1.0).requires_grad_(requires_grad)
    nbr_idx, _ = build_torus_layout(4, 4, ns, layout)  # type: ignore[arg-type]
    nbr_idx = nbr_idx.to(device)
    opp_dir = torch.tensor([1, 0, 3, 2], dtype=torch.long, device=device)
    return c_state, sense_upd, c_seed, w_send, w_recv, g_self, g_seed, cell_norm2, nbr_idx, opp_dir


def verify_torus_wave(backend: str, *, quick: bool = False) -> None:
    ref_fn = get_op("termite_torus_wave", "ref")
    tst_fn = get_op("termite_torus_wave", backend)
    shapes = (1, 17, 257) if quick else EDGE_SHAPES

    # 1. FP32 & BF16 exact fwd+bwd parity across all 3 modes, both torus layouts, and edge shapes
    for dtype, f_atol, f_rtol, b_atol, b_rtol in (
        (torch.float32, 1e-4, 1e-4, 2e-4, 2e-4),
        (torch.bfloat16, 2e-2, 2e-2, 3e-2, 4e-2),
    ):
        for mode_id in (MODE_NORMAL, MODE_SEVER, MODE_MEAN_FIELD):
            for layout in ("half_rows", "deep_interior"):
                for n in shapes:
                    inps_ref = _make_wave_inputs(n, dtype=dtype, layout=layout, requires_grad=True)
                    inps_tst = tuple(
                        t.detach().clone().requires_grad_(t.requires_grad) for t in inps_ref
                    )
                    cm_r, z_r = ref_fn(*inps_ref, eps=1e-6, mode_id=mode_id)
                    cm_t, z_t = tst_fn(*inps_tst, eps=1e-6, mode_id=mode_id)
                    tag = f"wave({dtype}, mode={mode_id}, {layout}, N={n})"
                    _assert_close(cm_t, cm_r, atol=f_atol, rtol=f_rtol, label=f"{tag} c_mid")
                    _assert_close(z_t, z_r, atol=f_atol, rtol=f_rtol, label=f"{tag} z_ffn")

                    g_cm = torch.randn_like(cm_r)
                    g_z = torch.randn_like(z_r)
                    (cm_r * g_cm).sum().add((z_r * g_z).sum()).backward()
                    (cm_t * g_cm).sum().add((z_t * g_z).sum()).backward()
                    for idx, name in enumerate(
                        ("c_state", "sense_upd", "c_seed", "w_send", "w_recv", "g_self", "g_seed", "cell_norm2")
                    ):
                        gr = inps_ref[idx].grad
                        gt = inps_tst[idx].grad
                        if gr is None:
                            assert gt is None or gt.abs().max().item() == 0.0
                        else:
                            assert gt is not None, f"{tag} missing grad for {name}"
                            # Parameter gradients sum over N rows; allow BF16 1-ULP accumulation O(sqrt(N))
                            eff_atol = b_atol if (dtype == torch.float32 or idx < 3) else max(b_atol, 0.008 * (n ** 0.5))
                            _assert_close(gt, gr, atol=eff_atol, rtol=b_rtol, label=f"{tag} d_{name}")

    # 2. Decode single-CTA mega-kernel inference path (no_grad, N=1..4)
    with torch.no_grad():
        for dtype, atol in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2)):
            for n in (1, 4):
                inps = _make_wave_inputs(n, dtype=dtype, requires_grad=False)
                cm_r, z_r = ref_fn(*inps, eps=1e-6, mode_id=MODE_NORMAL)
                cm_t, z_t = tst_fn(*inps, eps=1e-6, mode_id=MODE_NORMAL)
                _assert_close(cm_t, cm_r, atol=atol, rtol=atol, label=f"wave_decode({dtype}, N={n}) c_mid")
                _assert_close(z_t, z_r, atol=atol, rtol=atol, label=f"wave_decode({dtype}, N={n}) z_ffn")

    # 3. Autocast + torch.compile(fullgraph=True)
    inps_r = _make_wave_inputs(64, dtype=torch.bfloat16, requires_grad=True)
    inps_t = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in inps_r)

    def _fn(*args):
        cm, z = tst_fn(*args, eps=1e-6, mode_id=MODE_NORMAL)
        return cm, z

    compiled_fn = torch.compile(_fn, fullgraph=True)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        cm_r, z_r = ref_fn(*inps_r, eps=1e-6, mode_id=MODE_NORMAL)
        cm_t, z_t = compiled_fn(*inps_t)
    _assert_close(cm_t, cm_r, atol=2e-2, rtol=2e-2, label="wave_compile_autocast c_mid")
    _assert_close(z_t, z_r, atol=2e-2, rtol=2e-2, label="wave_compile_autocast z_ffn")
    (cm_t.sum() + z_t.sum()).backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in inps_t[:8])
    print(f"[PASS] termite_torus_wave ({backend}): FP32, BF16, decode mega-kernel, autocast, compile(fullgraph=True)")


def _make_ffn_inputs(
    n: int,
    *,
    nc: int = 16,
    dc: int = 128,
    fc: int = 1152,
    dtype: torch.dtype = torch.float32,
    device: str = "cuda",
    requires_grad: bool = True,
):
    torch.manual_seed(2027 + n)
    z_ffn = (torch.randn(nc, n, dc, device=device, dtype=dtype) * 0.5).requires_grad_(requires_grad)
    c_mid = (torch.randn(n, nc, dc, device=device, dtype=dtype) * 0.5).requires_grad_(requires_grad)
    w_gate = (torch.randn(nc, fc, dc, device=device, dtype=torch.float32) * 0.02).requires_grad_(requires_grad)
    w_up = (torch.randn(nc, fc, dc, device=device, dtype=torch.float32) * 0.02).requires_grad_(requires_grad)
    w_down = (torch.randn(nc, dc, fc, device=device, dtype=torch.float32) * 0.02).requires_grad_(requires_grad)
    return z_ffn, c_mid, w_gate, w_up, w_down


def verify_cell_ffn(backend: str, *, quick: bool = False) -> None:
    ref_fn = get_op("termite_cell_ffn", "ref")
    tst_fn = get_op("termite_cell_ffn", backend)
    shapes = (1, 17, 257) if quick else EDGE_SHAPES

    # 1. FP32 & BF16 fwd+bwd parity
    for dtype, f_atol, f_rtol, b_atol, b_rtol in (
        (torch.float32, 1e-4, 1e-4, 2e-4, 2e-4),
        (torch.bfloat16, 2e-2, 2e-2, 3e-2, 4e-2),
    ):
        for n in shapes:
            inps_r = _make_ffn_inputs(n, dtype=dtype, requires_grad=True)
            inps_t = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in inps_r)
            out_r = ref_fn(*inps_r)
            out_t = tst_fn(*inps_t)
            tag = f"ffn({dtype}, N={n})"
            _assert_close(out_t, out_r, atol=f_atol, rtol=f_rtol, label=f"{tag} c_out")

            g_out = torch.randn_like(out_r)
            (out_r * g_out).sum().backward()
            (out_t * g_out).sum().backward()
            for idx, name in enumerate(("z_ffn", "c_mid", "w_gate", "w_up", "w_down")):
                eff_atol = b_atol if (dtype == torch.float32 or idx < 2) else max(b_atol, 0.008 * (n ** 0.5))
                _assert_close(inps_t[idx].grad, inps_r[idx].grad, atol=eff_atol, rtol=b_rtol, label=f"{tag} d_{name}")

    # 2. Decode single-launch BF16 kernel (N=1, no_grad)
    with torch.no_grad():
        inps = _make_ffn_inputs(1, dtype=torch.bfloat16, requires_grad=False)
        out_r = ref_fn(*inps)
        out_t = tst_fn(*inps)
        _assert_close(out_t, out_r, atol=2e-2, rtol=2e-2, label="ffn_decode(bf16, N=1)")

    # 3. Autocast + torch.compile(fullgraph=True)
    inps_r = _make_ffn_inputs(64, dtype=torch.bfloat16, requires_grad=True)
    inps_t = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in inps_r)
    compiled_fn = torch.compile(lambda *a: tst_fn(*a), fullgraph=True)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        out_r = ref_fn(*inps_r)
        out_t = compiled_fn(*inps_t)
    _assert_close(out_t, out_r, atol=2e-2, rtol=2e-2, label="ffn_compile_autocast")
    out_t.sum().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in inps_t)
    print(f"[PASS] termite_cell_ffn ({backend}): FP32, BF16, decode mega-kernel, autocast, compile(fullgraph=True)")


def _time_ms(fn, *, warmup: int = 5, iters: int = 20) -> float:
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


def benchmark_ops(profile: bool = False) -> None:
    print("\n=== MICROBENCHMARK: Production Training Shape (N=4096, C=16, D=128, F=1152, BF16 fwd+bwd) ===")
    for op_name, make_fn in (
        ("termite_torus_wave", lambda: _make_wave_inputs(4096, dtype=torch.bfloat16, requires_grad=True)),
        ("termite_cell_ffn", lambda: _make_ffn_inputs(4096, dtype=torch.bfloat16, requires_grad=True)),
    ):
        torch_fn = get_op(op_name, "torch")
        custom_fn = get_op(op_name, "custom")
        compiled_torch = torch.compile(torch_fn)

        def _make_runner(fn, inps):
            def _run():
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = fn(*inps)
                loss = (out[0].sum() + out[1].sum()) if isinstance(out, tuple) else out.sum()
                loss.backward()
                for t in inps:
                    if t.grad is not None:
                        t.grad = None
            return _run

        t_eager = _time_ms(_make_runner(torch_fn, make_fn()))
        t_comp = _time_ms(_make_runner(compiled_torch, make_fn()))
        t_cust = _time_ms(_make_runner(custom_fn, make_fn()))
        print(
            f"  {op_name:22s}: eager={t_eager:6.3f} ms | compile={t_comp:6.3f} ms | custom={t_cust:6.3f} ms "
            f"({t_eager/t_cust:.2f}x vs eager, {t_comp/t_cust:.2f}x vs compile)"
        )
        if profile:
            inps = make_fn()
            runner = _make_runner(custom_fn, inps)
            runner()
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                runner()
                torch.cuda.synchronize()
            print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=12))

    print("\n=== MICROBENCHMARK: B=1 Decode Shape (N=1, C=16, D=128, F=1152, BF16 inference) ===")
    with torch.no_grad():
        for op_name, make_fn in (
            ("termite_torus_wave", lambda: _make_wave_inputs(1, dtype=torch.bfloat16, requires_grad=False)),
            ("termite_cell_ffn", lambda: _make_ffn_inputs(1, dtype=torch.bfloat16, requires_grad=False)),
        ):
            torch_fn = get_op(op_name, "torch")
            custom_fn = get_op(op_name, "custom")
            inps = make_fn()
            t_eager = _time_ms(lambda: torch_fn(*inps), warmup=10, iters=200) * 1000.0
            t_cust = _time_ms(lambda: custom_fn(*inps), warmup=10, iters=200) * 1000.0
            print(f"  {op_name:22s}: eager={t_eager:6.1f} us | custom={t_cust:6.1f} us ({t_eager/t_cust:.2f}x faster)")


def benchmark_e2e() -> None:
    print("\n=== END-TO-END Termite-35M (B=2, T=2048, R=10 Train + B=1, ctx=1024, R=8 Decode) ===")
    device = "cuda"
    cfg = Termite35ModelConfig(intra_doc_mask=True, grad_checkpoint_burrow=False)

    torch.manual_seed(1729)
    x = torch.randint(2, cfg.vocab_size, (2, 2048), device=device)
    y = torch.randint(2, cfg.vocab_size, (2, 2048), device=device)

    results = {}
    losses = {}
    for label, kcfg in (("torch", KernelConfig(default="torch")), ("custom", termite35_custom_kernels())):
        torch.manual_seed(1729)
        model = Termite35Transformer(cfg, kcfg).to(device).train()
        torch.cuda.reset_peak_memory_stats()

        def _step():
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss, _ = model(x, y, cycles=10)
            loss.backward()
            return float(loss.item())

        val = _step()
        losses[label] = val
        ms = _time_ms(_step, warmup=3, iters=10)
        peak_gib = torch.cuda.max_memory_reserved() / (1024**3)

        # Decode benchmark (B=1, ctx=1024, R=8)
        model.eval()
        prompt = torch.randint(2, cfg.vocab_size, (1, 1024), device=device)
        tok = torch.randint(2, cfg.vocab_size, (1, 1), device=device)
        cache = model.make_cache(batch_size=1, max_seq_len=1100, dtype=torch.bfloat16, device=device)
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            model(prompt, cycles=0, cache=cache, prefix_only=True)

            def _dec():
                cache.seq_len = 1024
                model(tok, cycles=8, cache=cache)

            dec_ms = _time_ms(_dec, warmup=5, iters=50)

        results[label] = (ms, peak_gib, dec_ms)
        tok_s_train = (2 * 2048) / (ms / 1000.0)
        tok_s_dec = 1000.0 / dec_ms
        print(
            f"  {label:8s}: train={ms:6.2f} ms/mb ({tok_s_train:7,.0f} tok/s) | peak_vram={peak_gib:.2f} GiB | "
            f"decode={dec_ms:.3f} ms/tok ({tok_s_dec:5.1f} tok/s) | loss={val:.6f}"
        )
        del model
        torch.cuda.empty_cache()

    diff_loss = abs(losses["torch"] - losses["custom"])
    print(
        f"  SPEEDUP : train={results['torch'][0]/results['custom'][0]:.2f}x | "
        f"decode={results['torch'][2]/results['custom'][2]:.2f}x | "
        f"vram_delta={results['custom'][1]-results['torch'][1]:+.2f} GiB | |dloss|={diff_loss:.2e}"
    )
    assert diff_loss < 1e-2, f"End-to-end loss parity failed: {diff_loss}"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--op", choices=("all", "termite_torus_wave", "termite_cell_ffn"), default="all")
    p.add_argument("--backend", choices=("ref", "torch", "custom"), default="custom")
    p.add_argument("--sanitizer", action="store_true")
    p.add_argument("--sanitizer-inner", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--bench", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--e2e", action="store_true")
    args = p.parse_args(argv)

    if args.sanitizer:
        cmd = [
            "/usr/local/cuda/bin/compute-sanitizer",
            "--tool",
            "memcheck",
            "--error-exitcode",
            "1",
            sys.executable,
            "-m",
            "models.termite35.kernels.verify",
            "--op",
            args.op,
            "--backend",
            args.backend,
            "--sanitizer-inner",
        ]
        subprocess.run(cmd, check=True)
        return

    if args.op in ("all", "termite_torus_wave"):
        verify_torus_wave(args.backend, quick=args.sanitizer_inner)
    if args.op in ("all", "termite_cell_ffn"):
        verify_cell_ffn(args.backend, quick=args.sanitizer_inner)

    if args.sanitizer_inner:
        return
    if args.bench or args.profile:
        benchmark_ops(profile=args.profile)
    if args.e2e:
        benchmark_e2e()


if __name__ == "__main__":
    main()
