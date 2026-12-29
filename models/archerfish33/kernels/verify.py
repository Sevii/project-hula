"""5-stage verification & profiling harness for Archerfish-33M Blackwell (sm_120) CUDA kernels.

Usage (on popos):
  python -m models.archerfish33.kernels.verify --op all --backend custom
  python -m models.archerfish33.kernels.verify --op all --backend custom --sanitizer
  python -m models.archerfish33.kernels.verify --op all --backend custom --bench --profile
  python -m models.archerfish33.kernels.verify --e2e
"""

from __future__ import annotations

import argparse
import subprocess
import sys

import torch

import models.archerfish33.kernels  # noqa: F401
from models.archerfish33.config import Archerfish33ModelConfig
from models.archerfish33.model import Archerfish33Transformer
from models.archerfish33.train import archerfish33_custom_kernels
from shared.blocks import build_rope_cache
from shared.kernels.registry import KernelConfig, get_op

ALL_OPS = (
    "archerfish_qnorm_partial_rope_pack",
    "archerfish_rms_free",
    "archerfish_convex_anchor_blend",
    "archerfish_smc_tournament_fork",
    "archerfish_particle_repel_attn",
)
EDGE_T = (1, 17, 255, 256, 257)


def _assert_close(a: torch.Tensor, b: torch.Tensor, *, atol: float, rtol: float, label: str) -> None:
    diff = (a.float() - b.float()).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    ref_scale = float(b.float().abs().max().item()) if b.numel() else 0.0
    if not torch.allclose(a.float(), b.float(), atol=atol, rtol=rtol):
        raise AssertionError(
            f"{label} mismatch: max_abs={max_abs:.3e} (ref_max={ref_scale:.3e}, atol={atol}, rtol={rtol})"
        )


def verify_qnorm_partial_rope_pack(backend: str, *, quick: bool = False) -> None:
    ref_fn = get_op("archerfish_qnorm_partial_rope_pack", "ref")
    tst_fn = get_op("archerfish_qnorm_partial_rope_pack", backend)
    ts = (1, 17, 64) if quick else EDGE_T

    for dtype, f_atol, f_rtol, b_atol, b_rtol in (
        (torch.float32, 1e-4, 1e-4, 3e-4, 3e-4),
        (torch.bfloat16, 2e-2, 2e-2, 4e-2, 4e-2),
    ):
        for p, d, rot in ((4, 16, 8), (8, 64, 32), (8, 64, 0), (8, 64, 64)):
            cos_full, sin_full = build_rope_cache(300, d, 10000.0, torch.device("cuda"))
            for t_len in ts:
                torch.manual_seed(111 + t_len + p + d + rot)
                q_r = (torch.randn(1, t_len, p, 8, d, device="cuda", dtype=dtype) * 0.5).requires_grad_(True)
                w_r = (torch.randn(d, device="cuda", dtype=torch.float32) * 0.1 + 1.0).requires_grad_(True)
                q_t = q_r.detach().clone().requires_grad_(True)
                w_t = w_r.detach().clone().requires_grad_(True)
                cos = cos_full[:, :, :t_len, :]
                sin = sin_full[:, :, :t_len, :]

                o_r = ref_fn(q_r, w_r, cos, sin, rot, 1e-6)
                o_t = tst_fn(q_t, w_t, cos, sin, rot, 1e-6)
                tag = f"qnorm_pack({dtype}, T={t_len}, P={p}, D={d}, rot={rot})"
                _assert_close(o_t, o_r, atol=f_atol, rtol=f_rtol, label=f"{tag} fwd")

                go = torch.randn_like(o_r)
                (o_r * go).sum().backward()
                (o_t * go).sum().backward()
                _assert_close(q_t.grad, q_r.grad, atol=b_atol, rtol=b_rtol, label=f"{tag} d_q")
                dw_atol = b_atol if dtype == torch.float32 else max(b_atol, 0.02 * ((t_len * p * 8) ** 0.5))
                _assert_close(w_t.grad, w_r.grad, atol=dw_atol, rtol=b_rtol, label=f"{tag} d_weight")

    cos_full, sin_full = build_rope_cache(64, 64, 10000.0, torch.device("cuda"))
    compiled = torch.compile(lambda q, w, c, s: tst_fn(q, w, c, s, 32, 1e-6), fullgraph=True)
    q = torch.randn(1, 32, 8, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.ones(64, device="cuda", dtype=torch.float32, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        compiled(q, w, cos_full[:, :, :32, :], sin_full[:, :, :32, :]).float().sum().backward()
    assert q.grad is not None and w.grad is not None and torch.isfinite(q.grad).all()
    print(f"[PASS] archerfish_qnorm_partial_rope_pack ({backend}): FP32, BF16, rot=0/8/32/64, compile(fullgraph=True)")


def verify_rms_free(backend: str, *, quick: bool = False) -> None:
    ref_fn = get_op("archerfish_rms_free", "ref")
    tst_fn = get_op("archerfish_rms_free", backend)
    ns = (1, 17, 257) if quick else (1, 17, 255, 256, 257, 1024)

    for dtype, f_atol, f_rtol, b_atol, b_rtol in (
        (torch.float32, 1e-4, 1e-4, 2e-4, 2e-4),
        (torch.bfloat16, 2e-2, 2e-2, 3e-2, 3e-2),
    ):
        for d in (64, 512):
            for n in ns:
                torch.manual_seed(222 + n + d)
                x_r = (torch.randn(n, d, device="cuda", dtype=dtype) * 0.5).requires_grad_(True)
                x_t = x_r.detach().clone().requires_grad_(True)
                y_r = ref_fn(x_r, 1e-6)
                y_t = tst_fn(x_t, 1e-6)
                _assert_close(y_t, y_r, atol=f_atol, rtol=f_rtol, label=f"rms_free({dtype}, N={n}, D={d}) fwd")
                gy = torch.randn_like(y_r)
                (y_r * gy).sum().backward()
                (y_t * gy).sum().backward()
                _assert_close(x_t.grad, x_r.grad, atol=b_atol, rtol=b_rtol, label=f"rms_free({dtype}, N={n}, D={d}) bwd")

    compiled = torch.compile(lambda x: tst_fn(x, 1e-6), fullgraph=True)
    x = torch.randn(1, 32, 8, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        compiled(x).float().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    print(f"[PASS] archerfish_rms_free ({backend}): FP32, BF16, D=64/512, compile(fullgraph=True)")


def verify_convex_anchor_blend(backend: str, *, quick: bool = False) -> None:
    ref_fn = get_op("archerfish_convex_anchor_blend", "ref")
    tst_fn = get_op("archerfish_convex_anchor_blend", backend)
    ts = (1, 17, 64) if quick else EDGE_T

    for dtype, f_atol, f_rtol, b_atol, b_rtol in (
        (torch.float32, 1e-4, 1e-4, 2e-4, 2e-4),
        (torch.bfloat16, 2e-2, 2e-2, 4e-2, 4e-2),
    ):
        for p, d in ((4, 64), (8, 512)):
            for t_len in ts:
                torch.manual_seed(333 + t_len + p + d)
                h_r = (torch.randn(1, t_len, p, d, device="cuda", dtype=dtype) * 0.5).requires_grad_(True)
                a_r = (torch.randn(1, t_len, d, device="cuda", dtype=dtype) * 0.5).requires_grad_(True)
                g_r = (torch.randn(1, t_len, p, d, device="cuda", dtype=dtype) * 0.5 - 2.0).requires_grad_(True)
                h_t = h_r.detach().clone().requires_grad_(True)
                a_t = a_r.detach().clone().requires_grad_(True)
                g_t = g_r.detach().clone().requires_grad_(True)

                o_r = ref_fn(h_r, a_r, g_r)
                o_t = tst_fn(h_t, a_t, g_t)
                tag = f"convex_blend({dtype}, T={t_len}, P={p}, D={d})"
                _assert_close(o_t, o_r, atol=f_atol, rtol=f_rtol, label=f"{tag} fwd")
                dy = torch.randn_like(o_r)
                (o_r * dy).sum().backward()
                (o_t * dy).sum().backward()
                _assert_close(h_t.grad, h_r.grad, atol=b_atol, rtol=b_rtol, label=f"{tag} d_h")
                _assert_close(a_t.grad, a_r.grad, atol=b_atol, rtol=b_rtol, label=f"{tag} d_anchor")
                _assert_close(g_t.grad, g_r.grad, atol=b_atol, rtol=b_rtol, label=f"{tag} d_logits")

    compiled = torch.compile(tst_fn, fullgraph=True)
    h = torch.randn(1, 32, 8, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    a = torch.randn(1, 32, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(1, 32, 8, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        compiled(h, a, g).float().sum().backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in (h, a, g))
    print(f"[PASS] archerfish_convex_anchor_blend ({backend}): FP32, BF16, broadcast anchor, compile(fullgraph=True)")


def verify_smc_tournament_fork(backend: str, *, quick: bool = False) -> None:
    ref_fn = get_op("archerfish_smc_tournament_fork", "ref")
    tst_fn = get_op("archerfish_smc_tournament_fork", backend)
    ts = (1, 17, 64) if quick else EDGE_T

    for dtype, f_atol, f_rtol, b_atol, b_rtol in (
        (torch.float32, 1e-4, 1e-4, 3e-4, 3e-4),
        (torch.bfloat16, 2e-2, 2e-2, 4e-2, 4e-2),
    ):
        for p, d in ((4, 64), (8, 512)):
            for is_train in (True, False):
                for t_len in ts:
                    torch.manual_seed(444 + t_len + p + d + int(is_train))
                    h_r = (torch.randn(1, t_len, p, d, device="cuda", dtype=dtype) * 0.5).requires_grad_(True)
                    df_r = (torch.randn(1, t_len, p, d, device="cuda", dtype=dtype) * 0.1).requires_grad_(True)
                    f_r = (torch.randn(1, t_len, p, device="cuda", dtype=torch.float32) * 1.5).requires_grad_(is_train)
                    h_t = h_r.detach().clone().requires_grad_(True)
                    df_t = df_r.detach().clone().requires_grad_(True)
                    f_t = f_r.detach().clone().requires_grad_(is_train)

                    o_r, idx_r = ref_fn(h_r, df_r, f_r, 0.75, is_train)
                    o_t, idx_t = tst_fn(h_t, df_t, f_t, 0.75, is_train)
                    tag = f"smc_fork({dtype}, train={is_train}, T={t_len}, P={p}, D={d})"
                    assert torch.equal(idx_t, idx_r), f"{tag} topk_idx mismatch"
                    _assert_close(o_t, o_r, atol=f_atol, rtol=f_rtol, label=f"{tag} fwd")

                    dy = torch.randn_like(o_r)
                    (o_r * dy).sum().backward()
                    (o_t * dy).sum().backward()
                    _assert_close(h_t.grad, h_r.grad, atol=b_atol, rtol=b_rtol, label=f"{tag} d_h")
                    _assert_close(df_t.grad, df_r.grad, atol=b_atol, rtol=b_rtol, label=f"{tag} d_df")
                    if is_train:
                        df_atol = b_atol if dtype == torch.float32 else max(b_atol, 0.015 * (d ** 0.5))
                        _assert_close(f_t.grad, f_r.grad, atol=df_atol, rtol=b_rtol, label=f"{tag} d_f_logits")

    compiled = torch.compile(lambda h, df, fl: tst_fn(h, df, fl, 0.75, True)[0], fullgraph=True)
    h = torch.randn(1, 32, 8, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    df = torch.randn(1, 32, 8, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    fl = torch.randn(1, 32, 8, device="cuda", dtype=torch.float32, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        compiled(h, df, fl).float().sum().backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in (h, df, fl))
    print(f"[PASS] archerfish_smc_tournament_fork ({backend}): FP32, BF16, STE+hard top-4, compile(fullgraph=True)")


def verify_particle_repel_attn(backend: str, *, quick: bool = False) -> None:
    ref_fn = get_op("archerfish_particle_repel_attn", "ref")
    tst_fn = get_op("archerfish_particle_repel_attn", backend)
    ts = (1, 17, 64) if quick else EDGE_T

    for dtype, f_atol, f_rtol, b_atol, b_rtol in (
        (torch.float32, 1e-4, 1e-4, 3e-4, 3e-4),
        (torch.bfloat16, 2e-2, 2e-2, 4e-2, 4e-2),
    ):
        for p, r, d in ((4, 16, 64), (8, 64, 512)):
            scale = r ** -0.5
            for t_len in ts:
                torch.manual_seed(555 + t_len + p + r + d)
                h_r = (torch.randn(1, t_len, p, d, device="cuda", dtype=dtype) * 0.5).requires_grad_(True)
                q_r = (torch.randn(1, t_len, p, r, device="cuda", dtype=dtype) * 0.5).requires_grad_(True)
                k_r = (torch.randn(1, t_len, p, r, device="cuda", dtype=dtype) * 0.5).requires_grad_(True)
                v_r = (torch.randn(1, t_len, p, d, device="cuda", dtype=dtype) * 0.5).requires_grad_(True)
                h_t, q_t, k_t, v_t = (x.detach().clone().requires_grad_(True) for x in (h_r, q_r, k_r, v_r))

                o_r = ref_fn(h_r, q_r, k_r, v_r, scale)
                o_t = tst_fn(h_t, q_t, k_t, v_t, scale)
                tag = f"repel_attn({dtype}, T={t_len}, P={p}, R={r}, D={d})"
                _assert_close(o_t, o_r, atol=f_atol, rtol=f_rtol, label=f"{tag} fwd")

                dy = torch.randn_like(o_r)
                (o_r * dy).sum().backward()
                (o_t * dy).sum().backward()
                _assert_close(h_t.grad, h_r.grad, atol=b_atol, rtol=b_rtol, label=f"{tag} d_h")
                _assert_close(v_t.grad, v_r.grad, atol=b_atol, rtol=b_rtol, label=f"{tag} d_v")
                qr_atol = b_atol if dtype == torch.float32 else max(b_atol, 0.015 * (d ** 0.5))
                _assert_close(q_t.grad, q_r.grad, atol=qr_atol, rtol=b_rtol, label=f"{tag} d_q")
                _assert_close(k_t.grad, k_r.grad, atol=qr_atol, rtol=b_rtol, label=f"{tag} d_k")

    compiled = torch.compile(lambda h, q, k, v: tst_fn(h, q, k, v, 64 ** -0.5), fullgraph=True)
    h = torch.randn(1, 32, 8, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q = torch.randn(1, 32, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 32, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, 32, 8, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        compiled(h, q, k, v).float().sum().backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in (h, q, k, v))
    print(f"[PASS] archerfish_particle_repel_attn ({backend}): FP32, BF16, P=4/8, compile(fullgraph=True)")


def verify_swiglu(backend: str, *, quick: bool = False) -> None:
    ref_fn = get_op("archerfish_swiglu", "ref")
    tst_fn = get_op("archerfish_swiglu", backend)
    shapes = ((1, 17), (64, 1280)) if quick else ((1, 1), (1, 17), (17, 255), (256, 1280))
    for dtype, atol, rtol in ((torch.float32, 1e-5, 1e-5), (torch.bfloat16, 2e-2, 2e-2)):
        for s0, s1 in shapes:
            torch.manual_seed(666 + s0 + s1)
            g_r = torch.randn(s0, s1, device="cuda", dtype=dtype, requires_grad=True)
            u_r = torch.randn(s0, s1, device="cuda", dtype=dtype, requires_grad=True)
            g_t, u_t = g_r.detach().clone().requires_grad_(True), u_r.detach().clone().requires_grad_(True)
            o_r, o_t = ref_fn(g_r, u_r), tst_fn(g_t, u_t)
            _assert_close(o_t, o_r, atol=atol, rtol=rtol, label=f"swiglu({dtype}, {s0}x{s1}) fwd")
            dy = torch.randn_like(o_r)
            (o_r * dy).sum().backward()
            (o_t * dy).sum().backward()
            _assert_close(g_t.grad, g_r.grad, atol=atol, rtol=rtol, label="swiglu d_gate")
            _assert_close(u_t.grad, u_r.grad, atol=atol, rtol=rtol, label="swiglu d_up")
    print(f"[PASS] archerfish_swiglu ({backend}): FP32, BF16, vec8+vec4+scalar")


VERIFIERS = {
    "archerfish_qnorm_partial_rope_pack": verify_qnorm_partial_rope_pack,
    "archerfish_rms_free": verify_rms_free,
    "archerfish_convex_anchor_blend": verify_convex_anchor_blend,
    "archerfish_smc_tournament_fork": verify_smc_tournament_fork,
    "archerfish_particle_repel_attn": verify_particle_repel_attn,
}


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
    print("\n=== MICROBENCHMARK: Archerfish-33M Production Shape (B=1, T=2048, P=8, BF16 fwd+bwd) ===")
    B, T, P, D = 1, 2048, 8, 512
    device = torch.device("cuda")
    cos, sin = build_rope_cache(T, 64, 10000.0, device)

    cases = [
        (
            "archerfish_qnorm_partial_rope_pack",
            lambda: (
                torch.randn(B, T, P, 8, 64, device=device, dtype=torch.bfloat16, requires_grad=True),
                torch.ones(64, device=device, dtype=torch.float32, requires_grad=True),
            ),
            lambda fn, inps: fn(inps[0], inps[1], cos, sin, 32, 1e-6).float().sum(),
        ),
        (
            "archerfish_rms_free",
            lambda: (torch.randn(B, T, P, D, device=device, dtype=torch.bfloat16, requires_grad=True),),
            lambda fn, inps: fn(inps[0], 1e-6).float().sum(),
        ),
        (
            "archerfish_convex_anchor_blend",
            lambda: (
                torch.randn(B, T, P, D, device=device, dtype=torch.bfloat16, requires_grad=True),
                torch.randn(B, T, D, device=device, dtype=torch.bfloat16, requires_grad=True),
                torch.randn(B, T, P, D, device=device, dtype=torch.bfloat16, requires_grad=True),
            ),
            lambda fn, inps: fn(inps[0], inps[1], inps[2]).float().sum(),
        ),
        (
            "archerfish_smc_tournament_fork",
            lambda: (
                torch.randn(B, T, P, D, device=device, dtype=torch.bfloat16, requires_grad=True),
                torch.randn(B, T, P, D, device=device, dtype=torch.bfloat16, requires_grad=True),
                torch.randn(B, T, P, device=device, dtype=torch.float32, requires_grad=True),
            ),
            lambda fn, inps: fn(inps[0], inps[1], inps[2], 0.75, True)[0].float().sum(),
        ),
        (
            "archerfish_particle_repel_attn",
            lambda: (
                torch.randn(B, T, P, D, device=device, dtype=torch.bfloat16, requires_grad=True),
                torch.randn(B, T, P, 64, device=device, dtype=torch.bfloat16, requires_grad=True),
                torch.randn(B, T, P, 64, device=device, dtype=torch.bfloat16, requires_grad=True),
                torch.randn(B, T, P, D, device=device, dtype=torch.bfloat16, requires_grad=True),
            ),
            lambda fn, inps: fn(inps[0], inps[1], inps[2], inps[3], 64 ** -0.5).float().sum(),
        ),
    ]

    for op_name, make_fn, loss_fn in cases:
        t_fn = get_op(op_name, "torch")
        c_fn = get_op(op_name, "custom")

        def _make_runner(fn, inps):
            def _run():
                loss_fn(fn, inps).backward()
                for t in inps:
                    if t.grad is not None:
                        t.grad = None
            return _run

        t_eager = _time_ms(_make_runner(t_fn, make_fn()))
        t_cust = _time_ms(_make_runner(c_fn, make_fn()))
        print(f"  {op_name:36s}: torch={t_eager:6.3f} ms | custom={t_cust:6.3f} ms ({t_eager/t_cust:5.2f}x faster)")
        if profile:
            runner = _make_runner(c_fn, make_fn())
            runner()
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                runner()
                torch.cuda.synchronize()
            print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=6))


def benchmark_e2e() -> None:
    print("\n=== END-TO-END Archerfish-33M (B=1, T=2048, R=6 & R=8 ckpt=True Train + B=1, ctx=1024, R=6 Decode) ===")
    device = "cuda"
    cfg = Archerfish33ModelConfig(intra_doc_mask=True, grad_checkpoint_burrow=True)
    torch.manual_seed(1729)
    x = torch.randint(2, cfg.vocab_size, (1, 2048), device=device)
    y = torch.randint(2, cfg.vocab_size, (1, 2048), device=device)

    configs = (
        ("torch", KernelConfig(default="torch")),
        ("moe_only", KernelConfig(overrides={"trapdoor_moe_decode": "custom"})),
        ("full_custom", archerfish33_custom_kernels()),
    )

    results: dict[str, dict[str, float]] = {}
    for label, kcfg in configs:
        torch.manual_seed(1729)
        model = Archerfish33Transformer(cfg, kcfg).to(device).train()
        rec: dict[str, float] = {}
        for cyc in (6, 8):
            torch.cuda.reset_peak_memory_stats()

            def _step():
                model.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss, _ = model(x, targets=y, cycles=cyc, aux_targets=y)
                    aux = model.consume_microbatch_aux_loss()
                    if aux is not None:
                        loss = loss + aux
                loss.backward()
                return float(loss.item())

            val = _step()
            ms = _time_ms(_step, warmup=2, iters=5)
            peak_gib = torch.cuda.max_memory_reserved() / (1024**3)
            rec[f"ms_r{cyc}"] = ms
            rec[f"gib_r{cyc}"] = peak_gib
            rec[f"loss_r{cyc}"] = val

        model.eval()
        prompt = torch.randint(2, cfg.vocab_size, (1, 1024), device=device)
        tok = torch.randint(2, cfg.vocab_size, (1, 1), device=device)
        cache = model.make_cache(batch_size=1, max_seq_len=1100, dtype=torch.bfloat16, device=device)
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            model(prompt, cycles=0, cache=cache, prefix_only=True)

            def _dec():
                cache.seq_len = 1024
                model(tok, cycles=6, cache=cache)

            dec_ms = _time_ms(_dec, warmup=5, iters=30)
        rec["dec_ms"] = dec_ms
        results[label] = rec
        print(
            f"  {label:11s} | R6={rec['ms_r6']:6.2f} ms ({2048/(rec['ms_r6']/1000):6,.0f} tok/s, {rec['gib_r6']:.2f} GiB) | "
            f"R8={rec['ms_r8']:6.2f} ms ({2048/(rec['ms_r8']/1000):6,.0f} tok/s, {rec['gib_r8']:.2f} GiB) | "
            f"dec6={dec_ms:.3f} ms ({1000/dec_ms:5.1f} tok/s) | loss8={rec['loss_r8']:.6f}"
        )
        del model
        torch.cuda.empty_cache()

    for base_label in ("torch", "moe_only"):
        b = results[base_label]
        c = results["full_custom"]
        print(
            f"  vs {base_label:10s}: R6={b['ms_r6']/c['ms_r6']:.2f}x | R8={b['ms_r8']/c['ms_r8']:.2f}x "
            f"(VRAM {c['gib_r8']-b['gib_r8']:+.2f} GiB) | dec6={b['dec_ms']/c['dec_ms']:.2f}x | "
            f"|dloss8|={abs(b['loss_r8']-c['loss_r8']):.2e}"
        )
    assert abs(results["torch"]["loss_r8"] - results["full_custom"]["loss_r8"]) < 2e-2


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--op", choices=("all", *ALL_OPS), default="all")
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
            "models.archerfish33.kernels.verify",
            "--op",
            args.op,
            "--backend",
            args.backend,
            "--sanitizer-inner",
        ]
        subprocess.run(cmd, check=True)
        return

    ops = ALL_OPS if args.op == "all" else (args.op,)
    for op in ops:
        VERIFIERS[op](args.backend, quick=args.sanitizer_inner)

    if args.sanitizer_inner:
        return
    if args.bench or args.profile:
        benchmark_ops(profile=args.profile)
    if args.e2e:
        benchmark_e2e()


if __name__ == "__main__":
    main()
