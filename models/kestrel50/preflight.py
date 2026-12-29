"""Bounded Kestrel-50M GPU preflight: kernel parity across all FiLM modes, memory, isolation & decode."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from models.kestrel25.kernels.custom.film_swiglu import film_swiglu_custom
from models.kestrel25.kernels.reference import (
    MODE_COUPLED_MULT,
    MODE_DECOUPLED_ADD,
    MODE_DECOUPLED_MULT,
    MODE_DISABLE,
    MODE_NORMAL,
    MODE_UNIFORM_MULT,
    MODE_UNIFORM_P,
    film_swiglu_ref,
)
from models.kestrel50.config import KESTREL50_EXACT_PARAMS
from models.kestrel50.model import Kestrel50Compare, Kestrel50Transformer
from models.kestrel50.train import parse_args
from models.mantis50.preflight import run_preflight


def check_gradients(model: Kestrel50Transformer) -> None:
    for label, bank in (("A", model.gear_a_film), ("B", model.compare.film)):
        for weight in (
            bank.router.weight,
            bank.expert_w_gate,
            bank.expert_w_up,
            bank.expert_w_down,
            bank.w_gate.weight,
            bank.w_up.weight,
            bank.w_down.weight,
            bank.gain_shift,
            bank.gain_scale,
        ):
            if weight.grad is None or not weight.grad.norm().item() > 0:
                raise RuntimeError(f"Missing gradient in Gear {label} FiLM bank")


def check_kernels(cfg) -> dict:
    """Verify extended `kestrel_film_swiglu` across all 7 modes (FP32 & BF16), Gear B kernels & grouped_mm."""
    mode_errors: dict[str, dict[str, float]] = {}
    for mode_name, mode_id in (
        ("normal", MODE_NORMAL),
        ("uniform_p", MODE_UNIFORM_P),
        ("disable", MODE_DISABLE),
        ("decoupled_add", MODE_DECOUPLED_ADD),
        ("decoupled_mult", MODE_DECOUPLED_MULT),
        ("uniform_mult", MODE_UNIFORM_MULT),
        ("coupled_mult", MODE_COUPLED_MULT),
    ):
        for dtype_name, dtype, out_atol, grad_atol in (
            ("fp32", torch.float32, 2e-5, 2e-4),
            ("bf16", torch.bfloat16, 2e-2, 5e-2),
        ):
            gate = torch.randn(32, 512, device="cuda", dtype=dtype, requires_grad=True)
            up = torch.randn(32, 512, device="cuda", dtype=dtype, requires_grad=True)
            codes = torch.randn(32, 4, 8, 64, device="cuda", dtype=dtype).tanh().detach().requires_grad_(True)
            s_prior = torch.randn(32, 4, device="cuda", dtype=torch.float32, requires_grad=True)
            gs = torch.full((8,), 0.15, device="cuda", dtype=torch.float32, requires_grad=True)
            gc = torch.full((8,), 0.12, device="cuda", dtype=torch.float32, requires_grad=True)
            upstream = torch.randn(32, 512, device="cuda", dtype=dtype)

            inputs = (gate, up, codes, s_prior, gs, gc)
            ref = film_swiglu_ref(*inputs, mode_id=mode_id)
            out = film_swiglu_custom(*inputs, mode_id=mode_id)
            ref_grads = torch.autograd.grad(ref, inputs, upstream, allow_unused=True)
            out_grads = torch.autograd.grad(out, inputs, upstream, allow_unused=True)

            out_err = (out.float() - ref.float()).abs().max().item()
            grad_err = max(
                ((a.float() if a is not None else torch.zeros_like(b.float())) - b.float()).abs().max().item()
                for a, b in zip(out_grads, ref_grads, strict=True)
                if b is not None
            )
            if out_err > out_atol or grad_err > grad_atol:
                raise RuntimeError(
                    f"film_swiglu parity failed for {mode_name}/{dtype_name}: out_err={out_err}, grad_err={grad_err}"
                )
            mode_errors[f"{mode_name}_{dtype_name}"] = {
                "max_out_err": out_err,
                "max_grad_err": grad_err,
            }

    # Verify full Gear B (prep + decoupled mult FiLM + writeback) parity and zero-difference invariant
    layer = Kestrel50Compare(cfg.model).cuda()
    x = torch.randn(1, 32, 4, cfg.model.d_model, device="cuda", requires_grad=True)
    upstream_x = torch.randn_like(x)

    def eval_gear_b(backend: str):
        diff, ctx, write, _ = layer.prep(x, prep_backend=backend)
        codes, s_prior, ids = layer.film.prepare(diff, ctx, torch.cat((ctx, diff), dim=-1))
        upd, _, _ = layer.film.step(diff, ctx, codes, s_prior, film_swiglu_backend=backend)
        out, _ = layer.writeback(x, upd, write, writeback_backend=backend)
        grads = torch.autograd.grad(out, (x, *layer.parameters()), upstream_x)
        return out.detach(), ids, grads

    ref_b, ids_b, grads_b = eval_gear_b("torch")
    out_b, actual_ids_b, acc_grads_b = eval_gear_b("custom")
    torch.testing.assert_close(actual_ids_b, ids_b)
    torch.testing.assert_close(out_b, ref_b, atol=3e-5, rtol=3e-4)
    torch.testing.assert_close(acc_grads_b, grads_b, atol=4e-4, rtol=4e-3)

    # Zero-difference invariant: identical lanes => ~0 update; zero_diff mode => bit-exact 0 on custom CUDA path
    with torch.no_grad():
        same = x[:, :, :1, :].expand_as(x).contiguous()
        for backend in ("torch", "custom"):
            diff, ctx, write, _ = layer.prep(same, prep_backend=backend)
            codes, s_prior, _ = layer.film.prepare(diff, ctx, torch.cat((ctx, diff), dim=-1))
            upd, _, _ = layer.film.step(diff, ctx, codes, s_prior, film_swiglu_backend=backend)
            out_same, _ = layer.writeback(same, upd, write, writeback_backend=backend)
            torch.testing.assert_close(out_same, same, rtol=0.0, atol=1e-6)
            diff0, ctx0, write0, _ = layer.prep(x, mode="zero_diff", prep_backend=backend)
            codes0, sp0, _ = layer.film.prepare(diff0, ctx0, torch.cat((ctx0, diff0), dim=-1))
            upd0, _, _ = layer.film.step(diff0, ctx0, codes0, sp0, film_swiglu_backend=backend)
            out0, _ = layer.writeback(x, upd0, write0, writeback_backend=backend)
            torch.testing.assert_close(out0, x, rtol=0.0, atol=0.0)

    # Verify BF16 dual-input grouped_mm matches explicit gather
    bank = layer.film
    d_in = torch.randn(16, cfg.model.d_model, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    u_in = torch.randn(16, cfg.model.d_model, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    r_in = torch.cat((u_in, d_in), dim=-1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        codes_gm, _, idx_gm = bank.prepare(d_in.unsqueeze(0), u_in.unsqueeze(0), r_in.unsqueeze(0))
        idx_flat = idx_gm.reshape(16, bank.top_k)
        g_e = (bank.expert_w_gate[idx_flat].bfloat16() @ d_in[:, None, :, None]).squeeze(-1)
        u_e = (bank.expert_w_up[idx_flat].bfloat16() @ u_in[:, None, :, None]).squeeze(-1)
        raw_exp = (bank.expert_w_down[idx_flat].bfloat16() @ (F.silu(g_e) * u_e).unsqueeze(-1)).squeeze(-1)
        rms = raw_exp.float().pow(2).mean(dim=-1, keepdim=True).add(bank.rmsnorm_eps).rsqrt()
        codes_exp = torch.tanh(raw_exp.float() * rms).reshape_as(codes_gm).bfloat16()
    rel_err = ((codes_gm.float() - codes_exp.float()).norm() / codes_exp.float().norm().clamp_min(1e-8)).item()
    if rel_err > 0.02:
        raise RuntimeError(f"Dual-input grouped_mm BF16 mismatch: rel_err={rel_err}")

    return {
        "film_modes": mode_errors,
        "gear_b_max_out_err": (out_b - ref_b).abs().max().item(),
        "gear_b_max_grad_err": max(
            (a - b).abs().max().item() for a, b in zip(grads_b, acc_grads_b, strict=True)
        ),
        "gear_b_zero_diff_exact": True,
        "dual_input_grouped_mm_rel_err": rel_err,
    }


@torch.no_grad()
def measure(model: Kestrel50Transformer, ids: torch.Tensor, valid: torch.Tensor) -> dict:
    """Measure one-time specialist prep vs. full 9-cycle forward time."""
    prep_events = {"a": [], "b": []}
    handles = []

    def _wrap_prepare(bank, bucket):
        orig = bank.prepare

        def wrapped(*args, **kwargs):
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            out = orig(*args, **kwargs)
            stop.record()
            bucket.append((start, stop))
            return out

        bank.prepare = wrapped
        handles.append((bank, orig))

    _wrap_prepare(model.gear_a_film, prep_events["a"])
    _wrap_prepare(model.compare.film, prep_events["b"])
    try:
        for _ in range(3):
            model.forward_hidden(ids, cycles=9, use_flex_mask=False)
        torch.cuda.synchronize()
    finally:
        for bank, orig in handles:
            bank.prepare = orig

    timing = {
        key: sum(a.elapsed_time(b) for a, b in pairs) / max(1, len(pairs))
        for key, pairs in prep_events.items()
    }
    return {
        "prep_ms_total": timing,
        "timing_positions": ids.numel(),
        "routing": model.routing_diagnostics(ids, valid),
    }


def main() -> None:
    run_preflight(
        parse_args,
        Kestrel50Transformer,
        KESTREL50_EXACT_PARAMS,
        check_gradients,
        check_kernels=check_kernels,
        measure=measure,
    )


if __name__ == "__main__":
    main()
