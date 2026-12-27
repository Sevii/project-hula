"""Bounded Raptor GPU validation, expert timing and memory comparison."""

import torch
from torch.nn import functional as F

from models.mantis50.preflight import run_preflight
from models.mantis_raptor.config import MANTIS_RAPTOR_EXACT_PARAMS
from models.mantis_raptor.model import MantisRaptorTransformer, RoutedCompare
from models.mantis_raptor.train import parse_args


def check_gradients(model):
    for label, bank in (("A", model.base.burrow_core.moe), ("B", model.compare.moe)):
        for weight in (bank.router.weight, bank.w_gate, bank.w_up, bank.w_down):
            if weight.grad is None or not weight.grad.norm().item() > 0:
                raise RuntimeError(f"Missing gradient in Gear {label}")


def check_kernels(cfg):
    """Compare full Gear B and its gradients, then test grouped dispatch in BF16."""
    layer = RoutedCompare(cfg.model).cuda()
    x = torch.randn(1, 32, 4, cfg.model.d_model, device="cuda", requires_grad=True)
    upstream = torch.randn_like(x)

    def evaluate(backend):
        out, _, route = layer(
            x, prep_backend=backend, writeback_backend=backend, decode_backend="custom"
        )
        grad = torch.autograd.grad(out, (x, *layer.parameters()), upstream)
        return out.detach(), route.ids, grad

    ref, ids, grads = evaluate("torch")
    out, actual, accelerated = evaluate("custom")
    torch.testing.assert_close(actual, ids)
    torch.testing.assert_close(out, ref, atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(accelerated, grads, atol=3e-4, rtol=3e-3)
    result = {
        "max_output_error": (out - ref).abs().max().item(),
        "max_gradient_error": max(
            (a - b).abs().max().item() for a, b in zip(grads, accelerated, strict=True)
        ),
    }

    # Use an independent explicit gather for a small, deliberately sparse selection.
    bank = layer.moe
    d, u = (
        torch.randn(
            8,
            cfg.model.d_model,
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        for _ in range(2)
    )
    idx = torch.tensor([[0, 31], [31, 3], [2, 0], [3, 2]] * 2, device="cuda")
    weights = torch.randn(8, 2, device="cuda").softmax(-1).requires_grad_()
    params = (d, u, weights, bank.w_gate, bank.w_up, bank.w_down)

    def project(w, v):
        return (w[idx].bfloat16() @ v.unsqueeze(-1)).squeeze(-1)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = bank._dispatch_routed(d, idx, weights, "torch", up_flat=u)
        gate = project(bank.w_gate, d[:, None])
        up = project(bank.w_up, u[:, None])
        expected = (
            project(bank.w_down, F.silu(gate) * up) * weights.bfloat16().unsqueeze(-1)
        ).sum(1)
    dy = torch.randn_like(y)
    grouped_grad = torch.autograd.grad(y, params, dy)
    expected_grad = torch.autograd.grad(expected, params, dy)

    def relative(a, b):
        return (
            (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-8)
        ).item()

    result["grouped_relative_error"] = relative(y, expected)
    result["grouped_max_relative_gradient_error"] = max(
        relative(a, b) for a, b in zip(grouped_grad, expected_grad, strict=True)
    )
    if not (
        result["grouped_relative_error"] < 0.02
        and result["grouped_max_relative_gradient_error"] < 0.03
    ):
        raise RuntimeError(f"Grouped BF16 dispatch failed reference check {result}")

    # With no routed signal the intervention must leave every lane unchanged
    # relative to the normal path, including the single-position decode case.
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        bank.w_down.zero_()
        for backend in ("torch", "custom"):
            options = {"prep_backend": backend, "writeback_backend": backend}
            for sample in (x, x[:, :1]):
                baseline = layer(sample, **options)[0]
                disabled = layer(sample, disable_routed=True, **options)[0]
                torch.testing.assert_close(disabled, baseline, rtol=0, atol=0)
    result["zero_routed_ablation_exact"] = True
    return result


@torch.no_grad()
def measure(model, ids, valid):
    """CUDA event intervals include selection, expert projections and reduction in each bank."""
    samples = {"a": [], "b": []}
    handles = []

    def timed(bank, events):
        def start(*args):
            pair = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            events.append(pair)
            pair[0].record()

        def stop(*args):
            events[-1][1].record()

        handles.extend(
            (bank.register_forward_pre_hook(start), bank.register_forward_hook(stop))
        )

    timed(model.base.burrow_core.moe, samples["a"])
    timed(model.compare.moe, samples["b"])
    try:
        for _ in range(3):
            model.forward_hidden(ids, cycles=9, use_flex_mask=False)
        torch.cuda.synchronize()
    finally:
        for handle in handles:
            handle.remove()
    timing = {
        key: sum(a.elapsed_time(b) for a, b in pairs) / len(pairs)
        for key, pairs in samples.items()
    }
    return {
        "expert_ms_per_cycle": timing,
        "timing_positions": ids.numel(),
        "routing": model.routing_diagnostics(ids, valid),
    }


def main():
    run_preflight(
        parse_args,
        MantisRaptorTransformer,
        MANTIS_RAPTOR_EXACT_PARAMS,
        check_gradients,
        check_kernels=check_kernels,
        measure=measure,
    )


if __name__ == "__main__":
    main()
