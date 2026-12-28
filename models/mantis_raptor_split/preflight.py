"""Bounded Raptor-Split GPU validation, per-slot dispatch parity, and saturation check."""

import torch
from torch.nn import functional as F

from models.mantis50.preflight import run_preflight
from models.mantis_raptor.preflight import measure
from models.mantis_raptor_split.config import MANTIS_RAPTOR_SPLIT_EXACT_PARAMS
from models.mantis_raptor_split.model import (
    MantisRaptorSplitTransformer,
    SplitRoutedCompare,
)
from models.mantis_raptor_split.train import parse_args


def check_gradients(model):
    for label, bank in (("A", model.base.burrow_core.moe), ("B", model.compare.moe)):
        for weight in (bank.router.weight, bank.w_gate, bank.w_up, bank.w_down):
            if weight.grad is None or not weight.grad.norm().item() > 0:
                raise RuntimeError(f"Missing gradient in Gear {label}")
    for name in model.compare.split_parameter_names():
        param = getattr(model.compare, name.split(".", 1)[1])
        if param.grad is None or not param.grad.norm().item() > 0:
            raise RuntimeError(f"Missing gradient in Split parameter {name}")


def check_kernels(cfg):
    """Verify per-slot BF16 grouped dispatch, donor parity, and zero-routed ablation on CUDA."""
    layer = SplitRoutedCompare(cfg.model).cuda()
    x = torch.randn(1, 32, 4, cfg.model.d_model, device="cuda", requires_grad=True)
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
        slots = bank._dispatch_routed_per_slot(d, idx, weights, "torch", up_flat=u)
        gate = project(bank.w_gate, d[:, None])
        up = project(bank.w_up, u[:, None])
        expected = project(bank.w_down, F.silu(gate) * up) * weights.bfloat16().unsqueeze(-1)
    dy = torch.randn_like(slots)
    grouped_grad = torch.autograd.grad(slots, params, dy)
    expected_grad = torch.autograd.grad(expected, params, dy)

    def relative(a, b):
        return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-8)).item()

    result = {
        "per_slot_grouped_relative_error": relative(slots, expected),
        "per_slot_grouped_max_relative_gradient_error": max(
            relative(a, b) for a, b in zip(grouped_grad, expected_grad, strict=True)
        ),
    }
    if not (
        result["per_slot_grouped_relative_error"] < 0.02
        and result["per_slot_grouped_max_relative_gradient_error"] < 0.03
    ):
        raise RuntimeError(f"Per-slot BF16 dispatch failed reference check {result}")

    # Verify zero-init tie_writes exactness and zero-routed ablation on CUDA BF16.
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for sample in (x, x[:, :1]):
            baseline = layer(sample)[0]
            tied = layer(sample, tie_writes=True)[0]
            torch.testing.assert_close(tied, baseline, rtol=0, atol=0)
        bank.w_down.zero_()
        for sample in (x, x[:, :1]):
            baseline = layer(sample)[0]
            disabled = layer(sample, disable_routed=True)[0]
            torch.testing.assert_close(disabled, baseline, rtol=0, atol=0)
    result["zero_init_tie_exact"] = True
    result["zero_routed_ablation_exact"] = True
    return result


def main():
    run_preflight(
        parse_args,
        MantisRaptorSplitTransformer,
        MANTIS_RAPTOR_SPLIT_EXACT_PARAMS,
        check_gradients,
        check_kernels=check_kernels,
        measure=measure,
    )


if __name__ == "__main__":
    main()
