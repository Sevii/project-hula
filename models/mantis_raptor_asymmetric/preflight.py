"""Bounded Raptor-Asymmetric GPU validation for A48 (48/16) and B48 (16/48) bank splits."""

import torch
from torch.nn import functional as F

from models.mantis50.preflight import run_preflight
from models.mantis_raptor.preflight import check_gradients, measure
from models.mantis_raptor_asymmetric.config import (
    MANTIS_RAPTOR_ASYMMETRIC_EXACT_PARAMS,
)
from models.mantis_raptor_asymmetric.model import (
    AsymmetricRoutedCompare,
    MantisRaptorAsymmetricTransformer,
)
from models.mantis_raptor_asymmetric.train import parse_args


def check_kernels(cfg):
    """Check boundary expert indices (0, 15, 47), grouped BF16 dispatch, and A decode kernel."""
    results = {}
    for label, n_a, n_b in (("a48", 48, 16), ("b48", 16, 48)):
        mcfg = type(cfg.model)(n_routed_experts=n_a, n_compare_experts=n_b)
        layer = AsymmetricRoutedCompare(mcfg).cuda()
        bank = layer.moe
        last_b = n_b - 1
        d, u = (
            torch.randn(
                8,
                mcfg.d_model,
                device="cuda",
                dtype=torch.bfloat16,
                requires_grad=True,
            )
            for _ in range(2)
        )
        idx = torch.tensor(
            [[0, last_b], [last_b, 3], [2, 0], [3, 2]] * 2, device="cuda"
        )
        weights = torch.randn(8, 2, device="cuda").softmax(-1).requires_grad_()

        def project(w, v, sel=idx):
            return (w[sel].bfloat16() @ v.unsqueeze(-1)).squeeze(-1)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = bank._dispatch_routed(d, idx, weights, "torch", up_flat=u)
            expected = (
                project(
                    bank.w_down,
                    F.silu(project(bank.w_gate, d[:, None]))
                    * project(bank.w_up, u[:, None]),
                )
                * weights.bfloat16().unsqueeze(-1)
            ).sum(1)
        rel_err = (
            (y.float() - expected.float()).norm()
            / expected.float().norm().clamp_min(1e-8)
        ).item()
        if rel_err >= 0.02:
            raise RuntimeError(f"{label} B grouped dispatch error {rel_err}")

        # Exercise Gear A fused Blackwell single-token decode at boundary IDs (0, n_a - 1).
        model = MantisRaptorAsymmetricTransformer(mcfg, cfg.kernels).cuda().eval()
        a_bank = model.base.burrow_core.moe
        z_one = torch.randn(1, 1, mcfg.d_model, device="cuda", dtype=torch.bfloat16)
        delta_one = torch.randn_like(z_one)
        frozen = torch.tensor([[[0, n_a - 1]]], device="cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            y_torch = a_bank(z_one, delta_one, moe_decode_backend="torch", frozen_idx=frozen)[0]
            y_custom = a_bank(z_one, delta_one, moe_decode_backend="custom", frozen_idx=frozen)[0]
        a_err = (y_custom.float() - y_torch.float()).abs().max().item()
        if a_err > 0.02:
            raise RuntimeError(f"{label} A decode boundary error {a_err}")
        results[label] = {
            "b_grouped_relative_error": rel_err,
            "a_decode_boundary_max_error": a_err,
        }
    return results


def main():
    run_preflight(
        parse_args,
        MantisRaptorAsymmetricTransformer,
        MANTIS_RAPTOR_ASYMMETRIC_EXACT_PARAMS,
        check_gradients,
        check_kernels=check_kernels,
        measure=measure,
        controls={"b48": {"n_routed_experts": 16, "n_compare_experts": 48}},
    )


if __name__ == "__main__":
    main()
