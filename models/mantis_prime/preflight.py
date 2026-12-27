"""Profile Prime and the top-4 control on the same pilot batches."""

from dataclasses import replace

import torch

from models.mantis50.preflight import run_preflight
from models.mantis_prime.config import MANTIS_PRIME_EXACT_PARAMS
from models.mantis_prime.model import MantisPrimeTransformer
from models.mantis_prime.train import parse_args
from models.trapdoor24.model import BurrowMicroMoEFFN


def check_gradients(model):
    bank = model.base.burrow_core.moe
    weights = [bank.router.weight, bank.w_gate, bank.w_up, bank.w_down]
    weights.extend(block.wq.weight for block in model.base.sync_core)
    weights.append(model.compare.gate.weight)
    for weight in weights:
        if weight.grad is None or not weight.grad.norm().item() > 0:
            raise RuntimeError("Missing gradient in Prime's Sync, router or gears")


@torch.no_grad()
def check_kernels(cfg):
    """Force selections above 31, including the last expert in the bank."""
    result = {}
    for ids in ([32, 63], [0, 31, 32, 63]):
        config = replace(cfg.model, top_k=len(ids))
        moe = BurrowMicroMoEFFN(config.to_trapdoor_config()).cuda().eval()
        z = torch.randn(1, 1, config.d_model, device="cuda", dtype=torch.bfloat16)
        delta = torch.randn_like(z)
        idx = torch.tensor([[ids]], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ref, _ = moe(z, delta, frozen_idx=idx)
            actual, selected = moe(
                z, delta, frozen_idx=idx, moe_decode_backend="custom"
            )
        torch.testing.assert_close(selected, idx)
        relative = ((actual.float() - ref.float()).norm() / ref.float().norm()).item()
        if not relative < 0.03:
            raise RuntimeError(f"Bad decode for {ids} with relative error {relative}")
        result[f"top{len(ids)}"] = {"ids": ids, "relative_error": relative}
    return result


def measure(model, ids, valid):
    return {"routing": model.routing_diagnostics(ids, valid)}


def main():
    run_preflight(
        parse_args,
        MantisPrimeTransformer,
        MANTIS_PRIME_EXACT_PARAMS,
        check_gradients,
        check_kernels=check_kernels,
        measure=measure,
        controls={"top4_trials": {"top_k": 4}},
    )


if __name__ == "__main__":
    main()
