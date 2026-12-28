"""Mantis-Raptor-Asymmetric: unequal Gear A / Gear B expert banks with scaled zero-centered balancing."""

from __future__ import annotations

import hashlib
import math
from dataclasses import replace

import torch

from models.mantis_raptor.model import (
    ComparisonExperts,
    MantisRaptorTransformer,
    RoutedCompare,
)
from models.mantis_raptor_asymmetric.config import (
    RAPTOR_ASYMMETRIC_ARCH,
    MantisRaptorAsymmetricModelConfig,
)
from models.mantis_turbo.model import CompareLanes
from shared.kernels.registry import KernelConfig


def _record_generator(seed: int, global_id: int, tensor_name: str) -> torch.Generator:
    digest = hashlib.blake2b(
        f"{seed}:{global_id}:{tensor_name}".encode(), digest_size=8
    ).digest()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int.from_bytes(digest, "little") & ((1 << 63) - 1))
    return gen


class AsymmetricRoutedCompare(RoutedCompare):
    """Gear B comparison layer with an independently sized routed expert bank."""

    def __init__(self, cfg: MantisRaptorAsymmetricModelConfig):
        CompareLanes.__init__(self, cfg)
        self.moe = ComparisonExperts(
            replace(
                cfg.to_trapdoor_config(),
                n_routed_experts=cfg.n_compare_experts,
                n_shared_experts=0,
            )
        )


class MantisRaptorAsymmetricTransformer(MantisRaptorTransformer):
    ARCH = RAPTOR_ASYMMETRIC_ARCH
    compare_cls = AsymmetricRoutedCompare

    def __init__(
        self,
        cfg: MantisRaptorAsymmetricModelConfig,
        kernels: KernelConfig | None = None,
    ):
        super().__init__(cfg, kernels)
        if cfg.common_init_seed is not None:
            self.init_common_expert_pool(cfg.common_init_seed)

    @torch.no_grad()
    def init_common_expert_pool(self, seed: int) -> None:
        """Partition one deterministic `(E_A + E_B)` expert pool into Gear A `[0..E_A)` and Gear B `[E_A..E_A+E_B)`."""
        bank_a = self.base.burrow_core.moe
        bank_b = self.compare.moe
        n_a = int(self.cfg.n_routed_experts)
        n_b = int(self.cfg.n_compare_experts)
        init_std = float(self.cfg.init_std)
        resid_std = float(self.cfg.residual_init_std)

        for global_id in range(n_a + n_b):
            if global_id < n_a:
                bank, local_id = bank_a, global_id
            else:
                bank, local_id = bank_b, global_id - n_a

            for name, target, std in (
                ("router", bank.router.weight[local_id], init_std),
                ("w_gate", bank.w_gate[local_id], init_std),
                ("w_up", bank.w_up[local_id], init_std),
                ("w_down", bank.w_down[local_id], resid_std),
            ):
                gen = _record_generator(seed, global_id, name)
                draw = torch.empty(target.shape, dtype=torch.float32).normal_(
                    mean=0.0, std=std, generator=gen
                )
                target.copy_(draw.to(device=target.device, dtype=target.dtype))

    def update_load_balance_biases(self, eta: float) -> dict[str, float]:
        metrics: dict[str, float] = {}
        for name, bank in (("a", self.base.burrow_core.moe), ("b", self.compare.moe)):
            e_count = int(bank.n_routed_experts)
            total = float(bank._load_total.item())
            eta_bank = float(eta) * math.sqrt(32.0 / float(e_count))
            metrics[f"{name}_inactive_experts"] = int(
                (bank._load_counts == 0).sum().item()
            )
            stats = bank.update_load_balance_bias(eta_bank)
            if self.cfg.zero_center_balance_bias and eta_bank > 0.0 and total > 0.0:
                bank.load_balance_bias.sub_(bank.load_balance_bias.mean())
            metrics.update({f"{name}_{key}": value for key, value in stats.items()})
            metrics[f"{name}_rel_load_max"] = float(e_count) * float(stats["load_max"])
            metrics[f"{name}_eta_bank"] = eta_bank
            bias = bank.load_balance_bias.detach().float()
            clamp = float(bank.load_balance_clamp)
            metrics[f"{name}_bias_mean"] = float(bias.mean().item())
            metrics[f"{name}_bias_std"] = float(bias.std(unbiased=False).item())
            metrics[f"{name}_bias_clamp_frac"] = float(
                (bias.abs() >= clamp - 1e-6).float().mean().item()
            )
        metrics["load_max"] = max(metrics["a_load_max"], metrics["b_load_max"])
        metrics["rel_load_max"] = max(
            metrics["a_rel_load_max"], metrics["b_rel_load_max"]
        )
        return metrics
