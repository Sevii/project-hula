"""Single-latch Mantis-Prime with dense signed lane comparison."""

import torch

from models.mantis50.model import Mantis50Transformer
from models.mantis_prime.config import PRIME_ARCH


class MantisPrimeTransformer(Mantis50Transformer):
    ARCH = PRIME_ARCH

    def update_load_balance_biases(self, eta):
        counts = self.base.burrow_core.moe._load_counts
        inactive = int((counts == 0).sum().item())
        return {**super().update_load_balance_biases(eta), "inactive_experts": inactive}

    @torch.no_grad()
    def routing_diagnostics(self, ids, active_mask):
        """Inspect both gears on a fixed validation batch without changing load counters."""
        valid = active_mask.bool()
        by_cycle = []

        def rms(x):
            selected = x[valid].float()
            return selected.square().mean().sqrt().item() if selected.numel() else 0.0

        def record_experts(module, args, result):
            output, indices = result
            counts = torch.bincount(
                indices[valid].flatten(), minlength=module.n_routed_experts
            )
            by_cycle.append(
                {"assignments": counts.tolist(), "expert_output_rms": rms(output)}
            )

        def record_comparison(module, args, result):
            by_cycle[-1]["compare_update_rms"] = rms(
                result[0].float() - args[0].float()
            )

        expert_hook = self.base.burrow_core.moe.register_forward_hook(record_experts)
        compare_hook = self.compare.register_forward_hook(record_comparison)
        try:
            self.forward_hidden(
                ids,
                cycles=self.cfg.max_train_cycles,
                use_flex_mask=False,
                track_load=False,
            )
        finally:
            expert_hook.remove()
            compare_hook.remove()
        return {"valid_positions": int(valid.sum().item()), "by_cycle": by_cycle}
