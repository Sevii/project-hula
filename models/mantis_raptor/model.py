"""Mantis-Raptor selects a second pair of experts after comparing the four post-fetch lanes."""

from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, replace
from typing import NamedTuple

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from models.mantis50.model import Mantis50Transformer
from models.mantis_raptor.config import RAPTOR_ARCH, MantisRaptorModelConfig
from models.mantis_turbo.kernels.reference import MODE_TO_ID
from models.mantis_turbo.model import CompareLanes
from models.trapdoor24.model import RoutedExpertBank
from shared.kernels.registry import get_op


class Route(NamedTuple):
    ids: torch.Tensor
    weights: torch.Tensor


@dataclass(frozen=True)
class RaptorRouting:
    """Per-forward B interventions. Capture and replay use one detached pair per executed cycle."""

    disable_routed: bool = False
    freeze_first: bool = False
    capture: list[Route] | None = None
    replay: tuple[Route, ...] | None = None

    def __post_init__(self):
        if self.disable_routed and (
            self.freeze_first or self.capture is not None or self.replay is not None
        ):
            raise ValueError("Cannot record or constrain a disabled route")
        if self.replay is not None and (self.freeze_first or self.capture is not None):
            raise ValueError("Replay requires a separate, unmodified capture")


class ComparisonExperts(RoutedExpertBank):
    """One route per token. Gate and up projections share a permutation, but use different inputs."""

    def forward(
        self, diff, context, *, frozen_idx=None, replay=None, swiglu_backend="torch"
    ):
        if replay is None:
            route = Route(*self.route(torch.cat((context, diff), dim=-1), frozen_idx))
        else:
            route = replay
            shape = (*diff.shape[:-1], self.top_k)
            if route.ids.shape != shape or route.weights.shape != shape:
                raise ValueError("B route trace does not match the current input")
        routed = self._dispatch_routed(
            diff.reshape(-1, self.d_model),
            route.ids.reshape(-1, self.top_k),
            route.weights.reshape(-1, self.top_k),
            swiglu_backend,
            up_flat=context.reshape(-1, self.d_model),
        )
        return routed.view_as(diff), route


class RoutedCompare(CompareLanes):
    def __init__(self, cfg: MantisRaptorModelConfig):
        super().__init__(cfg)
        self.moe = ComparisonExperts(
            replace(cfg.to_trapdoor_config(), n_shared_experts=0)
        )

    def forward(
        self,
        lanes,
        *,
        mode="compare",
        swiglu_backend="torch",
        prep_backend="torch",
        writeback_backend="torch",
        decode_backend="torch",
        return_stats=False,
        active_mask=None,
        frozen_idx=None,
        replay=None,
        disable_routed=False,
    ):
        # Both arms use the same controller and writeback. Turbo's single-token
        # kernel would perform its own dense write with a different rounding path.
        prep = get_op("mantis_compare_prep", prep_backend)
        writeback = get_op("mantis_compare_writeback", writeback_backend)
        swiglu = get_op("swiglu", swiglu_backend)
        qk = self.qk(lanes.to(self.qk.weight.dtype))
        with torch.autocast(lanes.device.type, enabled=False):
            diff, context, write = prep(
                lanes,
                qk,
                self.read,
                self.write,
                self.read_bias,
                self.write_bias,
                diff_floor=self.diff_floor,
                eps=self.rmsnorm_eps,
                mode_id=MODE_TO_ID[mode],
                out_bf16=qk.dtype == torch.bfloat16,
            )
        # Prep emits FP32 or BF16. Explicitly converted models (e.g. half())
        # need both dense and expert inputs in the projection dtype outside AMP.
        if not torch.is_autocast_enabled(lanes.device.type):
            diff = diff.to(self.gate.weight.dtype)
            context = context.to(self.up.weight.dtype)
        dense = self.down(swiglu(self.gate(diff), self.up(context)))
        routed = route = None
        if not disable_routed:
            routed, route = self.moe(
                diff,
                context,
                frozen_idx=frozen_idx,
                replay=replay,
                swiglu_backend=swiglu_backend,
            )
        out = writeback(lanes, dense if routed is None else dense + routed, write)
        stats = None
        if return_stats:
            with torch.no_grad():
                a = dense.float()
                b = torch.zeros_like(a) if routed is None else routed.float()
                if active_mask is not None:
                    a, b = a[active_mask], b[active_mask]
                stats = {
                    "b_dense_rms": a.square().mean().sqrt().item()
                    if a.numel()
                    else 0.0,
                    "b_routed_rms": b.square().mean().sqrt().item()
                    if b.numel()
                    else 0.0,
                    "b_update_cosine": F.cosine_similarity(a, b, dim=-1).mean().item()
                    if a.numel()
                    else 0.0,
                }
        return out, stats, route

    def step(
        self,
        lanes,
        *,
        cycle,
        first_ids,
        options,
        track_load,
        active_mask,
        checkpointed,
        **kwargs,
    ):
        options = options or RaptorRouting()
        if options.replay is not None and cycle > len(options.replay):
            raise ValueError("Missing cycle in B route trace")
        kwargs.update(
            active_mask=active_mask,
            frozen_idx=first_ids if options.freeze_first else None,
            replay=None if options.replay is None else options.replay[cycle - 1],
            disable_routed=options.disable_routed,
        )
        if checkpointed:
            out, stats, route = checkpoint(self, lanes, use_reentrant=False, **kwargs)
        else:
            fn = getattr(self, "_compiled_forward", None)
            out, stats, route = self(lanes, **kwargs) if fn is None else fn(lanes, **kwargs)
        if route is None:
            return out, stats, None
        # All mutable bookkeeping belongs outside the recomputed function.
        if track_load:
            self.moe.record_load(route.ids, active_mask)
        if options.capture is not None:
            options.capture.append(Route(route.ids.detach(), route.weights.detach()))
        return out, stats, route.ids


class MantisRaptorTransformer(Mantis50Transformer):
    ARCH = RAPTOR_ARCH
    compare_cls = RoutedCompare

    def _moe_weight_cache(self, device: torch.device):
        if not (device.type == "cuda" and hasattr(F, "grouped_mm")):
            return nullcontext()
        mm_dtype = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else next(self.parameters()).dtype
        )
        stack = ExitStack()
        stack.enter_context(
            self.base.burrow_core.moe.grouped_weight_cache(mm_dtype, fuse_gate_up=True)
        )
        stack.enter_context(
            self.compare.moe.grouped_weight_cache(mm_dtype, fuse_gate_up=False)
        )
        return stack

    def compile_cycle_body(self, *, dynamic: bool = True) -> None:
        """Compile the inner Gear B comparison body without altering state_dict keys or
        recompiling across variable cycle counts (C=6/9/12/15)."""
        self.compare._compiled_forward = torch.compile(
            self.compare.forward, dynamic=dynamic
        )

    def reset_load_stats(self):
        super().reset_load_stats()
        self.compare.moe.reset_load_stats()

    def update_load_balance_biases(self, eta, *, zero_center=False):
        metrics = {}
        for name, bank in (("a", self.base.burrow_core.moe), ("b", self.compare.moe)):
            metrics[f"{name}_inactive_experts"] = int(
                (bank._load_counts == 0).sum().item()
            )
            stats = bank.update_load_balance_bias(eta, zero_center=zero_center)
            metrics.update({f"{name}_{key}": value for key, value in stats.items()})
        metrics["load_max"] = max(metrics["a_load_max"], metrics["b_load_max"])
        metrics["rel_load_max"] = max(
            metrics["a_rel_load_max"], metrics["b_rel_load_max"]
        )
        return metrics

    def param_groups(
        self, weight_decay, *, use_muon=False, muon_weight_decay=0.05, core_lr_mult=1.0
    ):
        groups = super().param_groups(
            weight_decay,
            use_muon=use_muon,
            muon_weight_decay=muon_weight_decay,
            core_lr_mult=core_lr_mult,
        )
        bank = self.compare.moe
        for params, muon in (
            ([bank.router.weight], False),
            ([bank.w_gate, bank.w_up, bank.w_down], use_muon),
        ):
            trainable = [p for p in params if p.requires_grad]
            if trainable:
                groups.append(
                    {
                        "params": trainable,
                        "use_muon": muon,
                        "weight_decay": muon_weight_decay if muon else weight_decay,
                        "lr_mult": core_lr_mult if muon else 1.0,
                    }
                )
        return groups

    @torch.no_grad()
    def routing_diagnostics(self, ids, active_mask):
        if self.cfg.default_eval_cycles == 0:
            return {"a_switch_rates": [], "b_switch_rates": [], "compare_by_cycle": []}
        _, _, stats = self.forward_hidden(
            ids,
            cycles=self.cfg.default_eval_cycles,
            active_mask=active_mask,
            return_diagnostics=True,
            use_flex_mask=False,
        )
        return {
            k: stats[k]
            for k in ("a_switch_rates", "b_switch_rates", "compare_by_cycle")
        }
