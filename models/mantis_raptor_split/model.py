"""Mantis-Raptor-Split: learns read/key-aware and per-expert lane write corrections in Gear B."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from models.mantis_raptor.model import (
    ComparisonExperts,
    MantisRaptorTransformer,
    RaptorRouting,
    Route,
    RoutedCompare,
)
from models.mantis_raptor_split.config import (
    RAPTOR_SPLIT_ARCH,
    MantisRaptorSplitModelConfig,
)
from models.mantis_turbo.kernels.reference import (
    MODE_CONTEXT_ONLY,
    MODE_FLIP_DIFF,
    MODE_TO_ID,
    MODE_UNIFORM,
    MODE_ZERO_DIFF,
)
from models.trapdoor24.model import parameter_free_rms
from shared.kernels.registry import KernelConfig, get_op


@dataclass(frozen=True)
class SplitRouting(RaptorRouting):
    """Per-forward Gear B interventions, adding Split write-tying controls."""

    tie_writes: bool = False
    disable_expert_offsets: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.disable_routed and (self.tie_writes or self.disable_expert_offsets):
            raise ValueError("Cannot tie or mask writes when routed B is disabled")


class SplitComparisonExperts(ComparisonExperts):
    """Comparison experts that can preserve individual top-k expert outputs before reduction."""

    def _dispatch_routed_per_slot(
        self,
        z_flat: torch.Tensor,
        idx: torch.Tensor,
        weights: torch.Tensor,
        swiglu_backend: str,
        *,
        up_flat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return weighted per-slot expert outputs `[n_tok, top_k, d_model]`."""
        n_tok, _ = z_flat.shape
        k = idx.shape[1]
        swiglu_fn = get_op("swiglu", swiglu_backend)  # type: ignore[arg-type]

        if n_tok == 1:
            sel = idx[0]
            z_k = z_flat.expand(k, -1).unsqueeze(-1)
            g_k = torch.bmm(self.w_gate[sel].to(z_flat.dtype), z_k).squeeze(-1)
            up_k = z_k if up_flat is None else up_flat.expand(k, -1).unsqueeze(-1)
            u_k = torch.bmm(self.w_up[sel].to(z_flat.dtype), up_k).squeeze(-1)
            act_k = swiglu_fn(g_k, u_k)
            out_k = torch.bmm(self.w_down[sel].to(z_flat.dtype), act_k.unsqueeze(-1)).squeeze(-1)
            return (out_k * weights[0].unsqueeze(-1).to(out_k.dtype)).unsqueeze(0)

        flat_idx = idx.reshape(-1)
        flat_w = weights.reshape(-1, 1).to(z_flat.dtype)

        order = torch.argsort(flat_idx)
        sorted_exp = flat_idx[order]
        sorted_tok = torch.div(order, k, rounding_mode="floor")
        sorted_w = flat_w[order]
        sorted_z = z_flat.index_select(0, sorted_tok).contiguous()
        sorted_up = sorted_z if up_flat is None else up_flat.index_select(0, sorted_tok)
        counts = torch.bincount(sorted_exp, minlength=self.n_routed_experts)

        use_grouped = sorted_z.is_cuda and hasattr(F, "grouped_mm")
        mm_dtype = (
            torch.get_autocast_dtype("cuda")
            if (use_grouped and torch.is_autocast_enabled("cuda"))
            else sorted_z.dtype
        )
        if use_grouped and mm_dtype in (torch.bfloat16, torch.float16):
            offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
            z_mm = sorted_z.to(mm_dtype).contiguous()
            w_d_t, w_gu_t, w_g_t, w_u_t = self._resolve_grouped_weights(
                mm_dtype, has_up_flat=(up_flat is not None)
            )
            if w_gu_t is not None:
                g_all, u_all = F.grouped_mm(z_mm, w_gu_t, offs=offs).chunk(2, dim=-1)
            else:
                assert w_g_t is not None and w_u_t is not None
                g_all = F.grouped_mm(z_mm, w_g_t, offs=offs)
                u_all = F.grouped_mm(sorted_up.to(mm_dtype), w_u_t, offs=offs)
            act_all = swiglu_fn(g_all, u_all).to(mm_dtype).contiguous()
            sorted_out = F.grouped_mm(act_all, w_d_t, offs=offs).to(z_flat.dtype)
        else:
            out_chunks: list[torch.Tensor] = []
            offset = 0
            for e_id, cnt in enumerate(counts.tolist()):
                if cnt == 0:
                    continue
                z_c = sorted_z[offset : offset + cnt]
                g_c = F.linear(z_c, self.w_gate[e_id].to(z_c.dtype))
                u_c = F.linear(sorted_up[offset : offset + cnt], self.w_up[e_id].to(z_c.dtype))
                act_c = swiglu_fn(g_c, u_c)
                out_chunks.append(F.linear(act_c, self.w_down[e_id].to(act_c.dtype)))
                offset += cnt
            sorted_out = torch.cat(out_chunks, dim=0)

        weighted = sorted_out * sorted_w
        out_flat = torch.zeros_like(weighted).index_copy(0, order, weighted)
        return out_flat.view(n_tok, k, self.d_model)

    def forward_per_slot(
        self, diff, context, *, frozen_idx=None, replay=None, swiglu_backend="torch"
    ) -> tuple[torch.Tensor, Route]:
        if replay is None:
            route = Route(*self.route(torch.cat((context, diff), dim=-1), frozen_idx))
        else:
            route = replay
            shape = (*diff.shape[:-1], self.top_k)
            if route.ids.shape != shape or route.weights.shape != shape:
                raise ValueError("B route trace does not match the current input")
        slots = self._dispatch_routed_per_slot(
            diff.reshape(-1, self.d_model),
            route.ids.reshape(-1, self.top_k),
            route.weights.reshape(-1, self.top_k),
            swiglu_backend,
            up_flat=context.reshape(-1, self.d_model),
        )
        return slots.view(*diff.shape[:-1], self.top_k, self.d_model), route


class SplitRoutedCompare(RoutedCompare):
    """Gear B comparison with separate zero-initialized routed write corrections."""

    def __init__(self, cfg: MantisRaptorSplitModelConfig):
        super().__init__(cfg)
        self.split_form = cfg.split_form
        self.moe = SplitComparisonExperts(
            replace(cfg.to_trapdoor_config(), n_shared_experts=0)
        )
        # Register only the offset parameters belonging to the chosen split form,
        # all zero-initialized so step 0 reproduces the Raptor donor bit-for-bit.
        if self.split_form == "gain":
            self.split_gain = nn.Parameter(torch.zeros(cfg.k_lanes, dtype=torch.float32))
        if self.split_form in ("bias", "key", "qk", "full"):
            self.split_write_bias = nn.Parameter(
                torch.zeros(cfg.k_lanes, dtype=torch.float32)
            )
        if self.split_form in ("key", "qk", "full"):
            self.split_write_k = nn.Parameter(torch.zeros(self.rank, dtype=torch.float32))
        if self.split_form in ("qk", "full"):
            self.split_write_q = nn.Parameter(torch.zeros(self.rank, dtype=torch.float32))
        if self.split_form == "full":
            self.split_expert_bias = nn.Parameter(
                torch.zeros(cfg.n_routed_experts, cfg.k_lanes, dtype=torch.float32)
            )

    def split_parameters(self) -> list[nn.Parameter]:
        names = (
            "split_gain",
            "split_write_q",
            "split_write_k",
            "split_write_bias",
            "split_expert_bias",
        )
        return [getattr(self, name) for name in names if hasattr(self, name)]

    def split_parameter_names(self) -> tuple[str, ...]:
        names = (
            "split_gain",
            "split_write_q",
            "split_write_k",
            "split_write_bias",
            "split_expert_bias",
        )
        return tuple(f"compare.{name}" for name in names if hasattr(self, name))

    def _prepare(
        self, lanes: torch.Tensor, qk_raw: torch.Tensor, mode: str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact FP32 Gear B preparation matching `compare_prep_ref` while returning `q, k, z, w`."""
        mode_id = MODE_CONTEXT_ONLY if self.context_only else MODE_TO_ID[mode]
        with torch.autocast(lanes.device.type, enabled=False):
            lf = lanes.float()
            ms = lf.square().mean(dim=-1, keepdim=True)
            inv_rms = torch.rsqrt(ms + self.rmsnorm_eps)
            unit = lf * inv_rms

            qk = qk_raw.float() * inv_rms
            q, k = qk.split(self.rank, dim=-1)

            scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.rank)
            if mode_id == MODE_UNIFORM:
                scores = torch.zeros_like(scores)
            peers = scores.masked_fill(self.diagonal, -torch.inf).softmax(dim=-1)

            read = (q @ self.read.float() + self.read_bias.float()).softmax(dim=-1)
            z = k @ self.write.float() + self.write_bias.float()
            w = z.tanh()

            coeff = read - (read.unsqueeze(-2) @ peers).squeeze(-2)
            context, diff = (torch.stack((read, coeff), dim=-2) @ unit).unbind(-2)

            power = unit.square().mean(dim=(-2, -1)).unsqueeze(-1)
            diff_sq_mean = diff.square().mean(dim=-1, keepdim=True)
            denom = (diff_sq_mean + self.diff_floor * power + self.rmsnorm_eps).sqrt()

            u_out = parameter_free_rms(context, self.rmsnorm_eps)
            diff_norm = diff / denom
            if mode_id == MODE_CONTEXT_ONLY:
                g_out = u_out
            elif mode_id == MODE_FLIP_DIFF:
                g_out = -diff_norm
            elif mode_id == MODE_ZERO_DIFF:
                g_out = torch.zeros_like(diff_norm)
            else:
                g_out = diff_norm

            out_dtype = torch.bfloat16 if qk_raw.dtype == torch.bfloat16 else torch.float32
            return g_out.to(out_dtype), u_out.to(out_dtype), q, k, z, w

    def _compute_routed_writes(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        z: torch.Tensor,
        w: torch.Tensor,
        route_ids: torch.Tensor | None,
        *,
        tie_writes: bool,
        disable_expert_offsets: bool,
    ) -> torch.Tensor:
        if tie_writes:
            if self.split_form == "full":
                return w.unsqueeze(-2).expand(*w.shape[:-1], self.moe.top_k, w.shape[-1])
            return w
        if self.split_form == "gain":
            return ((1.0 + self.split_gain.float().tanh()) * z).tanh()
        if self.split_form == "bias":
            return (z + self.split_write_bias.float()).tanh()
        if self.split_form == "key":
            return (z + k @ self.split_write_k.float() + self.split_write_bias.float()).tanh()
        z_qk = (
            z
            + q @ self.split_write_q.float()
            + k @ self.split_write_k.float()
            + self.split_write_bias.float()
        )
        if self.split_form == "qk":
            return z_qk.tanh()
        assert route_ids is not None
        z_exp = z_qk.unsqueeze(-2)
        if disable_expert_offsets:
            z_exp = z_exp.expand(*z_qk.shape[:-1], self.moe.top_k, z_qk.shape[-1])
        else:
            z_exp = z_exp + self.split_expert_bias.float()[route_ids]
        return z_exp.tanh()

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
        tie_writes=False,
        disable_expert_offsets=False,
    ):
        # Split keeps exact FP32 prep/writeback in PyTorch until fused Split kernels exist.
        swiglu = get_op("swiglu", swiglu_backend)
        qk_raw = self.qk(lanes.to(self.qk.weight.dtype))
        diff, context, q, k, z, w = self._prepare(lanes, qk_raw, mode)

        if not torch.is_autocast_enabled(lanes.device.type):
            diff = diff.to(self.gate.weight.dtype)
            context = context.to(self.up.weight.dtype)

        dense = self.down(swiglu(self.gate(diff), self.up(context)))
        routed = route = dv = None

        if disable_routed:
            delta = w.unsqueeze(-1) * dense.float().unsqueeze(-2)
        elif self.split_form == "full":
            routed_slots, route = self.moe.forward_per_slot(
                diff,
                context,
                frozen_idx=frozen_idx,
                replay=replay,
                swiglu_backend=swiglu_backend,
            )
            routed = routed_slots.sum(dim=-2)
            combined = dense + routed
            v = self._compute_routed_writes(
                q,
                k,
                z,
                w,
                route.ids,
                tie_writes=tie_writes,
                disable_expert_offsets=disable_expert_offsets,
            )
            dv = v - w.unsqueeze(-2)
            delta = w.unsqueeze(-1) * combined.float().unsqueeze(-2) + torch.einsum(
                "...kl,...kd->...ld", dv, routed_slots.float()
            )
        else:
            routed, route = self.moe(
                diff,
                context,
                frozen_idx=frozen_idx,
                replay=replay,
                swiglu_backend=swiglu_backend,
            )
            combined = dense + routed
            v = self._compute_routed_writes(
                q,
                k,
                z,
                w,
                route.ids,
                tie_writes=tie_writes,
                disable_expert_offsets=disable_expert_offsets,
            )
            dv = v - w
            delta = (
                w.unsqueeze(-1) * combined.float().unsqueeze(-2)
                + dv.unsqueeze(-1) * routed.float().unsqueeze(-2)
            )

        out = (lanes.float() + delta).to(lanes.dtype)

        stats = None
        if return_stats:
            with torch.no_grad():
                a = dense.float()
                b = torch.zeros_like(a) if routed is None else routed.float()
                z_stat = z.detach().float()
                w_stat = w.detach().float()
                d_stat = delta.detach().float()
                dv_stat = None if dv is None else dv.detach().float()
                if active_mask is not None:
                    mask = active_mask.bool()
                    a, b = a[mask], b[mask]
                    z_stat, w_stat = z_stat[mask], w_stat[mask]
                    d_stat = d_stat[mask]
                    if dv_stat is not None:
                        dv_stat = dv_stat[mask]
                if a.numel():
                    flat_delta = d_stat.reshape(-1, d_stat.shape[-2], d_stat.shape[-1])
                    gram = flat_delta @ flat_delta.transpose(-1, -2)
                    sv = torch.linalg.eigvalsh(gram).clamp_min(0.0).sqrt()
                    s1 = sv[:, -1].clamp_min(1e-8)
                    s2_ratio = (sv[:, -2] / s1).mean().item()
                    s3_ratio = (sv[:, -3] / s1).mean().item()
                    stats = {
                        "b_dense_rms": a.square().mean().sqrt().item(),
                        "b_routed_rms": b.square().mean().sqrt().item(),
                        "b_update_cosine": F.cosine_similarity(a, b, dim=-1).mean().item(),
                        "b_write_z_abs_mean": z_stat.abs().mean().item(),
                        "b_write_tanh_deriv_mean": (1.0 - w_stat.square()).mean().item(),
                        "b_split_coeff_diff_rms": (
                            0.0 if dv_stat is None else dv_stat.square().mean().sqrt().item()
                        ),
                        "b_delta_s2_ratio": s2_ratio,
                        "b_delta_s3_ratio": s3_ratio,
                    }
                else:
                    stats = {
                        "b_dense_rms": 0.0,
                        "b_routed_rms": 0.0,
                        "b_update_cosine": 0.0,
                        "b_write_z_abs_mean": 0.0,
                        "b_write_tanh_deriv_mean": 0.0,
                        "b_split_coeff_diff_rms": 0.0,
                        "b_delta_s2_ratio": 0.0,
                        "b_delta_s3_ratio": 0.0,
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
        options = options or SplitRouting()
        if options.replay is not None and cycle > len(options.replay):
            raise ValueError("Missing cycle in B route trace")
        kwargs.update(
            active_mask=active_mask,
            frozen_idx=first_ids if options.freeze_first else None,
            replay=None if options.replay is None else options.replay[cycle - 1],
            disable_routed=options.disable_routed,
            tie_writes=getattr(options, "tie_writes", False),
            disable_expert_offsets=getattr(options, "disable_expert_offsets", False),
        )
        if checkpointed:
            out, stats, route = checkpoint(self, lanes, use_reentrant=False, **kwargs)
        else:
            fn = getattr(self, "_compiled_forward", None)
            out, stats, route = self(lanes, **kwargs) if fn is None else fn(lanes, **kwargs)
        if route is None:
            return out, stats, None
        if track_load:
            self.moe.record_load(route.ids, active_mask)
        if options.capture is not None:
            options.capture.append(Route(route.ids.detach(), route.weights.detach()))
        return out, stats, route.ids


class MantisRaptorSplitTransformer(MantisRaptorTransformer):
    ARCH = RAPTOR_SPLIT_ARCH
    compare_cls = SplitRoutedCompare

    def param_groups(
        self, weight_decay, *, use_muon=False, muon_weight_decay=0.05, core_lr_mult=1.0
    ):
        groups = super().param_groups(
            weight_decay,
            use_muon=use_muon,
            muon_weight_decay=muon_weight_decay,
            core_lr_mult=core_lr_mult,
        )
        trainable = [p for p in self.compare.split_parameters() if p.requires_grad]
        if trainable:
            groups.append(
                {
                    "params": trainable,
                    "use_muon": False,
                    "weight_decay": 0.0,
                    "lr_mult": float(self.cfg.split_lr_mult),
                }
            )
        return groups


def load_from_raptor_donor(
    donor_ckpt_or_path: Path | str | dict[str, Any],
    *,
    split_form: str = "full",
    split_lr_mult: float = 1.0,
    device: torch.device | str = "cpu",
    kernels: KernelConfig | None = None,
) -> tuple[MantisRaptorSplitTransformer, dict[str, Any]]:
    """Construct a zero-initialized Split model from a trusted `mantis_raptor` donor."""
    ckpt = (
        donor_ckpt_or_path
        if isinstance(donor_ckpt_or_path, dict)
        else torch.load(Path(donor_ckpt_or_path), map_location="cpu", weights_only=False)
    )
    arch = ckpt.get("arch") or ckpt.get("model_config", {}).get("arch")
    if arch != "mantis_raptor":
        raise ValueError(f"Expected mantis_raptor donor checkpoint, got arch={arch!r}")

    donor_cfg = {k: v for k, v in ckpt["model_config"].items() if k != "arch"}
    split_cfg = MantisRaptorSplitModelConfig(
        **donor_cfg, split_form=split_form, split_lr_mult=split_lr_mult
    )
    model = MantisRaptorSplitTransformer(split_cfg, kernels).to(device)
    mismatch = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    expected_missing = set(model.compare.split_parameter_names())
    if mismatch.unexpected_keys:
        raise ValueError(
            f"Unexpected donor keys when loading Raptor-Split: {mismatch.unexpected_keys}"
        )
    if set(mismatch.missing_keys) != expected_missing:
        raise ValueError(
            f"Missing donor keys {sorted(mismatch.missing_keys)} != expected split keys "
            f"{sorted(expected_missing)}"
        )
    for param in model.compare.split_parameters():
        if param.abs().max().item() != 0.0:
            raise RuntimeError("Split offsets must be zero at donor initialization")
    return model, ckpt


def fork_raptor_checkpoint(
    donor_path: Path | str,
    out_path: Path | str,
    *,
    split_form: str = "full",
    split_lr_mult: float = 1.0,
    verify_parity: bool = True,
) -> dict[str, Any]:
    """Fork a raw `mantis_raptor` checkpoint into a verified zero-init `mantis_raptor_split` checkpoint."""
    donor_path = Path(donor_path)
    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing checkpoint: {out_path}")

    donor_ckpt = torch.load(donor_path, map_location="cpu", weights_only=False)
    split_model, _ = load_from_raptor_donor(
        donor_ckpt, split_form=split_form, split_lr_mult=split_lr_mult, device="cpu"
    )
    split_model.eval()

    parity: dict[str, Any] = {}
    if verify_parity:
        from models.mantis_raptor.config import MantisRaptorModelConfig

        donor_cfg = MantisRaptorModelConfig(
            **{k: v for k, v in donor_ckpt["model_config"].items() if k != "arch"}
        )
        donor_model = MantisRaptorTransformer(donor_cfg).eval()
        donor_model.load_state_dict(donor_ckpt["model_state_dict"], strict=True)

        gen = torch.Generator(device="cpu").manual_seed(1729)
        probe_len = min(16, donor_cfg.max_seq_len)
        probe = torch.randint(2, donor_cfg.vocab_size, (1, probe_len), generator=gen)
        with torch.no_grad():
            ref_fp32 = donor_model(probe, cycles=donor_cfg.default_eval_cycles)[0]
            got_fp32, _, diag = split_model(
                probe, cycles=donor_cfg.default_eval_cycles, return_diagnostics=True
            )
            fp32_max = (got_fp32 - ref_fp32).abs().max().item()
            if fp32_max > 1e-6:
                raise RuntimeError(f"FP32 donor parity failed: max abs diff {fp32_max}")

            with torch.autocast("cpu", dtype=torch.bfloat16):
                ref_bf16 = donor_model(probe, cycles=donor_cfg.default_eval_cycles)[0]
                got_bf16 = split_model(probe, cycles=donor_cfg.default_eval_cycles)[0]
            bf16_max = (got_bf16.float() - ref_bf16.float()).abs().max().item()
            if bf16_max > 1e-5:
                raise RuntimeError(f"BF16 donor parity failed: max abs diff {bf16_max}")

        parity = {
            "fp32_max_abs_diff": fp32_max,
            "bf16_max_abs_diff": bf16_max,
            "b_write_z_abs_mean": diag["b_write_z_abs_mean"],
            "b_write_tanh_deriv_mean": diag["b_write_tanh_deriv_mean"],
            "b_update_cosine": diag["b_update_cosine"],
            "b_dense_rms": diag["b_dense_rms"],
            "b_routed_rms": diag["b_routed_rms"],
        }

    from shared.provenance import CKPT_SCHEMA_VERSION, build_provenance

    payload: dict[str, Any] = {
        "ckpt_schema_version": CKPT_SCHEMA_VERSION,
        "arch": RAPTOR_SPLIT_ARCH,
        "model_config": split_model.cfg.to_dict(),
        "model_state_dict": split_model.state_dict(),
        "step": int(donor_ckpt.get("step", 0)),
        "tokens_seen": int(donor_ckpt.get("tokens_seen", 0)),
        "donor_path": str(donor_path),
        "donor_arch": "mantis_raptor",
        "split_form": split_form,
        "split_lr_mult": float(split_lr_mult),
        "is_ema": bool(donor_ckpt.get("is_ema", False)),
        "provenance": build_provenance(
            arch=RAPTOR_SPLIT_ARCH,
            stage="fork/raptor_split",
            recipe=f"split_{split_form}",
            run_id=out_path.parent.name,
            parent_path=donor_path,
            parent_state=donor_ckpt,
        ),
    }
    for key in ("tokenizer_sha256", "manifest_sha256"):
        if key in donor_ckpt:
            payload[key] = donor_ckpt[key]
    if parity:
        payload["donor_parity"] = parity

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(out_path)
    return {
        "output": str(out_path),
        "arch": RAPTOR_SPLIT_ARCH,
        "split_form": split_form,
        "split_lr_mult": float(split_lr_mult),
        "param_count": split_model.count_parameters(),
        "added_params": split_model.cfg.split_param_count(),
        "donor_parity": parity,
    }
