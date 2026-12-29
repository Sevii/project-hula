"""Kestrel-50M (`50.46M`) — Dual-gear post-fetch FiLM looped transformer.

Combines:
  - Mantis-50M untied 4-Sync front end + Causal Memory Latch (12 MiB fixed BF16 KV @ T=2048)
  - Gear A (Fetch): 4-lane mHC + Cross-Attention + once-per-token post-fetch top-4 of 32 specialists
    driving an L2-resident dense SwiGLU via decoupled gate-shift / up-scale FiLM
  - Gear B (Compare): CompareLanes rank-32 peer attention + once-per-token Cycle-1 top-4 of 32
    dual-input `(d, u)` specialists driving an L2-resident dense SwiGLU via zero-preserving
    multiplicative dual-FiLM (`d == 0 => update_B == 0` identically)
  - Optional `mid_refresh=True` single refresh of both banks at `cycle = (C // 2) + 1`.
"""

from __future__ import annotations

import math
from typing import Any, get_args

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

import models.kestrel25.kernels
import models.mantis_turbo.kernels
import models.trapdoor24.kernels  # noqa: F401
from models.kestrel25.kernels.reference import (
    MODE_COUPLED_MULT,
    MODE_DECOUPLED_ADD,
    MODE_DECOUPLED_MULT,
    MODE_DISABLE,
    MODE_NORMAL,
    MODE_UNIFORM_MULT,
    MODE_UNIFORM_P,
)
from models.kestrel50.config import KESTREL50_ARCH, Kestrel50ModelConfig
from models.mantis50.model import Mantis50Transformer
from models.mantis_turbo.kernels.reference import MODE_TO_ID
from models.mantis_turbo.model import (
    CompareLanes,
    GearMode,
    _switch_rate,
    exit_boundary,
    lane_inputs,
)
from models.trapdoor24.model import (
    BurrowMoECore,
    Trapdoor24KVCache,
    parameter_free_rms,
)
from shared.blocks import build_intra_doc_dense_mask, compute_doc_ids
from shared.kernels.registry import KernelConfig, get_op


class Kestrel50SpecialistBank(nn.Module):
    """Once-per-token top-4 specialist bank + L2-resident dense FiLM-SwiGLU.

    Supports both Gear A (`dual_input=False, multiplicative_gate=False`) and
    Gear B (`dual_input=True, multiplicative_gate=True`) with identical Blackwell
    single-warp `kestrel_film_swiglu` dispatch.
    """

    def __init__(
        self,
        *,
        d_model: int,
        n_experts: int,
        d_expert: int,
        top_k: int,
        d_ff: int,
        group_size: int,
        prior_bound: float,
        init_gain: float,
        init_std: float,
        residual_init_std: float,
        rmsnorm_eps: float,
        load_balance_clamp: float,
        decouple_film: bool,
        dual_input: bool,
        multiplicative_gate: bool,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_experts = int(n_experts)
        self.d_expert = int(d_expert)
        self.top_k = int(top_k)
        self.d_ff = int(d_ff)
        self.group_size = int(group_size)
        self.n_groups = self.d_ff // self.group_size
        self.prior_bound = float(prior_bound)
        self.rmsnorm_eps = float(rmsnorm_eps)
        self.load_balance_clamp = float(load_balance_clamp)
        self.decouple_film = bool(decouple_film)
        self.dual_input = bool(dual_input)
        self.multiplicative_gate = bool(multiplicative_gate)

        # Delta-aware (Gear A: [z_m, RMS(u_m - h_sync)]) or comparison-aware (Gear B: [u, d]) router.
        self.router = nn.Linear(2 * self.d_model, self.n_experts, bias=False)
        self.register_buffer("balance_bias", torch.zeros(self.n_experts, dtype=torch.float32))
        self.register_buffer("_load_counts", torch.zeros(self.n_experts, dtype=torch.float32), persistent=False)
        self.register_buffer("_load_total", torch.zeros((), dtype=torch.float32), persistent=False)

        # Separate gate/up expert tensors so Muon orthogonalizes them cleanly.
        self.expert_w_gate = nn.Parameter(torch.empty(self.n_experts, self.d_expert, self.d_model))
        self.expert_w_up = nn.Parameter(torch.empty(self.n_experts, self.d_expert, self.d_model))
        self.expert_w_down = nn.Parameter(torch.empty(self.n_experts, self.d_ff, self.d_expert))

        # L2-resident dense recurrent SwiGLU (1.50 MiB BF16 at d_ff=512).
        self.w_gate = nn.Linear(self.d_model, self.d_ff, bias=False)
        self.w_up = nn.Linear(self.d_model, self.d_ff, bias=False)
        self.w_down = nn.Linear(self.d_ff, self.d_model, bias=False)

        # Strictly 1D gains so param_groups() excludes them from weight decay & Muon.
        self.gain_shift = nn.Parameter(torch.full((self.n_groups,), float(init_gain)))
        self.gain_scale = nn.Parameter(torch.full((self.n_groups,), float(init_gain)))

        self.reset_parameters(init_std, residual_init_std, init_gain)

    def reset_parameters(self, init_std: float, resid_std: float, init_gain: float) -> None:
        for w in (
            self.router.weight,
            self.expert_w_gate,
            self.expert_w_up,
            self.expert_w_down,
            self.w_gate.weight,
            self.w_up.weight,
        ):
            nn.init.normal_(w, mean=0.0, std=init_std)
        nn.init.normal_(self.w_down.weight, mean=0.0, std=resid_std)
        with torch.no_grad():
            self.gain_shift.fill_(float(init_gain))
            self.gain_scale.fill_(float(init_gain))

    @torch.no_grad()
    def reset_load_stats(self) -> None:
        self._load_counts.zero_()
        self._load_total.zero_()

    @torch.no_grad()
    def record_load(self, idx: torch.Tensor, active_mask: torch.Tensor | None = None) -> None:
        flat_e = idx.reshape(-1).long()
        if active_mask is not None:
            flat_w = active_mask.reshape(-1, 1).expand(-1, self.top_k).reshape(-1).to(self._load_counts.dtype)
            self._load_counts.scatter_add_(0, flat_e, flat_w)
            self._load_total.add_(flat_w.sum())
        else:
            ones = torch.ones_like(flat_e, dtype=self._load_counts.dtype)
            self._load_counts.scatter_add_(0, flat_e, ones)
            self._load_total.add_(float(flat_e.numel()))

    @torch.no_grad()
    def update_load_balance_bias(self, eta: float, *, zero_center: bool = False) -> dict[str, float]:
        total = float(self._load_total.item())
        if total <= 0.0:
            return {
                "load_entropy": 1.0,
                "load_min": 0.0,
                "load_max": 0.0,
                "rel_load_max": 0.0,
                "inactive_experts": 0,
            }
        inactive = int((self._load_counts == 0).sum().item())
        fracs = (self._load_counts / total).to(torch.float32)
        target = 1.0 / float(self.n_experts)
        if eta > 0.0:
            delta = float(eta) * torch.sign(target - fracs)
            self.balance_bias.add_(delta).clamp_(-self.load_balance_clamp, self.load_balance_clamp)
            if zero_center:
                self.balance_bias.sub_(self.balance_bias.mean()).clamp_(
                    -self.load_balance_clamp, self.load_balance_clamp
                )
        probs = fracs.clamp_min(1e-12)
        entropy = float(-(probs * probs.log()).sum().item() / math.log(float(self.n_experts)))
        load_max = float(fracs.max().item())
        stats = {
            "load_entropy": entropy,
            "load_min": float(fracs.min().item()),
            "load_max": load_max,
            "rel_load_max": float(self.n_experts) * load_max,
            "inactive_experts": inactive,
        }
        self.reset_load_stats()
        return stats

    def _run_sorted_experts_dense(
        self,
        sorted_g: torch.Tensor,
        sorted_u: torch.Tensor,
        counts: torch.Tensor,
        mm_dtype: torch.dtype,
        swiglu_fn: Any,
    ) -> torch.Tensor:
        raw_chunks: list[torch.Tensor] = []
        offset = 0
        for e_id, cnt in enumerate(counts.tolist()):
            if cnt == 0:
                continue
            g_c = F.linear(sorted_g[offset : offset + cnt], self.expert_w_gate[e_id].to(mm_dtype))
            u_c = F.linear(sorted_u[offset : offset + cnt], self.expert_w_up[e_id].to(mm_dtype))
            act_c = swiglu_fn(g_c, u_c)
            raw_chunks.append(F.linear(act_c, self.expert_w_down[e_id].to(mm_dtype)))
            offset += cnt
        return torch.cat(raw_chunks, dim=0)

    def prepare(
        self,
        gate_in: torch.Tensor,
        up_in: torch.Tensor,
        router_in: torch.Tensor,
        *,
        swiglu_backend: str = "torch",
        track_load: bool = False,
        active_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select top-K specialists once per active token and emit `(codes[N,K,G,64], s_prior[N,K], idx[B,T,K])`."""
        b, t, d = gate_in.shape
        n_tok = b * t
        r_flat = router_in.reshape(n_tok, 2 * d)
        g_flat = gate_in.reshape(n_tok, d)
        u_flat = g_flat if (not self.dual_input and up_in is gate_in) else up_in.reshape(n_tok, d)

        with torch.autocast(device_type=gate_in.device.type, enabled=False):
            s_raw = F.linear(r_flat.float(), self.router.weight.float())
            idx = (s_raw + self.balance_bias).topk(self.top_k, dim=-1).indices
            s_sel = s_raw.gather(-1, idx)
            s_centered = s_sel - s_sel.mean(dim=-1, keepdim=True)
            s_prior = self.prior_bound * torch.tanh(s_centered / self.prior_bound)

        if track_load:
            self.record_load(idx, active_mask=active_mask)

        swiglu_fn = get_op("swiglu", swiglu_backend)  # type: ignore[arg-type]
        out_dtype = gate_in.dtype

        if n_tok == 1:
            sel = idx[0]
            g_k = g_flat.expand(self.top_k, -1).unsqueeze(-1)
            u_k = g_k if not self.dual_input else u_flat.expand(self.top_k, -1).unsqueeze(-1)
            g_e = torch.bmm(self.expert_w_gate[sel].to(out_dtype), g_k).squeeze(-1)
            u_e = torch.bmm(self.expert_w_up[sel].to(out_dtype), u_k).squeeze(-1)
            act_e = swiglu_fn(g_e, u_e)
            raw = torch.bmm(self.expert_w_down[sel].to(out_dtype), act_e.unsqueeze(-1)).squeeze(-1).unsqueeze(0)
        elif gate_in.is_cuda:
            k = self.top_k
            flat_idx = idx.reshape(-1)
            flat_tok = torch.arange(n_tok, device=gate_in.device).repeat_interleave(k)
            order = torch.argsort(flat_idx)
            sorted_exp = flat_idx[order]
            sorted_tok = flat_tok[order]
            counts = torch.bincount(sorted_exp, minlength=self.n_experts)

            mm_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else out_dtype
            sorted_g = g_flat.index_select(0, sorted_tok).to(mm_dtype).contiguous()
            if hasattr(F, "grouped_mm") and mm_dtype in (torch.bfloat16, torch.float16):
                offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
                if not self.dual_input:
                    w_gu_t = torch.cat((self.expert_w_gate, self.expert_w_up), dim=1).to(mm_dtype).transpose(-2, -1)
                    gu_all = F.grouped_mm(sorted_g, w_gu_t, offs=offs)
                    g_all, u_all = gu_all.chunk(2, dim=-1)
                else:
                    sorted_u = u_flat.index_select(0, sorted_tok).to(mm_dtype).contiguous()
                    g_all = F.grouped_mm(sorted_g, self.expert_w_gate.to(mm_dtype).transpose(-2, -1), offs=offs)
                    u_all = F.grouped_mm(sorted_u, self.expert_w_up.to(mm_dtype).transpose(-2, -1), offs=offs)
                act_all = swiglu_fn(g_all, u_all).to(mm_dtype).contiguous()
                w_d_t = self.expert_w_down.to(mm_dtype).transpose(-2, -1)
                sorted_raw = F.grouped_mm(act_all, w_d_t, offs=offs)
            else:
                sorted_u = (
                    sorted_g
                    if not self.dual_input
                    else u_flat.index_select(0, sorted_tok).to(mm_dtype).contiguous()
                )
                sorted_raw = self._run_sorted_experts_dense(
                    sorted_g, sorted_u, counts, mm_dtype, swiglu_fn
                )

            raw_flat = torch.empty_like(sorted_raw)
            raw_flat.index_copy_(0, order, sorted_raw)
            raw = raw_flat.view(n_tok, k, self.d_ff)
        else:
            g_in = g_flat[:, None, :, None]
            u_in = g_in if not self.dual_input else u_flat[:, None, :, None]
            g_e = (self.expert_w_gate[idx].to(out_dtype) @ g_in).squeeze(-1)
            u_e = (self.expert_w_up[idx].to(out_dtype) @ u_in).squeeze(-1)
            act_e = swiglu_fn(g_e, u_e)
            raw = (self.expert_w_down[idx].to(out_dtype) @ act_e.unsqueeze(-1)).squeeze(-1)

        codes = torch.tanh(parameter_free_rms(raw, self.rmsnorm_eps)).reshape(
            n_tok, self.top_k, self.n_groups, self.group_size
        )
        return codes.to(out_dtype), s_prior, idx.view(b, t, self.top_k)

    def _mode_id(self, *, uniform_p: bool, disable_conditioning: bool) -> int:
        if disable_conditioning:
            return MODE_DISABLE
        if uniform_p:
            return MODE_UNIFORM_MULT if self.multiplicative_gate else MODE_UNIFORM_P
        if self.decouple_film:
            return MODE_DECOUPLED_MULT if self.multiplicative_gate else MODE_DECOUPLED_ADD
        return MODE_COUPLED_MULT if self.multiplicative_gate else MODE_NORMAL

    def step(
        self,
        gate_in: torch.Tensor,
        up_in: torch.Tensor,
        codes: torch.Tensor,
        s_prior: torch.Tensor,
        *,
        swiglu_backend: str = "torch",
        film_swiglu_backend: str = "torch",
        freeze_p: tuple[torch.Tensor, torch.Tensor] | None = None,
        uniform_p: bool = False,
        disable_conditioning: bool = False,
        return_stats: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, dict[str, float] | None]:
        """Run one dense L2-resident FiLM-SwiGLU step."""
        b, t, d = gate_in.shape
        n = b * t
        g_flat = gate_in.reshape(n, d)
        if (not self.dual_input) and up_in is gate_in:
            w_gu = torch.cat((self.w_gate.weight, self.w_up.weight), dim=0)
            gate, up = F.linear(g_flat, w_gu).chunk(2, dim=-1)
        else:
            u_flat = up_in.reshape(n, d)
            gate = self.w_gate(g_flat)
            up = self.w_up(u_flat)

        mode_id = self._mode_id(uniform_p=uniform_p, disable_conditioning=disable_conditioning)

        if (
            film_swiglu_backend == "custom"
            and freeze_p is None
            and (not return_stats)
            and gate_in.is_cuda
            and self.d_ff == 512
            and self.top_k == 4
            and self.n_groups == 8
        ):
            film_fn = get_op("kestrel_film_swiglu", "custom")
            act = film_fn(
                gate,
                up,
                codes,
                s_prior,
                self.gain_shift,
                self.gain_scale,
                eps=self.rmsnorm_eps,
                mode_id=mode_id,
            )
            out = self.w_down(act).view(b, t, d)
            return out, None, None

        swiglu_fn = get_op("swiglu", swiglu_backend)  # type: ignore[arg-type]

        if disable_conditioning:
            p_dummy = torch.full(
                (n, self.top_k, self.n_groups),
                1.0 / float(self.top_k),
                dtype=torch.float32,
                device=gate_in.device,
            )
            out = self.w_down(swiglu_fn(gate, up)).view(b, t, d)
            return out, (p_dummy, p_dummy), None

        inv_sqrt_g = 1.0 / math.sqrt(float(self.group_size))
        with torch.autocast(device_type=gate_in.device.type, enabled=False):
            gate_f, up_f, codes_f = gate.float(), up.float(), codes.float()
            prior_f = s_prior.float().unsqueeze(-1)
            g_hat = parameter_free_rms(gate_f.reshape(n, self.n_groups, self.group_size), self.rmsnorm_eps)
            dots_g = torch.einsum("ngd,nkgd->nkg", g_hat, codes_f) * inv_sqrt_g

            if self.decouple_film:
                u_hat = parameter_free_rms(up_f.reshape(n, self.n_groups, self.group_size), self.rmsnorm_eps)
                dots_u = torch.einsum("ngd,nkgd->nkg", u_hat, codes_f) * inv_sqrt_g
            else:
                dots_u = dots_g

            if freeze_p is not None:
                p_g, p_u = freeze_p
            elif uniform_p:
                p_g = torch.full_like(dots_g, 1.0 / float(self.top_k))
                p_u = p_g
            else:
                p_g = F.softmax(prior_f + dots_g, dim=1)
                p_u = F.softmax(prior_f + dots_u, dim=1) if self.decouple_film else p_g

            mix_g = torch.einsum("nkg,nkgd->ngd", p_g, codes_f)
            mix_u = torch.einsum("nkg,nkgd->ngd", p_u, codes_f) if self.decouple_film else mix_g

            gs = self.gain_shift.float().view(1, self.n_groups, 1)
            gc = self.gain_scale.float().view(1, self.n_groups, 1)
            if self.multiplicative_gate:
                gate_mod = gate_f * (1.0 + (gs * mix_g).reshape(n, self.d_ff))
            else:
                gate_mod = gate_f + (gs * mix_g).reshape(n, self.d_ff)
            scale_mod = (1.0 + gc * mix_u).reshape(n, self.d_ff)
            act = (F.silu(gate_mod) * (up_f * scale_mod)).to(gate.dtype)

        out = self.w_down(act).view(b, t, d)

        stats: dict[str, float] | None = None
        if return_stats:
            with torch.no_grad():
                stats = {
                    "abs_s_prior": float(s_prior.detach().abs().mean().item()),
                    "abs_dot_g": float(dots_g.detach().abs().mean().item()),
                    "abs_dot_u": float(dots_u.detach().abs().mean().item()),
                    "p_g_max_mean": float(p_g.detach().max(dim=1).values.mean().item()),
                    "p_u_max_mean": float(p_u.detach().max(dim=1).values.mean().item()),
                    "p_gu_abs_diff": float((p_g.detach() - p_u.detach()).abs().mean().item()),
                    "gain_shift_abs": float(self.gain_shift.detach().abs().mean().item()),
                    "gain_scale_abs": float(self.gain_scale.detach().abs().mean().item()),
                }
        return out, (p_g, p_u), stats


class Kestrel50Compare(CompareLanes):
    """Gear B: CompareLanes peer attention + once-per-token dual-input FiLM specialist bank."""

    def __init__(self, cfg: Kestrel50ModelConfig) -> None:
        super().__init__(cfg)
        # Replace CompareLanes' plain dense FFN with Kestrel-50M's multiplicative FiLM bank.
        del self.gate, self.up, self.down
        self.film = Kestrel50SpecialistBank(
            d_model=cfg.d_model,
            n_experts=cfg.n_compare_experts,
            d_expert=cfg.d_expert,
            top_k=cfg.top_k,
            d_ff=cfg.d_ff_compare,
            group_size=cfg.group_size,
            prior_bound=cfg.prior_bound,
            init_gain=cfg.init_gain,
            init_std=cfg.init_std,
            residual_init_std=cfg.residual_init_std,
            rmsnorm_eps=cfg.rmsnorm_eps,
            load_balance_clamp=cfg.load_balance_clamp,
            decouple_film=cfg.decouple_film,
            dual_input=True,
            multiplicative_gate=True,
        )

    def reset_parameters(self, init_std: float, resid_std: float) -> None:
        nn.init.normal_(self.qk.weight, mean=0.0, std=init_std)
        if hasattr(self, "gate"):
            nn.init.normal_(self.gate.weight, mean=0.0, std=init_std)
            nn.init.normal_(self.up.weight, mean=0.0, std=init_std)
            nn.init.normal_(self.down.weight, mean=0.0, std=resid_std)
        nn.init.zeros_(self.read)
        nn.init.zeros_(self.write)
        with torch.no_grad():
            self.read_bias.copy_(torch.tensor([0.6, 0.2, -0.2, -0.6], dtype=torch.float32))
            self.write_bias.copy_(torch.tensor([-0.4, -0.2, 0.2, 0.6], dtype=torch.float32))

    def prep(
        self,
        lanes: torch.Tensor,
        *,
        mode: GearMode = "compare",
        prep_backend: str = "torch",
        return_stats: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float] | None]:
        """Compute `(diff, context, write, prep_stats)` from the four post-A lanes."""
        mode_id = MODE_TO_ID[mode]
        if prep_backend == "custom" and (not return_stats) and lanes.is_cuda:
            in_autocast = torch.is_autocast_enabled("cuda")
            out_bf16 = (
                (torch.get_autocast_dtype("cuda") == torch.bfloat16)
                if in_autocast
                else (self.film.w_gate.weight.dtype == torch.bfloat16)
            )
            qk_in = lanes if (in_autocast or lanes.dtype == self.qk.weight.dtype) else lanes.to(self.qk.weight.dtype)
            qk_raw = self.qk(qk_in)
            prep_fn = get_op("mantis_compare_prep", prep_backend)  # type: ignore[arg-type]
            diff, context, write = prep_fn(
                lanes,
                qk_raw,
                self.read,
                self.write,
                self.read_bias,
                self.write_bias,
                diff_floor=self.diff_floor,
                eps=self.rmsnorm_eps,
                mode_id=mode_id,
                out_bf16=out_bf16,
            )
            if not in_autocast:
                diff = diff.to(self.film.w_gate.weight.dtype)
                context = context.to(self.film.w_up.weight.dtype)
            return diff, context, write, None

        with torch.autocast(device_type=lanes.device.type, enabled=False):
            unit = parameter_free_rms(lanes.float(), self.rmsnorm_eps)
            q, k = F.linear(unit, self.qk.weight.float()).chunk(2, dim=-1)
            scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.rank)
            if mode == "uniform":
                scores = torch.zeros_like(scores)
            peers = scores.masked_fill(self.diagonal, -torch.inf).softmax(dim=-1)
            read = (q @ self.read.float() + self.read_bias.float()).softmax(dim=-1)
            write = (k @ self.write.float() + self.write_bias.float()).tanh()
            context, diff, diff_sq_mean, floor_term = lane_inputs(
                unit, read, peers, diff_floor=self.diff_floor, eps=self.rmsnorm_eps
            )

        if mode == "flip_diff":
            diff_in = -diff
        elif mode == "zero_diff":
            diff_in = torch.zeros_like(diff)
        else:
            diff_in = diff

        w_dtype = self.film.w_gate.weight.dtype
        g_in = diff_in if diff_in.dtype == w_dtype else diff_in.to(w_dtype)
        u_in = context if context.dtype == w_dtype else context.to(w_dtype)

        stats: dict[str, float] | None = None
        if return_stats:
            with torch.no_grad():
                stats = {
                    "compare_diff_raw_rms": float(diff_sq_mean.detach().sqrt().mean().item()),
                    "compare_below_floor_frac": float((diff_sq_mean.detach() < floor_term.detach()).float().mean().item()),
                    "compare_write_abs_mean": float(write.detach().abs().mean().item()),
                }
        return g_in, u_in, write, stats

    def writeback(
        self,
        lanes: torch.Tensor,
        update: torch.Tensor,
        write: torch.Tensor,
        *,
        writeback_backend: str = "torch",
        return_stats: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float] | None]:
        if writeback_backend == "custom" and (not return_stats) and lanes.is_cuda:
            wb_fn = get_op("mantis_compare_writeback", writeback_backend)  # type: ignore[arg-type]
            return wb_fn(lanes, update, write), None

        delta = write.unsqueeze(-1) * update.float().unsqueeze(-2)
        lanes_next = (lanes.float() + delta).to(lanes.dtype)
        stats: dict[str, float] | None = None
        if return_stats:
            with torch.no_grad():
                lane_rms = lanes.detach().float().pow(2).mean(dim=-1).sqrt().clamp_min(1e-6)
                delta_rms = delta.detach().pow(2).mean(dim=-1).sqrt()
                mean_drift = delta.detach().mean(dim=-2).pow(2).mean().sqrt()
                stats = {
                    "compare_rel_update_rms": float((delta_rms / lane_rms).mean().item()),
                    "compare_mean_drift_rms": float(mean_drift.item()),
                }
        return lanes_next, stats

    def dense_step(
        self,
        lanes: torch.Tensor,
        codes: torch.Tensor,
        s_prior: torch.Tensor,
        *,
        mode: GearMode = "compare",
        swiglu_backend: str = "torch",
        film_swiglu_backend: str = "torch",
        prep_backend: str = "torch",
        writeback_backend: str = "torch",
        freeze_p: tuple[torch.Tensor, torch.Tensor] | None = None,
        uniform_p: bool = False,
        disable_conditioning: bool = False,
        return_stats: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, dict[str, float] | None]:
        diff, context, write, p_stats = self.prep(
            lanes, mode=mode, prep_backend=prep_backend, return_stats=return_stats
        )
        update, p_cur, f_stats = self.film.step(
            diff,
            context,
            codes,
            s_prior,
            swiglu_backend=swiglu_backend,
            film_swiglu_backend=film_swiglu_backend,
            freeze_p=freeze_p,
            uniform_p=uniform_p,
            disable_conditioning=disable_conditioning,
            return_stats=return_stats,
        )
        lanes_next, w_stats = self.writeback(
            lanes, update, write, writeback_backend=writeback_backend, return_stats=return_stats
        )
        stats: dict[str, float] | None = None
        if return_stats:
            stats = {}
            if p_stats:
                stats.update(p_stats)
            if w_stats:
                stats.update(w_stats)
            if f_stats:
                stats.update({f"b_{k}": v for k, v in f_stats.items()})
        return lanes_next, p_cur, stats


class Kestrel50Transformer(Mantis50Transformer):
    """Production Kestrel-50M (`50,461,840` params) dual-gear post-fetch FiLM looped transformer."""

    ARCH = KESTREL50_ARCH
    prefix_cycles = 0
    compare_cls = Kestrel50Compare

    def __init__(self, cfg: Kestrel50ModelConfig, kernels: KernelConfig | None = None) -> None:
        super().__init__(cfg, kernels)
        assert isinstance(self.base.burrow_core, BurrowMoECore)
        # Drop Trapdoor's per-step MoE; Kestrel-50M uses post-fetch once-per-token FiLM banks.
        self.base.burrow_core.moe = None  # type: ignore[assignment]
        self.gear_a_film = Kestrel50SpecialistBank(
            d_model=cfg.d_model,
            n_experts=cfg.n_routed_experts,
            d_expert=cfg.d_expert,
            top_k=cfg.top_k,
            d_ff=cfg.d_ff_burrow,
            group_size=cfg.group_size,
            prior_bound=cfg.prior_bound,
            init_gain=cfg.init_gain,
            init_std=cfg.init_std,
            residual_init_std=cfg.residual_init_std,
            rmsnorm_eps=cfg.rmsnorm_eps,
            load_balance_clamp=cfg.load_balance_clamp,
            decouple_film=cfg.decouple_film,
            dual_input=False,
            multiplicative_gate=False,
        )

    def reset_load_stats(self) -> None:
        self.gear_a_film.reset_load_stats()
        self.compare.film.reset_load_stats()

    def update_load_balance_biases(
        self, eta: float, *, zero_center: bool = False
    ) -> dict[str, float]:
        metrics: dict[str, float] = {}
        for name, bank in (("a", self.gear_a_film), ("b", self.compare.film)):
            stats = bank.update_load_balance_bias(eta, zero_center=zero_center)
            metrics.update({f"{name}_{k}": v for k, v in stats.items()})
        metrics["load_max"] = max(metrics["a_load_max"], metrics["b_load_max"])
        metrics["rel_load_max"] = max(metrics["a_rel_load_max"], metrics["b_rel_load_max"])
        metrics["load_entropy"] = 0.5 * (metrics["a_load_entropy"] + metrics["b_load_entropy"])
        metrics["load_min"] = min(metrics["a_load_min"], metrics["b_load_min"])
        return metrics

    def param_groups(
        self,
        weight_decay: float,
        *,
        use_muon: bool = False,
        muon_weight_decay: float = 0.05,
        core_lr_mult: float = 1.0,
    ) -> list[dict[str, Any]]:
        groups = self.base.param_groups(
            weight_decay,
            use_muon=use_muon,
            muon_weight_decay=muon_weight_decay,
            core_lr_mult=core_lr_mult,
        )
        b = self.compare
        # CompareLanes controller params
        for params, decay in (
            ([b.qk.weight], weight_decay),
            ([b.read, b.write, b.read_bias, b.write_bias], 0.0),
        ):
            trainable = [p for p in params if p.requires_grad]
            if trainable:
                groups.append(
                    {
                        "params": trainable,
                        "use_muon": False,
                        "weight_decay": decay,
                        "lr_mult": 1.0,
                    }
                )
        # Gear A and Gear B specialist banks + dense FiLM-SwiGLUs
        for bank in (self.gear_a_film, self.compare.film):
            for params, muon, decay in (
                ([bank.router.weight], False, weight_decay),
                ([bank.gain_shift, bank.gain_scale], False, 0.0),
                (
                    [
                        bank.expert_w_gate,
                        bank.expert_w_up,
                        bank.expert_w_down,
                        bank.w_gate.weight,
                        bank.w_up.weight,
                        bank.w_down.weight,
                    ],
                    use_muon,
                    muon_weight_decay if use_muon else weight_decay,
                ),
            ):
                trainable = [p for p in params if p.requires_grad]
                if trainable:
                    groups.append(
                        {
                            "params": trainable,
                            "use_muon": muon,
                            "weight_decay": decay,
                            "lr_mult": core_lr_mult if muon else 1.0,
                        }
                    )
        return groups

    def _gear_a_fetch(
        self,
        lanes: torch.Tensor,
        h_sync: torch.Tensor,
        k_mem: torch.Tensor,
        v_mem: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        rmsnorm_backend: str,
        sinkhorn_backend: str,
        mhc_scatter_backend: str,
        block_mask: Any,
        dense_mask: torch.Tensor | None,
        is_cached: bool,
        start_pos: int,
        collapse_lanes: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        core = self.base.burrow_core
        assert core is not None and core.mhc is not None
        m_mat, alpha_a, beta_a, alpha_m, beta_m, gamma = core.mhc(
            lanes, h_sync, collapse_lanes=collapse_lanes, sinkhorn_backend=sinkhorn_backend
        )
        u_a = (lanes.float() * alpha_a.unsqueeze(-1)).sum(dim=-2).to(lanes.dtype)
        d_attn = core._cross_attn(
            u_a,
            k_mem,
            v_mem,
            cos,
            sin,
            rmsnorm_backend=rmsnorm_backend,
            block_mask=block_mask,
            dense_mask=dense_mask,
            is_cached=is_cached,
            start_pos=start_pos,
        )
        sc_fn = get_op("trapdoor_mhc_scatter_combine", mhc_scatter_backend)  # type: ignore[arg-type]
        lanes_mid, u_m = sc_fn(lanes, d_attn, beta_a, alpha_m)
        z_m = core.mlp_norm(u_m, rmsnorm_backend)
        return lanes_mid, u_m, z_m, m_mat, gamma, beta_m

    def _gear_a_dense_step(
        self,
        lanes: torch.Tensor,
        h_sync: torch.Tensor,
        k_mem: torch.Tensor,
        v_mem: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        codes_a: torch.Tensor,
        s_prior_a: torch.Tensor,
        *,
        rmsnorm_backend: str,
        swiglu_backend: str,
        film_swiglu_backend: str,
        sinkhorn_backend: str,
        mhc_scatter_backend: str,
        mhc_mix_backend: str,
        block_mask: Any,
        dense_mask: torch.Tensor | None,
        is_cached: bool,
        start_pos: int,
        collapse_lanes: bool,
        freeze_p_a: tuple[torch.Tensor, torch.Tensor] | None,
        uniform_p_a: bool,
        disable_conditioning_a: bool,
        return_stats: bool,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, dict[str, float] | None]:
        lanes_mid, _, z_m, m_mat, gamma, beta_m = self._gear_a_fetch(
            lanes,
            h_sync,
            k_mem,
            v_mem,
            cos,
            sin,
            rmsnorm_backend=rmsnorm_backend,
            sinkhorn_backend=sinkhorn_backend,
            mhc_scatter_backend=mhc_scatter_backend,
            block_mask=block_mask,
            dense_mask=dense_mask,
            is_cached=is_cached,
            start_pos=start_pos,
            collapse_lanes=collapse_lanes,
        )
        d_ffn, p_a, stats_a = self.gear_a_film.step(
            z_m,
            z_m,
            codes_a,
            s_prior_a,
            swiglu_backend=swiglu_backend,
            film_swiglu_backend=film_swiglu_backend,
            freeze_p=freeze_p_a,
            uniform_p=uniform_p_a,
            disable_conditioning=disable_conditioning_a,
            return_stats=return_stats,
        )
        mw_fn = get_op("trapdoor_mhc_mix_writeback", mhc_mix_backend)  # type: ignore[arg-type]
        l_next = mw_fn(lanes_mid, m_mat, h_sync, d_ffn, gamma, beta_m)
        return l_next, p_a, stats_a

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        cycles: int | None = None,
        cache: Trapdoor24KVCache | None = None,
        prefix_only: bool = False,
        gear: GearMode = "compare",
        normalize: bool | None = None,
        alpha: float | None = None,
        return_diagnostics: bool = False,
        collapse_lanes: bool = False,
        disable_conditioning_a: bool = False,
        disable_conditioning_b: bool = False,
        freeze_p_a: bool = False,
        freeze_p_b: bool = False,
        uniform_p_a: bool = False,
        uniform_p_b: bool = False,
        compare_options: Any = None,
        track_load: bool = False,
        active_mask: torch.Tensor | None = None,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
    ) -> tuple[torch.Tensor | None, None, dict[str, Any] | None]:
        """Forward pass returning `(final_hidden, None, diagnostics)` (or `(None, None, None)` if `prefix_only`)."""
        if gear not in get_args(GearMode):
            raise ValueError(f"Unknown gear mode {gear!r}")
        if compare_options is not None:
            raise ValueError(
                f"Kestrel50Transformer does not support compare_options={compare_options!r}"
            )

        b, t = input_ids.shape
        start_pos = 0 if cache is None else cache.seq_len
        end_pos = start_pos + t
        c_req = self.cfg.default_eval_cycles if cycles is None else int(cycles)

        if c_req < 0 or end_pos > self.cfg.max_seq_len or (cache is not None and end_pos > cache.max_seq_len):
            raise ValueError(f"Invalid cycles={c_req} or end_pos={end_pos} (max_seq_len={self.cfg.max_seq_len})")
        if prefix_only and (cache is None or c_req != 0):
            raise ValueError("prefix_only=True requires a KV cache and cycles=0")
        if cache is not None:
            self._validate_cache(cache, b, c_req)

        m = self.base
        assert m.prelude is not None and m.sync_core is not None and m.sync_anchor is not None
        assert m.latch is not None and m.burrow_core is not None and m.coda is not None
        assert m.burrow_core.p_lane is not None

        cos = m.rope_cos[:, :, start_pos:end_pos, :]
        sin = m.rope_sin[:, :, start_pos:end_pos, :]
        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        swiglu_b = self.kernels.backend_for("swiglu")
        film_a_b = "torch" if (freeze_p_a or return_diagnostics) else self.kernels.backend_for("kestrel_film_swiglu")
        film_b_b = "torch" if (freeze_p_b or return_diagnostics) else self.kernels.backend_for("kestrel_film_swiglu")
        sinkhorn_b = self.kernels.backend_for("trapdoor_sinkhorn")
        mhc_sc_b = self.kernels.backend_for("trapdoor_mhc_scatter_combine")
        mhc_mw_b = self.kernels.backend_for("trapdoor_mhc_mix_writeback")
        cmp_prep_b = self.kernels.backend_for("mantis_compare_prep")
        cmp_wb_b = self.kernels.backend_for("mantis_compare_writeback")

        use_intra = self.cfg.intra_doc_mask if intra_doc_mask is None else bool(intra_doc_mask)
        block_mask = None
        dense_mask = None
        if cache is None and use_intra:
            doc_ids = compute_doc_ids(input_ids, eos_id=self.cfg.eos_id)
            if input_ids.is_cuda and t >= 128 and use_flex_mask:
                block_mask = self._document_mask(doc_ids)
            else:
                dense_mask = build_intra_doc_dense_mask(doc_ids)

        # 1. Prelude + 2. Four independent Sync layers
        e = m.prelude(
            m.tok_emb(input_ids),
            cos,
            sin,
            rmsnorm_backend=rmsnorm_b,
            swiglu_backend=swiglu_b,
            block_mask=block_mask,
            dense_mask=dense_mask,
            cache=cache,
            bank_idx=0,
            start_pos=start_pos,
        )
        h_sync = e
        for r in range(self.cfg.r_sync):
            if r > 0:
                h_sync, _ = m.sync_anchor(h_sync, e)
            h_sync = self._sync_block(r)(
                h_sync,
                cos,
                sin,
                rmsnorm_backend=rmsnorm_b,
                swiglu_backend=swiglu_b,
                block_mask=block_mask,
                dense_mask=dense_mask,
                cache=cache,
                bank_idx=1 + r,
                start_pos=start_pos,
            )

        # 3. Causal Memory Latch (12 MiB BF16 KV @ B=1, T=2048)
        k_mem, v_mem = m.latch(h_sync, cos, sin, rmsnorm_backend=rmsnorm_b)
        if cache is not None:
            k_mem_full, v_mem_full = cache.update(cache.latch_bank_idx, k_mem, v_mem, start_pos)
            cache.seq_len = end_pos
        else:
            k_mem_full, v_mem_full = k_mem, v_mem

        if prefix_only:
            return None, None, None

        # 4. Initialize four mHC lanes and run Dual-Gear Post-Fetch FiLM Burrow
        lanes = h_sync.unsqueeze(-2) + m.burrow_core.p_lane.to(h_sync.dtype).view(1, 1, self.cfg.k_lanes, -1)

        codes_a: torch.Tensor | None = None
        s_prior_a: torch.Tensor | None = None
        codes_b: torch.Tensor | None = None
        s_prior_b: torch.Tensor | None = None

        first_p_a: tuple[torch.Tensor, torch.Tensor] | None = None
        prev_p_a: tuple[torch.Tensor, torch.Tensor] | None = None
        first_p_b: tuple[torch.Tensor, torch.Tensor] | None = None
        prev_p_b: tuple[torch.Tensor, torch.Tensor] | None = None
        prev_idx_a: torch.Tensor | None = None
        prev_idx_b: torch.Tensor | None = None

        rel_deltas: list[float] = []
        a_p_drifts: list[float] = []
        b_p_drifts: list[float] = []
        a_switch_rates: list[float] = []
        b_switch_rates: list[float] = []
        a_stats_list: list[dict[str, float]] = []
        b_stats_list: list[dict[str, float]] = []

        use_ckpt_a = self.cfg.grad_checkpoint_burrow and self.training and torch.is_grad_enabled()
        use_ckpt_b = (
            (self.cfg.grad_checkpoint_compare or self.cfg.grad_checkpoint_burrow)
            and self.training
            and torch.is_grad_enabled()
        )
        mid_cycle = (c_req // 2) + 1 if (self.cfg.mid_refresh and c_req >= 2) else -1
        mw_fn = get_op("trapdoor_mhc_mix_writeback", mhc_mw_b)  # type: ignore[arg-type]

        for cyc in range(1, c_req + 1):
            prev_bar = lanes.mean(dim=-2) if return_diagnostics else None
            prep_now = cyc == 1 or cyc == mid_cycle
            frozen_a = first_p_a if (freeze_p_a and cyc > 1) else None
            frozen_b = first_p_b if (freeze_p_b and cyc > 1) else None

            # --- Gear A ---
            if prep_now:
                # Uncheckpointed on prep cycles so specialist dispatch & load accounting run strictly once.
                lanes_mid, u_m, z_m, m_mat, gamma, beta_m = self._gear_a_fetch(
                    lanes,
                    h_sync,
                    k_mem_full,
                    v_mem_full,
                    cos,
                    sin,
                    rmsnorm_backend=rmsnorm_b,
                    sinkhorn_backend=sinkhorn_b,
                    mhc_scatter_backend=mhc_sc_b,
                    block_mask=block_mask,
                    dense_mask=dense_mask,
                    is_cached=cache is not None,
                    start_pos=start_pos,
                    collapse_lanes=collapse_lanes,
                )
                delta_a = parameter_free_rms(u_m - h_sync, self.cfg.rmsnorm_eps)
                router_in_a = torch.cat((z_m, delta_a), dim=-1)
                codes_a, s_prior_a, idx_a = self.gear_a_film.prepare(
                    z_m,
                    z_m,
                    router_in_a,
                    swiglu_backend=swiglu_b,
                    track_load=track_load,
                    active_mask=active_mask,
                )
                if return_diagnostics:
                    if prev_idx_a is not None:
                        a_switch_rates.append(_switch_rate(prev_idx_a, idx_a, active_mask))
                    prev_idx_a = idx_a.detach()
                d_ffn_a, p_a, stats_a = self.gear_a_film.step(
                    z_m,
                    z_m,
                    codes_a,
                    s_prior_a,
                    swiglu_backend=swiglu_b,
                    film_swiglu_backend=film_a_b,
                    freeze_p=frozen_a,
                    uniform_p=uniform_p_a,
                    disable_conditioning=disable_conditioning_a,
                    return_stats=return_diagnostics,
                )
                lanes = mw_fn(lanes_mid, m_mat, h_sync, d_ffn_a, gamma, beta_m)
            else:
                assert codes_a is not None and s_prior_a is not None
                if use_ckpt_a and not return_diagnostics:
                    def _ckpt_a(st, hs, km, vm, cd, sp, _fa=frozen_a):
                        ln, _, _ = self._gear_a_dense_step(
                            st, hs, km, vm, cos, sin, cd, sp,
                            rmsnorm_backend=rmsnorm_b, swiglu_backend=swiglu_b,
                            film_swiglu_backend=film_a_b, sinkhorn_backend=sinkhorn_b,
                            mhc_scatter_backend=mhc_sc_b, mhc_mix_backend=mhc_mw_b,
                            block_mask=block_mask, dense_mask=dense_mask,
                            is_cached=cache is not None, start_pos=start_pos,
                            collapse_lanes=collapse_lanes, freeze_p_a=_fa,
                            uniform_p_a=uniform_p_a,
                            disable_conditioning_a=disable_conditioning_a,
                            return_stats=False,
                        )
                        return ln

                    lanes = checkpoint(_ckpt_a, lanes, h_sync, k_mem_full, v_mem_full, codes_a, s_prior_a, use_reentrant=False)
                    p_a, stats_a = None, None
                else:
                    lanes, p_a, stats_a = self._gear_a_dense_step(
                        lanes, h_sync, k_mem_full, v_mem_full, cos, sin, codes_a, s_prior_a,
                        rmsnorm_backend=rmsnorm_b, swiglu_backend=swiglu_b,
                        film_swiglu_backend=film_a_b, sinkhorn_backend=sinkhorn_b,
                        mhc_scatter_backend=mhc_sc_b, mhc_mix_backend=mhc_mw_b,
                        block_mask=block_mask, dense_mask=dense_mask,
                        is_cached=cache is not None, start_pos=start_pos,
                        collapse_lanes=collapse_lanes, freeze_p_a=frozen_a,
                        uniform_p_a=uniform_p_a,
                        disable_conditioning_a=disable_conditioning_a,
                        return_stats=return_diagnostics,
                    )

            if p_a is not None:
                if cyc == 1:
                    first_p_a = (p_a[0].detach(), p_a[1].detach())
                if return_diagnostics:
                    if prev_p_a is not None:
                        drift_g = float((p_a[0].detach() - prev_p_a[0]).abs().mean().item())
                        drift_u = float((p_a[1].detach() - prev_p_a[1]).abs().mean().item())
                        a_p_drifts.append(0.5 * (drift_g + drift_u))
                    prev_p_a = (p_a[0].detach(), p_a[1].detach())
            if stats_a is not None:
                a_stats_list.append(stats_a)

            # --- Gear B ---
            run_b = not (gear == "skip" or (gear == "skip_last" and cyc == c_req))
            if run_b:
                if prep_now or codes_b is None:
                    diff_b, ctx_b, write_b, p_stats_b = self.compare.prep(
                        lanes, mode=gear, prep_backend=cmp_prep_b, return_stats=return_diagnostics
                    )
                    router_in_b = torch.cat((ctx_b, diff_b), dim=-1)
                    codes_b, s_prior_b, idx_b = self.compare.film.prepare(
                        diff_b,
                        ctx_b,
                        router_in_b,
                        swiglu_backend=swiglu_b,
                        track_load=track_load,
                        active_mask=active_mask,
                    )
                    if return_diagnostics:
                        if prev_idx_b is not None:
                            b_switch_rates.append(_switch_rate(prev_idx_b, idx_b, active_mask))
                        prev_idx_b = idx_b.detach()
                    upd_b, p_b, f_stats_b = self.compare.film.step(
                        diff_b,
                        ctx_b,
                        codes_b,
                        s_prior_b,
                        swiglu_backend=swiglu_b,
                        film_swiglu_backend=film_b_b,
                        freeze_p=frozen_b,
                        uniform_p=uniform_p_b,
                        disable_conditioning=disable_conditioning_b,
                        return_stats=return_diagnostics,
                    )
                    lanes, w_stats_b = self.compare.writeback(
                        lanes, upd_b, write_b, writeback_backend=cmp_wb_b, return_stats=return_diagnostics
                    )
                    if return_diagnostics:
                        stats_b: dict[str, float] | None = {}
                        if p_stats_b:
                            stats_b.update(p_stats_b)
                        if w_stats_b:
                            stats_b.update(w_stats_b)
                        if f_stats_b:
                            stats_b.update({f"b_{k}": v for k, v in f_stats_b.items()})
                    else:
                        stats_b = None
                else:
                    assert s_prior_b is not None
                    if use_ckpt_b and not return_diagnostics:
                        def _ckpt_b(st, cd, sp, _fb=frozen_b):
                            ln, _, _ = self.compare.dense_step(
                                st, cd, sp, mode=gear,
                                swiglu_backend=swiglu_b, film_swiglu_backend=film_b_b,
                                prep_backend=cmp_prep_b, writeback_backend=cmp_wb_b,
                                freeze_p=_fb, uniform_p=uniform_p_b,
                                disable_conditioning=disable_conditioning_b,
                                return_stats=False,
                            )
                            return ln

                        lanes = checkpoint(_ckpt_b, lanes, codes_b, s_prior_b, use_reentrant=False)
                        p_b, stats_b = None, None
                    else:
                        lanes, p_b, stats_b = self.compare.dense_step(
                            lanes, codes_b, s_prior_b, mode=gear,
                            swiglu_backend=swiglu_b, film_swiglu_backend=film_b_b,
                            prep_backend=cmp_prep_b, writeback_backend=cmp_wb_b,
                            freeze_p=frozen_b, uniform_p=uniform_p_b,
                            disable_conditioning=disable_conditioning_b,
                            return_stats=return_diagnostics,
                        )

                if p_b is not None:
                    if cyc == 1:
                        first_p_b = (p_b[0].detach(), p_b[1].detach())
                    if return_diagnostics:
                        if prev_p_b is not None:
                            drift_g = float((p_b[0].detach() - prev_p_b[0]).abs().mean().item())
                            drift_u = float((p_b[1].detach() - prev_p_b[1]).abs().mean().item())
                            b_p_drifts.append(0.5 * (drift_g + drift_u))
                        prev_p_b = (p_b[0].detach(), p_b[1].detach())
                if stats_b is not None:
                    b_stats_list.append(stats_b)

            if return_diagnostics and prev_bar is not None:
                with torch.no_grad():
                    cur_bar = lanes.mean(dim=-2)
                    delta_rms = (cur_bar.float() - prev_bar.float()).pow(2).mean().sqrt()
                    cur_rms = cur_bar.float().pow(2).mean().sqrt().clamp_min(1e-6)
                    rel_deltas.append(float((delta_rms / cur_rms).item()))

        # 5. Weighted Lane Collapse + Normalized Exit Boundary + Token-Wise Coda SwiGLU
        coda = m.coda
        pooled = self._pool_lanes(lanes)
        eff_norm = self.cfg.exit_normalize if normalize is None else bool(normalize)
        eff_alpha = self.cfg.exit_sync_alpha if alpha is None else float(alpha)
        x = exit_boundary(pooled, h_sync, normalize=eff_norm, alpha=eff_alpha, eps=self.cfg.rmsnorm_eps)
        z = coda.coda_norm(x, rmsnorm_b)
        swiglu_fn = get_op("swiglu", swiglu_b)  # type: ignore[arg-type]
        h_coda = x + coda.w_down(swiglu_fn(coda.w_gate(z), coda.w_up(z)))
        h_out = m.final_norm(h_coda, rmsnorm_b)

        diag: dict[str, Any] | None = None
        if return_diagnostics:
            with torch.no_grad():
                lf = lanes.detach().float()
                lnorm = F.normalize(lf, dim=-1)
                gram = torch.einsum("btid,btjd->btij", lnorm, lnorm).mean(dim=(0, 1))
                off_mask = ~torch.eye(self.cfg.k_lanes, dtype=torch.bool, device=gram.device)
                lane_rms_per = lf.pow(2).mean(dim=-1).sqrt().mean(dim=(0, 1))
                diag = {
                    "r_sync": self.cfg.r_sync,
                    "cycles": c_req,
                    "burrow_last_rel_delta": rel_deltas[-1] if rel_deltas else 0.0,
                    "lane_mean_offdiag_cos": float(gram[off_mask].mean().item()),
                    "lane_rms_min": float(lane_rms_per.min().item()),
                    "lane_rms_max": float(lane_rms_per.max().item()),
                    "h_sync_rms": float(h_sync.detach().float().pow(2).mean().sqrt().item()),
                    "pooled_rms": float(pooled.detach().float().pow(2).mean().sqrt().item()),
                    "a_mean_p_drift": sum(a_p_drifts) / max(1, len(a_p_drifts)) if a_p_drifts else 0.0,
                    "b_mean_p_drift": sum(b_p_drifts) / max(1, len(b_p_drifts)) if b_p_drifts else 0.0,
                    "a_switch_rates": a_switch_rates,
                    "b_switch_rates": b_switch_rates,
                    "compare_by_cycle": b_stats_list,
                }
                if a_stats_list:
                    for key in a_stats_list[0]:
                        diag[f"a_{key}"] = sum(d[key] for d in a_stats_list) / len(a_stats_list)
                if b_stats_list:
                    for key in b_stats_list[0]:
                        diag[key] = sum(d[key] for d in b_stats_list) / len(b_stats_list)

        return h_out, None, diag

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        cycles: int | None = None,
        cache: Trapdoor24KVCache | None = None,
        prefix_only: bool = False,
        gear: GearMode = "compare",
        normalize: bool | None = None,
        alpha: float | None = None,
        return_diagnostics: bool = False,
        collapse_lanes: bool = False,
        disable_conditioning_a: bool = False,
        disable_conditioning_b: bool = False,
        freeze_p_a: bool = False,
        freeze_p_b: bool = False,
        uniform_p_a: bool = False,
        uniform_p_b: bool = False,
        compare_options: Any = None,
        track_load: bool = False,
        active_mask: torch.Tensor | None = None,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any] | None]:
        h_out, _, diag = self.forward_hidden(
            input_ids,
            cycles=cycles,
            cache=cache,
            prefix_only=prefix_only,
            gear=gear,
            normalize=normalize,
            alpha=alpha,
            return_diagnostics=return_diagnostics,
            collapse_lanes=collapse_lanes,
            disable_conditioning_a=disable_conditioning_a,
            disable_conditioning_b=disable_conditioning_b,
            freeze_p_a=freeze_p_a,
            freeze_p_b=freeze_p_b,
            uniform_p_a=uniform_p_a,
            uniform_p_b=uniform_p_b,
            compare_options=compare_options,
            track_load=track_load,
            active_mask=active_mask,
            intra_doc_mask=intra_doc_mask,
            use_flex_mask=use_flex_mask,
        )
        if h_out is None:
            return None, None, diag
        logits = F.linear(h_out, self.tok_emb.weight)
        loss: torch.Tensor | None = None
        if targets is not None:
            ce_fn = get_op("cross_entropy", self.kernels.backend_for("cross_entropy"))  # type: ignore[arg-type]
            loss = ce_fn(h_out, self.tok_emb.weight, targets)
        return logits, loss, diag

    @torch.no_grad()
    def routing_diagnostics(self, ids: torch.Tensor, active_mask: torch.Tensor) -> dict[str, Any]:
        if self.cfg.default_eval_cycles == 0:
            return {
                "a_mean_p_drift": 0.0,
                "b_mean_p_drift": 0.0,
                "a_switch_rates": [],
                "b_switch_rates": [],
                "compare_by_cycle": [],
            }
        _, _, stats = self.forward_hidden(
            ids,
            cycles=self.cfg.default_eval_cycles,
            active_mask=active_mask,
            return_diagnostics=True,
            use_flex_mask=False,
        )
        assert stats is not None
        return {
            k: stats[k]
            for k in (
                "a_mean_p_drift",
                "b_mean_p_drift",
                "a_p_gu_abs_diff",
                "b_p_gu_abs_diff",
                "a_switch_rates",
                "b_switch_rates",
                "compare_by_cycle",
            )
            if k in stats
        }

    @torch.no_grad()
    def generate_asymmetric(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        cycles_answer: int | None = None,
        eos_id: int | None = None,
        gear: GearMode = "compare",
        disable_conditioning_a: bool = False,
        disable_conditioning_b: bool = False,
        freeze_p_a: bool = False,
        freeze_p_b: bool = False,
        uniform_p_a: bool = False,
        uniform_p_b: bool = False,
        compare_options: Any = None,
    ) -> torch.Tensor:
        b, p_len = prompt_ids.shape
        if not p_len or max_new_tokens < 0:
            raise ValueError("Expected a nonempty prompt and nonnegative generation length")
        if compare_options is not None:
            raise ValueError(
                f"Kestrel50Transformer does not support compare_options={compare_options!r}"
            )
        if max_new_tokens == 0:
            return prompt_ids[:, :0]
        device = prompt_ids.device
        param_dtype = next(self.parameters()).dtype
        use_cuda_bf16 = device.type == "cuda" and param_dtype == torch.float32
        cache_dtype = torch.bfloat16 if use_cuda_bf16 else param_dtype
        c_ans = self.cfg.default_eval_cycles if cycles_answer is None else int(cycles_answer)
        cache = self.make_cache(batch_size=b, max_seq_len=p_len + max_new_tokens + 1, dtype=cache_dtype, device=device)

        step_kw = {
            "gear": gear,
            "disable_conditioning_a": disable_conditioning_a,
            "disable_conditioning_b": disable_conditioning_b,
            "freeze_p_a": freeze_p_a,
            "freeze_p_b": freeze_p_b,
            "uniform_p_a": uniform_p_a,
            "uniform_p_b": uniform_p_b,
        }
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda_bf16):
            if p_len > 1:
                self.forward(prompt_ids[:, :-1], cycles=0, cache=cache, prefix_only=True)
            logits, _, _ = self.forward(prompt_ids[:, -1:], cycles=c_ans, cache=cache, **step_kw)
            assert logits is not None
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = [next_tok]
            stop_eos = self.cfg.eos_id if eos_id is None else eos_id
            for _ in range(max_new_tokens - 1):
                if b == 1 and int(next_tok.item()) == stop_eos:
                    break
                logits, _, _ = self.forward(next_tok, cycles=c_ans, cache=cache, **step_kw)
                assert logits is not None
                next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                generated.append(next_tok)
        return torch.cat(generated, dim=1)
