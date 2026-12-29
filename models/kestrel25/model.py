"""Kestrel-25M (`25,210,552` params) — Once-per-token top-4 specialist FiLM looped transformer.

Reuses Trapdoor-24M's Prelude, Sync x 4, Causal Memory Latch (12 MiB KV @ T=2048), Burrow Cross-Attention,
4-lane mHC (with custom Blackwell Sinkhorn & mHC CUDA kernels), and Coda, replacing the per-step routed
BurrowMicroMoEFFN with `Kestrel25FFN`:
  - Once per active token (when R > 0): top-4 of 32 width-256 SwiGLU specialists via Blackwell `F.grouped_mm`
  - Inside the Burrow loop (every step): L2-resident dense SwiGLU (512 -> 512 -> 512) modulated in the
    gate coordinate basis via per-64-channel 4-way softmax FiLM (shift + scale).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import models.kestrel25.kernels  # noqa: F401
import models.trapdoor24.kernels  # noqa: F401
from models.kestrel25.config import Kestrel25ModelConfig
from models.kestrel25.kernels.reference import MODE_DISABLE, MODE_NORMAL, MODE_UNIFORM_P
from models.trapdoor24.model import (
    BurrowMoECore,
    Trapdoor24KVCache,
    Trapdoor24Transformer,
    parameter_free_rms,
)
from shared.blocks import build_intra_doc_block_mask, build_intra_doc_dense_mask, compute_doc_ids
from shared.kernels.registry import KernelConfig, get_op


class Kestrel25FFN(nn.Module):
    """Compute 4 private specialist basis vectors once per token, then remix them in the gate basis
    on every Burrow iteration via unbounded FiLM modulation (shift + multiplicative scale)."""

    def __init__(self, cfg: Kestrel25ModelConfig) -> None:
        super().__init__()
        self.d_model = int(cfg.d_model)
        self.n_experts = int(cfg.n_experts)
        self.d_expert = int(cfg.d_expert)
        self.top_k = int(cfg.top_k)
        self.d_ff = int(cfg.d_ff_burrow)
        self.group_size = int(cfg.group_size)
        self.n_groups = self.d_ff // self.group_size
        self.prior_bound = float(cfg.prior_bound)
        self.rmsnorm_eps = float(cfg.rmsnorm_eps)
        self.load_balance_clamp = float(cfg.load_balance_clamp)

        # One-time sparse specialist setup (skipped when R == 0).
        self.router = nn.Linear(self.d_model, self.n_experts, bias=False)
        self.register_buffer("balance_bias", torch.zeros(self.n_experts, dtype=torch.float32))
        self.register_buffer("_load_counts", torch.zeros(self.n_experts, dtype=torch.float32), persistent=False)
        self.register_buffer("_load_total", torch.zeros((), dtype=torch.float32), persistent=False)

        # Separate gate/up tensors so Muon orthogonalizes them identically to Trapdoor-24M.
        self.expert_w_gate = nn.Parameter(torch.empty(self.n_experts, self.d_expert, self.d_model))
        self.expert_w_up = nn.Parameter(torch.empty(self.n_experts, self.d_expert, self.d_model))
        self.expert_w_down = nn.Parameter(torch.empty(self.n_experts, self.d_ff, self.d_expert))

        # Recurrent L2-resident dense SwiGLU (1.50 MiB BF16 at d_ff=512).
        self.w_gate = nn.Linear(self.d_model, self.d_ff, bias=False)
        self.w_up = nn.Linear(self.d_model, self.d_ff, bias=False)
        self.w_down = nn.Linear(self.d_ff, self.d_model, bias=False)

        # Strictly 1D gains so param_groups() excludes them from weight decay & Muon.
        self.gain_shift = nn.Parameter(torch.full((self.n_groups,), float(cfg.init_gain)))
        self.gain_scale = nn.Parameter(torch.full((self.n_groups,), float(cfg.init_gain)))

        self.reset_parameters(cfg.init_std, cfg.residual_init_std, cfg.init_gain)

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
    def update_load_balance_bias(self, eta: float) -> dict[str, float]:
        total = float(self._load_total.item())
        if total <= 0.0:
            return {"load_entropy": 1.0, "load_min": 0.0, "load_max": 0.0}
        fracs = (self._load_counts / total).to(torch.float32)
        target = 1.0 / float(self.n_experts)
        if eta > 0.0:
            delta = float(eta) * torch.sign(target - fracs)
            self.balance_bias.add_(delta).clamp_(-self.load_balance_clamp, self.load_balance_clamp)
        probs = fracs.clamp_min(1e-12)
        entropy = float(-(probs * probs.log()).sum().item() / math.log(float(self.n_experts)))
        stats = {
            "load_entropy": entropy,
            "load_min": float(fracs.min().item()),
            "load_max": float(fracs.max().item()),
        }
        self.reset_load_stats()
        return stats

    def prepare(
        self,
        h_cond: torch.Tensor,
        *,
        swiglu_backend: str = "torch",
        track_load: bool = False,
        active_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select top-4 specialists once per token and emit `(codes[N,4,G,64], s_prior[N,4], idx[N,4])`."""
        b, t, d = h_cond.shape
        n_tok = b * t
        h = parameter_free_rms(h_cond.reshape(n_tok, d), self.rmsnorm_eps)
        with torch.autocast(device_type=h.device.type, enabled=False):
            s_raw = F.linear(h.float(), self.router.weight.float())
            idx = (s_raw + self.balance_bias).topk(self.top_k, dim=-1).indices
            s_sel = s_raw.gather(-1, idx)
            s_centered = s_sel - s_sel.mean(dim=-1, keepdim=True)
            s_prior = self.prior_bound * torch.tanh(s_centered / self.prior_bound)

        if track_load:
            self.record_load(idx, active_mask=active_mask)

        swiglu_fn = get_op("swiglu", swiglu_backend)  # type: ignore[arg-type]

        if n_tok == 1:
            sel = idx[0]
            h_k = h.expand(self.top_k, -1).unsqueeze(-1)
            g_e = torch.bmm(self.expert_w_gate[sel].to(h.dtype), h_k).squeeze(-1)
            u_e = torch.bmm(self.expert_w_up[sel].to(h.dtype), h_k).squeeze(-1)
            act_e = swiglu_fn(g_e, u_e)
            raw = torch.bmm(self.expert_w_down[sel].to(h.dtype), act_e.unsqueeze(-1)).squeeze(-1).unsqueeze(0)
        elif h.is_cuda:
            k = self.top_k
            flat_idx = idx.reshape(-1)
            flat_tok = torch.arange(n_tok, device=h.device).repeat_interleave(k)
            order = torch.argsort(flat_idx)
            sorted_exp = flat_idx[order]
            sorted_tok = flat_tok[order]
            sorted_h = h.index_select(0, sorted_tok).contiguous()
            counts = torch.bincount(sorted_exp, minlength=self.n_experts)

            mm_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else sorted_h.dtype
            if hasattr(F, "grouped_mm") and mm_dtype in (torch.bfloat16, torch.float16):
                offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
                h_mm = sorted_h.to(mm_dtype).contiguous()
                w_gu_t = torch.cat((self.expert_w_gate, self.expert_w_up), dim=1).to(mm_dtype).transpose(-2, -1)
                w_d_t = self.expert_w_down.to(mm_dtype).transpose(-2, -1)
                gu_all = F.grouped_mm(h_mm, w_gu_t, offs=offs)
                g_all, u_all = gu_all.chunk(2, dim=-1)
                act_all = swiglu_fn(g_all, u_all).to(mm_dtype).contiguous()
                sorted_raw = F.grouped_mm(act_all, w_d_t, offs=offs)
            else:
                h_mm = sorted_h.to(mm_dtype).contiguous()
                raw_chunks: list[torch.Tensor] = []
                offset = 0
                for e_id, cnt in enumerate(counts.tolist()):
                    if cnt == 0:
                        continue
                    h_c = h_mm[offset : offset + cnt]
                    g_c = F.linear(h_c, self.expert_w_gate[e_id].to(mm_dtype))
                    u_c = F.linear(h_c, self.expert_w_up[e_id].to(mm_dtype))
                    act_c = swiglu_fn(g_c, u_c)
                    raw_chunks.append(F.linear(act_c, self.expert_w_down[e_id].to(mm_dtype)))
                    offset += cnt
                sorted_raw = torch.cat(raw_chunks, dim=0)

            raw_flat = torch.empty_like(sorted_raw)
            raw_flat.index_copy_(0, order, sorted_raw)
            raw = raw_flat.view(n_tok, k, self.d_ff)
        else:
            # Clean CPU / fallback exact gather
            h_in = h[:, None, :, None]
            g_e = (self.expert_w_gate[idx].to(h.dtype) @ h_in).squeeze(-1)
            u_e = (self.expert_w_up[idx].to(h.dtype) @ h_in).squeeze(-1)
            act_e = swiglu_fn(g_e, u_e)
            raw = (self.expert_w_down[idx].to(h.dtype) @ act_e.unsqueeze(-1)).squeeze(-1)

        codes = torch.tanh(parameter_free_rms(raw, self.rmsnorm_eps)).reshape(
            n_tok, self.top_k, self.n_groups, self.group_size
        )
        return codes.to(h.dtype), s_prior, idx.view(b, t, self.top_k)

    def step(
        self,
        z_m: torch.Tensor,
        codes: torch.Tensor,
        s_prior: torch.Tensor,
        *,
        swiglu_backend: str = "torch",
        film_swiglu_backend: str = "torch",
        freeze_p: torch.Tensor | None = None,
        uniform_p: bool = False,
        disable_conditioning: bool = False,
        return_stats: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, float] | None]:
        """Run one dense Burrow FFN step with gate-basis FiLM conditioning."""
        b, t, d = z_m.shape
        z_flat = z_m.reshape(b * t, d)
        w_gu = torch.cat((self.w_gate.weight, self.w_up.weight), dim=0)
        gate, up = F.linear(z_flat, w_gu).chunk(2, dim=-1)

        if (
            film_swiglu_backend == "custom"
            and freeze_p is None
            and (not return_stats)
            and z_m.is_cuda
            and self.d_ff == 512
            and self.top_k == 4
            and self.n_groups == 8
        ):
            mode_id = MODE_DISABLE if disable_conditioning else (MODE_UNIFORM_P if uniform_p else MODE_NORMAL)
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
                (b * t, self.top_k, self.n_groups),
                1.0 / self.top_k,
                dtype=torch.float32,
                device=z_m.device,
            )
            out = self.w_down(swiglu_fn(gate, up)).view(b, t, d)
            return out, p_dummy, None

        g_view = gate.reshape(b * t, self.n_groups, self.group_size)
        with torch.autocast(device_type=z_m.device.type, enabled=False):
            g_hat = parameter_free_rms(g_view.float(), self.rmsnorm_eps)
            dots = torch.einsum("ngd,nkgd->nkg", g_hat, codes.float()) / math.sqrt(float(self.group_size))
            logits = s_prior.float().unsqueeze(-1) + dots
            if freeze_p is not None:
                p = freeze_p
            elif uniform_p:
                p = torch.full_like(logits, 1.0 / self.top_k)
            else:
                p = F.softmax(logits, dim=1)
            mix = torch.einsum("nkg,nkgd->ngd", p, codes.float())
            shift = (self.gain_shift.float().view(1, self.n_groups, 1) * mix).reshape_as(gate)
            scale = (1.0 + self.gain_scale.float().view(1, self.n_groups, 1) * mix).reshape_as(up)

        act = swiglu_fn(gate + shift.to(gate.dtype), up * scale.to(up.dtype))
        out = self.w_down(act).view(b, t, d)

        stats: dict[str, float] | None = None
        if return_stats:
            with torch.no_grad():
                stats = {
                    "kestrel_abs_s_prior": float(s_prior.detach().abs().mean().item()),
                    "kestrel_abs_dot": float(dots.detach().abs().mean().item()),
                    "kestrel_p_max_mean": float(p.detach().max(dim=1).values.mean().item()),
                    "kestrel_gain_shift_abs": float(self.gain_shift.detach().abs().mean().item()),
                    "kestrel_gain_scale_abs": float(self.gain_scale.detach().abs().mean().item()),
                }
        return out, p, stats


class Kestrel25Transformer(nn.Module):
    """Production Kestrel-25M (`25,210,552` params) once-per-token specialist FiLM looped transformer."""

    ARCH = "kestrel25"

    def __init__(self, cfg: Kestrel25ModelConfig, kernels: KernelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.kernels = kernels or KernelConfig()
        self.base = Trapdoor24Transformer(cfg.to_trapdoor_config(), self.kernels)
        # Drop Trapdoor's per-step BurrowMicroMoEFFN so only the 11,824,808 retained params exist.
        assert isinstance(self.base.burrow_core, BurrowMoECore)
        self.base.burrow_core.moe = None  # type: ignore[assignment]
        self.kestrel_ffn = Kestrel25FFN(cfg)

    @property
    def tok_emb(self) -> nn.Embedding:
        return self.base.tok_emb

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def reset_load_stats(self) -> None:
        self.kestrel_ffn.reset_load_stats()

    def update_load_balance_biases(self, eta: float) -> dict[str, float]:
        return self.kestrel_ffn.update_load_balance_bias(eta)

    def make_cache(
        self,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
        **_ignored: Any,
    ) -> Trapdoor24KVCache:
        return self.base.make_cache(batch_size=batch_size, max_seq_len=max_seq_len, dtype=dtype, device=device)

    def param_groups(
        self,
        weight_decay: float,
        *,
        use_muon: bool = False,
        muon_weight_decay: float = 0.05,
        core_lr_mult: float = 1.0,
    ) -> list[dict[str, Any]]:
        """Delegate base params to Trapdoor24 and partition Kestrel25FFN cleanly (Muon vs AdamW)."""
        groups = self.base.param_groups(
            weight_decay,
            use_muon=use_muon,
            muon_weight_decay=muon_weight_decay,
            core_lr_mult=core_lr_mult,
        )
        f = self.kestrel_ffn
        # Router -> AdamW with weight_decay; 1D gains -> AdamW with 0 weight_decay;
        # expert 3D weights & dense SwiGLU matrices -> Muon (if enabled) with core_lr_mult.
        for params, muon, decay in (
            ([f.router.weight], False, weight_decay),
            ([f.gain_shift, f.gain_scale], False, 0.0),
            (
                [f.expert_w_gate, f.expert_w_up, f.expert_w_down, f.w_gate.weight, f.w_up.weight, f.w_down.weight],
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

    def _burrow_step(
        self,
        lanes: torch.Tensor,
        h_sync: torch.Tensor,
        k_mem: torch.Tensor,
        v_mem: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        codes: torch.Tensor,
        s_prior: torch.Tensor,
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
        freeze_p: torch.Tensor | None,
        uniform_p: bool,
        disable_conditioning: bool,
        return_stats: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, float] | None]:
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
        d_ffn, p, f_stats = self.kestrel_ffn.step(
            z_m,
            codes,
            s_prior,
            swiglu_backend=swiglu_backend,
            film_swiglu_backend=film_swiglu_backend,
            freeze_p=freeze_p,
            uniform_p=uniform_p,
            disable_conditioning=disable_conditioning,
            return_stats=return_stats,
        )
        mw_fn = get_op("trapdoor_mhc_mix_writeback", mhc_mix_backend)  # type: ignore[arg-type]
        l_next = mw_fn(lanes_mid, m_mat, h_sync, d_ffn, gamma, beta_m)
        return l_next, p, f_stats

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        r_burrow: int | None = None,
        cache: Trapdoor24KVCache | None = None,
        prefix_only: bool = False,
        return_diagnostics: bool = False,
        collapse_lanes: bool = False,
        disable_conditioning: bool = False,
        freeze_p: bool = False,
        uniform_p: bool = False,
        track_load: bool = False,
        active_mask: torch.Tensor | None = None,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
    ) -> tuple[torch.Tensor | None, None, dict[str, Any] | None]:
        b, t = input_ids.shape
        start_pos = 0 if cache is None else cache.seq_len
        end_pos = start_pos + t
        r_req = self.cfg.default_eval_burrow if r_burrow is None else int(r_burrow)

        if r_req < 0 or end_pos > self.cfg.max_seq_len or (cache is not None and end_pos > cache.max_seq_len):
            raise ValueError(f"Invalid r_burrow={r_req} or end_pos={end_pos} (max_seq_len={self.cfg.max_seq_len})")
        if prefix_only and (cache is None or r_req != 0):
            raise ValueError("prefix_only=True requires a KV cache and r_burrow=0")

        m = self.base
        assert m.prelude is not None and m.sync_core is not None and m.sync_anchor is not None
        assert m.latch is not None and m.burrow_core is not None and m.coda is not None
        assert m.burrow_core.p_lane is not None

        cos = m.rope_cos[:, :, start_pos:end_pos, :]
        sin = m.rope_sin[:, :, start_pos:end_pos, :]
        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        swiglu_b = self.kernels.backend_for("swiglu")
        film_b = "torch" if (freeze_p or return_diagnostics) else self.kernels.backend_for("kestrel_film_swiglu")
        sinkhorn_b = self.kernels.backend_for("trapdoor_sinkhorn")
        mhc_sc_b = self.kernels.backend_for("trapdoor_mhc_scatter_combine")
        mhc_mw_b = self.kernels.backend_for("trapdoor_mhc_mix_writeback")

        use_intra = self.cfg.intra_doc_mask if intra_doc_mask is None else bool(intra_doc_mask)
        block_mask = None
        dense_mask = None
        if cache is None and use_intra:
            doc_ids = compute_doc_ids(input_ids, eos_id=self.cfg.eos_id)
            if input_ids.is_cuda and t >= 128 and use_flex_mask:
                block_mask = build_intra_doc_block_mask(doc_ids)
            else:
                dense_mask = build_intra_doc_dense_mask(doc_ids)

        # 1. Prelude + 2. Sync x R_sync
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
            h_sync = m.sync_core(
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

        # 3. Causal Memory Latch
        k_mem, v_mem = m.latch(h_sync, cos, sin, rmsnorm_backend=rmsnorm_b)
        if cache is not None:
            k_mem_full, v_mem_full = cache.update(cache.latch_bank_idx, k_mem, v_mem, start_pos)
            cache.seq_len = end_pos
        else:
            k_mem_full, v_mem_full = k_mem, v_mem

        if prefix_only:
            return None, None, None

        # 4. Initialize 4 lanes & prepare specialists ONCE if r_req > 0
        lanes = h_sync.unsqueeze(-2) + m.burrow_core.p_lane.to(h_sync.dtype).view(1, 1, self.cfg.k_lanes, -1)

        rel_deltas: list[float] = []
        p_drifts: list[float] = []
        f_stats_list: list[dict[str, float]] = []

        if r_req > 0:
            codes, s_prior, _ = self.kestrel_ffn.prepare(
                h_sync,
                swiglu_backend=swiglu_b,
                track_load=track_load,
                active_mask=active_mask,
            )
            use_ckpt = self.cfg.grad_checkpoint_burrow and self.training and torch.is_grad_enabled()
            first_p: torch.Tensor | None = None
            prev_p: torch.Tensor | None = None
            mid_step = (r_req // 2) + 1 if (self.cfg.mid_refresh and r_req >= 2) else -1

            for step_i in range(1, r_req + 1):
                if step_i == mid_step:
                    codes, s_prior, _ = self.kestrel_ffn.prepare(
                        lanes.mean(dim=-2),
                        swiglu_backend=swiglu_b,
                        track_load=False,
                    )
                prev_bar = lanes.mean(dim=-2) if return_diagnostics else None
                frozen_p_for_step = first_p if (freeze_p and step_i > 1) else None

                if use_ckpt and not return_diagnostics:
                    def _run_step(
                        st: torch.Tensor, hs: torch.Tensor, km: torch.Tensor, vm: torch.Tensor, cd: torch.Tensor, sp: torch.Tensor
                    ) -> torch.Tensor:
                        ln, _, _ = self._burrow_step(
                            st, hs, km, vm, cos, sin, cd, sp,
                            rmsnorm_backend=rmsnorm_b, swiglu_backend=swiglu_b,
                            film_swiglu_backend=film_b,
                            sinkhorn_backend=sinkhorn_b, mhc_scatter_backend=mhc_sc_b,
                            mhc_mix_backend=mhc_mw_b, block_mask=block_mask, dense_mask=dense_mask,
                            is_cached=(cache is not None), start_pos=start_pos,
                            collapse_lanes=collapse_lanes, freeze_p=frozen_p_for_step,
                            uniform_p=uniform_p, disable_conditioning=disable_conditioning,
                            return_stats=False,
                        )
                        return ln

                    lanes = checkpoint(_run_step, lanes, h_sync, k_mem_full, v_mem_full, codes, s_prior, use_reentrant=False)
                else:
                    lanes, p_cur, f_stats = self._burrow_step(
                        lanes, h_sync, k_mem_full, v_mem_full, cos, sin, codes, s_prior,
                        rmsnorm_backend=rmsnorm_b, swiglu_backend=swiglu_b,
                        film_swiglu_backend=film_b,
                        sinkhorn_backend=sinkhorn_b, mhc_scatter_backend=mhc_sc_b,
                        mhc_mix_backend=mhc_mw_b, block_mask=block_mask, dense_mask=dense_mask,
                        is_cached=(cache is not None), start_pos=start_pos,
                        collapse_lanes=collapse_lanes, freeze_p=frozen_p_for_step,
                        uniform_p=uniform_p, disable_conditioning=disable_conditioning,
                        return_stats=return_diagnostics,
                    )
                    if step_i == 1 and p_cur is not None:
                        first_p = p_cur.detach()
                    if return_diagnostics:
                        if f_stats is not None:
                            f_stats_list.append(f_stats)
                        if prev_p is not None and p_cur is not None:
                            p_drifts.append(float((p_cur.detach() - prev_p).abs().mean().item()))
                        if p_cur is not None:
                            prev_p = p_cur.detach()

                if return_diagnostics and prev_bar is not None:
                    with torch.no_grad():
                        cur_bar = lanes.mean(dim=-2)
                        delta_rms = (cur_bar.float() - prev_bar.float()).pow(2).mean().sqrt()
                        cur_rms = cur_bar.float().pow(2).mean().sqrt().clamp_min(1e-6)
                        rel_deltas.append(float((delta_rms / cur_rms).item()))

        # 5. Original Trapdoor per-lane readout + Token-wise Coda SwiGLU + Final RMSNorm
        h_coda = m.coda(lanes, rmsnorm_backend=rmsnorm_b, swiglu_backend=swiglu_b)
        h_out = m.final_norm(h_coda, rmsnorm_b)

        diag: dict[str, Any] | None = None
        if return_diagnostics:
            with torch.no_grad():
                lf = lanes.detach().float()
                lnorm = F.normalize(lf, dim=-1)
                gram = torch.einsum("btid,btjd->btij", lnorm, lnorm).mean(dim=(0, 1))
                off_mask = ~torch.eye(self.cfg.k_lanes, dtype=torch.bool, device=gram.device)
                diag = {
                    "r_sync": self.cfg.r_sync,
                    "r_burrow": r_req,
                    "burrow_last_rel_delta": rel_deltas[-1] if rel_deltas else 0.0,
                    "kestrel_mean_p_drift": sum(p_drifts) / max(1, len(p_drifts)) if p_drifts else 0.0,
                    "lane_mean_offdiag_cos": float(gram[off_mask].mean().item()),
                }
                if f_stats_list:
                    for key in f_stats_list[0]:
                        diag[key] = sum(d[key] for d in f_stats_list) / len(f_stats_list)

        return h_out, None, diag

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        r_burrow: int | None = None,
        cache: Trapdoor24KVCache | None = None,
        prefix_only: bool = False,
        return_diagnostics: bool = False,
        collapse_lanes: bool = False,
        disable_conditioning: bool = False,
        freeze_p: bool = False,
        uniform_p: bool = False,
        track_load: bool = False,
        active_mask: torch.Tensor | None = None,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any] | None]:
        h_out, _, diag = self.forward_hidden(
            input_ids,
            r_burrow=r_burrow,
            cache=cache,
            prefix_only=prefix_only,
            return_diagnostics=return_diagnostics,
            collapse_lanes=collapse_lanes,
            disable_conditioning=disable_conditioning,
            freeze_p=freeze_p,
            uniform_p=uniform_p,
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
    def generate_asymmetric(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        r_burrow_answer: int | None = None,
        eos_id: int | None = None,
        disable_conditioning: bool = False,
        freeze_p: bool = False,
        uniform_p: bool = False,
    ) -> torch.Tensor:
        b, p_len = prompt_ids.shape
        device = prompt_ids.device
        param_dtype = next(self.parameters()).dtype
        use_cuda_bf16 = device.type == "cuda" and param_dtype == torch.float32
        cache_dtype = torch.bfloat16 if use_cuda_bf16 else param_dtype
        r_ans = self.cfg.default_eval_burrow if r_burrow_answer is None else int(r_burrow_answer)
        cache = self.make_cache(batch_size=b, max_seq_len=p_len + max_new_tokens + 1, dtype=cache_dtype, device=device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda_bf16):
            if p_len > 1:
                self.forward(prompt_ids[:, :-1], r_burrow=0, cache=cache, prefix_only=True)
            logits, _, _ = self.forward(
                prompt_ids[:, -1:],
                r_burrow=r_ans,
                cache=cache,
                disable_conditioning=disable_conditioning,
                freeze_p=freeze_p,
                uniform_p=uniform_p,
            )
            assert logits is not None
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = [next_tok]
            stop_eos = self.cfg.eos_id if eos_id is None else eos_id
            for _ in range(max_new_tokens - 1):
                if b == 1 and int(next_tok.item()) == stop_eos:
                    break
                logits, _, _ = self.forward(
                    next_tok,
                    r_burrow=r_ans,
                    cache=cache,
                    disable_conditioning=disable_conditioning,
                    freeze_p=freeze_p,
                    uniform_p=uniform_p,
                )
                assert logits is not None
                next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                generated.append(next_tok)
        return torch.cat(generated, dim=1)
