"""Bombardier-30M (`29,522,744` params) — Test-Time Contrastive Energy-Gradient Loop.

Architecture:
  - Proposal Generator (`24,833,704` params): `Trapdoor24` donor (`12.00 MiB` BF16 KV cache @ `B=1, T=2,048`,
    exact `R = 0` prefill!), run for `R_warm = 2` steps -> `post_anchor` -> Coda pre-norm -> unit-RMS `h_0`.
  - `2`-Layer Spectral-Normed Energy Critic (`4,196,480` params): `2` untied verification blocks querying
    `(K_mem, V_mem)` with smooth SwiGLU (`f = 1,024`) and double-backward-safe `SDPBackend.MATH`.
  - Quadratic Energy Head (`65,536` params): `E_psi(h) = 0.5 * ||W_energy c_2(h)||_2^2 in [0, inf)`.
  - Riemannian Preconditioner (`66,064` params): `P(h) = softplus(W_p2 SiLU(W_p1 h) + b_p).clamp(max=2.0)`
    + `16` per-step `log_eta` step sizes.
  - Tangent & Anchor Bridge (`360,960` params): `W_tangent [512, 512]` (`init = I + N(0, 0.005)`) + `SyncAnchor`.

Wave-4 Binding Fixes:
  - Post-Coda energy descent on the unit RMS sphere so `h_r` aligns directly with `RMS(tok_emb[y_gold])` basins.
  - `max_forward_batch_size = 1`, `n_sup_train <= 512`, and truncated `create_graph=True` on final `2` steps.
  - Three-part objective: `L_ce + 0.20 * L_contrast + 0.05 * L_monotone`.
  - Inference-mode-safe inner `autograd.grad` + zero-external-verifier `generate_best_of_k()`.
  - Zero-training kill-switches: `grad_mode in {"normal", "flip_sign", "random_direction"}`.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Any, Literal, get_args

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from models.bombardier30.config import BOMBARDIER30_ARCH, Bombardier30ModelConfig
from models.mantis50.model import Mantis50Transformer
from models.mantis_turbo.model import exit_boundary
from models.trapdoor24.model import (
    ConvexAnchorGate,
    PerHeadRMSNorm,
    Trapdoor24KVCache,
    parameter_free_rms,
)
from shared.blocks import (
    RMSNorm,
    apply_partial_rope_single,
    build_intra_doc_dense_mask,
    compute_doc_ids,
)
from shared.data import ROLE_ANSWER
from shared.kernels.registry import KernelConfig, get_op

GradMode = Literal["normal", "flip_sign", "random_direction"]


def _spectral_norm_weight(weight: torch.Tensor, u_buf: torch.Tensor, *, n_iters: int = 2) -> torch.Tensor:
    """Double-backward-safe spectral normalization (`||W_sn||_2 <= 1.0`) without in-place mutation during autograd."""
    with torch.no_grad():
        wf = weight.detach().float()
        u = u_buf.detach().float()
        for _ in range(n_iters):
            v = F.normalize(torch.mv(wf.T, u), dim=0, eps=1e-12)
            u = F.normalize(torch.mv(wf, v), dim=0, eps=1e-12)
        sigma = torch.dot(u, torch.mv(wf, v)).abs().clamp_min(1.0)
    return weight / sigma.to(weight.dtype)


class EnergyCriticBlock(nn.Module):
    """One spectral-normed verification block (`2,098,240` params) querying `(K_mem, V_mem)` from `h`."""

    def __init__(self, cfg: Bombardier30ModelConfig) -> None:
        super().__init__()
        self.d_model = int(cfg.d_model)
        self.n_q_heads = int(cfg.n_q_heads)
        self.n_kv_heads = int(cfg.n_kv_heads)
        self.head_dim = int(cfg.head_dim)
        self.rotary_dim = int(cfg.rotary_dim)
        self.n_rep = self.n_q_heads // self.n_kv_heads

        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.q_norm = PerHeadRMSNorm(cfg.head_dim, eps=cfg.rmsnorm_eps)

        self.mlp_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff_critic, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff_critic, bias=False)
        self.w_down = nn.Linear(cfg.d_ff_critic, cfg.d_model, bias=False)

        # Fixed unit power-iteration probes (non-persistent, never mutated inside autograd!)
        self.register_buffer("_u_q", F.normalize(torch.randn(cfg.d_model), dim=0), persistent=False)
        self.register_buffer("_u_o", F.normalize(torch.randn(cfg.d_model), dim=0), persistent=False)
        self.register_buffer("_u_g", F.normalize(torch.randn(cfg.d_ff_critic), dim=0), persistent=False)
        self.register_buffer("_u_u", F.normalize(torch.randn(cfg.d_ff_critic), dim=0), persistent=False)
        self.register_buffer("_u_d", F.normalize(torch.randn(cfg.d_model), dim=0), persistent=False)

        self.reset_parameters(cfg.init_std)

    def reset_parameters(self, init_std: float) -> None:
        nn.init.ones_(self.attn_norm.weight)
        nn.init.ones_(self.mlp_norm.weight)
        nn.init.ones_(self.q_norm.weight)
        for proj in (self.wq, self.wo, self.w_gate, self.w_up, self.w_down):
            nn.init.normal_(proj.weight, mean=0.0, std=init_std)

    def forward(
        self,
        h: torch.Tensor,
        k_exp: torch.Tensor,
        v_exp: torch.Tensor,
        q_cos: torch.Tensor,
        q_sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Run one FP32 spectral-normed verification block on `h [B, N_q, D]`."""
        b, n_q, d = h.shape
        z_a = self.attn_norm(h, "torch").float()
        wq_sn = _spectral_norm_weight(self.wq.weight.float(), self._u_q)
        wo_sn = _spectral_norm_weight(self.wo.weight.float(), self._u_o)

        q = F.linear(z_a, wq_sn).view(b, n_q, self.n_q_heads, self.head_dim).transpose(1, 2)
        q = apply_partial_rope_single(self.q_norm(q), q_cos, q_sin, self.rotary_dim)
        # Strict SDPBackend.MATH guarantees exact double-backward (`create_graph=True`) on Blackwell sm_120 & CPU!
        with sdpa_kernel([SDPBackend.MATH]):
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_mask, is_causal=False)
        h = h + F.linear(attn_out.transpose(1, 2).contiguous().view(b, n_q, d), wo_sn)

        z_m = self.mlp_norm(h, "torch").float()
        wg_sn = _spectral_norm_weight(self.w_gate.weight.float(), self._u_g)
        wu_sn = _spectral_norm_weight(self.w_up.weight.float(), self._u_u)
        wd_sn = _spectral_norm_weight(self.w_down.weight.float(), self._u_d)
        h = h + F.linear(F.silu(F.linear(z_m, wg_sn)) * F.linear(z_m, wu_sn), wd_sn)
        return h


class EnergyCritic(nn.Module):
    """`2`-Layer Spectral-Normed Critic (`4,196,480`) + Quadratic Energy Head (`65,536`)."""

    def __init__(self, cfg: Bombardier30ModelConfig) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([EnergyCriticBlock(cfg) for _ in range(cfg.n_critic_layers)])
        self.w_energy = nn.Linear(cfg.d_model, cfg.d_energy_head, bias=False)
        nn.init.normal_(self.w_energy.weight, mean=0.0, std=cfg.init_std)

    def energy(
        self,
        h: torch.Tensor,
        k_exp: torch.Tensor,
        v_exp: torch.Tensor,
        q_cos: torch.Tensor,
        q_sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Return non-negative FP32 energy `E_psi(h) = 0.5 * ||W_energy c_2(h)||_2^2` of shape `[B, N_q]`."""
        c = h.float()
        for blk in self.blocks:
            c = blk(c, k_exp, v_exp, q_cos, q_sin, attn_mask)
        proj = F.linear(c, self.w_energy.weight.float())
        return 0.5 * proj.pow(2).sum(dim=-1)


class RiemannianPreconditioner(nn.Module):
    """Riemannian Preconditioner (`66,064` params) + Tangent Bridge (`W_tangent`: `262,144` params)."""

    def __init__(self, cfg: Bombardier30ModelConfig) -> None:
        super().__init__()
        self.precond_max = float(cfg.precond_max)
        self.grad_norm_eps = float(cfg.grad_norm_eps)
        self.eps = float(cfg.rmsnorm_eps)
        self.max_eta_steps = int(cfg.max_eta_steps)

        self.w_p1 = nn.Linear(cfg.d_model, cfg.precond_bottleneck, bias=False)
        self.w_p2 = nn.Linear(cfg.precond_bottleneck, cfg.d_model, bias=True)
        self.log_eta = nn.Parameter(torch.empty(cfg.max_eta_steps))
        self.w_tangent = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.reset_parameters(cfg.init_std, cfg.precond_out_init_std, cfg.tangent_noise_std, cfg.init_eta)

    def reset_parameters(self, init_std: float, out_std: float, tangent_std: float, init_eta: float) -> None:
        nn.init.normal_(self.w_p1.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_p2.weight, mean=0.0, std=out_std)
        # softplus(0.5413248546) == 1.0 -> identity preconditioner at init!
        nn.init.constant_(self.w_p2.bias, math.log(math.e - 1.0))
        # softplus(log(exp(init_eta) - 1)) == init_eta (= 0.15)
        init_log_eta = math.log(max(1e-6, math.expm1(float(init_eta))))
        nn.init.constant_(self.log_eta, init_log_eta)
        with torch.no_grad():
            eye = torch.eye(self.w_tangent.weight.shape[0], dtype=self.w_tangent.weight.dtype)
            self.w_tangent.weight.copy_(eye + float(tangent_std) * torch.randn_like(eye))

    def step(self, h: torch.Tensor, grad_h: torch.Tensor, step_idx: int, *, grad_mode: GradMode) -> torch.Tensor:
        """Take one preconditioned Riemannian tangent step on the unit RMS sphere."""
        hf = h.float()
        gf = grad_h.float()
        if grad_mode == "random_direction":
            noise = torch.randn_like(gf)
            g_rms = gf.pow(2).mean(dim=-1, keepdim=True).sqrt()
            n_rms = noise.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            gf = noise * (g_rms / n_rms)

        precond = F.softplus(
            F.linear(F.silu(F.linear(hf, self.w_p1.weight.float())), self.w_p2.weight.float(), self.w_p2.bias.float())
        ).clamp(max=self.precond_max)
        g_step = F.linear(precond * gf, self.w_tangent.weight.float())
        # Project onto tangent plane of the unit RMS sphere: g_tan = g - mean(g * h) * h
        g_tan = g_step - (g_step * hf).mean(dim=-1, keepdim=True) * hf
        g_tan_rms = g_tan.pow(2).mean(dim=-1, keepdim=True).sqrt()
        eta = F.softplus(self.log_eta[min(int(step_idx), self.max_eta_steps - 1)].float())
        sign = 1.0 if grad_mode == "flip_sign" else -1.0
        h_next = hf + sign * eta * g_tan / (g_tan_rms + self.grad_norm_eps)
        return parameter_free_rms(h_next, self.eps)


class Bombardier30Transformer(Mantis50Transformer):
    """Bombardier-30M (`29,522,744` params) — Test-Time Contrastive Energy-Gradient Loop."""

    ARCH = BOMBARDIER30_ARCH
    prefix_cycles = 0
    uses_microbatch_aux = True
    max_forward_batch_size = 1  # Splits B=2 paired microbatches into B=1 forwards for <=12 GiB VRAM!

    def __init__(self, cfg: Bombardier30ModelConfig, kernels: KernelConfig | None = None) -> None:
        super().__init__(cfg, kernels)
        assert self.base.burrow_core is not None and self.base.burrow_core.uses_mhc
        # Replace Mantis-Turbo's CompareLanes with Bombardier-30M's Contrastive Energy-Gradient modules
        self.compare = None  # type: ignore[assignment]
        self.critic = EnergyCritic(cfg)
        self.precond = RiemannianPreconditioner(cfg)
        self.post_anchor = ConvexAnchorGate(
            cfg.d_model, cfg.anchor_bottleneck, cfg.init_sync_anchor_bias, cfg.rmsnorm_eps
        )
        self._last_microbatch_aux: torch.Tensor | None = None

    def consume_microbatch_aux_loss(self) -> torch.Tensor | None:
        loss = self._last_microbatch_aux
        self._last_microbatch_aux = None
        return loss

    def param_groups(
        self,
        weight_decay: float,
        *,
        use_muon: bool = False,
        muon_weight_decay: float = 0.05,
        core_lr_mult: float = 1.0,
    ) -> list[dict[str, Any]]:
        """Disjoint Muon/AdamW groups: Trapdoor24 donor rules + Critic/Preconditioner/Bridge in AdamW."""
        groups = self.base.param_groups(
            weight_decay,
            use_muon=use_muon,
            muon_weight_decay=muon_weight_decay,
            core_lr_mult=core_lr_mult,
        )

        critic_decay: list[nn.Parameter] = []
        adam_nodecay: list[nn.Parameter] = [
            self.precond.w_p1.weight,
            self.precond.w_p2.weight,
            self.precond.w_p2.bias,
            self.precond.log_eta,
            self.post_anchor.w_up.bias,
        ]
        for blk in self.critic.blocks:
            critic_decay.extend(
                [
                    blk.wq.weight,
                    blk.wo.weight,
                    blk.w_gate.weight,
                    blk.w_up.weight,
                    blk.w_down.weight,
                ]
            )
            adam_nodecay.extend([blk.attn_norm.weight, blk.mlp_norm.weight, blk.q_norm.weight])

        bridge_decay: list[nn.Parameter] = [
            self.critic.w_energy.weight,
            self.precond.w_tangent.weight,
            self.post_anchor.w_down.weight,
            self.post_anchor.w_up.weight,
        ]

        groups.append(
            {
                "params": critic_decay,
                "use_muon": False,
                "weight_decay": weight_decay,
                "lr_mult": float(self.cfg.critic_lr_mult),
            }
        )
        groups.append({"params": bridge_decay, "use_muon": False, "weight_decay": weight_decay, "lr_mult": 1.0})
        groups.append({"params": adam_nodecay, "use_muon": False, "weight_decay": 0.0, "lr_mult": 1.0})
        return groups

    def _run_proposal(
        self,
        input_ids: torch.Tensor,
        *,
        cache: Trapdoor24KVCache | None,
        prefix_only: bool,
        collapse_lanes: bool,
        freeze_burrow1_routing: bool,
        track_load: bool,
        valid_bool: torch.Tensor | None,
        intra_doc_mask: bool | None,
        use_flex_mask: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, int]:
        """Run Trapdoor24 front end + `R_warm = 2` proposal steps -> `(h_0_unit, h_sync, k_mem, v_mem, doc_ids, start_pos)`."""
        m = self.base
        assert m.prelude is not None and m.sync_core is not None and m.sync_anchor is not None
        assert m.latch is not None and m.burrow_core is not None and m.coda is not None

        b, t = input_ids.shape
        start_pos = 0 if cache is None else cache.seq_len
        end_pos = start_pos + t
        cos = m.rope_cos[:, :, start_pos:end_pos, :]
        sin = m.rope_sin[:, :, start_pos:end_pos, :]
        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        swiglu_b = self.kernels.backend_for("swiglu")
        sinkhorn_b = self.kernels.backend_for("trapdoor_sinkhorn")
        mhc_sc_b = self.kernels.backend_for("trapdoor_mhc_scatter_combine")
        mhc_mw_b = self.kernels.backend_for("trapdoor_mhc_mix_writeback")
        moe_dec_b = self.kernels.backend_for("trapdoor_moe_decode")

        use_intra = self.cfg.intra_doc_mask if intra_doc_mask is None else bool(intra_doc_mask)
        doc_ids: torch.Tensor | None = None
        block_mask = None
        dense_mask = None
        if cache is None and use_intra:
            doc_ids = compute_doc_ids(input_ids, eos_id=self.cfg.eos_id)
            if input_ids.is_cuda and t >= 128 and use_flex_mask:
                block_mask = self._document_mask(doc_ids)
            else:
                dense_mask = build_intra_doc_dense_mask(doc_ids)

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

        k_mem, v_mem = m.latch(h_sync, cos, sin, rmsnorm_backend=rmsnorm_b)
        if cache is not None:
            k_mem_full, v_mem_full = cache.update(cache.latch_bank_idx, k_mem, v_mem, start_pos)
            cache.seq_len = end_pos
        else:
            k_mem_full, v_mem_full = k_mem, v_mem

        if prefix_only:
            return None, None, None, None, None, start_pos

        # R_warm (= 2) fast Trapdoor24 proposal steps
        bc = m.burrow_core
        assert bc.p_lane is not None and m.coda.w_ro is not None and m.coda.b_ro is not None
        lanes = h_sync.unsqueeze(-2) + bc.p_lane.to(h_sync.dtype).view(1, 1, self.cfg.k_lanes, self.cfg.d_model)

        first_idx: torch.Tensor | None = None
        for r in range(self.cfg.r_warm):
            frz = first_idx if (freeze_burrow1_routing and r > 0) else None
            lanes, idx, _ = bc.step_mhc(
                lanes,
                h_sync,
                k_mem_full,
                v_mem_full,
                cos,
                sin,
                rmsnorm_backend=rmsnorm_b,
                swiglu_backend=swiglu_b,
                sinkhorn_backend=sinkhorn_b,
                mhc_scatter_backend=mhc_sc_b,
                mhc_mix_backend=mhc_mw_b,
                moe_decode_backend=moe_dec_b,
                block_mask=block_mask,
                dense_mask=dense_mask,
                start_pos=start_pos,
                is_cached=cache is not None,
                collapse_lanes=collapse_lanes,
                frozen_idx=frz,
                track_load=False,
            )
            if track_load:
                bc.moe.record_load(idx, valid_bool)
            if r == 0:
                first_idx = idx.detach()

        # Pool 4 lanes -> post_anchor -> Coda SwiGLU -> unit-RMS `h_0` (Post-Coda Wave-4 binding!)
        with torch.autocast(device_type=lanes.device.type, enabled=False):
            normed_l = parameter_free_rms(lanes.float(), self.cfg.rmsnorm_eps)
            ro_scores = torch.einsum("btkd,kd->btk", normed_l, m.coda.w_ro.float()) + m.coda.b_ro.float()
            w_ro = F.softmax(ro_scores, dim=-1)
            p_warm = (lanes.float() * w_ro.unsqueeze(-1)).sum(dim=-2).to(lanes.dtype)

        h_bridged, _ = self.post_anchor(p_warm, h_sync)
        x_exit = exit_boundary(
            h_bridged,
            h_sync,
            normalize=self.cfg.exit_normalize,
            alpha=self.cfg.exit_sync_alpha,
            eps=self.cfg.rmsnorm_eps,
        )
        zc = m.coda.coda_norm(x_exit, rmsnorm_b)
        swiglu_fn = get_op("swiglu", swiglu_b)  # type: ignore[arg-type]
        h_coda = x_exit + m.coda.w_down(swiglu_fn(m.coda.w_gate(zc), m.coda.w_up(zc)))
        h_0 = parameter_free_rms(h_coda.float(), self.cfg.rmsnorm_eps)  # [B, T, D] FP32 on unit RMS sphere
        return h_0, h_sync, k_mem_full, v_mem_full, doc_ids, start_pos

    def _build_critic_ctx(
        self,
        k_mem_full: torch.Tensor,
        v_mem_full: torch.Tensor,
        pos_idx: torch.Tensor,
        *,
        start_pos: int,
        doc_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Prepare FP32 `(k_exp, v_exp, q_cos, q_sin, attn_mask)` for critic queries at positions `pos_idx [B, N_q]`."""
        b, n_q = pos_idx.shape
        device = k_mem_full.device
        k_len = k_mem_full.shape[2]
        n_rep = self.cfg.n_q_heads // self.cfg.n_kv_heads
        k_exp = (k_mem_full.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_mem_full).float()
        v_exp = (v_mem_full.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_mem_full).float()

        abs_pos = start_pos + pos_idx  # [B, N_q]
        cos_tbl = self.base.rope_cos[0, 0]  # [max_len, hd//2]
        sin_tbl = self.base.rope_sin[0, 0]
        q_cos = cos_tbl[abs_pos].unsqueeze(1)  # [B, 1, N_q, hd//2]
        q_sin = sin_tbl[abs_pos].unsqueeze(1)

        if n_q == 1 and doc_ids is None and start_pos + 1 == k_len:
            return k_exp, v_exp, q_cos, q_sin, None

        kv_pos = torch.arange(k_len, device=device, dtype=torch.long)
        allow = kv_pos.view(1, 1, k_len) <= abs_pos.unsqueeze(-1)  # [B, N_q, k_len]
        if doc_ids is not None:
            q_doc = doc_ids.gather(1, pos_idx)  # [B, N_q]
            allow = allow & (doc_ids.unsqueeze(1) == q_doc.unsqueeze(-1))
        return k_exp, v_exp, q_cos, q_sin, allow.unsqueeze(1)

    def _run_energy_descent(
        self,
        h_init: torch.Tensor,
        k_exp: torch.Tensor,
        v_exp: torch.Tensor,
        q_cos: torch.Tensor,
        q_sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
        *,
        r_grad: int,
        grad_mode: GradMode,
        create_graph_steps: int,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Execute `r_grad` Riemannian preconditioned energy-gradient steps on the unit RMS sphere.

        Works cleanly during training (with truncated `create_graph=True` on final `create_graph_steps` steps)
        AND during `@torch.no_grad()` / `@torch.inference_mode()` evaluation!
        """
        is_train_grad = self.training and torch.is_grad_enabled()
        h = h_init.float()
        energies: list[torch.Tensor] = []

        if r_grad <= 0:
            return h, energies

        if is_train_grad:
            # Detach K/V context inside energy-gradient computation for clean critic shaping & lower VRAM
            km = k_exp.detach()
            vm = v_exp.detach()
            cg_start = max(0, r_grad - max(1, int(create_graph_steps)))
            for r in range(r_grad):
                use_cg = r >= cg_start
                h_req = h if use_cg else h.detach().requires_grad_(True)
                if not h_req.requires_grad:
                    h_req = h_req.requires_grad_(True)
                with torch.autocast(device_type=h.device.type, enabled=False):
                    e_vec = self.critic.energy(h_req, km, vm, q_cos, q_sin, attn_mask)
                    energies.append(e_vec if use_cg else e_vec.detach())
                    (grad_h,) = torch.autograd.grad(e_vec.sum(), h_req, create_graph=use_cg, retain_graph=use_cg)
                    h_step_in = h_req if use_cg else h
                    h = self.precond.step(h_step_in, grad_h, r, grad_mode=grad_mode)
            with torch.autocast(device_type=h.device.type, enabled=False):
                energies.append(self.critic.energy(h, km, vm, q_cos, q_sin, attn_mask))
            return h, energies

        # Inference / eval path (safe under BOTH `torch.no_grad()` AND `@torch.inference_mode()`!)
        with torch.inference_mode(False), torch.enable_grad():
            h_cur = h.detach().clone()
            km = k_exp.detach().clone() if k_exp.is_inference() else k_exp.detach()
            vm = v_exp.detach().clone() if v_exp.is_inference() else v_exp.detach()
            qc = q_cos.detach().clone() if q_cos.is_inference() else q_cos.detach()
            qs = q_sin.detach().clone() if q_sin.is_inference() else q_sin.detach()
            am = (attn_mask.detach().clone() if attn_mask.is_inference() else attn_mask.detach()) if attn_mask is not None else None
            with torch.autocast(device_type=h_cur.device.type, enabled=False):
                for r in range(r_grad):
                    h_req = h_cur.detach().requires_grad_(True)
                    e_vec = self.critic.energy(h_req, km, vm, qc, qs, am)
                    energies.append(e_vec.detach())
                    (grad_h,) = torch.autograd.grad(e_vec.sum(), h_req, create_graph=False)
                    h_cur = self.precond.step(h_req, grad_h, r, grad_mode=grad_mode).detach()
                energies.append(self.critic.energy(h_cur, km, vm, qc, qs, am).detach())
        return h_cur.detach(), energies

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        cycles: int | None = None,
        cache: Trapdoor24KVCache | None = None,
        prefix_only: bool = False,
        grad_mode: GradMode = "normal",
        collapse_lanes: bool = False,
        normalize: bool | None = None,
        alpha: float | None = None,
        return_diagnostics: bool = False,
        freeze_burrow1_routing: bool = False,
        compare_options: Any = None,
        track_load: bool = False,
        active_mask: torch.Tensor | None = None,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
        aux_targets: torch.Tensor | None = None,
        aux_roles: torch.Tensor | None = None,
        aux_domains: list[str] | None = None,
    ) -> tuple[torch.Tensor | None, None, dict[str, Any] | None]:
        """Run Bombardier-30M returning `(final_hidden, None, diagnostics)` (or `(None, None, None)` if `prefix_only`)."""
        del normalize, alpha, aux_domains
        if grad_mode not in get_args(GradMode):
            raise ValueError(f"Unknown grad_mode {grad_mode!r}")
        if compare_options is not None:
            raise ValueError(f"Bombardier30Transformer does not support compare_options={compare_options!r}")

        self._last_microbatch_aux = None
        b, t = input_ids.shape
        device = input_ids.device

        valid_bool: torch.Tensor | None = None
        diag_mask: torch.Tensor | None = None
        if active_mask is not None:
            valid_bool = active_mask.to(device=device, dtype=torch.bool)
            if valid_bool.shape != (b, t):
                raise ValueError(f"Expected active_mask shape {(b, t)}, got {tuple(valid_bool.shape)}")
            diag_mask = valid_bool if bool(valid_bool.any().item()) else None

        start_pos = 0 if cache is None else cache.seq_len
        end_pos = start_pos + t
        r_grad = self.cfg.default_eval_cycles if cycles is None else int(cycles)
        if r_grad < 0 or end_pos > self.cfg.max_seq_len or (cache is not None and end_pos > cache.max_seq_len):
            raise ValueError(f"Invalid cycles={r_grad} or end_pos={end_pos} (max_seq_len={self.cfg.max_seq_len})")
        if prefix_only and (cache is None or r_grad != 0):
            raise ValueError("prefix_only=True requires a KV cache and cycles=0")
        if cache is not None:
            self._validate_cache(cache, b, r_grad)

        h_0, h_sync, k_mem_full, v_mem_full, doc_ids, start_pos = self._run_proposal(
            input_ids,
            cache=cache,
            prefix_only=prefix_only,
            collapse_lanes=collapse_lanes,
            freeze_burrow1_routing=freeze_burrow1_routing,
            track_load=track_load,
            valid_bool=valid_bool,
            intra_doc_mask=intra_doc_mask,
            use_flex_mask=use_flex_mask,
        )
        if prefix_only or h_0 is None:
            return None, None, None
        assert h_sync is not None and k_mem_full is not None and v_mem_full is not None

        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        e_start_mean = 0.0
        e_end_mean = 0.0
        e_drop_frac = 0.0

        if r_grad == 0:
            h_refined = h_0
        else:
            # Select positions for inner energy descent:
            # - During training: cap to `n_sup_train <= 512` per row (prioritizing `role == 2` answer tokens!)
            # - During eval / cached decode: run on all `t` positions (`t=1` in cached decode, chunked if large)
            is_train_grad = self.training and torch.is_grad_enabled()
            if is_train_grad and t > self.cfg.n_sup_train:
                cap = int(self.cfg.n_sup_train)
                pos_rows: list[torch.Tensor] = []
                for bi in range(b):
                    mask_b = valid_bool[bi] if valid_bool is not None else torch.ones(t, dtype=torch.bool, device=device)
                    cand = torch.nonzero(mask_b, as_tuple=False).squeeze(-1)
                    if cand.numel() == 0:
                        cand = torch.arange(min(t, cap), device=device)
                    elif cand.numel() > cap:
                        if aux_roles is not None:
                            ans = cand[aux_roles[bi, cand] == ROLE_ANSWER]
                            oth = cand[aux_roles[bi, cand] != ROLE_ANSWER]
                            if ans.numel() >= cap:
                                cand = ans[:cap]
                            else:
                                rem = cap - ans.numel()
                                stride = max(1, oth.numel() // max(1, rem))
                                cand = torch.cat((ans, oth[::stride][:rem]), dim=0)
                        else:
                            stride = max(1, cand.numel() // cap)
                            cand = cand[::stride][:cap]
                    if cand.numel() < cap:
                        pad = torch.zeros(cap - cand.numel(), dtype=torch.long, device=device)
                        cand = torch.cat((cand, pad), dim=0)
                    pos_rows.append(cand)
                pos_idx = torch.stack(pos_rows, dim=0)  # [B, cap]
            else:
                pos_idx = torch.arange(t, device=device, dtype=torch.long).unsqueeze(0).expand(b, t)

            h_sub_0 = h_0.gather(1, pos_idx.unsqueeze(-1).expand(b, pos_idx.shape[1], self.cfg.d_model))
            k_exp, v_exp, q_cos, q_sin, attn_mask = self._build_critic_ctx(
                k_mem_full, v_mem_full, pos_idx, start_pos=start_pos, doc_ids=doc_ids
            )
            h_sub_ref, e_trace = self._run_energy_descent(
                h_sub_0,
                k_exp,
                v_exp,
                q_cos,
                q_sin,
                attn_mask,
                r_grad=r_grad,
                grad_mode=grad_mode,
                create_graph_steps=self.cfg.create_graph_steps,
            )

            if pos_idx.shape[1] == t and not (is_train_grad and t > self.cfg.n_sup_train):
                h_refined = h_sub_ref
            else:
                h_refined = h_0.clone()
                h_refined.scatter_(1, pos_idx.unsqueeze(-1).expand_as(h_sub_ref), h_sub_ref)

            # Contrastive Basin + Strict Monotone Descent auxiliary losses during training
            if is_train_grad and aux_targets is not None and (
                self.cfg.contrast_loss_coeff > 0.0 or self.cfg.monotone_loss_coeff > 0.0
            ):
                y_sub = aux_targets.gather(1, pos_idx)  # [B, N_sup]
                sup_valid = y_sub.ne(-100)
                if valid_bool is not None:
                    sup_valid = sup_valid & valid_bool.gather(1, pos_idx)
                if bool(sup_valid.any().item()):
                    with torch.autocast(device_type=device.type, enabled=False):
                        aux_total = torch.zeros((), device=device, dtype=torch.float32)
                        if self.cfg.contrast_loss_coeff > 0.0:
                            y_safe = y_sub.clamp(min=0, max=self.cfg.vocab_size - 1)
                            h_pos = parameter_free_rms(
                                self.base.tok_emb.weight[y_safe].detach().float(), self.cfg.rmsnorm_eps
                            )
                            h_neg1 = h_sub_0.detach().float()
                            h_neg2 = parameter_free_rms(
                                h_neg1 + float(self.cfg.neg_noise_std) * torch.randn_like(h_neg1),
                                self.cfg.rmsnorm_eps,
                            )
                            y_wrong = torch.roll(y_safe, shifts=1, dims=-1)
                            y_wrong = torch.where(y_wrong == y_safe, (y_safe + 1) % self.cfg.vocab_size, y_wrong)
                            h_neg3 = parameter_free_rms(
                                self.base.tok_emb.weight[y_wrong].detach().float(), self.cfg.rmsnorm_eps
                            )
                            km_d, vm_d = k_exp.detach(), v_exp.detach()
                            e_pos = self.critic.energy(h_pos, km_d, vm_d, q_cos, q_sin, attn_mask)
                            e_n1 = self.critic.energy(h_neg1, km_d, vm_d, q_cos, q_sin, attn_mask)
                            e_n2 = self.critic.energy(h_neg2, km_d, vm_d, q_cos, q_sin, attn_mask)
                            e_n3 = self.critic.energy(h_neg3, km_d, vm_d, q_cos, q_sin, attn_mask)
                            m_c = float(self.cfg.contrast_margin)
                            l_c_tok = e_pos + (
                                F.relu(m_c - e_n1 + e_pos)
                                + F.relu(m_c - e_n2 + e_pos)
                                + F.relu(m_c - e_n3 + e_pos)
                            ) / 3.0
                            aux_total = aux_total + float(self.cfg.contrast_loss_coeff) * l_c_tok[sup_valid].mean()

                        if self.cfg.monotone_loss_coeff > 0.0 and len(e_trace) >= 2:
                            m_m = float(self.cfg.monotone_margin)
                            mono_terms = [
                                F.relu(e_trace[ri] - e_trace[ri - 1] + m_m)[sup_valid].mean()
                                for ri in range(1, len(e_trace))
                            ]
                            aux_total = aux_total + float(self.cfg.monotone_loss_coeff) * (
                                sum(mono_terms) / float(len(mono_terms))
                            )
                        self._last_microbatch_aux = aux_total

            if return_diagnostics and len(e_trace) >= 2:
                with torch.no_grad():
                    e0_d = e_trace[0].detach().float()
                    ef_d = e_trace[-1].detach().float()
                    if diag_mask is not None and e0_d.shape == diag_mask.shape:
                        e0_d = e0_d[diag_mask]
                        ef_d = ef_d[diag_mask]
                    e_start_mean = float(e0_d.mean().item())
                    e_end_mean = float(ef_d.mean().item())
                    e_drop_frac = float((ef_d < e0_d).float().mean().item())

        h_out = self.base.final_norm(h_refined.to(h_sync.dtype), rmsnorm_b)

        diag: dict[str, Any] | None = None
        if return_diagnostics:
            with torch.no_grad():
                hs_f = h_sync.detach().float()
                hr_f = h_refined.detach().float()
                h0_f = h_0.detach().float()
                if diag_mask is not None:
                    hs_act = hs_f[diag_mask]
                    hr_act = hr_f[diag_mask]
                    h0_act = h0_f[diag_mask]
                else:
                    hs_act = hs_f.reshape(-1, self.cfg.d_model)
                    hr_act = hr_f.reshape(-1, self.cfg.d_model)
                    h0_act = h0_f.reshape(-1, self.cfg.d_model)
                delta_rms = (hr_act - h0_act).pow(2).mean().sqrt()
                diag = {
                    "r_warm": self.cfg.r_warm,
                    "cycles": r_grad,
                    "grad_mode": grad_mode,
                    "energy_start_mean": e_start_mean,
                    "energy_end_mean": e_end_mean,
                    "energy_drop_frac": e_drop_frac,
                    "burrow_last_rel_delta": float(delta_rms.item()),
                    "h_sync_rms": float(hs_act.pow(2).mean().sqrt().item()),
                }

        return h_out, None, diag

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        cycles: int | None = None,
        cache: Trapdoor24KVCache | None = None,
        prefix_only: bool = False,
        grad_mode: GradMode = "normal",
        collapse_lanes: bool = False,
        normalize: bool | None = None,
        alpha: float | None = None,
        return_diagnostics: bool = False,
        freeze_burrow1_routing: bool = False,
        compare_options: Any = None,
        track_load: bool = False,
        active_mask: torch.Tensor | None = None,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
        aux_targets: torch.Tensor | None = None,
        aux_roles: torch.Tensor | None = None,
        aux_domains: list[str] | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any] | None]:
        """Forward pass returning `(logits, loss_or_None, diagnostics)`."""
        standalone_aux = self.training and torch.is_grad_enabled() and targets is not None and aux_targets is None
        eff_aux_targets = targets if standalone_aux else aux_targets
        h_out, _, diag = self.forward_hidden(
            input_ids,
            cycles=cycles,
            cache=cache,
            prefix_only=prefix_only,
            grad_mode=grad_mode,
            collapse_lanes=collapse_lanes,
            normalize=normalize,
            alpha=alpha,
            return_diagnostics=return_diagnostics,
            freeze_burrow1_routing=freeze_burrow1_routing,
            compare_options=compare_options,
            track_load=track_load,
            active_mask=active_mask,
            intra_doc_mask=intra_doc_mask,
            use_flex_mask=use_flex_mask,
            aux_targets=eff_aux_targets,
            aux_roles=aux_roles,
            aux_domains=aux_domains,
        )
        if prefix_only or h_out is None:
            return None, None, diag

        logits = F.linear(h_out, self.tok_emb.weight)
        loss: torch.Tensor | None = None
        if targets is not None:
            ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
            if standalone_aux:
                aux = self.consume_microbatch_aux_loss()
                loss = ce + (aux if aux is not None else 0.0)
            else:
                loss = ce
        return logits, loss, diag

    @torch.no_grad()
    def predict_best_of_k(
        self,
        input_ids: torch.Tensor,
        *,
        k_restarts: int = 4,
        jitter_std: float = 0.15,
        cycles: int | None = None,
        grad_mode: GradMode = "normal",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Test-time Best-of-`K` latent restarts on the final position, selecting `argmin_k E_psi(h_R^{(k)}, ctx)`.

        Returns `(best_logits [B, V], all_final_energies [B, K])` with zero external verifier!
        """
        b, t = input_ids.shape
        device = input_ids.device
        r_grad = self.cfg.default_eval_cycles if cycles is None else int(cycles)
        k_n = max(1, int(k_restarts))

        h_0, h_sync, k_mem, v_mem, doc_ids, start_pos = self._run_proposal(
            input_ids,
            cache=None,
            prefix_only=False,
            collapse_lanes=False,
            freeze_burrow1_routing=False,
            track_load=False,
            valid_bool=None,
            intra_doc_mask=False,
            use_flex_mask=False,
        )
        assert h_0 is not None and h_sync is not None and k_mem is not None and v_mem is not None

        last_pos = torch.full((b, 1), t - 1, dtype=torch.long, device=device)
        k_exp, v_exp, q_cos, q_sin, attn_mask = self._build_critic_ctx(
            k_mem, v_mem, last_pos, start_pos=start_pos, doc_ids=doc_ids
        )
        h_last_0 = h_0[:, -1:, :]  # [B, 1, D]

        # Build K seeds per batch item: seed 0 is clean h_0, seeds 1..K-1 are jittered on unit RMS sphere
        seeds = [h_last_0]
        for _ in range(k_n - 1):
            seeds.append(parameter_free_rms(h_last_0 + float(jitter_std) * torch.randn_like(h_last_0), self.cfg.rmsnorm_eps))
        h_k = torch.cat(seeds, dim=1)  # [B, K, D]

        q_cos_k = q_cos.expand(b, 1, k_n, -1)
        q_sin_k = q_sin.expand(b, 1, k_n, -1)
        am_k = attn_mask.expand(b, 1, k_n, -1) if attn_mask is not None else None

        h_ref_k, e_trace = self._run_energy_descent(
            h_k,
            k_exp,
            v_exp,
            q_cos_k,
            q_sin_k,
            am_k,
            r_grad=r_grad,
            grad_mode=grad_mode,
            create_graph_steps=1,
        )
        if e_trace:
            e_final = e_trace[-1]  # [B, K]
        else:
            with torch.inference_mode(False):
                e_final = self.critic.energy(h_ref_k.detach().clone(), k_exp.detach().clone(), v_exp.detach().clone(), q_cos_k.detach().clone(), q_sin_k.detach().clone(), am_k.detach().clone() if am_k is not None else None).detach()

        best_idx = e_final.argmin(dim=-1)  # [B]
        h_best = h_ref_k[torch.arange(b, device=device), best_idx]  # [B, D]
        h_out = self.base.final_norm(h_best.to(h_sync.dtype), self.kernels.backend_for("rmsnorm"))
        return F.linear(h_out, self.tok_emb.weight), e_final

    @torch.no_grad()
    def generate_asymmetric(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        cycles_answer: int | None = None,
        eos_id: int | None = None,
        grad_mode: GradMode = "normal",
        compare_options: Any = None,
    ) -> torch.Tensor:
        """Exact `R=0` prompt prefill (`12.00 MiB` KV) + `R_warm=2` proposal + `R_grad` Riemannian descent decode."""
        if grad_mode not in get_args(GradMode):
            raise ValueError(f"Unknown grad_mode {grad_mode!r}")
        if compare_options is not None:
            raise ValueError(f"Bombardier30Transformer does not support compare_options={compare_options!r}")
        if max_new_tokens <= 0:
            return torch.empty((prompt_ids.shape[0], 0), dtype=torch.long, device=prompt_ids.device)

        b, p_len = prompt_ids.shape
        device = prompt_ids.device
        r_ans = self.cfg.default_eval_cycles if cycles_answer is None else int(cycles_answer)
        max_len = min(self.cfg.max_seq_len, p_len + max_new_tokens)
        cache_dtype = (
            torch.get_autocast_dtype("cuda")
            if (device.type == "cuda" and torch.is_autocast_enabled("cuda"))
            else self.tok_emb.weight.dtype
        )
        cache = self.make_cache(batch_size=b, max_seq_len=max_len, dtype=cache_dtype, device=device)

        if p_len > 1:
            self.forward(prompt_ids[:, :-1], cycles=0, cache=cache, prefix_only=True, intra_doc_mask=False)
        logits, _, _ = self.forward(
            prompt_ids[:, -1:], cycles=r_ans, cache=cache, grad_mode=grad_mode, intra_doc_mask=False
        )
        assert logits is not None
        next_tok = logits[:, -1].argmax(dim=-1, keepdim=True)
        out_tokens = [next_tok]
        finished = torch.zeros(b, dtype=torch.bool, device=device)
        if eos_id is not None:
            finished |= next_tok.squeeze(-1) == eos_id

        for _ in range(max_new_tokens - 1):
            if bool(finished.all().item()) or cache.seq_len >= max_len:
                break
            step_logits, _, _ = self.forward(
                next_tok, cycles=r_ans, cache=cache, grad_mode=grad_mode, intra_doc_mask=False
            )
            assert step_logits is not None
            next_tok = step_logits[:, -1].argmax(dim=-1, keepdim=True)
            out_tokens.append(next_tok)
            if eos_id is not None:
                finished |= next_tok.squeeze(-1) == eos_id

        return torch.cat(out_tokens, dim=1)

    @torch.no_grad()
    def routing_diagnostics(
        self,
        input_ids: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        *,
        cycles: int | None = None,
    ) -> dict[str, float]:
        """Measure critic energy descent (`energy_start_mean`, `energy_end_mean`, `energy_drop_frac`) & MoE health."""
        r = self.cfg.default_eval_cycles if cycles is None else int(cycles)
        was_training = self.training
        self.eval()
        self.reset_load_stats()
        try:
            _, _, diag = self.forward_hidden(
                input_ids,
                cycles=r,
                return_diagnostics=True,
                track_load=True,
                active_mask=active_mask,
                use_flex_mask=False,
            )
            load = self.update_load_balance_biases(0.0)
        finally:
            self.train(was_training)
        assert diag is not None
        return {
            "cycles": float(r),
            "energy_start_mean": float(diag["energy_start_mean"]),
            "energy_end_mean": float(diag["energy_end_mean"]),
            "energy_drop_frac": float(diag["energy_drop_frac"]),
            "burrow_last_rel_delta": float(diag["burrow_last_rel_delta"]),
            "h_sync_rms": float(diag["h_sync_rms"]),
            **{k: float(v) for k, v in load.items()},
        }
