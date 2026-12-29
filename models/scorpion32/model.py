"""Scorpion-32M (`32,191,977` params) — Adversarial Thesis-Antithesis ("Devil's Advocate") Loop.

Architecture:
  - Front End: Trapdoor-24M donor (`Prelude(1,024)` + shared `Sync(1,024) x 4` + `SyncAnchor` + `MemoryLatch`,
    fixed `12.0 MiB` BF16 KV cache @ `B=1, T=2,048`).
  - Per-Cycle Adversarial Loop:
      1. Thesis (`h+`): Trapdoor-24M 4-lane Sinkhorn `mHC` + Latch Cross-Attention + `32+1` top-2 Micro-MoE.
      2. Orthogonal Belief Projection: extracts provisional top-1 belief direction `v_belief` from tied
         vocabulary embeddings (under `no_grad`) and projects it OUT of `u_pos` (`u_orth = u_pos - Proj(u_pos)`).
      3. Skeptic (`h-`): dedicated Latch Cross-Attention querying from `u_orth` + `16`-expert (`0` shared,
         `top_k=1`, `d_expert=256`) Micro-MoE to retrieve disconfirming evidence.
      4. Referee Reconciliation Gate: computes `g_thesis = sigmoid(W_ref_up(z_ref) + b_ref)` and
         `conflict_logit = W_conf(z_ref) + b_conf`, merging `u_merged = g_thesis * u_pos + (1 - g_thesis) * u_neg`
         and writing `u_merged - u_m` back through `mHC` (`skeptic_mode="off"` recovers exact Trapdoor-24M!).
  - Mandatory Pretraining Auxiliary Hooks:
      * Conflict Detection BCE on all `role == 2` (`ROLE_ANSWER`) tokens (`target = 1[top1_ids != y_gold]`),
        preventing dead `W_conf` weights.
      * Counterfactual Twin Edit-Span Discovery Loss restricted strictly to answer query rows on twin domains
        (`prontoqa`, `lua_exec_pairs`, `reading_twins`), maximizing `Attn_neg` mass on edited prompt tokens.
  - Exit: Weighted 4-lane readout -> `RMS(pool) + 0.1 * RMS(h_sync)` -> Coda SwiGLU (1,280) -> Final norm.
"""

from __future__ import annotations

from contextlib import ExitStack
from typing import Any, Literal, get_args

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import models.trapdoor24.kernels  # noqa: F401
from models.mantis50.model import Mantis50Transformer
from models.mantis_turbo.model import _switch_rate, exit_boundary
from models.scorpion32.config import SCORPION32_ARCH, Scorpion32ModelConfig
from models.trapdoor24.model import (
    PerHeadRMSNorm,
    RMSNorm,
    RoutedExpertBank,
    Trapdoor24KVCache,
    _cached_causal_sdpa,
    apply_partial_rope_single,
    intra_doc_sdpa,
    parameter_free_rms,
)
from shared.blocks import build_intra_doc_dense_mask, compute_doc_ids
from shared.data import ROLE_ANSWER, ROLE_PROMPT
from shared.kernels.registry import KernelConfig, get_op

SkepticMode = Literal["normal", "off", "echo_chamber", "always_veto"]
TWIN_DOMAINS = frozenset({"prontoqa", "lua_exec_pairs", "reading_twins"})


class SkepticBranch(nn.Module):
    """Antithesis / Skeptic branch: Latch Cross-Attention on orthogonalized state + 16-expert top-1 MoE."""

    def __init__(self, cfg: Scorpion32ModelConfig) -> None:
        super().__init__()
        self.d_model = int(cfg.d_model)
        self.n_q_heads = int(cfg.n_q_heads)
        self.n_kv_heads = int(cfg.n_kv_heads)
        self.head_dim = int(cfg.head_dim)
        self.rotary_dim = int(cfg.rotary_dim)
        self.eps = float(cfg.rmsnorm_eps)

        self.attn_norm = RMSNorm(self.d_model, eps=self.eps)
        self.wq = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wo = nn.Linear(self.d_model, self.d_model, bias=False)
        self.q_norm = PerHeadRMSNorm(self.head_dim, eps=self.eps)

        self.mlp_norm = RMSNorm(self.d_model, eps=self.eps)
        self.moe = RoutedExpertBank(cfg.to_skeptic_moe_config())

        self.reset_parameters(cfg.init_std, cfg.residual_init_std)

    def reset_parameters(self, init_std: float, resid_std: float) -> None:
        nn.init.ones_(self.attn_norm.weight)
        nn.init.ones_(self.q_norm.weight)
        nn.init.ones_(self.mlp_norm.weight)
        nn.init.normal_(self.wq.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.wo.weight, mean=0.0, std=resid_std)

    def forward(
        self,
        u_orth: torch.Tensor,
        h_sync: torch.Tensor,
        k_mem: torch.Tensor,
        v_mem: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        rmsnorm_backend: str,
        swiglu_backend: str,
        block_mask: Any,
        dense_mask: torch.Tensor | None,
        is_cached: bool,
        start_pos: int,
        frozen_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(u_neg [B,T,D], idx_neg [B,T,top_k], q_neg [B,H,T,head_dim])`."""
        b, t, _ = u_orth.shape
        z_a = self.attn_norm(u_orth, rmsnorm_backend)
        q = self.wq(z_a).view(b, t, self.n_q_heads, self.head_dim).transpose(1, 2)
        q = apply_partial_rope_single(self.q_norm(q), cos, sin, self.rotary_dim)

        if is_cached:
            attn_out = _cached_causal_sdpa(q, k_mem, v_mem, start_pos, dense_mask=dense_mask)
        else:
            attn_out = intra_doc_sdpa(q, k_mem, v_mem, block_mask=block_mask, dense_mask=dense_mask, is_causal=True)

        d_attn = self.wo(attn_out.transpose(1, 2).contiguous().view(b, t, self.n_q_heads * self.head_dim))
        e_neg = u_orth + d_attn

        z_m = self.mlp_norm(e_neg, rmsnorm_backend)
        delta_moe = parameter_free_rms(e_neg - h_sync, self.eps)
        router_logits = self.moe.router(torch.cat((z_m, delta_moe), dim=-1)).float()
        idx_neg = frozen_idx
        if idx_neg is None:
            idx_neg = torch.topk(router_logits + self.moe.load_balance_bias, k=self.moe.top_k, dim=-1).indices
        if self.moe.top_k == 1:
            # Top-1 Switch gating: full softmax over all E experts before gather (softmax over length-1 is constant 1.0 -> 0 grad!)
            w_neg = F.softmax(router_logits, dim=-1).gather(-1, idx_neg)
        else:
            w_neg = F.softmax(router_logits.gather(-1, idx_neg), dim=-1)
        d_moe = self.moe._dispatch_routed(
            z_m.reshape(b * t, self.d_model),
            idx_neg.reshape(b * t, self.moe.top_k),
            w_neg.reshape(b * t, self.moe.top_k),
            swiglu_backend,
        ).view(b, t, self.d_model)
        u_neg = e_neg + d_moe
        return u_neg, idx_neg, q


class RefereeReconciliationGate(nn.Module):
    """Reconciles Thesis `u_pos` and Skeptic `u_neg` and emits `conflict_logit` for twin/answer supervision."""

    def __init__(self, cfg: Scorpion32ModelConfig) -> None:
        super().__init__()
        self.d_model = int(cfg.d_model)
        self.hidden = int(cfg.referee_hidden)
        self.eps = float(cfg.rmsnorm_eps)
        self.init_referee_bias = float(cfg.init_referee_bias)

        self.w_ref_down = nn.Linear(3 * self.d_model, self.hidden, bias=False)
        self.w_ref_up = nn.Linear(self.hidden, self.d_model, bias=True)
        self.w_conf = nn.Linear(self.hidden, 1, bias=True)

        self.reset_parameters(cfg.init_std)

    def reset_parameters(self, init_std: float) -> None:
        nn.init.normal_(self.w_ref_down.weight, mean=0.0, std=init_std)
        # Small non-zero init preserves Thesis prior (b_ref = +1.0 -> sigmoid ~ 0.73) with step-0 grad to w_ref_down
        nn.init.normal_(self.w_ref_up.weight, mean=0.0, std=0.005)
        nn.init.constant_(self.w_ref_up.bias, self.init_referee_bias)
        nn.init.normal_(self.w_conf.weight, mean=0.0, std=init_std)
        nn.init.zeros_(self.w_conf.bias)

    def forward(
        self,
        u_pos: torch.Tensor,
        u_neg: torch.Tensor,
        *,
        skeptic_mode: SkepticMode,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(u_merged [B,T,D], g_thesis [B,T,D] FP32, conflict_logit [B,T] FP32)`."""
        with torch.autocast(device_type=u_pos.device.type, enabled=False):
            up_f = u_pos.float()
            un_f = u_neg.float()
            ref_in = torch.cat(
                (
                    parameter_free_rms(up_f, self.eps),
                    parameter_free_rms(un_f, self.eps),
                    parameter_free_rms(up_f - un_f, self.eps),
                ),
                dim=-1,
            ).to(u_pos.dtype)

        z_ref = F.silu(self.w_ref_down(ref_in))
        gate_raw = self.w_ref_up(z_ref)
        conf_raw = self.w_conf(z_ref).squeeze(-1)

        with torch.autocast(device_type=u_pos.device.type, enabled=False):
            conflict_logit = conf_raw.float()
            if skeptic_mode == "always_veto":
                g_thesis = torch.full_like(up_f, 0.5)
            else:
                g_thesis = torch.sigmoid(gate_raw.float())
            u_merged = (g_thesis * up_f + (1.0 - g_thesis) * un_f).to(u_pos.dtype)
        return u_merged, g_thesis, conflict_logit


def _twin_edit_span_loss(
    q_neg: torch.Tensor,
    k_mem: torch.Tensor,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    roles: torch.Tensor,
    domains: list[str],
    doc_ids: torch.Tensor | None,
    valid_mask: torch.Tensor | None,
) -> torch.Tensor | None:
    """Answer-query-only `Attn_neg` edit-span discovery loss on lockstep counterfactual twin pairs `(2p, 2p+1)`.

    Restricts manual attention computation strictly to `ROLE_ANSWER` rows on twin domains where the
    twin answer flipped (`targets[a] != targets[b]`) and same-document edited prompt tokens exist.
    """
    b, h_q, t, hd = q_neg.shape
    h_kv = k_mem.shape[1]
    if b < 2 or len(domains) != b:
        return None
    n_rep = h_q // h_kv
    scale = hd ** -0.5

    losses: list[torch.Tensor] = []
    with torch.autocast(device_type=q_neg.device.type, enabled=False):
        k_exp = (
            k_mem.float().repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_mem.float()
        )  # [B, H_q, T, hd]
        pos_idx = torch.arange(t, device=q_neg.device)

        for p in range(b // 2):
            ia, ib = 2 * p, 2 * p + 1
            if domains[ia] != domains[ib] or domains[ia] not in TWIN_DOMAINS:
                continue
            diff_tok = input_ids[ia] != input_ids[ib]  # [T]
            if not bool(diff_tok.any().item()):
                continue

            ans_a = roles[ia] == ROLE_ANSWER
            ans_b = roles[ib] == ROLE_ANSWER
            if valid_mask is not None:
                ans_a = ans_a & valid_mask[ia]
                ans_b = ans_b & valid_mask[ib]
            flipped = targets[ia] != targets[ib]

            for row_i, ans_row in ((ia, ans_a & flipped), (ib, ans_b & flipped)):
                q_pos = ans_row.nonzero(as_tuple=False).flatten()
                if q_pos.numel() == 0:
                    continue
                prompt_edit = diff_tok & (roles[row_i] == ROLE_PROMPT)  # [T]
                if not bool(prompt_edit.any().item()):
                    continue

                # Restrict attention matrix strictly to `[H_q, N_ans, T]`
                q_sel = q_neg[row_i, :, q_pos, :].float()  # [H_q, N_ans, hd]
                k_row = k_exp[row_i]  # [H_q, T, hd]
                scores = torch.matmul(q_sel, k_row.transpose(-2, -1)) * scale  # [H_q, N_ans, T]

                # Causal + intra-doc mask `[N_ans, T]`
                allowed = pos_idx.unsqueeze(0) <= q_pos.unsqueeze(1)
                if doc_ids is not None:
                    d_row = doc_ids[row_i]
                    allowed = allowed & (d_row.unsqueeze(0) == d_row[q_pos].unsqueeze(1))

                edit_mask = allowed & prompt_edit.unsqueeze(0)  # [N_ans, T]
                has_edit = edit_mask.any(dim=-1)  # [N_ans]
                if not bool(has_edit.any().item()):
                    continue

                scores = scores[:, has_edit, :].masked_fill(~allowed[has_edit].unsqueeze(0), float("-inf"))
                probs = F.softmax(scores, dim=-1)  # [H_q, N_hit, T]
                mass_edit = (probs * edit_mask[has_edit].unsqueeze(0).float()).sum(dim=-1)  # [H_q, N_hit]
                losses.append(-torch.log(mass_edit.clamp_min(1e-6)).mean())

    if not losses:
        return None
    return torch.stack(losses).mean()


class Scorpion32Transformer(Mantis50Transformer):
    """Scorpion-32M (`32,191,977` params) — Adversarial Thesis-Antithesis ("Devil's Advocate") Loop."""

    ARCH = SCORPION32_ARCH
    prefix_cycles = 0
    uses_microbatch_aux = True

    def __init__(self, cfg: Scorpion32ModelConfig, kernels: KernelConfig | None = None) -> None:
        super().__init__(cfg, kernels)
        assert self.base.burrow_core is not None and self.base.burrow_core.uses_mhc
        # Replace Mantis-Turbo's CompareLanes with Scorpion-32M's Skeptic Branch & Referee Gate
        self.compare = None  # type: ignore[assignment]
        self.skeptic = SkepticBranch(cfg)
        self.referee = RefereeReconciliationGate(cfg)
        self._last_microbatch_aux: torch.Tensor | None = None

    def consume_microbatch_aux_loss(self) -> torch.Tensor | None:
        """Pop the differentiable auxiliary loss (conflict BCE + twin edit-span loss) from the latest forward."""
        loss = self._last_microbatch_aux
        self._last_microbatch_aux = None
        return loss

    def reset_load_stats(self) -> None:
        super().reset_load_stats()
        self.skeptic.moe.reset_load_stats()

    def update_load_balance_biases(self, eta: float, *, zero_center: bool = False) -> dict[str, float]:
        stats = super().update_load_balance_biases(eta, zero_center=zero_center)
        sk_stats = self.skeptic.moe.update_load_balance_bias(eta, zero_center=zero_center)
        for k, v in sk_stats.items():
            stats[f"skeptic_{k}"] = v
        return stats

    def _moe_weight_cache(self, device: torch.device, *, n_tokens: int, cycles: int):
        assert self.base.burrow_core is not None
        stack = ExitStack()
        if cycles <= 0 or n_tokens <= 1 or not (device.type == "cuda" and hasattr(F, "grouped_mm")):
            return stack
        mm_dtype = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else next(self.parameters()).dtype
        )
        stack.enter_context(self.base.burrow_core.moe.grouped_weight_cache(mm_dtype, fuse_gate_up=True))
        stack.enter_context(self.skeptic.moe.grouped_weight_cache(mm_dtype, fuse_gate_up=True))
        return stack

    def param_groups(
        self,
        weight_decay: float,
        *,
        use_muon: bool = False,
        muon_weight_decay: float = 0.05,
        core_lr_mult: float = 1.0,
    ) -> list[dict[str, Any]]:
        """Disjoint Muon/AdamW groups: Trapdoor24 + Skeptic Attn/MoE -> Muon; Skeptic router + Referee -> AdamW."""
        groups = self.base.param_groups(
            weight_decay,
            use_muon=use_muon,
            muon_weight_decay=muon_weight_decay,
            core_lr_mult=core_lr_mult,
        )

        sk = self.skeptic
        rf = self.referee
        muon_core: list[nn.Parameter] = [
            sk.wq.weight,
            sk.wo.weight,
            sk.moe.w_gate,
            sk.moe.w_up,
            sk.moe.w_down,
        ]
        adam_decay: list[nn.Parameter] = [
            sk.moe.router.weight,
            rf.w_ref_down.weight,
            rf.w_ref_up.weight,
            rf.w_conf.weight,
        ]
        adam_nodecay: list[nn.Parameter] = [
            sk.attn_norm.weight,
            sk.q_norm.weight,
            sk.mlp_norm.weight,
            rf.w_ref_up.bias,
            rf.w_conf.bias,
        ]

        if use_muon:
            groups.append(
                {"params": muon_core, "use_muon": True, "weight_decay": muon_weight_decay, "lr_mult": core_lr_mult}
            )
        else:
            adam_decay.extend(muon_core)
        groups.append({"params": adam_decay, "use_muon": False, "weight_decay": weight_decay, "lr_mult": 1.0})
        groups.append({"params": adam_nodecay, "use_muon": False, "weight_decay": 0.0, "lr_mult": 1.0})
        return groups

    def _adversarial_step(
        self,
        lanes: torch.Tensor,
        h_sync: torch.Tensor,
        k_mem: torch.Tensor,
        v_mem: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        skeptic_mode: SkepticMode,
        rmsnorm_backend: str,
        swiglu_backend: str,
        sinkhorn_backend: str,
        mhc_scatter_backend: str,
        mhc_mix_backend: str,
        moe_decode_backend: str,
        block_mask: Any,
        dense_mask: torch.Tensor | None,
        is_cached: bool,
        start_pos: int,
        collapse_lanes: bool,
        frozen_pos: torch.Tensor | None,
        frozen_neg: torch.Tensor | None,
        input_ids: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        aux_targets: torch.Tensor | None = None,
        aux_roles: torch.Tensor | None = None,
        aux_domains: list[str] | None = None,
        valid_mask: torch.Tensor | None = None,
        compute_aux: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Execute one Thesis -> Orthogonal Projection -> Skeptic -> Referee cycle.

        Returns `(lanes_next, idx_pos, idx_neg, g_thesis, conflict_logit, aux_loss_scalar)`.
        """
        bc = self.base.burrow_core
        assert bc is not None and bc.mhc is not None

        # 1. Thesis Branch (exact Trapdoor-24M Fetch + 32+1 top-2 Micro-MoE)
        m_mat, alpha_a, beta_a, alpha_m, beta_m, gamma = bc.mhc(
            lanes, h_sync, collapse_lanes=collapse_lanes, sinkhorn_backend=sinkhorn_backend
        )
        u_a = (lanes.float() * alpha_a.unsqueeze(-1)).sum(dim=-2).to(lanes.dtype)
        d_attn_pos = bc._cross_attn(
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
        lanes_mid, u_m = sc_fn(lanes, d_attn_pos, beta_a, alpha_m)
        z_m = bc.mlp_norm(u_m, rmsnorm_backend)
        d_moe_pos, idx_pos = bc.moe(
            z_m,
            u_m - h_sync,
            swiglu_backend=swiglu_backend,
            moe_decode_backend=moe_decode_backend,
            frozen_idx=frozen_pos,
            track_load=False,
        )
        u_pos = u_m + d_moe_pos
        zero_aux = torch.zeros((), dtype=torch.float32, device=lanes.device)

        mw_fn = get_op("trapdoor_mhc_mix_writeback", mhc_mix_backend)  # type: ignore[arg-type]
        if skeptic_mode == "off":
            lanes_next = mw_fn(lanes_mid, m_mat, h_sync, d_moe_pos, gamma, beta_m)
            g_one = torch.ones_like(u_pos, dtype=torch.float32)
            conf_zero = torch.zeros(u_pos.shape[:2], dtype=torch.float32, device=lanes.device)
            return lanes_next, idx_pos, None, g_one, conf_zero, zero_aux

        # 2. Extract provisional top-1 belief direction WITHOUT full softmax graph
        with torch.no_grad():
            h_probe = self.base.final_norm(u_pos, rmsnorm_backend)
            top1_ids = F.linear(h_probe, self.tok_emb.weight).argmax(dim=-1)  # [B, T]
            v_belief = F.normalize(self.tok_emb.weight[top1_ids].float(), dim=-1, eps=1e-6)  # [B, T, D] FP32

        with torch.autocast(device_type=lanes.device.type, enabled=False):
            up_f = u_pos.float()
            proj = (up_f * v_belief).sum(dim=-1, keepdim=True) * v_belief
            if skeptic_mode == "echo_chamber":
                # Kill-switch: feed ONLY the confirming belief projection into the Skeptic
                u_orth = proj.to(u_pos.dtype)
            else:
                # Project top-1 belief direction OUT so Skeptic searches for disconfirming evidence
                u_orth = (up_f - proj).to(u_pos.dtype)

        # 3. Skeptic Branch (Latch Cross-Attention from orthogonalized subspace + 16-expert top-1 MoE)
        u_neg, idx_neg, q_neg = self.skeptic(
            u_orth,
            h_sync,
            k_mem,
            v_mem,
            cos,
            sin,
            rmsnorm_backend=rmsnorm_backend,
            swiglu_backend=swiglu_backend,
            block_mask=block_mask,
            dense_mask=dense_mask,
            is_cached=is_cached,
            start_pos=start_pos,
            frozen_idx=frozen_neg,
        )

        # 4. Referee Reconciliation Gate -> write reconciled delta `u_merged - u_m` via mHC
        u_merged, g_thesis, conflict_logit = self.referee(u_pos, u_neg, skeptic_mode=skeptic_mode)
        d_write = u_merged - u_m
        lanes_next = mw_fn(lanes_mid, m_mat, h_sync, d_write, gamma, beta_m)

        # 5. Mandatory pretraining auxiliary losses (Conflict BCE on role == 2 + Twin Edit-Span Discovery)
        aux_loss = zero_aux
        if compute_aux and aux_targets is not None:
            if self.cfg.conflict_loss_coeff > 0.0:
                if aux_roles is not None:
                    conf_mask = aux_roles == ROLE_ANSWER
                    if valid_mask is not None:
                        conf_mask = conf_mask & valid_mask
                else:
                    conf_mask = (
                        valid_mask
                        if valid_mask is not None
                        else torch.ones_like(aux_targets, dtype=torch.bool)
                    )
                if bool(conf_mask.any().item()):
                    with torch.autocast(device_type=lanes.device.type, enabled=False):
                        conf_tgt = (top1_ids != aux_targets).float()
                        conf_bce = F.binary_cross_entropy_with_logits(
                            conflict_logit[conf_mask], conf_tgt[conf_mask]
                        )
                    aux_loss = aux_loss + float(self.cfg.conflict_loss_coeff) * conf_bce

            if (
                self.cfg.edit_span_loss_coeff > 0.0
                and input_ids is not None
                and aux_roles is not None
                and aux_domains is not None
                and not is_cached
            ):
                edit_loss = _twin_edit_span_loss(
                    q_neg,
                    k_mem,
                    input_ids,
                    aux_targets,
                    aux_roles,
                    aux_domains,
                    doc_ids,
                    valid_mask,
                )
                if edit_loss is not None:
                    aux_loss = aux_loss + float(self.cfg.edit_span_loss_coeff) * edit_loss

        return lanes_next, idx_pos, idx_neg, g_thesis, conflict_logit, aux_loss

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        cycles: int | None = None,
        cache: Trapdoor24KVCache | None = None,
        prefix_only: bool = False,
        skeptic_mode: SkepticMode = "normal",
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
        """Forward pass returning `(final_hidden, None, diagnostics)` (or `(None, None, None)` if `prefix_only`)."""
        if skeptic_mode not in get_args(SkepticMode):
            raise ValueError(f"Unknown skeptic_mode {skeptic_mode!r}")
        if compare_options is not None:
            raise ValueError(f"Scorpion32Transformer does not support compare_options={compare_options!r}")

        self._last_microbatch_aux = None
        b, t = input_ids.shape
        diag_mask: torch.Tensor | None = None
        valid_bool: torch.Tensor | None = None
        if active_mask is not None:
            valid_bool = active_mask.to(device=input_ids.device, dtype=torch.bool)
            if valid_bool.shape != (b, t):
                raise ValueError(f"Expected active_mask shape {(b, t)}, got {tuple(valid_bool.shape)}")
            diag_mask = valid_bool if bool(valid_bool.any().item()) else None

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
        sinkhorn_b = self.kernels.backend_for("trapdoor_sinkhorn")
        mhc_sc_b = self.kernels.backend_for("trapdoor_mhc_scatter_combine")
        mhc_mw_b = self.kernels.backend_for("trapdoor_mhc_mix_writeback")
        moe_dec_b = self.kernels.backend_for("trapdoor_moe_decode")
        bc = m.burrow_core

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

        # 1. Prelude + 2. Shared Sync x 4 + SyncAnchor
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

        # 3. Causal Memory Latch (fixed 12.0 MiB BF16 KV @ B=1, T=2048)
        k_mem, v_mem = m.latch(h_sync, cos, sin, rmsnorm_backend=rmsnorm_b)
        if cache is not None:
            k_mem_full, v_mem_full = cache.update(cache.latch_bank_idx, k_mem, v_mem, start_pos)
            cache.seq_len = end_pos
        else:
            k_mem_full, v_mem_full = k_mem, v_mem

        if prefix_only:
            return None, None, None

        # 4. Initialize 4 lanes and execute `c_req` adversarial Thesis-Skeptic-Referee cycles
        lanes = h_sync.unsqueeze(-2) + bc.p_lane.to(h_sync.dtype).view(1, 1, self.cfg.k_lanes, self.cfg.d_model)
        compute_aux = (
            self.training
            and torch.is_grad_enabled()
            and aux_targets is not None
            and skeptic_mode != "off"
            and (self.cfg.conflict_loss_coeff > 0.0 or self.cfg.edit_span_loss_coeff > 0.0)
        )
        use_ckpt = self.cfg.grad_checkpoint_burrow and self.training and torch.is_grad_enabled() and not return_diagnostics

        first_pos_idx: torch.Tensor | None = None
        first_neg_idx: torch.Tensor | None = None
        prev_pos_idx: torch.Tensor | None = None
        prev_neg_idx: torch.Tensor | None = None
        switch_rates: list[float] = []
        skeptic_switch_rates: list[float] = []
        rel_deltas: list[float] = []
        gate_means: list[float] = []
        veto_rates: list[float] = []
        conf_probs: list[float] = []
        aux_losses: list[torch.Tensor] = []

        with self._moe_weight_cache(input_ids.device, n_tokens=b * t, cycles=c_req):
            for cyc in range(c_req):
                prev_lanes = lanes if return_diagnostics else None
                frozen_p = first_pos_idx if (freeze_burrow1_routing and cyc > 0) else None
                frozen_n = first_neg_idx if (freeze_burrow1_routing and cyc > 0) else None

                def _run_cycle(ln, hs, km, vm, fp, fn):
                    return self._adversarial_step(
                        ln,
                        hs,
                        km,
                        vm,
                        cos,
                        sin,
                        skeptic_mode=skeptic_mode,
                        rmsnorm_backend=rmsnorm_b,
                        swiglu_backend=swiglu_b,
                        sinkhorn_backend=sinkhorn_b,
                        mhc_scatter_backend=mhc_sc_b,
                        mhc_mix_backend=mhc_mw_b,
                        moe_decode_backend=moe_dec_b,
                        block_mask=block_mask,
                        dense_mask=dense_mask,
                        is_cached=cache is not None,
                        start_pos=start_pos,
                        collapse_lanes=collapse_lanes,
                        frozen_pos=fp,
                        frozen_neg=fn,
                        input_ids=input_ids,
                        doc_ids=doc_ids,
                        aux_targets=aux_targets,
                        aux_roles=aux_roles,
                        aux_domains=aux_domains,
                        valid_mask=valid_bool,
                        compute_aux=compute_aux,
                    )

                if use_ckpt:
                    lanes, idx_pos, idx_neg, g_thesis, conf_logit, cyc_aux = checkpoint(
                        _run_cycle,
                        lanes,
                        h_sync,
                        k_mem_full,
                        v_mem_full,
                        frozen_p,
                        frozen_n,
                        use_reentrant=False,
                    )
                else:
                    lanes, idx_pos, idx_neg, g_thesis, conf_logit, cyc_aux = _run_cycle(
                        lanes, h_sync, k_mem_full, v_mem_full, frozen_p, frozen_n
                    )

                if compute_aux and cyc_aux.requires_grad:
                    aux_losses.append(cyc_aux)

                if track_load:
                    bc.moe.record_load(idx_pos, active_mask)
                    if idx_neg is not None:
                        self.skeptic.moe.record_load(idx_neg, active_mask)
                if cyc == 0:
                    first_pos_idx = idx_pos.detach()
                    first_neg_idx = idx_neg.detach() if idx_neg is not None else None
                if return_diagnostics:
                    with torch.no_grad():
                        if prev_pos_idx is not None:
                            switch_rates.append(_switch_rate(prev_pos_idx, idx_pos, active_mask))
                        prev_pos_idx = idx_pos.detach()
                        if idx_neg is not None:
                            if prev_neg_idx is not None:
                                skeptic_switch_rates.append(_switch_rate(prev_neg_idx, idx_neg, active_mask))
                            prev_neg_idx = idx_neg.detach()
                        g_act = g_thesis.detach()[diag_mask] if diag_mask is not None else g_thesis.detach()
                        c_act = conf_logit.detach()[diag_mask] if diag_mask is not None else conf_logit.detach()
                        gate_means.append(float(g_act.mean().item()))
                        veto_rates.append(float((g_act < 0.5).float().mean().item()))
                        conf_probs.append(float(torch.sigmoid(c_act).mean().item()))
                        if prev_lanes is not None:
                            cur_f = lanes.detach().float()
                            prev_f = prev_lanes.detach().float()
                            if diag_mask is not None:
                                cur_f = cur_f[diag_mask]
                                prev_f = prev_f[diag_mask]
                            delta_rms = (cur_f - prev_f).pow(2).mean().sqrt()
                            cur_rms = cur_f.pow(2).mean().sqrt().clamp_min(1e-6)
                            rel_deltas.append(float((delta_rms / cur_rms).item()))

        if aux_losses:
            self._last_microbatch_aux = torch.stack(aux_losses).mean()

        # 5. Weighted 4-Lane Readout + Normalized Exit Boundary + Token-Wise Coda SwiGLU
        coda = m.coda
        assert coda.w_ro is not None and coda.b_ro is not None
        with torch.autocast(device_type=lanes.device.type, enabled=False):
            normed = parameter_free_rms(lanes.float(), self.cfg.rmsnorm_eps)
            scores = torch.einsum("btkd,kd->btk", normed, coda.w_ro.float()) + coda.b_ro.float()
            w_out = F.softmax(scores, dim=-1)
            pooled = (lanes.float() * w_out.unsqueeze(-1)).sum(dim=-2).to(lanes.dtype)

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
                lf_full = lanes.detach().float()
                hs_full = h_sync.detach().float()
                pl_full = pooled.detach().float()
                if diag_mask is not None:
                    lf = lf_full[diag_mask]
                    hs_act = hs_full[diag_mask]
                    pl_act = pl_full[diag_mask]
                else:
                    lf = lf_full.reshape(-1, self.cfg.k_lanes, self.cfg.d_model)
                    hs_act = hs_full.reshape(-1, self.cfg.d_model)
                    pl_act = pl_full.reshape(-1, self.cfg.d_model)
                lnorm = F.normalize(lf, dim=-1)
                gram = torch.einsum("nid,njd->nij", lnorm, lnorm).mean(dim=0)
                off_mask = ~torch.eye(self.cfg.k_lanes, dtype=torch.bool, device=gram.device)
                lane_rms = lf.pow(2).mean(dim=-1).sqrt().mean(dim=0)
                diag = {
                    "r_sync": self.cfg.r_sync,
                    "cycles": c_req,
                    "skeptic_mode": skeptic_mode,
                    "burrow_last_rel_delta": rel_deltas[-1] if rel_deltas else 0.0,
                    "burrow_mean_switch_rate": sum(switch_rates) / max(1, len(switch_rates)) if switch_rates else 0.0,
                    "skeptic_mean_switch_rate": (
                        sum(skeptic_switch_rates) / max(1, len(skeptic_switch_rates))
                        if skeptic_switch_rates
                        else 0.0
                    ),
                    "lane_mean_offdiag_cos": float(gram[off_mask].mean().item()) if off_mask.any() else 0.0,
                    "lane_rms_min": float(lane_rms.min().item()),
                    "lane_rms_max": float(lane_rms.max().item()),
                    "thesis_gate_mean": sum(gate_means) / max(1, len(gate_means)) if gate_means else 1.0,
                    "skeptic_veto_rate": sum(veto_rates) / max(1, len(veto_rates)) if veto_rates else 0.0,
                    "conflict_prob_mean": sum(conf_probs) / max(1, len(conf_probs)) if conf_probs else 0.0,
                    "h_sync_rms": float(hs_act.pow(2).mean().sqrt().item()),
                    "pooled_rms": float(pl_act.pow(2).mean().sqrt().item()),
                }

        return h_out, None, diag

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        cycles: int | None = None,
        cache: Trapdoor24KVCache | None = None,
        prefix_only: bool = False,
        skeptic_mode: SkepticMode = "normal",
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
        eff_aux_targets = aux_targets if aux_targets is not None else targets
        h_out, _, diag = self.forward_hidden(
            input_ids,
            cycles=cycles,
            cache=cache,
            prefix_only=prefix_only,
            skeptic_mode=skeptic_mode,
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
        if h_out is None:
            return None, None, diag
        logits = F.linear(h_out, self.tok_emb.weight)
        loss: torch.Tensor | None = None
        if targets is not None:
            ce_fn = get_op("cross_entropy", self.kernels.backend_for("cross_entropy"))  # type: ignore[arg-type]
            loss = ce_fn(h_out, self.tok_emb.weight, targets)
            aux = self.consume_microbatch_aux_loss()
            if aux is not None:
                loss = loss + aux
        return logits, loss, diag

    @torch.no_grad()
    def routing_diagnostics(self, ids: torch.Tensor, active_mask: torch.Tensor) -> dict[str, Any]:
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
                "burrow_mean_switch_rate",
                "skeptic_mean_switch_rate",
                "thesis_gate_mean",
                "skeptic_veto_rate",
                "conflict_prob_mean",
                "lane_mean_offdiag_cos",
                "burrow_last_rel_delta",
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
        skeptic_mode: SkepticMode = "normal",
        collapse_lanes: bool = False,
        compare_options: Any = None,
    ) -> torch.Tensor:
        b, p_len = prompt_ids.shape
        if not p_len or max_new_tokens < 0:
            raise ValueError("Expected a nonempty prompt and nonnegative generation length")
        if compare_options is not None:
            raise ValueError(f"Scorpion32Transformer does not support compare_options={compare_options!r}")
        if max_new_tokens == 0:
            return prompt_ids[:, :0]

        device = prompt_ids.device
        param_dtype = next(self.parameters()).dtype
        use_cuda_bf16 = device.type == "cuda" and param_dtype == torch.float32
        cache_dtype = torch.bfloat16 if use_cuda_bf16 else param_dtype
        c_ans = self.cfg.default_eval_cycles if cycles_answer is None else int(cycles_answer)
        cache = self.make_cache(batch_size=b, max_seq_len=p_len + max_new_tokens + 1, dtype=cache_dtype, device=device)

        step_kw = {"skeptic_mode": skeptic_mode, "collapse_lanes": collapse_lanes}
        stop_id = self.cfg.eos_id if eos_id is None else int(eos_id)
        out_tokens: list[torch.Tensor] = []

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda_bf16):
            if p_len > 1:
                self.forward(prompt_ids[:, :-1], cycles=0, cache=cache, prefix_only=True)
            logits, _, _ = self.forward(prompt_ids[:, -1:], cycles=c_ans, cache=cache, **step_kw)
            assert logits is not None
            next_tok = logits[:, -1].argmax(dim=-1, keepdim=True)
            out_tokens.append(next_tok)
            if not (b == 1 and int(next_tok.item()) == stop_id):
                for _ in range(max_new_tokens - 1):
                    logits, _, _ = self.forward(next_tok, cycles=c_ans, cache=cache, **step_kw)
                    assert logits is not None
                    next_tok = logits[:, -1].argmax(dim=-1, keepdim=True)
                    out_tokens.append(next_tok)
                    if b == 1 and int(next_tok.item()) == stop_id:
                        break
        return torch.cat(out_tokens, dim=1)
