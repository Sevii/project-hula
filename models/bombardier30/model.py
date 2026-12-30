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
from contextlib import contextmanager, nullcontext
from typing import Any, Literal, get_args

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

import models.bombardier30.kernels  # noqa: F401
from models.bombardier30.config import BOMBARDIER30_ARCH, Bombardier30ModelConfig
from models.bombardier30.kernels.custom.energy_ops import (
    bombardier_critic_cross_attn_bwd_dq,
    bombardier_critic_cross_attn_fwd_lse,
    bombardier_critic_q_norm_rope_bwd_raw,
    bombardier_critic_q_norm_rope_custom,
    bombardier_critic_rms_scale_bwd_raw,
    bombardier_critic_rms_scale_fwd_raw,
    bombardier_critic_swiglu_scaled_bwd_raw,
    bombardier_critic_swiglu_scaled_custom,
)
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
from shared.data import ROLE_ANSWER, ROLE_PAD
from shared.kernels.registry import KernelConfig, get_op

GradMode = Literal["normal", "flip_sign", "random_direction"]
TWIN_DOMAINS = frozenset({"prontoqa", "lua_exec_pairs", "reading_twins"})


def _safe_param(w: torch.Tensor) -> torch.Tensor:
    """Return a non-inference tensor so eval-time inner `autograd.grad` works even if weights were moved under inference_mode."""
    return w.detach().clone() if w.is_inference() else w


def _init_top_left_singular_vec(weight: torch.Tensor) -> torch.Tensor:
    """Compute exact leading left singular vector for strict initial spectral normalization (`||W_sn||_2 <= 1`)."""
    with torch.no_grad():
        wf = weight.detach().float()
        u = torch.linalg.svd(wf, full_matrices=False)[0][:, 0]
        return F.normalize(u, dim=0, eps=1e-12)


def _power_iter_spectral(
    weight: torch.Tensor, u_buf: torch.Tensor, *, n_iters: int = 8
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run `n_iters` read-only power iterations starting from `u_buf`, returning `(sigma >= 1, unit_u)`."""
    with torch.no_grad():
        wf = weight.detach().float()
        u_prev = u_buf.detach().float()
        if float(u_prev.norm().item()) < 1e-12:
            u = torch.zeros_like(u_prev)
            u[0] = 1.0
        else:
            u = F.normalize(u_prev, dim=0, eps=1e-12)
        v = F.normalize(torch.mv(wf.T, u), dim=0, eps=1e-12)
        for _ in range(max(1, int(n_iters))):
            v = F.normalize(torch.mv(wf.T, u), dim=0, eps=1e-12)
            u = F.normalize(torch.mv(wf, v), dim=0, eps=1e-12)
        sigma = torch.dot(u, torch.mv(wf, v)).abs().clamp_min(1.0)
        if float(torch.dot(u, u_prev).item()) < 0.0:
            u = -u
    return sigma, u


def _spectral_norm_weight(weight: torch.Tensor, u_buf: torch.Tensor, *, n_iters: int = 8) -> torch.Tensor:
    """Double-backward-safe, read-only spectral normalization (`||W_sn||_2 <= 1.0`) from persisted probe `u_buf`."""
    sigma, _ = _power_iter_spectral(weight, u_buf, n_iters=n_iters)
    return _safe_param(weight) / sigma.to(weight.dtype)


def _extract_doc_spans(doc_row: list[int] | None, role_row: list[int] | None, seq_len: int) -> list[tuple[int, int]]:
    """Split a row into non-pad document `(start, end)` spans."""
    if doc_row is None:
        if role_row is not None and all(r == ROLE_PAD for r in role_row):
            return []
        return [(0, seq_len)]
    spans: list[tuple[int, int]] = []
    start = 0
    while start < seq_len:
        did = doc_row[start]
        end = start + 1
        while end < seq_len and doc_row[end] == did:
            end += 1
        if role_row is None or any(role_row[k] != ROLE_PAD for k in range(start, end)):
            spans.append((start, end))
        start = end
    return spans


def _build_aligned_twin_neg_ids(
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    roles: torch.Tensor | None,
    domains: list[str] | None,
    doc_ids: torch.Tensor | None,
    valid_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Construct document-aligned counterfactual wrong-answer token IDs (`-1` where unavailable) before splitting pairs.

    For each adjacent twin pair `(2p, 2p+1)` in `TWIN_DOMAINS`, aligns lockstep documents even across unequal
    prompt lengths and assigns Twin B's flipped answer token(s) as Twin A's negative target(s) and vice versa.
    """
    b, t = targets.shape
    neg_ids = torch.full((b, t), -1, dtype=torch.long, device=targets.device)
    if b < 2 or domains is None or len(domains) != b:
        return neg_ids

    tgt_cpu = targets.detach().cpu().tolist()
    role_cpu = roles.detach().cpu().tolist() if roles is not None else None
    doc_cpu = doc_ids.detach().cpu().tolist() if doc_ids is not None else None
    val_cpu = valid_mask.detach().cpu().tolist() if valid_mask is not None else None

    for p in range(b // 2):
        ia, ib = 2 * p, 2 * p + 1
        if domains[ia] != domains[ib] or domains[ia] not in TWIN_DOMAINS:
            continue

        docs_a = _extract_doc_spans(
            doc_cpu[ia] if doc_cpu is not None else None,
            role_cpu[ia] if role_cpu is not None else None,
            t,
        )
        docs_b = _extract_doc_spans(
            doc_cpu[ib] if doc_cpu is not None else None,
            role_cpu[ib] if role_cpu is not None else None,
            t,
        )

        for (sa, ea), (sb, eb) in zip(docs_a, docs_b):
            if role_cpu is not None:
                ans_pos_a = [
                    pos
                    for pos in range(sa, ea)
                    if role_cpu[ia][pos] == ROLE_ANSWER
                    and tgt_cpu[ia][pos] != -100
                    and (val_cpu is None or val_cpu[ia][pos])
                ]
                ans_pos_b = [
                    pos
                    for pos in range(sb, eb)
                    if role_cpu[ib][pos] == ROLE_ANSWER
                    and tgt_cpu[ib][pos] != -100
                    and (val_cpu is None or val_cpu[ib][pos])
                ]
            else:
                ans_pos_a = [
                    pos
                    for pos in range(sa, ea)
                    if tgt_cpu[ia][pos] != -100 and (val_cpu is None or val_cpu[ia][pos])
                ]
                ans_pos_b = [
                    pos
                    for pos in range(sb, eb)
                    if tgt_cpu[ib][pos] != -100 and (val_cpu is None or val_cpu[ib][pos])
                ]

            if not ans_pos_a or not ans_pos_b:
                continue
            ans_toks_a = [tgt_cpu[ia][pos] for pos in ans_pos_a]
            ans_toks_b = [tgt_cpu[ib][pos] for pos in ans_pos_b]
            if ans_toks_a == ans_toks_b:
                continue

            for j, pos_a in enumerate(ans_pos_a):
                gold_a = tgt_cpu[ia][pos_a]
                cand_b = ans_toks_b[min(j, len(ans_toks_b) - 1)]
                if cand_b == gold_a:
                    alt = next((tok for tok in ans_toks_b if tok != gold_a), -1)
                    cand_b = alt
                if cand_b >= 0:
                    neg_ids[ia, pos_a] = cand_b

            for j, pos_b in enumerate(ans_pos_b):
                gold_b = tgt_cpu[ib][pos_b]
                cand_a = ans_toks_a[min(j, len(ans_toks_a) - 1)]
                if cand_a == gold_b:
                    alt = next((tok for tok in ans_toks_a if tok != gold_b), -1)
                    cand_a = alt
                if cand_a >= 0:
                    neg_ids[ib, pos_b] = cand_a

    return neg_ids


def _select_sup_positions(
    b: int,
    t: int,
    device: torch.device,
    *,
    cap: int,
    valid_bool: torch.Tensor | None,
    aux_roles: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select up to `cap` unique active positions per row without duplicating index 0.

    Returns `(pos_idx [B, N_max], pos_mask [B, N_max])` where `N_max <= cap`. For `B == 1`, `N_max` equals
    the exact count of selected positions (zero padding); for `B > 1`, `pos_mask` strictly marks non-padded entries.
    """
    cand_rows: list[torch.Tensor] = []
    for bi in range(b):
        if valid_bool is not None:
            cand = torch.nonzero(valid_bool[bi], as_tuple=False).squeeze(-1)
        else:
            cand = torch.arange(t, device=device, dtype=torch.long)
        if cand.numel() > cap:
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
        cand_rows.append(cand)

    n_max = max((c.numel() for c in cand_rows), default=0)
    if n_max == 0:
        return (
            torch.empty((b, 0), dtype=torch.long, device=device),
            torch.empty((b, 0), dtype=torch.bool, device=device),
        )

    pos_idx = torch.zeros((b, n_max), dtype=torch.long, device=device)
    pos_mask = torch.zeros((b, n_max), dtype=torch.bool, device=device)
    for bi, cand in enumerate(cand_rows):
        n_b = cand.numel()
        if n_b > 0:
            pos_idx[bi, :n_b] = cand
            pos_mask[bi, :n_b] = True
    return pos_idx, pos_mask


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

        # Persisted unit power-iteration probes for strict, checkpoint-reproducible spectral normalization
        self.register_buffer("_u_q", torch.zeros(cfg.d_model), persistent=True)
        self.register_buffer("_u_o", torch.zeros(cfg.d_model), persistent=True)
        self.register_buffer("_u_g", torch.zeros(cfg.d_ff_critic), persistent=True)
        self.register_buffer("_u_u", torch.zeros(cfg.d_ff_critic), persistent=True)
        self.register_buffer("_u_d", torch.zeros(cfg.d_model), persistent=True)
        self._cached_inv_sigmas: torch.Tensor | None = None

        self.reset_parameters(cfg.init_std)

    def reset_parameters(self, init_std: float) -> None:
        nn.init.ones_(self.attn_norm.weight)
        nn.init.ones_(self.mlp_norm.weight)
        nn.init.ones_(self.q_norm.weight)
        for proj, buf in (
            (self.wq, self._u_q),
            (self.wo, self._u_o),
            (self.w_gate, self._u_g),
            (self.w_up, self._u_u),
            (self.w_down, self._u_d),
        ):
            nn.init.normal_(proj.weight, mean=0.0, std=init_std)
            buf.copy_(_init_top_left_singular_vec(proj.weight))

    @torch.no_grad()
    def compute_inv_sigmas(self, *, n_iters: int = 8, backend: str = "torch") -> torch.Tensor:
        """Compute `[5]` FP32 `inv_sigma = 1 / max(1, ||W||_2)` scalars for `(wq, wo, w_gate, w_up, w_down)`."""
        if backend != "torch" and self.wq.weight.is_cuda:
            sig_fn = get_op("bombardier_critic_block_sigmas", backend)  # type: ignore[arg-type]
            inv_s, *_ = sig_fn(
                self.wq.weight,
                self._u_q,
                self.wo.weight,
                self._u_o,
                self.w_gate.weight,
                self._u_g,
                self.w_up.weight,
                self._u_u,
                self.w_down.weight,
                self._u_d,
                n_iters,
            )
            return inv_s
        vals = [
            1.0 / _power_iter_spectral(proj.weight, buf, n_iters=n_iters)[0]
            for proj, buf in (
                (self.wq, self._u_q),
                (self.wo, self._u_o),
                (self.w_gate, self._u_g),
                (self.w_up, self._u_u),
                (self.w_down, self._u_d),
            )
        ]
        return torch.stack(vals, dim=0).to(dtype=torch.float32)

    @torch.no_grad()
    def update_spectral_probes(self, *, n_iters: int = 8, backend: str = "torch") -> None:
        """Advance persisted power-iteration probes once per training step outside autograd/checkpoint graphs."""
        bufs = (self._u_q, self._u_o, self._u_g, self._u_u, self._u_d)
        if backend != "torch" and self.wq.weight.is_cuda and not any(b.is_inference() for b in bufs):
            sig_fn = get_op("bombardier_critic_block_sigmas", backend)  # type: ignore[arg-type]
            _, uq_n, uo_n, ug_n, uu_n, ud_n = sig_fn(
                self.wq.weight,
                self._u_q,
                self.wo.weight,
                self._u_o,
                self.w_gate.weight,
                self._u_g,
                self.w_up.weight,
                self._u_u,
                self.w_down.weight,
                self._u_d,
                n_iters,
            )
            for buf, u_new in zip(bufs, (uq_n, uo_n, ug_n, uu_n, ud_n), strict=True):
                buf.copy_(u_new.to(dtype=buf.dtype))
            return

        for proj, buf in (
            (self.wq, self._u_q),
            (self.wo, self._u_o),
            (self.w_gate, self._u_g),
            (self.w_up, self._u_u),
            (self.w_down, self._u_d),
        ):
            if not buf.is_inference():
                _, u_new = _power_iter_spectral(proj.weight, buf, n_iters=n_iters)
                buf.copy_(u_new.to(dtype=buf.dtype))

    def forward(
        self,
        h: torch.Tensor,
        k_exp: torch.Tensor,
        v_exp: torch.Tensor,
        q_cos: torch.Tensor,
        q_sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
        *,
        k_bounds: tuple[torch.Tensor, torch.Tensor] | None = None,
        kv_raw: tuple[torch.Tensor, torch.Tensor] | None = None,
        allow_custom_1st_order: bool = False,
        kernels: KernelConfig | None = None,
        inv_sigmas: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run one FP32 spectral-normed verification block on `h [B, N_q, D]`."""
        b, n_q, d = h.shape
        inv_s = inv_sigmas if inv_sigmas is not None else self._cached_inv_sigmas
        if inv_s is not None:
            inv_sq, inv_so, inv_sg, inv_su, inv_sd = inv_s[0], inv_s[1], inv_s[2], inv_s[3], inv_s[4]
            wq_w = _safe_param(self.wq.weight).float()
            wo_w = _safe_param(self.wo.weight).float()
            wg_w = _safe_param(self.w_gate.weight).float()
            wu_w = _safe_param(self.w_up.weight).float()
            wd_w = _safe_param(self.w_down.weight).float()

            if (
                allow_custom_1st_order
                and h.is_cuda
                and k_bounds is not None
                and kernels is not None
                and kernels.backend_for("bombardier_critic_cross_attn") != "torch"
            ):
                q_rope_fn = get_op("bombardier_critic_q_norm_rope", kernels.backend_for("bombardier_critic_q_norm_rope"))
                attn_fn = get_op("bombardier_critic_cross_attn", kernels.backend_for("bombardier_critic_cross_attn"))
                sw_fn = get_op("bombardier_critic_swiglu_scaled", kernels.backend_for("bombardier_critic_swiglu_scaled"))

                z_a = F.rms_norm(h.float(), (d,), _safe_param(self.attn_norm.weight).float(), self.attn_norm.eps) * inv_sq
                q_proj = F.linear(z_a, wq_w).view(b, n_q, self.n_q_heads, self.head_dim)
                q = q_rope_fn(q_proj, _safe_param(self.q_norm.weight).float(), q_cos, q_sin, self.rotary_dim, self.q_norm.eps)
                k_in, v_in = kv_raw if kv_raw is not None else (k_exp, v_exp)
                attn_out = attn_fn(q, k_in, v_in, k_bounds[0], k_bounds[1])
                h = h + F.linear(attn_out.transpose(1, 2).contiguous().view(b, n_q, d), wo_w) * inv_so

                z_m = F.rms_norm(h.float(), (d,), _safe_param(self.mlp_norm.weight).float(), self.mlp_norm.eps)
                act = sw_fn(F.linear(z_m, wg_w), F.linear(z_m, wu_w), inv_sg, inv_su, inv_sd)
                h = h + F.linear(act, wd_w)
                return h

            # Double-backward-safe (`create_graph=True`) path using cached inv_sigmas (zero weight copies!)
            z_a = parameter_free_rms(h.float(), self.attn_norm.eps) * _safe_param(self.attn_norm.weight).float() * inv_sq
            q = F.linear(z_a, wq_w).view(b, n_q, self.n_q_heads, self.head_dim).transpose(1, 2)
            q_normed = (
                q.float()
                * torch.rsqrt(q.float().pow(2).mean(dim=-1, keepdim=True) + self.q_norm.eps)
                * _safe_param(self.q_norm.weight).float()
            )
            q = apply_partial_rope_single(q_normed, q_cos, q_sin, self.rotary_dim)
            with sdpa_kernel([SDPBackend.MATH]):
                attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_mask, is_causal=False)
            h = h + F.linear(attn_out.transpose(1, 2).contiguous().view(b, n_q, d), wo_w) * inv_so

            z_m = parameter_free_rms(h.float(), self.mlp_norm.eps) * _safe_param(self.mlp_norm.weight).float()
            act = F.silu(F.linear(z_m, wg_w) * inv_sg) * (F.linear(z_m, wu_w) * inv_su) * inv_sd
            h = h + F.linear(act, wd_w)
            return h

        z_a = parameter_free_rms(h.float(), self.attn_norm.eps) * _safe_param(self.attn_norm.weight).float()
        wq_sn = _spectral_norm_weight(self.wq.weight.float(), self._u_q)
        wo_sn = _spectral_norm_weight(self.wo.weight.float(), self._u_o)

        q = F.linear(z_a, wq_sn).view(b, n_q, self.n_q_heads, self.head_dim).transpose(1, 2)
        q_normed = (
            q.float()
            * torch.rsqrt(q.float().pow(2).mean(dim=-1, keepdim=True) + self.q_norm.eps)
            * _safe_param(self.q_norm.weight).float()
        )
        q = apply_partial_rope_single(q_normed, q_cos, q_sin, self.rotary_dim)
        # Strict SDPBackend.MATH guarantees exact double-backward (`create_graph=True`) on Blackwell sm_120 & CPU!
        with sdpa_kernel([SDPBackend.MATH]):
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_mask, is_causal=False)
        h = h + F.linear(attn_out.transpose(1, 2).contiguous().view(b, n_q, d), wo_sn)

        z_m = parameter_free_rms(h.float(), self.mlp_norm.eps) * _safe_param(self.mlp_norm.weight).float()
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

    @torch.no_grad()
    def update_spectral_probes(self, *, n_iters: int = 8, backend: str = "torch") -> None:
        for blk in self.blocks:
            blk.update_spectral_probes(n_iters=n_iters, backend=backend)

    @contextmanager
    def spectral_cache(self, *, n_iters: int = 8, backend: str = "torch"):
        """Compute and cache read-only spectral `inv_sigma` scalars once across all critic calls in a forward/gen."""
        if all(blk._cached_inv_sigmas is not None for blk in self.blocks):
            yield
            return
        prev = [blk._cached_inv_sigmas for blk in self.blocks]
        try:
            for blk in self.blocks:
                blk._cached_inv_sigmas = blk.compute_inv_sigmas(n_iters=n_iters, backend=backend)
            yield
        finally:
            for blk, p in zip(self.blocks, prev, strict=True):
                blk._cached_inv_sigmas = p

    def snapshot_inv_sigmas(self) -> tuple[torch.Tensor | None, ...]:
        return tuple(blk._cached_inv_sigmas for blk in self.blocks)

    def energy(
        self,
        h: torch.Tensor,
        k_exp: torch.Tensor,
        v_exp: torch.Tensor,
        q_cos: torch.Tensor,
        q_sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
        *,
        k_bounds: tuple[torch.Tensor, torch.Tensor] | None = None,
        kv_raw: tuple[torch.Tensor, torch.Tensor] | None = None,
        allow_custom_1st_order: bool = False,
        kernels: KernelConfig | None = None,
        inv_sigmas_per_blk: tuple[torch.Tensor | None, ...] | None = None,
    ) -> torch.Tensor:
        """Return non-negative FP32 energy `E_psi(h) = 0.5 * ||W_energy c_2(h)||_2^2` of shape `[B, N_q]`."""
        c = h.float()
        for idx, blk in enumerate(self.blocks):
            inv_s = inv_sigmas_per_blk[idx] if inv_sigmas_per_blk is not None else None
            c = blk(
                c,
                k_exp,
                v_exp,
                q_cos,
                q_sin,
                attn_mask,
                k_bounds=k_bounds,
                kv_raw=kv_raw,
                allow_custom_1st_order=allow_custom_1st_order,
                kernels=kernels,
                inv_sigmas=inv_s,
            )
        proj = F.linear(c, _safe_param(self.w_energy.weight).float())
        return 0.5 * proj.pow(2).sum(dim=-1)

    @torch.no_grad()
    def energy_and_grad_analytic(
        self,
        h: torch.Tensor,
        k_mem: torch.Tensor,
        v_mem: torch.Tensor,
        q_cos: torch.Tensor,
        q_sin: torch.Tensor,
        k_bounds: tuple[torch.Tensor, torch.Tensor],
        *,
        kernels: KernelConfig,
        compute_grad: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Zero-autograd exact FP32 critic energy + analytic `dE/dh` for decode/Best-of-K and training prefix steps."""
        b, n_q, d = h.shape
        m = b * n_q
        inv_sigs = [
            blk._cached_inv_sigmas
            if blk._cached_inv_sigmas is not None
            else blk.compute_inv_sigmas(backend=kernels.backend_for("bombardier_critic_block_sigmas"))
            for blk in self.blocks
        ]

        # Ultra-fast Blackwell warp-GEMV + Split-KV path for decode (M=1) and Best-of-K (M<=8)
        if (
            m <= 8
            and len(self.blocks) == 2
            and h.is_cuda
            and kernels.backend_for("bombardier_critic_energy_grad_decode") != "torch"
        ):
            b0, b1 = self.blocks[0], self.blocks[1]
            eg_fn = get_op(
                "bombardier_critic_energy_grad_decode", kernels.backend_for("bombardier_critic_energy_grad_decode")
            )
            e, gh = eg_fn(
                h.float(),
                k_mem,
                v_mem,
                q_cos,
                q_sin,
                k_bounds[0],
                k_bounds[1],
                b0.attn_norm.weight,
                b0.wq.weight,
                b0.q_norm.weight,
                b0.wo.weight,
                b0.mlp_norm.weight,
                b0.w_gate.weight,
                b0.w_up.weight,
                b0.w_down.weight,
                inv_sigs[0],
                b1.attn_norm.weight,
                b1.wq.weight,
                b1.q_norm.weight,
                b1.wo.weight,
                b1.mlp_norm.weight,
                b1.w_gate.weight,
                b1.w_up.weight,
                b1.w_down.weight,
                inv_sigs[1],
                self.w_energy.weight,
                b0.rotary_dim,
                b0.attn_norm.eps,
                compute_grad,
            )
            return e, (gh if compute_grad else None)

        # Analytic large-N_q path (training prefix steps N_sup=512 & long eval sequences): cuBLAS dX GEMMs + fused ops
        ks, ke = k_bounds
        ones_s = torch.ones((1,), dtype=torch.float32, device=h.device)
        c = h.float()
        saved: list[tuple[torch.Tensor, ...]] = []
        for blk, inv_s in zip(self.blocks, inv_sigs, strict=True):
            h_in = c
            z_a = bombardier_critic_rms_scale_fwd_raw(h_in, blk.attn_norm.weight.float(), inv_s[0], blk.attn_norm.eps)
            q_pre = F.linear(z_a, blk.wq.weight.float()).view(b, n_q, blk.n_q_heads, blk.head_dim)
            q_rot = bombardier_critic_q_norm_rope_custom(
                q_pre, blk.q_norm.weight.float(), q_cos, q_sin, blk.rotary_dim, blk.q_norm.eps
            )
            attn_out, lse = bombardier_critic_cross_attn_fwd_lse(q_rot, k_mem, v_mem, ks, ke)
            o_flat = attn_out.transpose(1, 2).contiguous().view(b, n_q, d)
            h_mid = h_in + F.linear(o_flat, blk.wo.weight.float()) * inv_s[1]
            z_m = bombardier_critic_rms_scale_fwd_raw(h_mid, blk.mlp_norm.weight.float(), ones_s, blk.mlp_norm.eps)
            g_raw = F.linear(z_m, blk.w_gate.weight.float())
            u_raw = F.linear(z_m, blk.w_up.weight.float())
            act = bombardier_critic_swiglu_scaled_custom(g_raw, u_raw, inv_s[2], inv_s[3], inv_s[4])
            c = h_mid + F.linear(act, blk.w_down.weight.float())
            if compute_grad:
                saved.append((h_in, h_mid, q_pre, q_rot, attn_out, lse, g_raw, u_raw))

        we = self.w_energy.weight.float()
        proj = F.linear(c, we)
        energy = 0.5 * proj.pow(2).sum(dim=-1)
        if not compute_grad:
            return energy, None

        dh = torch.matmul(proj, we)
        for idx in range(len(self.blocks) - 1, -1, -1):
            blk = self.blocks[idx]
            inv_s = inv_sigs[idx]
            h_in, h_mid, q_pre, q_rot, attn_out, lse, g_raw, u_raw = saved[idx]

            d_act = torch.matmul(dh, blk.w_down.weight.float())
            dg, du = bombardier_critic_swiglu_scaled_bwd_raw(d_act, g_raw, u_raw, inv_s[2], inv_s[3], inv_s[4])
            dz_m = torch.matmul(dg, blk.w_gate.weight.float()) + torch.matmul(du, blk.w_up.weight.float())
            dh_mid = dh + bombardier_critic_rms_scale_bwd_raw(dz_m, h_mid, blk.mlp_norm.weight.float(), ones_s, blk.mlp_norm.eps)

            d_o_flat = torch.matmul(dh_mid, blk.wo.weight.float()) * inv_s[1]
            d_attn_out = d_o_flat.view(b, n_q, blk.n_q_heads, blk.head_dim).transpose(1, 2).contiguous()
            dq_rot = bombardier_critic_cross_attn_bwd_dq(q_rot, k_mem, v_mem, attn_out, lse, d_attn_out, ks, ke)
            dq_pre = bombardier_critic_q_norm_rope_bwd_raw(
                dq_rot, q_pre, blk.q_norm.weight.float(), q_cos, q_sin, blk.rotary_dim, blk.q_norm.eps
            ).reshape(b, n_q, d)
            dz_a = torch.matmul(dq_pre, blk.wq.weight.float())
            dh = dh_mid + bombardier_critic_rms_scale_bwd_raw(dz_a, h_in, blk.attn_norm.weight.float(), inv_s[0], blk.attn_norm.eps)

        return energy, dh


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

    def step(
        self,
        h: torch.Tensor,
        grad_h: torch.Tensor,
        step_idx: int,
        *,
        grad_mode: GradMode,
        kernels: KernelConfig | None = None,
    ) -> torch.Tensor:
        """Take one preconditioned Riemannian tangent step on the unit RMS sphere."""
        hf = h.float()
        gf = grad_h.float()
        if grad_mode == "random_direction":
            noise = torch.randn_like(gf)
            g_rms = gf.pow(2).mean(dim=-1, keepdim=True).sqrt()
            n_rms = noise.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            gf = noise * (g_rms / n_rms)

        sign = 1.0 if grad_mode == "flip_sign" else -1.0
        log_eta_s = self.log_eta[min(int(step_idx), self.max_eta_steps - 1)]

        if (
            not torch.is_grad_enabled()
            and hf.is_cuda
            and kernels is not None
            and kernels.backend_for("bombardier_riemannian_step_decode") != "torch"
            and 1 <= (hf.numel() // hf.shape[-1]) <= 8
        ):
            dec_fn = get_op(
                "bombardier_riemannian_step_decode", kernels.backend_for("bombardier_riemannian_step_decode")
            )
            return dec_fn(
                hf,
                gf,
                self.w_p1.weight,
                self.w_p2.weight,
                self.w_p2.bias,
                self.w_tangent.weight,
                log_eta_s,
                self.precond_max,
                self.grad_norm_eps,
                self.eps,
                sign,
            )

        if (
            hf.is_cuda
            and kernels is not None
            and kernels.backend_for("bombardier_tangent_sphere_step") != "torch"
        ):
            pg_fn = get_op("bombardier_precond_gate", kernels.backend_for("bombardier_precond_gate"))
            ts_fn = get_op("bombardier_tangent_sphere_step", kernels.backend_for("bombardier_tangent_sphere_step"))
            p_raw = F.linear(F.silu(F.linear(hf, self.w_p1.weight.float())), self.w_p2.weight.float(), self.w_p2.bias.float())
            pg = pg_fn(p_raw, gf, self.precond_max)
            g_step = F.linear(pg, self.w_tangent.weight.float())
            return ts_fn(hf, g_step, log_eta_s.float(), self.grad_norm_eps, self.eps, sign)

        precond = F.softplus(
            F.linear(F.silu(F.linear(hf, self.w_p1.weight.float())), self.w_p2.weight.float(), self.w_p2.bias.float())
        ).clamp(max=self.precond_max)
        g_step = F.linear(precond * gf, self.w_tangent.weight.float())
        # Project onto tangent plane of the unit RMS sphere: g_tan = g - mean(g * h) * h
        g_tan = g_step - (g_step * hf).mean(dim=-1, keepdim=True) * hf
        g_tan_rms = g_tan.pow(2).mean(dim=-1, keepdim=True).sqrt()
        eta = F.softplus(log_eta_s.float())
        h_next = hf + sign * eta * g_tan / (g_tan_rms + self.grad_norm_eps)
        return parameter_free_rms(h_next, self.eps)


class Bombardier30Transformer(Mantis50Transformer):
    """Bombardier-30M (`29,522,744` params) — Test-Time Contrastive Energy-Gradient Loop."""

    ARCH = BOMBARDIER30_ARCH
    prefix_cycles = 0
    uses_microbatch_aux = True
    max_forward_batch_size = 1  # Splits B=2 paired microbatches into B=1 forwards for <=12 GiB VRAM!

    def __init__(self, cfg: Bombardier30ModelConfig, kernels: KernelConfig | None = None) -> None:
        # Construct outside inference_mode so critic/preconditioner params are never frozen as inference tensors.
        with torch.inference_mode(False):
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

    def prepare_step_aux(self, sub_slices: list[tuple[int, Any, slice]]) -> list[dict[str, Any]]:
        """Build document-aligned counterfactual twin negatives before splitting microbatches & global sup denom."""
        mb_neg_cache: dict[int, torch.Tensor] = {}
        global_sup_valid = 0
        slice_neg_ids: list[torch.Tensor | None] = []
        need_aux = self.cfg.contrast_loss_coeff > 0.0 or self.cfg.monotone_loss_coeff > 0.0
        cap = int(self.cfg.n_sup_train)

        for mb_idx, mb, sl in sub_slices:
            inp_sl = mb.input_ids[sl]
            tgt_sl = mb.targets[sl]
            tw_sl = mb.token_weights[sl]
            vm_sl = mb.valid_mask[sl]
            roles_sl = mb.roles[sl] if mb.roles is not None else None
            active_sl = vm_sl.to(device=inp_sl.device, dtype=torch.bool) & (tw_sl.to(device=inp_sl.device) > 0)

            neg_sl: torch.Tensor | None = None
            if need_aux:
                if mb_idx not in mb_neg_cache:
                    mb_active = mb.valid_mask.to(device=mb.input_ids.device, dtype=torch.bool) & (
                        mb.token_weights.to(device=mb.input_ids.device) > 0
                    )
                    mb_docs = (
                        compute_doc_ids(mb.input_ids, eos_id=self.cfg.eos_id)
                        if self.cfg.intra_doc_mask
                        else None
                    )
                    mb_neg_cache[mb_idx] = _build_aligned_twin_neg_ids(
                        mb.input_ids,
                        mb.targets,
                        mb.roles,
                        mb.domains,
                        mb_docs,
                        mb_active,
                    )
                neg_sl = mb_neg_cache[mb_idx][sl]

                b_sl, t_sl = inp_sl.shape
                if t_sl > cap:
                    pos_idx, pos_mask = _select_sup_positions(
                        b_sl, t_sl, inp_sl.device, cap=cap, valid_bool=active_sl, aux_roles=roles_sl
                    )
                else:
                    pos_idx = torch.arange(t_sl, device=inp_sl.device, dtype=torch.long).unsqueeze(0).expand(b_sl, t_sl)
                    pos_mask = torch.ones((b_sl, t_sl), dtype=torch.bool, device=inp_sl.device)
                if pos_idx.shape[1] > 0:
                    y_sub = tgt_sl.gather(1, pos_idx)
                    sup_valid = pos_mask & y_sub.ne(-100) & active_sl.gather(1, pos_idx)
                    global_sup_valid += int(sup_valid.sum().item())
            slice_neg_ids.append(neg_sl)

        sup_denom = float(global_sup_valid) if global_sup_valid > 0 else None
        out: list[dict[str, Any]] = []
        for neg_sl in slice_neg_ids:
            kw: dict[str, Any] = {}
            if neg_sl is not None:
                kw["aux_neg_ids"] = neg_sl
            if sup_denom is not None:
                kw["aux_sup_denom"] = sup_denom
            out.append(kw)
        return out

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
        if cache is not None:
            all_doc_ids = cache.update_doc_ids(input_ids, self.cfg.eos_id, start_pos)
            if use_intra:
                doc_ids = all_doc_ids
                q_doc = all_doc_ids[:, start_pos:end_pos]
                same_doc = q_doc[:, :, None] == all_doc_ids[:, None, :]
                if t == 1:
                    dense_mask = same_doc[:, None, :, :]
                else:
                    q_pos = torch.arange(start_pos, end_pos, device=input_ids.device).view(t, 1)
                    k_pos = torch.arange(end_pos, device=input_ids.device).view(1, end_pos)
                    dense_mask = (same_doc & (k_pos <= q_pos))[:, None, :, :]
        elif use_intra:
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

        use_ckpt = self.cfg.grad_checkpoint_burrow and self.training and torch.is_grad_enabled()
        mm_dtype = (
            torch.get_autocast_dtype("cuda")
            if (lanes.is_cuda and torch.is_autocast_enabled("cuda"))
            else lanes.dtype
        )
        first_idx: torch.Tensor | None = None
        with bc.moe.grouped_weight_cache(mm_dtype):
            for r in range(self.cfg.r_warm):
                frz = first_idx if (freeze_burrow1_routing and r > 0) else None

                def _run_warm(ln, hs, km, vm, f_idx):
                    return bc.step_mhc(
                        ln,
                        hs,
                        km,
                        vm,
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
                        frozen_idx=f_idx,
                        track_load=False,
                    )

                if use_ckpt:
                    lanes, idx, _ = checkpoint(_run_warm, lanes, h_sync, k_mem_full, v_mem_full, frz, use_reentrant=False)
                else:
                    lanes, idx, _ = _run_warm(lanes, h_sync, k_mem_full, v_mem_full, frz)
                if track_load:
                    bc.moe.record_load(idx, valid_bool)
                if r == 0:
                    first_idx = idx.detach()

        # Pool 4 lanes -> post_anchor -> Coda SwiGLU -> unit-RMS `h_0` (Post-Coda Wave-4 binding!)
        lane_pool_b = self.kernels.backend_for("bombardier_lane_pool")
        if lane_pool_b != "torch" and lanes.is_cuda:
            lp_fn = get_op("bombardier_lane_pool", lane_pool_b)  # type: ignore[arg-type]
            p_warm = lp_fn(lanes, m.coda.w_ro, m.coda.b_ro, self.cfg.rmsnorm_eps)
        else:
            with torch.autocast(device_type=lanes.device.type, enabled=False):
                normed_l = parameter_free_rms(lanes.float(), self.cfg.rmsnorm_eps)
                ro_scores = torch.einsum("btkd,kd->btk", normed_l, m.coda.w_ro.float()) + m.coda.b_ro.float()
                w_ro = F.softmax(ro_scores, dim=-1)
                p_warm = (lanes.float() * w_ro.unsqueeze(-1)).sum(dim=-2).to(lanes.dtype)

        anchor_exit_b = self.kernels.backend_for("bombardier_anchor_exit_norm")
        if anchor_exit_b != "torch" and p_warm.is_cuda:
            uh = parameter_free_rms(p_warm, self.post_anchor.rmsnorm_eps)
            ua = parameter_free_rms(h_sync, self.post_anchor.rmsnorm_eps)
            gate_raw = self.post_anchor.w_up(F.silu(self.post_anchor.w_down(torch.cat((uh, ua), dim=-1))))
            ae_fn = get_op("bombardier_anchor_exit_norm", anchor_exit_b)  # type: ignore[arg-type]
            x_exit, zc = ae_fn(
                gate_raw,
                p_warm,
                h_sync,
                m.coda.coda_norm.weight,
                self.cfg.exit_normalize,
                self.cfg.exit_sync_alpha,
                self.cfg.rmsnorm_eps,
            )
        else:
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
        need_dense_kv: bool = True,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        tuple[torch.Tensor, torch.Tensor],
    ]:
        """Prepare critic RoPE tables, compact `[k_start, k_end]` KV bounds, and optional dense FP32 `(k_exp, v_exp, mask)`."""
        b, n_q = pos_idx.shape
        device = k_mem_full.device
        k_len = k_mem_full.shape[2]

        abs_pos = start_pos + pos_idx  # [B, N_q]
        cos_tbl = self.base.rope_cos[0, 0]  # [max_len, hd//2]
        sin_tbl = self.base.rope_sin[0, 0]
        q_cos = cos_tbl[abs_pos].unsqueeze(1)  # [B, 1, N_q, hd//2]
        q_sin = sin_tbl[abs_pos].unsqueeze(1)

        k_end = abs_pos.clamp(max=k_len - 1).to(torch.int32).contiguous()
        if doc_ids is None:
            k_start = torch.zeros_like(k_end)
        else:
            q_doc = doc_ids.gather(1, abs_pos)
            k_start = torch.searchsorted(doc_ids.contiguous(), q_doc.contiguous(), side="left").to(torch.int32).contiguous()
        k_bounds = (k_start, k_end)

        if not need_dense_kv:
            return None, None, q_cos, q_sin, None, k_bounds

        n_rep = self.cfg.n_q_heads // self.cfg.n_kv_heads
        k_exp = (k_mem_full.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_mem_full).float()
        v_exp = (v_mem_full.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_mem_full).float()

        if n_q == 1 and doc_ids is None and start_pos + 1 == k_len:
            return k_exp, v_exp, q_cos, q_sin, None, k_bounds

        kv_pos = torch.arange(k_len, device=device, dtype=torch.long)
        allow = kv_pos.view(1, 1, k_len) <= abs_pos.unsqueeze(-1)  # [B, N_q, k_len]
        if doc_ids is not None:
            q_doc = doc_ids.gather(1, abs_pos)  # [B, N_q] — MUST use absolute positions when cache is active!
            allow = allow & (doc_ids.unsqueeze(1) == q_doc.unsqueeze(-1))
        return k_exp, v_exp, q_cos, q_sin, allow.unsqueeze(1), k_bounds

    def _run_energy_descent(
        self,
        h_init: torch.Tensor,
        k_exp: torch.Tensor | None,
        v_exp: torch.Tensor | None,
        q_cos: torch.Tensor,
        q_sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
        *,
        r_grad: int,
        grad_mode: GradMode,
        create_graph_steps: int,
        k_bounds: tuple[torch.Tensor, torch.Tensor] | None = None,
        kv_raw: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """Execute `r_grad` Riemannian preconditioned energy-gradient steps on the unit RMS sphere.

        Returns `(h_final, energies [R_grad + 1], detached_prefix_states [cg_start])`.
        Works cleanly during training (with truncated `create_graph=True` on final `create_graph_steps` steps)
        AND during `@torch.no_grad()` / `@torch.inference_mode()` evaluation!
        """
        is_train_grad = self.training and torch.is_grad_enabled()
        h = h_init.float()
        energies: list[torch.Tensor] = []
        prefix_states: list[torch.Tensor] = []

        if r_grad <= 0:
            return h, energies, prefix_states

        is_energy_patched = ("energy" in self.critic.__dict__) or (type(self.critic).energy is not EnergyCritic.energy)
        use_custom_analytic = (
            (not is_energy_patched)
            and h.is_cuda
            and k_bounds is not None
            and kv_raw is not None
            and self.kernels.backend_for("bombardier_critic_cross_attn") != "torch"
        )

        if is_train_grad:
            km = k_exp.detach() if k_exp is not None else None
            vm = v_exp.detach() if v_exp is not None else None
            kv_raw_d = (kv_raw[0].detach(), kv_raw[1].detach()) if kv_raw is not None else None
            cg_start = max(0, r_grad - max(1, int(create_graph_steps)))
            for r in range(r_grad):
                use_cg = r >= cg_start
                if not use_cg:
                    prefix_states.append(h.detach())
                with torch.autocast(device_type=h.device.type, enabled=False):
                    if (not use_cg) and use_custom_analytic:
                        assert kv_raw_d is not None and k_bounds is not None
                        e_vec, grad_h = self.critic.energy_and_grad_analytic(
                            h.detach(), kv_raw_d[0], kv_raw_d[1], q_cos, q_sin, k_bounds, kernels=self.kernels, compute_grad=True
                        )
                        assert grad_h is not None
                        energies.append(e_vec.detach())
                        h = self.precond.step(h, grad_h, r, grad_mode=grad_mode, kernels=self.kernels)
                    else:
                        assert km is not None and vm is not None
                        h_req = h if use_cg else h.detach().requires_grad_(True)
                        if not h_req.requires_grad:
                            h_req = h_req.requires_grad_(True)
                        if is_energy_patched:
                            e_vec = self.critic.energy(h_req, km, vm, q_cos, q_sin, attn_mask)
                        else:
                            e_vec = self.critic.energy(
                                h_req,
                                km,
                                vm,
                                q_cos,
                                q_sin,
                                attn_mask,
                                k_bounds=k_bounds,
                                kv_raw=kv_raw_d,
                                allow_custom_1st_order=not use_cg,
                                kernels=self.kernels,
                            )
                        energies.append(e_vec if use_cg else e_vec.detach())
                        (grad_h,) = torch.autograd.grad(e_vec.sum(), h_req, create_graph=use_cg, retain_graph=use_cg)
                        h_step_in = h_req if use_cg else h
                        h = self.precond.step(h_step_in, grad_h, r, grad_mode=grad_mode, kernels=self.kernels)
            with torch.autocast(device_type=h.device.type, enabled=False):
                if is_energy_patched:
                    assert km is not None and vm is not None
                    energies.append(self.critic.energy(h, km, vm, q_cos, q_sin, attn_mask))
                else:
                    energies.append(
                        self.critic.energy(
                            h,
                            km if km is not None else kv_raw_d[0],  # type: ignore[index]
                            vm if vm is not None else kv_raw_d[1],  # type: ignore[index]
                            q_cos,
                            q_sin,
                            attn_mask,
                            k_bounds=k_bounds,
                            kv_raw=kv_raw_d,
                            allow_custom_1st_order=True,
                            kernels=self.kernels,
                        )
                    )
            return h, energies, prefix_states

        # Zero-autograd Blackwell analytic eval / decode / Best-of-K path (100% inference_mode-safe!)
        if use_custom_analytic:
            assert kv_raw is not None and k_bounds is not None
            km_r, vm_r = kv_raw
            h_cur = h.detach()
            with torch.no_grad(), torch.autocast(device_type=h_cur.device.type, enabled=False):
                for r in range(r_grad):
                    e_vec, grad_h = self.critic.energy_and_grad_analytic(
                        h_cur, km_r, vm_r, q_cos, q_sin, k_bounds, kernels=self.kernels, compute_grad=True
                    )
                    assert grad_h is not None
                    energies.append(e_vec)
                    h_cur = self.precond.step(h_cur, grad_h, r, grad_mode=grad_mode, kernels=self.kernels)
                e_fin, _ = self.critic.energy_and_grad_analytic(
                    h_cur, km_r, vm_r, q_cos, q_sin, k_bounds, kernels=self.kernels, compute_grad=False
                )
                energies.append(e_fin)
            return h_cur, energies, prefix_states

        # Inference / eval torch fallback (safe under BOTH `torch.no_grad()` AND `@torch.inference_mode()`!)
        assert k_exp is not None and v_exp is not None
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
        return h_cur.detach(), energies, prefix_states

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
        aux_neg_ids: torch.Tensor | None = None,
        aux_neg_emb: torch.Tensor | None = None,
        aux_sup_denom: float | None = None,
    ) -> tuple[torch.Tensor | None, None, dict[str, Any] | None]:
        """Run Bombardier-30M returning `(final_hidden, None, diagnostics)` (or `(None, None, None)` if `prefix_only`)."""
        del normalize, alpha
        if grad_mode not in get_args(GradMode):
            raise ValueError(f"Unknown grad_mode {grad_mode!r}")
        if compare_options is not None:
            raise ValueError(f"Bombardier30Transformer does not support compare_options={compare_options!r}")

        self._last_microbatch_aux = None
        sig_b = self.kernels.backend_for("bombardier_critic_block_sigmas")
        if self.training and torch.is_grad_enabled():
            self.critic.update_spectral_probes(backend=sig_b)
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
            # - During training: cap to unique `n_sup_train <= 512` active positions per row (zero index-0 duplication!)
            # - During eval / cached decode: run on all `t` positions (`t=1` in cached decode)
            is_train_grad = self.training and torch.is_grad_enabled()
            is_subset = is_train_grad and t > self.cfg.n_sup_train
            if is_subset:
                pos_idx, pos_mask = _select_sup_positions(
                    b,
                    t,
                    device,
                    cap=int(self.cfg.n_sup_train),
                    valid_bool=valid_bool,
                    aux_roles=aux_roles,
                )
            else:
                pos_idx = torch.arange(t, device=device, dtype=torch.long).unsqueeze(0).expand(b, t)
                pos_mask = torch.ones((b, t), dtype=torch.bool, device=device)

            if pos_idx.shape[1] == 0:
                h_refined = h_0
                e_trace: list[torch.Tensor] = []
                prefix_states: list[torch.Tensor] = []
            else:
                h_sub_0 = h_0.gather(1, pos_idx.unsqueeze(-1).expand(b, pos_idx.shape[1], self.cfg.d_model))
                is_energy_patched = ("energy" in self.critic.__dict__) or (
                    type(self.critic).energy is not EnergyCritic.energy
                )
                use_custom_critic = (
                    (not is_energy_patched)
                    and input_ids.is_cuda
                    and self.kernels.backend_for("bombardier_critic_cross_attn") != "torch"
                )
                need_dense_kv = is_train_grad or (not use_custom_critic)
                k_exp, v_exp, q_cos, q_sin, attn_mask, k_bounds = self._build_critic_ctx(
                    k_mem_full,
                    v_mem_full,
                    pos_idx,
                    start_pos=start_pos,
                    doc_ids=doc_ids,
                    need_dense_kv=need_dense_kv,
                )
                spec_ctx = (
                    self.critic.spectral_cache(backend=sig_b)
                    if (sig_b != "torch" and input_ids.is_cuda)
                    else nullcontext()
                )
                with spec_ctx:
                    h_sub_ref, e_trace, prefix_states = self._run_energy_descent(
                        h_sub_0,
                        k_exp,
                        v_exp,
                        q_cos,
                        q_sin,
                        attn_mask,
                        r_grad=r_grad,
                        grad_mode=grad_mode,
                        create_graph_steps=self.cfg.create_graph_steps,
                        k_bounds=k_bounds,
                        kv_raw=(k_mem_full, v_mem_full),
                    )

                    if not is_subset:
                        h_refined = h_sub_ref
                    elif b == 1 or bool(pos_mask.all().item()):
                        h_refined = h_0.clone()
                        h_refined.scatter_(1, pos_idx.unsqueeze(-1).expand_as(h_sub_ref), h_sub_ref)
                    else:
                        # Batched subset with heterogeneous active lengths: write ONLY unique valid indices!
                        h_refined = h_0.clone()
                        for bi in range(b):
                            n_b = int(pos_mask[bi].sum().item())
                            if n_b > 0:
                                idx_b = pos_idx[bi, :n_b]
                                h_refined[bi, idx_b] = h_sub_ref[bi, :n_b]

                    # Contrastive Basin + Full-Step Strict Monotone Descent auxiliary losses during training
                    if is_train_grad and aux_targets is not None and (
                        self.cfg.contrast_loss_coeff > 0.0 or self.cfg.monotone_loss_coeff > 0.0
                    ):
                        y_sub = aux_targets.gather(1, pos_idx)  # [B, N_sup]
                        sup_valid = pos_mask & y_sub.ne(-100)
                        if valid_bool is not None:
                            sup_valid = sup_valid & valid_bool.gather(1, pos_idx)
                        local_valid_cnt = int(sup_valid.sum().item())
                        if local_valid_cnt > 0:
                            denom_sup = float(aux_sup_denom) if aux_sup_denom is not None else float(local_valid_cnt)
                            assert k_exp is not None and v_exp is not None
                            km_d, vm_d = k_exp.detach(), v_exp.detach()
                            kv_raw_d = (k_mem_full.detach(), v_mem_full.detach())
                            inv_snap = self.critic.snapshot_inv_sigmas()

                            def _critic_1st_order(h_in: torch.Tensor) -> torch.Tensor:
                                if is_energy_patched:
                                    return self.critic.energy(h_in, km_d, vm_d, q_cos, q_sin, attn_mask)
                                return self.critic.energy(
                                    h_in,
                                    km_d,
                                    vm_d,
                                    q_cos,
                                    q_sin,
                                    attn_mask,
                                    k_bounds=k_bounds,
                                    kv_raw=kv_raw_d,
                                    allow_custom_1st_order=True,
                                    kernels=self.kernels,
                                    inv_sigmas_per_blk=inv_snap,
                                )

                            with torch.autocast(device_type=device.type, enabled=False):
                                aux_total = torch.zeros((), device=device, dtype=torch.float32)
                                do_contrast = self.cfg.contrast_loss_coeff > 0.0
                                do_mono = self.cfg.monotone_loss_coeff > 0.0 and len(e_trace) >= 2
                                use_mono_ckpt = self.cfg.grad_checkpoint_burrow

                                c_inputs: list[torch.Tensor] = []
                                if do_contrast:
                                    y_safe = y_sub.clamp(min=0, max=self.cfg.vocab_size - 1)
                                    h_pos = parameter_free_rms(
                                        self.base.tok_emb.weight[y_safe].detach().float(), self.cfg.rmsnorm_eps
                                    )
                                    h_neg1 = h_sub_0.detach().float()
                                    h_neg2 = parameter_free_rms(
                                        h_neg1 + float(self.cfg.neg_noise_std) * torch.randn_like(h_neg1),
                                        self.cfg.rmsnorm_eps,
                                    )

                                    # Third negative: aligned counterfactual twin wrong-answer embedding when available!
                                    eff_neg_ids = aux_neg_ids
                                    if eff_neg_ids is None and b >= 2 and aux_domains is not None:
                                        eff_neg_ids = _build_aligned_twin_neg_ids(
                                            input_ids, aux_targets, aux_roles, aux_domains, doc_ids, valid_bool
                                        )
                                    y_roll = torch.roll(y_safe, shifts=1, dims=-1)
                                    y_roll = torch.where(y_roll == y_safe, (y_safe + 1) % self.cfg.vocab_size, y_roll)
                                    if eff_neg_ids is not None:
                                        neg_sub = eff_neg_ids.to(device=device, dtype=torch.long).gather(1, pos_idx)
                                        has_twin_neg = (neg_sub >= 0) & (neg_sub < self.cfg.vocab_size) & (neg_sub != y_safe)
                                        y_wrong = torch.where(has_twin_neg, neg_sub.clamp(min=0, max=self.cfg.vocab_size - 1), y_roll)
                                    else:
                                        y_wrong = y_roll
                                    h_neg3 = parameter_free_rms(
                                        self.base.tok_emb.weight[y_wrong].detach().float(), self.cfg.rmsnorm_eps
                                    )
                                    if aux_neg_emb is not None:
                                        emb_sub = aux_neg_emb.to(device=device, dtype=torch.float32).detach().gather(
                                            1, pos_idx.unsqueeze(-1).expand(b, pos_idx.shape[1], self.cfg.d_model)
                                        )
                                        has_emb = emb_sub.pow(2).sum(dim=-1, keepdim=True) > 0.0
                                        h_neg3 = torch.where(
                                            has_emb, parameter_free_rms(emb_sub, self.cfg.rmsnorm_eps), h_neg3
                                        )
                                    c_inputs = [h_pos, h_neg1, h_neg2, h_neg3]

                                if use_custom_critic and not is_energy_patched:
                                    # Batch all independent 1st-order critic calls sharing (K_mem, V_mem, k_bounds) into ONE pass!
                                    e_mono_pre: list[torch.Tensor] = []
                                    if do_contrast and do_mono and prefix_states and not use_mono_ckpt:
                                        all_in = torch.cat(c_inputs + prefix_states, dim=0)
                                        all_e = _critic_1st_order(all_in).split(b, dim=0)
                                        e_pos, e_n1, e_n2, e_n3 = all_e[0], all_e[1], all_e[2], all_e[3]
                                        e_mono_pre = list(all_e[4:])
                                    else:
                                        if do_contrast:
                                            e_pos, e_n1, e_n2, e_n3 = _critic_1st_order(torch.cat(c_inputs, dim=0)).split(b, dim=0)
                                        if do_mono and prefix_states:
                                            if use_mono_ckpt:
                                                e_mono_pre = list(
                                                    checkpoint(_critic_1st_order, torch.cat(prefix_states, dim=0), use_reentrant=False).split(b, dim=0)
                                                )
                                            else:
                                                e_mono_pre = list(_critic_1st_order(torch.cat(prefix_states, dim=0)).split(b, dim=0))

                                    if do_contrast:
                                        m_c = float(self.cfg.contrast_margin)
                                        l_c_tok = e_pos + (
                                            F.relu(m_c - e_n1 + e_pos)
                                            + F.relu(m_c - e_n2 + e_pos)
                                            + F.relu(m_c - e_n3 + e_pos)
                                        ) / 3.0
                                        aux_total = aux_total + float(self.cfg.contrast_loss_coeff) * (
                                            l_c_tok[sup_valid].sum() / denom_sup
                                        )
                                    if do_mono:
                                        e_mono = e_mono_pre + list(e_trace[len(prefix_states) :])
                                        m_m = float(self.cfg.monotone_margin)
                                        mono_tok = torch.zeros_like(e_mono[0])
                                        for ri in range(1, len(e_mono)):
                                            mono_tok = mono_tok + F.relu(e_mono[ri] - e_mono[ri - 1] + m_m)
                                        aux_total = aux_total + float(self.cfg.monotone_loss_coeff) * (
                                            mono_tok[sup_valid].sum() / denom_sup
                                        )
                                else:
                                    if do_contrast:
                                        e_pos = _critic_1st_order(c_inputs[0])
                                        e_n1 = _critic_1st_order(c_inputs[1])
                                        e_n2 = _critic_1st_order(c_inputs[2])
                                        e_n3 = _critic_1st_order(c_inputs[3])
                                        m_c = float(self.cfg.contrast_margin)
                                        l_c_tok = e_pos + (
                                            F.relu(m_c - e_n1 + e_pos)
                                            + F.relu(m_c - e_n2 + e_pos)
                                            + F.relu(m_c - e_n3 + e_pos)
                                        ) / 3.0
                                        aux_total = aux_total + float(self.cfg.contrast_loss_coeff) * (
                                            l_c_tok[sup_valid].sum() / denom_sup
                                        )

                                    if do_mono:
                                        e_mono = []
                                        for h_pre in prefix_states:
                                            if use_mono_ckpt:
                                                e_pre = checkpoint(_critic_1st_order, h_pre, use_reentrant=False)
                                            else:
                                                e_pre = _critic_1st_order(h_pre)
                                            e_mono.append(e_pre)
                                        e_mono.extend(e_trace[len(prefix_states) :])
                                        m_m = float(self.cfg.monotone_margin)
                                        mono_tok = torch.zeros_like(e_mono[0])
                                        for ri in range(1, len(e_mono)):
                                            mono_tok = mono_tok + F.relu(e_mono[ri] - e_mono[ri - 1] + m_m)
                                        aux_total = aux_total + float(self.cfg.monotone_loss_coeff) * (
                                            mono_tok[sup_valid].sum() / denom_sup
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
        aux_neg_ids: torch.Tensor | None = None,
        aux_neg_emb: torch.Tensor | None = None,
        aux_sup_denom: float | None = None,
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
            aux_neg_ids=aux_neg_ids,
            aux_neg_emb=aux_neg_emb,
            aux_sup_denom=aux_sup_denom,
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
        intra_doc_mask: bool | None = None,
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
            intra_doc_mask=intra_doc_mask,
            use_flex_mask=False,
        )
        assert h_0 is not None and h_sync is not None and k_mem is not None and v_mem is not None

        last_pos = torch.full((b, 1), t - 1, dtype=torch.long, device=device)
        sig_b = self.kernels.backend_for("bombardier_critic_block_sigmas")
        use_custom_critic = (
            input_ids.is_cuda and self.kernels.backend_for("bombardier_critic_cross_attn") != "torch"
        )
        k_exp, v_exp, q_cos, q_sin, attn_mask, k_bounds = self._build_critic_ctx(
            k_mem, v_mem, last_pos, start_pos=start_pos, doc_ids=doc_ids, need_dense_kv=not use_custom_critic
        )
        h_last_0 = h_0[:, -1:, :]  # [B, 1, D]

        # Build K seeds per batch item: seed 0 is clean h_0, seeds 1..K-1 are jittered on unit RMS sphere
        seeds = [h_last_0]
        for _ in range(k_n - 1):
            seeds.append(parameter_free_rms(h_last_0 + float(jitter_std) * torch.randn_like(h_last_0), self.cfg.rmsnorm_eps))
        h_k = torch.cat(seeds, dim=1)  # [B, K, D]

        q_cos_k = q_cos.expand(b, 1, k_n, -1).contiguous()
        q_sin_k = q_sin.expand(b, 1, k_n, -1).contiguous()
        am_k = attn_mask.expand(b, 1, k_n, -1) if attn_mask is not None else None
        kb_k = (k_bounds[0].expand(b, k_n).contiguous(), k_bounds[1].expand(b, k_n).contiguous())

        spec_ctx = (
            self.critic.spectral_cache(backend=sig_b)
            if (sig_b != "torch" and input_ids.is_cuda)
            else nullcontext()
        )
        with spec_ctx:
            h_ref_k, e_trace, _ = self._run_energy_descent(
                h_k,
                k_exp,
                v_exp,
                q_cos_k,
                q_sin_k,
                am_k,
                r_grad=r_grad,
                grad_mode=grad_mode,
                create_graph_steps=1,
                k_bounds=kb_k,
                kv_raw=(k_mem, v_mem),
            )
            if e_trace:
                e_final = e_trace[-1]  # [B, K]
            elif use_custom_critic:
                e_final, _ = self.critic.energy_and_grad_analytic(
                    h_ref_k, k_mem, v_mem, q_cos_k, q_sin_k, kb_k, kernels=self.kernels, compute_grad=False
                )
            else:
                assert k_exp is not None and v_exp is not None
                with torch.inference_mode(False):
                    e_final = self.critic.energy(
                        h_ref_k.detach().clone(),
                        k_exp.detach().clone(),
                        v_exp.detach().clone(),
                        q_cos_k.detach().clone(),
                        q_sin_k.detach().clone(),
                        am_k.detach().clone() if am_k is not None else None,
                    ).detach()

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
        sig_b = self.kernels.backend_for("bombardier_critic_block_sigmas")
        gen_spec_ctx = (
            self.critic.spectral_cache(backend=sig_b)
            if (sig_b != "torch" and prompt_ids.is_cuda)
            else nullcontext()
        )

        with gen_spec_ctx:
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
