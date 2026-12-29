"""Chameleon-38M (`38.27M`) — Continuous-Depth Chebyshev Weight-Manifold Network.

Architecture:
  - Front End: Prelude (1,024) -> 4 independent Sync blocks (1,024) + SyncAnchor -> Causal Memory Latch
    (fixed `12.0 MiB` BF16 KV cache @ `B=1, T=2,048` for ANY virtual depth `L`)
  - Virtual Burrow (Gear A): `K=6` mutually orthogonal Chebyshev basis blocks (`36.38 MiB` BF16,
    within RTX 5070 Ti `48 MiB` L2 capacity) synthesizing depth-specialized dense weights
    `W(tau_l) = sum_k c_k(tau_l) W^(k)` with `||c(tau_l)||_2 == 1` and ODE step-size scaling
    `dt = min(1.0, L_ref / L)`.
    Uses ONE shared set of Burrow RMSNorms (`attn_norm`, `mlp_norm`, `q_norm`) to avoid signed Chebyshev
    norm flips, plus exact `4`-lane Sinkhorn `mHC` and automatic fixed-`L` pre-materialization for fast
    `B=1` cached decode (`6.06 MiB`/layer dense GEMVs with zero per-token basis-synthesis overhead).
  - Gear B (Compare): Exact Mantis-Turbo `CompareLanes` (rank-32 peer attention + signed gated writeback).
  - Exit: Weighted 4-lane readout -> `RMS(pool) + 0.1 * RMS(h_sync)` -> Coda SwiGLU (1,280) -> Final norm.
"""

from __future__ import annotations

import math
from typing import Any, Literal, get_args

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import models.chameleon38.kernels  # noqa: F401
import models.mantis_turbo.kernels  # noqa: F401
import models.trapdoor24.kernels  # noqa: F401
from models.chameleon38.config import CHAMELEON38_ARCH, Chameleon38ModelConfig
from models.mantis50.model import Mantis50Transformer
from models.mantis_turbo.model import GearMode, exit_boundary
from models.trapdoor24.model import (
    Trapdoor24KVCache,
    _cached_causal_sdpa,
    parameter_free_rms,
)
from shared.blocks import (
    apply_partial_rope_single,
    build_intra_doc_dense_mask,
    compute_doc_ids,
    intra_doc_sdpa,
)
from shared.kernels.registry import KernelConfig, get_op

ChebMode = Literal["normal", "freeze_tau_mid", "reverse_tau", "basis0_only"]


def _init_orthogonal_basis(weight: torch.Tensor, std: float) -> None:
    """Initialize `[K, out, in]` basis tensors mutually orthogonal in Frobenius inner product with equal std `std`.

    Because `<W^(j), W^(k)>_F = 0` for `j != k` and `||W^(k)||_F = std * sqrt(out * in)`, any unit-norm
    coefficient vector `c` (`||c||_2 = 1`) yields `W(tau) = sum_k c_k W^(k)` with exact element-wise std `std`
    at every normalized depth `tau in (0, 1)`.
    """
    k = weight.shape[0]
    fan = weight[0].numel()
    with torch.no_grad():
        if fan >= k:
            raw = torch.randn(fan, k, device=weight.device, dtype=torch.float32)
            q, _ = torch.linalg.qr(raw, mode="reduced")  # [fan, K], orthonormal columns
            scaled = (q.T * (float(std) * math.sqrt(float(fan)))).reshape_as(weight)
            weight.copy_(scaled.to(dtype=weight.dtype))
        else:
            nn.init.normal_(weight, mean=0.0, std=float(std))


def chebyshev_T_matrix(x: torch.Tensor, k: int) -> torch.Tensor:
    """Evaluate Chebyshev polynomials of the first kind `T_0(x)..T_{k-1}(x)` in FP32.

    Args:
        x: 1D tensor of depth coordinates in `[-1, 1]` with shape `[L]`.
        k: Number of basis polynomials (`K >= 1`).

    Returns:
        Tensor of shape `[L, K]` in FP32.
    """
    xf = x.float()
    polys = [torch.ones_like(xf)]
    if k > 1:
        polys.append(xf)
    for _ in range(2, k):
        polys.append(2.0 * xf * polys[-1] - polys[-2])
    return torch.stack(polys, dim=-1)


class ChebyshevBurrowBasis(nn.Module):
    """`K`-basis Chebyshev weight-manifold generator for virtual Burrow layers `l = 0..L-1`."""

    def __init__(self, cfg: Chameleon38ModelConfig) -> None:
        super().__init__()
        self.n_bases = int(cfg.n_cheb_bases)
        self.d_model = int(cfg.d_model)
        self.d_ff = int(cfg.d_ff_burrow)
        self.eps = float(cfg.rmsnorm_eps)

        k, d, d_ff = self.n_bases, self.d_model, self.d_ff
        # 3D `[K, out, in]` tensors so `shared/muon.py` orthogonalizes each basis `k` independently.
        self.w_q_basis = nn.Parameter(torch.empty(k, d, d))
        self.w_o_basis = nn.Parameter(torch.empty(k, d, d))
        self.w_gate_basis = nn.Parameter(torch.empty(k, d_ff, d))
        self.w_up_basis = nn.Parameter(torch.empty(k, d_ff, d))
        self.w_down_basis = nn.Parameter(torch.empty(k, d, d_ff))

        # Spectral mixer (strictly AdamW zero-decay, lr_mult=0.5)
        self.a_cheb = nn.Parameter(torch.empty(k, k))
        self.g_cheb = nn.Parameter(torch.ones(k))

        self.reset_parameters(cfg.init_std, cfg.residual_init_std)

        # Cached pre-materialized layers for fast no-grad B=1 decode (`(key, list_of_tuples)`).
        self._mat_cache_key: tuple[Any, ...] | None = None
        self._mat_cache_layers: list[tuple[torch.Tensor, ...]] | None = None

    def reset_parameters(self, init_std: float, resid_std: float) -> None:
        _init_orthogonal_basis(self.w_q_basis, init_std)
        _init_orthogonal_basis(self.w_o_basis, resid_std)
        _init_orthogonal_basis(self.w_gate_basis, init_std)
        _init_orthogonal_basis(self.w_up_basis, init_std)
        _init_orthogonal_basis(self.w_down_basis, resid_std)

        default_diag = (1.0, 0.25, 0.15, 0.10, 0.05, 0.05)
        diag_vals = [default_diag[i] if i < len(default_diag) else 0.05 for i in range(self.n_bases)]
        with torch.no_grad():
            self.a_cheb.zero_()
            for i, v in enumerate(diag_vals):
                self.a_cheb[i, i] = v
            self.g_cheb.fill_(1.0)
        self.clear_materialized()

    def clear_materialized(self) -> None:
        self._mat_cache_key = None
        self._mat_cache_layers = None

    def train(self, mode: bool = True):
        if mode:
            self.clear_materialized()
        return super().train(mode)

    def register_parameter(self, name: str, param: nn.Parameter | None) -> None:
        super().register_parameter(name, param)
        self.clear_materialized()

    def _apply(self, fn, recurse: bool = True):
        out = super()._apply(fn, recurse=recurse)
        self.clear_materialized()
        return out

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        self.clear_materialized()

    def _param_cache_tokens(self) -> tuple[tuple[int, int, torch.dtype, torch.device, int | None], ...]:
        tokens: list[tuple[int, int, torch.dtype, torch.device, int | None]] = []
        for p in (
            self.w_q_basis,
            self.w_o_basis,
            self.w_gate_basis,
            self.w_up_basis,
            self.w_down_basis,
            self.a_cheb,
            self.g_cheb,
        ):
            version = None if p.is_inference() else int(p._version)
            tokens.append((id(p), p.data_ptr(), p.dtype, p.device, version))
        return tuple(tokens)

    def cast_basis_bank(
        self,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Cast all 5 basis tensors to `dtype` once so virtual layers share one bank."""
        return (
            self.w_q_basis.to(dtype=dtype),
            self.w_o_basis.to(dtype=dtype),
            self.w_gate_basis.to(dtype=dtype),
            self.w_up_basis.to(dtype=dtype),
            self.w_down_basis.to(dtype=dtype),
        )

    def coefficients(
        self,
        depth: int,
        *,
        cheb_mode: ChebMode = "normal",
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Compute L2-normalized `[L, K]` Chebyshev synthesis coefficients in FP32."""
        if cheb_mode not in get_args(ChebMode):
            raise ValueError(f"Unknown cheb_mode {cheb_mode!r}")
        dev = self.a_cheb.device if device is None else device
        if depth <= 0:
            return torch.empty((0, self.n_bases), dtype=torch.float32, device=dev)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            if cheb_mode == "basis0_only":
                c = torch.zeros((depth, self.n_bases), dtype=torch.float32, device=dev)
                c[:, 0] = 1.0
                return c

            if cheb_mode == "freeze_tau_mid":
                tau = torch.full((depth,), 0.5, dtype=torch.float32, device=dev)
            elif cheb_mode == "reverse_tau":
                tau = 1.0 - (torch.arange(depth, dtype=torch.float32, device=dev) + 0.5) / float(depth)
            else:
                tau = (torch.arange(depth, dtype=torch.float32, device=dev) + 0.5) / float(depth)

            x = 2.0 * tau - 1.0  # in (-1, 1)
            t_poly = chebyshev_T_matrix(x, self.n_bases)  # [L, K] FP32
            raw_c = (t_poly @ self.a_cheb.float().T) * self.g_cheb.float().unsqueeze(0)  # [L, K]
            return raw_c / torch.sqrt(raw_c.square().sum(dim=-1, keepdim=True) + self.eps)

    def synthesize_layer(
        self,
        coeff: torch.Tensor,
        dtype: torch.dtype,
        *,
        basis_bank: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        synth_backend: str = "torch",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Materialize `(W_q, W_o, W_gate, W_up, W_down)` for one virtual depth `l` from `coeff [K]`."""
        if synth_backend == "custom" and self.w_q_basis.is_cuda and basis_bank is None:
            synth_fn = get_op("chameleon_cheb_synth", synth_backend)  # type: ignore[arg-type]
            return (
                synth_fn(coeff, self.w_q_basis, out_dtype=dtype),
                synth_fn(coeff, self.w_o_basis, out_dtype=dtype),
                synth_fn(coeff, self.w_gate_basis, out_dtype=dtype),
                synth_fn(coeff, self.w_up_basis, out_dtype=dtype),
                synth_fn(coeff, self.w_down_basis, out_dtype=dtype),
            )
        w_q_b, w_o_b, w_gate_b, w_up_b, w_down_b = (
            self.cast_basis_bank(dtype) if basis_bank is None else basis_bank
        )
        with torch.amp.autocast(device_type=w_q_b.device.type, enabled=False):
            c = coeff.to(dtype=dtype)
            w_q = torch.einsum("k,kij->ij", c, w_q_b)
            w_o = torch.einsum("k,kij->ij", c, w_o_b)
            w_gate = torch.einsum("k,kij->ij", c, w_gate_b)
            w_up = torch.einsum("k,kij->ij", c, w_up_b)
            w_down = torch.einsum("k,kij->ij", c, w_down_b)
        return w_q, w_o, w_gate, w_up, w_down

    def synthesize_all(
        self,
        coeffs: torch.Tensor,
        dtype: torch.dtype,
        *,
        synth_backend: str = "custom",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Materialize all `L` virtual layers `(W_q..W_down) [L, out, in]` in one pass over each basis bank."""
        synth_fn = get_op("chameleon_cheb_synth", synth_backend)  # type: ignore[arg-type]
        return (
            synth_fn(coeffs, self.w_q_basis, out_dtype=dtype),
            synth_fn(coeffs, self.w_o_basis, out_dtype=dtype),
            synth_fn(coeffs, self.w_gate_basis, out_dtype=dtype),
            synth_fn(coeffs, self.w_up_basis, out_dtype=dtype),
            synth_fn(coeffs, self.w_down_basis, out_dtype=dtype),
        )

    @torch.no_grad()
    def get_materialized(
        self,
        depth: int,
        *,
        cheb_mode: ChebMode,
        dtype: torch.dtype,
        synth_backend: str = "torch",
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Pre-materialize all `L` virtual layers once for zero-overhead `B=1` inference decode."""
        key = (depth, cheb_mode, dtype, self.w_q_basis.device, self._param_cache_tokens())
        if self._mat_cache_key == key and self._mat_cache_layers is not None:
            return self._mat_cache_layers
        coeffs = self.coefficients(depth, cheb_mode=cheb_mode)
        if synth_backend == "custom" and self.w_q_basis.is_cuda and depth > 0:
            wq_a, wo_a, wg_a, wu_a, wd_a = self.synthesize_all(coeffs, dtype, synth_backend=synth_backend)
            layers = [(wq_a[l], wo_a[l], wg_a[l], wu_a[l], wd_a[l]) for l in range(depth)]
        else:
            basis_bank = self.cast_basis_bank(dtype)
            layers = [self.synthesize_layer(coeffs[l], dtype, basis_bank=basis_bank) for l in range(depth)]
        self._mat_cache_key = key
        self._mat_cache_layers = layers
        return layers

    def ortho_loss(self, *, ortho_backend: str = "torch") -> torch.Tensor:
        """Sum of pairwise squared cosine similarities across `W_down_basis` bases (0 when orthogonal)."""
        k = self.n_bases
        if k <= 1:
            return self.w_down_basis.new_zeros((), dtype=torch.float32)
        if ortho_backend == "custom" and self.w_down_basis.is_cuda:
            return get_op("chameleon_ortho_loss", ortho_backend)(self.w_down_basis, 1e-8)  # type: ignore[arg-type]
        with torch.amp.autocast(device_type=self.w_down_basis.device.type, enabled=False):
            flat = F.normalize(self.w_down_basis.float().reshape(k, -1), dim=-1, eps=1e-8)
            gram = flat @ flat.T
            mask = torch.triu(torch.ones((k, k), dtype=torch.bool, device=gram.device), diagonal=1)
            return gram[mask].square().sum()

    @torch.no_grad()
    def basis_diagnostics(self, depth: int, cheb_mode: ChebMode = "normal") -> dict[str, float]:
        k = self.n_bases
        out: dict[str, float] = {}
        with torch.amp.autocast(device_type=self.w_down_basis.device.type, enabled=False):
            if k > 1:
                mask = torch.triu(torch.ones((k, k), dtype=torch.bool, device=self.w_down_basis.device), diagonal=1)
                for name, param in (("down", self.w_down_basis), ("q", self.w_q_basis), ("gate", self.w_gate_basis)):
                    flat = F.normalize(param.detach().float().reshape(k, -1), dim=-1, eps=1e-8)
                    gram = flat @ flat.T
                    out[f"basis_{name}_mean_abs_cos"] = float(gram[mask].abs().mean().item())
            if depth > 0:
                c = self.coefficients(depth, cheb_mode=cheb_mode)
                out["coeff_start_end_cos"] = float((c[0] * c[-1]).sum().item())
                if depth > 1:
                    out["coeff_step_tv"] = float((c[1:] - c[:-1]).norm(dim=-1).mean().item())
                else:
                    out["coeff_step_tv"] = 0.0
        return out


class Chameleon38Transformer(Mantis50Transformer):
    """Chameleon-38M (`38,272,154` params) — Continuous-Depth Chebyshev Weight-Manifold Network."""

    ARCH = CHAMELEON38_ARCH
    prefix_cycles = 0

    def __init__(self, cfg: Chameleon38ModelConfig, kernels: KernelConfig | None = None) -> None:
        super().__init__(cfg, kernels)
        assert self.base.burrow_core is not None
        # Remove unused Trapdoor Burrow projections & dummy MoE; keep shared attn_norm, mlp_norm, q_norm, p_lane, mhc.
        self.base.burrow_core.wq = None  # type: ignore[assignment]
        self.base.burrow_core.wo = None  # type: ignore[assignment]
        self.base.burrow_core.moe = None  # type: ignore[assignment]
        self.cheb_burrow = ChebyshevBurrowBasis(cfg)

    def reset_load_stats(self) -> None:
        return None

    def update_load_balance_biases(self, eta: float, *, zero_center: bool = False) -> dict[str, float]:
        del eta, zero_center
        return {}

    def auxiliary_loss(self) -> torch.Tensor | None:
        """Basis-orthogonality regularizer added once per optimizer step during training."""
        coeff = float(self.cfg.ortho_reg_coeff)
        if coeff <= 0.0 or self.cfg.n_cheb_bases <= 1:
            return None
        ortho_b = self.kernels.backend_for("chameleon_ortho_loss")
        return coeff * self.cheb_burrow.ortho_loss(ortho_backend=ortho_b)

    def materialize_for_depth(
        self,
        depth: int | None = None,
        *,
        cheb_mode: ChebMode = "normal",
        dtype: torch.dtype | None = None,
    ) -> list[tuple[torch.Tensor, ...]]:
        """Explicitly pre-materialize virtual layers `0..L-1` for zero-synthesis-cost inference."""
        eff_depth = self.cfg.default_eval_cycles if depth is None else int(depth)
        eff_dtype = self.cheb_burrow.w_q_basis.dtype if dtype is None else dtype
        synth_b = self.kernels.backend_for("chameleon_cheb_synth")
        return self.cheb_burrow.get_materialized(
            eff_depth, cheb_mode=cheb_mode, dtype=eff_dtype, synth_backend=synth_b
        )

    def clear_materialized(self) -> None:
        self.cheb_burrow.clear_materialized()

    def param_groups(
        self,
        weight_decay: float,
        *,
        use_muon: bool = False,
        muon_weight_decay: float = 0.05,
        core_lr_mult: float = 1.0,
    ) -> list[dict[str, Any]]:
        """Disjoint Muon/AdamW parameter groups: 3D Chebyshev bases -> Muon; mixer & 1D norms -> AdamW zero-decay."""
        muon_front: list[nn.Parameter] = []
        muon_core: list[nn.Parameter] = []
        adam_decay: list[nn.Parameter] = []
        adam_nodecay: list[nn.Parameter] = []
        adam_cheb_nodecay: list[nn.Parameter] = []

        m = self.base
        # 1. Tied embeddings -> AdamW zero-decay
        adam_nodecay.append(m.tok_emb.weight)

        # 2. Prelude & 4 untied Sync blocks -> Muon (2D matrices), AdamW zero-decay (norms)
        assert m.prelude is not None and m.sync_core is not None and m.sync_anchor is not None
        assert m.latch is not None and m.burrow_core is not None and m.coda is not None

        def _add_dense_blk(blk: nn.Module, is_core: bool) -> None:
            target = muon_core if is_core else muon_front
            for name, p in blk.named_parameters():
                if not p.requires_grad:
                    continue
                if p.ndim == 2:
                    target.append(p)
                else:
                    adam_nodecay.append(p)

        _add_dense_blk(m.prelude, is_core=False)
        for blk in m.sync_core:
            _add_dense_blk(blk, is_core=True)

        # SyncAnchor: rank-64 bottleneck controller -> AdamW decay (weights), zero-decay (bias)
        for name, p in m.sync_anchor.named_parameters():
            (adam_decay if p.ndim >= 2 else adam_nodecay).append(p)

        # Memory Latch: wk/wv -> Muon front; norms -> AdamW zero-decay
        for name, p in m.latch.named_parameters():
            if p.ndim == 2:
                muon_front.append(p)
            else:
                adam_nodecay.append(p)

        # Shared Burrow norms, lane init `p_lane`, and 4-lane mHC controller
        bc = m.burrow_core
        for norm_mod in (bc.attn_norm, bc.mlp_norm, bc.q_norm):
            adam_nodecay.extend(norm_mod.parameters())
        assert bc.p_lane is not None and bc.mhc is not None
        adam_nodecay.append(bc.p_lane)
        for p in bc.mhc.parameters():
            (adam_decay if p.ndim >= 2 else adam_nodecay).append(p)

        # Chebyshev K=6 3D basis blocks -> Muon core (`zeropower_via_newtonschulz5` handles 3D `[K, out, in]`!)
        for p in (
            self.cheb_burrow.w_q_basis,
            self.cheb_burrow.w_o_basis,
            self.cheb_burrow.w_gate_basis,
            self.cheb_burrow.w_up_basis,
            self.cheb_burrow.w_down_basis,
        ):
            muon_core.append(p)
        # Spectral mixer (`A_cheb [K,K]`, `g_cheb [K]`) -> AdamW zero-decay at `cheb_lr_mult`
        adam_cheb_nodecay.extend((self.cheb_burrow.a_cheb, self.cheb_burrow.g_cheb))

        # Gear B (`CompareLanes`): gate/up/down -> Muon core; qk (rank-32) -> AdamW decay; 1D vectors/biases -> zero-decay
        for name, p in self.compare.named_parameters():
            if name in ("gate.weight", "up.weight", "down.weight"):
                muon_core.append(p)
            elif p.ndim >= 2:
                adam_decay.append(p)
            else:
                adam_nodecay.append(p)

        # Coda readout & dense SwiGLU + final_norm
        assert m.coda.w_ro is not None and m.coda.b_ro is not None
        adam_nodecay.extend((m.coda.w_ro, m.coda.b_ro))
        adam_nodecay.extend(m.coda.coda_norm.parameters())
        muon_front.extend((m.coda.w_gate.weight, m.coda.w_up.weight, m.coda.w_down.weight))
        adam_nodecay.extend(m.final_norm.parameters())

        groups: list[dict[str, Any]] = []
        if use_muon:
            if muon_front:
                groups.append(
                    {"params": muon_front, "use_muon": True, "weight_decay": muon_weight_decay, "lr_mult": 1.0}
                )
            if muon_core:
                groups.append(
                    {"params": muon_core, "use_muon": True, "weight_decay": muon_weight_decay, "lr_mult": core_lr_mult}
                )
        else:
            adam_decay.extend(muon_front)
            adam_decay.extend(muon_core)

        if adam_decay:
            groups.append({"params": adam_decay, "use_muon": False, "weight_decay": weight_decay, "lr_mult": 1.0})
        if adam_nodecay:
            groups.append({"params": adam_nodecay, "use_muon": False, "weight_decay": 0.0, "lr_mult": 1.0})
        if adam_cheb_nodecay:
            groups.append(
                {
                    "params": adam_cheb_nodecay,
                    "use_muon": False,
                    "weight_decay": 0.0,
                    "lr_mult": float(self.cfg.cheb_lr_mult),
                }
            )
        return groups

    def _virtual_gear_a_step(
        self,
        lanes: torch.Tensor,
        h_sync: torch.Tensor,
        k_mem: torch.Tensor,
        v_mem: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        w_q: torch.Tensor,
        w_o: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
        dt_scale: float,
        rmsnorm_backend: str,
        swiglu_backend: str,
        sinkhorn_backend: str,
        mhc_scatter_backend: str,
        mhc_mix_backend: str,
        block_mask: Any,
        dense_mask: torch.Tensor | None,
        is_cached: bool,
        start_pos: int,
        collapse_lanes: bool,
    ) -> torch.Tensor:
        bc = self.base.burrow_core
        assert bc is not None and bc.mhc is not None
        b, t, _, _ = lanes.shape
        mhc_prep_b = self.kernels.backend_for("chameleon_mhc_prep")
        lane_comb_b = self.kernels.backend_for("chameleon_lane_combine_rmsnorm")
        qnorm_rope_b = self.kernels.backend_for("chameleon_qnorm_partial_rope")
        ch_swiglu_b = self.kernels.backend_for("chameleon_swiglu")
        ode_lerp_b = self.kernels.backend_for("chameleon_ode_lerp")

        if collapse_lanes or mhc_prep_b != "custom" or not lanes.is_cuda:
            m_mat, alpha_a, beta_a, alpha_m, beta_m, gamma = bc.mhc(
                lanes, h_sync, collapse_lanes=collapse_lanes, sinkhorn_backend=sinkhorn_backend
            )
        else:
            mhc = bc.mhc
            rms_l, rms_d = get_op("chameleon_mhc_prep", mhc_prep_b)(lanes, h_sync, mhc.rmsnorm_eps)  # type: ignore[arg-type]
            k = mhc.k_lanes
            sig = mhc.w_sig(rms_l).reshape(b, t, k * mhc.w_sig.out_features)
            d_feat = mhc.w_delta(rms_d)
            raw = mhc.w_out(F.silu(mhc.w_h(torch.cat((sig, d_feat), dim=-1)))).float()
            m_log, aa_log, ba_log, am_log, bm_log, g_log = torch.split(raw, [k * k, k, k, k, k, k], dim=-1)
            sinkhorn_fn = get_op("trapdoor_sinkhorn", sinkhorn_backend)  # type: ignore[arg-type]
            m_mat = sinkhorn_fn(m_log.view(b, t, k, k), mhc.sinkhorn_iters)
            alpha_a = F.softmax(aa_log, dim=-1)
            beta_a = torch.sigmoid(ba_log)
            alpha_m = F.softmax(am_log, dim=-1)
            beta_m = torch.sigmoid(bm_log)
            gamma = torch.sigmoid(g_log)

        if lane_comb_b == "custom" and lanes.is_cuda:
            z_a = get_op("chameleon_lane_combine_rmsnorm", lane_comb_b)(  # type: ignore[arg-type]
                lanes, alpha_a, bc.attn_norm.weight, bc.attn_norm.eps
            )
        else:
            u_a = (lanes.float() * alpha_a.unsqueeze(-1)).sum(dim=-2).to(lanes.dtype)
            z_a = bc.attn_norm(u_a, rmsnorm_backend)

        q = F.linear(z_a, w_q).view(b, t, bc.n_q_heads, bc.head_dim).transpose(1, 2)
        if qnorm_rope_b == "custom" and q.is_cuda:
            q = get_op("chameleon_qnorm_partial_rope", qnorm_rope_b)(  # type: ignore[arg-type]
                q, bc.q_norm.weight, cos, sin, bc.rotary_dim, bc.q_norm.eps
            )
        else:
            q = apply_partial_rope_single(bc.q_norm(q), cos, sin, bc.rotary_dim)

        if is_cached:
            attn_out = _cached_causal_sdpa(q, k_mem, v_mem, start_pos)
        else:
            attn_out = intra_doc_sdpa(q, k_mem, v_mem, block_mask=block_mask, dense_mask=dense_mask, is_causal=True)
        d_attn = F.linear(attn_out.transpose(1, 2).contiguous().view(b, t, bc.n_q_heads * bc.head_dim), w_o)

        sc_fn = get_op("trapdoor_mhc_scatter_combine", mhc_scatter_backend)  # type: ignore[arg-type]
        lanes_mid, u_m = sc_fn(lanes, d_attn, beta_a, alpha_m)

        z_m = bc.mlp_norm(u_m, rmsnorm_backend)
        if ch_swiglu_b == "custom" and z_m.is_cuda:
            d_ffn = F.linear(
                get_op("chameleon_swiglu", ch_swiglu_b)(F.linear(z_m, w_gate), F.linear(z_m, w_up)),  # type: ignore[arg-type]
                w_down,
            )
        else:
            swiglu_fn = get_op("swiglu", swiglu_backend)  # type: ignore[arg-type]
            d_ffn = F.linear(swiglu_fn(F.linear(z_m, w_gate), F.linear(z_m, w_up)), w_down)

        mw_fn = get_op("trapdoor_mhc_mix_writeback", mhc_mix_backend)  # type: ignore[arg-type]
        lanes_next = mw_fn(lanes_mid, m_mat, h_sync, d_ffn, gamma, beta_m)
        if dt_scale != 1.0:
            if ode_lerp_b == "custom" and lanes.is_cuda:
                lanes_next = get_op("chameleon_ode_lerp", ode_lerp_b)(lanes, lanes_next, dt_scale)  # type: ignore[arg-type]
            else:
                lanes_next = (lanes.float() + dt_scale * (lanes_next.float() - lanes.float())).to(lanes.dtype)
        return lanes_next

    def _pool_lanes(self, lanes: torch.Tensor) -> torch.Tensor:
        coda = self.base.coda
        assert coda is not None and coda.w_ro is not None and coda.b_ro is not None
        normed = parameter_free_rms(lanes, self.cfg.rmsnorm_eps).float()
        scores = torch.einsum("btkd,kd->btk", normed, coda.w_ro.float()) + coda.b_ro.float()
        w_out = F.softmax(scores, dim=-1)
        return (lanes.float() * w_out.unsqueeze(-1)).sum(dim=-2).to(lanes.dtype)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        cycles: int | None = None,
        cache: Trapdoor24KVCache | None = None,
        prefix_only: bool = False,
        gear: GearMode = "compare",
        cheb_mode: ChebMode = "normal",
        ode_scale: bool | None = None,
        normalize: bool | None = None,
        alpha: float | None = None,
        return_diagnostics: bool = False,
        collapse_lanes: bool = False,
        compare_options: Any = None,
        track_load: bool = False,
        active_mask: torch.Tensor | None = None,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
        use_materialized: bool | None = None,
    ) -> tuple[torch.Tensor | None, None, dict[str, Any] | None]:
        """Forward pass returning `(final_hidden, None, diagnostics)` (or `(None, None, None)` if `prefix_only`)."""
        del track_load, active_mask
        if gear not in get_args(GearMode):
            raise ValueError(f"Unknown gear mode {gear!r}")
        if cheb_mode not in get_args(ChebMode):
            raise ValueError(f"Unknown cheb_mode {cheb_mode!r}")
        if compare_options is not None:
            raise ValueError(f"Chameleon38Transformer does not support compare_options={compare_options!r}")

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
        sinkhorn_b = self.kernels.backend_for("trapdoor_sinkhorn")
        mhc_sc_b = self.kernels.backend_for("trapdoor_mhc_scatter_combine")
        mhc_mw_b = self.kernels.backend_for("trapdoor_mhc_mix_writeback")
        cmp_prep_b = self.kernels.backend_for("mantis_compare_prep")
        cmp_wb_b = self.kernels.backend_for("mantis_compare_writeback")
        cmp_dec_b = self.kernels.backend_for("mantis_compare_decode")
        cheb_synth_b = self.kernels.backend_for("chameleon_cheb_synth")
        ch_swiglu_b = self.kernels.backend_for("chameleon_swiglu")
        ode_lerp_b = self.kernels.backend_for("chameleon_ode_lerp")

        use_intra = self.cfg.intra_doc_mask if intra_doc_mask is None else bool(intra_doc_mask)
        block_mask = None
        dense_mask = None
        if cache is None and use_intra:
            doc_ids = compute_doc_ids(input_ids, eos_id=self.cfg.eos_id)
            if input_ids.is_cuda and t >= 128 and use_flex_mask:
                block_mask = self._document_mask(doc_ids)
            else:
                dense_mask = build_intra_doc_dense_mask(doc_ids)

        # 1. Prelude + 2. Four independent Sync layers + SyncAnchor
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

        # 4. Initialize 4 mHC lanes and run L continuous-depth Chebyshev virtual layers
        lanes = h_sync.unsqueeze(-2) + m.burrow_core.p_lane.to(h_sync.dtype).view(1, 1, self.cfg.k_lanes, -1)
        dt_scale = self.cfg.ode_dt_scale(c_req, ode_scale=ode_scale)

        in_autocast = torch.is_autocast_enabled(input_ids.device.type)
        work_dtype = (
            torch.get_autocast_dtype(input_ids.device.type)
            if in_autocast
            else self.cheb_burrow.w_q_basis.dtype
        )
        can_use_mat = (not self.training) and (not torch.is_grad_enabled())
        do_mat = (cache is not None) if use_materialized is None else bool(use_materialized)
        use_mat_now = can_use_mat and do_mat and c_req > 0

        mat_layers = (
            self.cheb_burrow.get_materialized(
                c_req, cheb_mode=cheb_mode, dtype=work_dtype, synth_backend=cheb_synth_b
            )
            if use_mat_now
            else None
        )
        coeffs = (
            None
            if use_mat_now
            else self.cheb_burrow.coefficients(c_req, cheb_mode=cheb_mode, device=input_ids.device)
        )

        use_ckpt_a = self.cfg.grad_checkpoint_burrow and self.training and torch.is_grad_enabled()
        use_ckpt_b = (
            (self.cfg.grad_checkpoint_compare or self.cfg.grad_checkpoint_burrow)
            and self.training
            and torch.is_grad_enabled()
        )
        use_custom_synth = (cheb_synth_b == "custom") and input_ids.is_cuda
        batched_layers = (
            self.cheb_burrow.synthesize_all(coeffs, work_dtype, synth_backend=cheb_synth_b)
            if (not use_mat_now and c_req > 0 and use_custom_synth and not (use_ckpt_a and not return_diagnostics))
            else None
        )
        basis_bank = (
            self.cheb_burrow.cast_basis_bank(work_dtype)
            if (not use_mat_now and c_req > 0 and not use_custom_synth)
            else None
        )
        rel_deltas: list[float] = []
        b_stats_list: list[dict[str, float]] = []

        for l in range(c_req):
            prev_bar = lanes.mean(dim=-2) if return_diagnostics else None

            # --- Virtual Gear A (depth-specialized Chebyshev weights) ---
            if mat_layers is not None:
                w_q_l, w_o_l, w_gate_l, w_up_l, w_down_l = mat_layers[l]
                lanes = self._virtual_gear_a_step(
                    lanes,
                    h_sync,
                    k_mem_full,
                    v_mem_full,
                    cos,
                    sin,
                    w_q=w_q_l,
                    w_o=w_o_l,
                    w_gate=w_gate_l,
                    w_up=w_up_l,
                    w_down=w_down_l,
                    dt_scale=dt_scale,
                    rmsnorm_backend=rmsnorm_b,
                    swiglu_backend=swiglu_b,
                    sinkhorn_backend=sinkhorn_b,
                    mhc_scatter_backend=mhc_sc_b,
                    mhc_mix_backend=mhc_mw_b,
                    block_mask=block_mask,
                    dense_mask=dense_mask,
                    is_cached=cache is not None,
                    start_pos=start_pos,
                    collapse_lanes=collapse_lanes,
                )
            elif batched_layers is not None:
                lanes = self._virtual_gear_a_step(
                    lanes,
                    h_sync,
                    k_mem_full,
                    v_mem_full,
                    cos,
                    sin,
                    w_q=batched_layers[0][l],
                    w_o=batched_layers[1][l],
                    w_gate=batched_layers[2][l],
                    w_up=batched_layers[3][l],
                    w_down=batched_layers[4][l],
                    dt_scale=dt_scale,
                    rmsnorm_backend=rmsnorm_b,
                    swiglu_backend=swiglu_b,
                    sinkhorn_backend=sinkhorn_b,
                    mhc_scatter_backend=mhc_sc_b,
                    mhc_mix_backend=mhc_mw_b,
                    block_mask=block_mask,
                    dense_mask=dense_mask,
                    is_cached=cache is not None,
                    start_pos=start_pos,
                    collapse_lanes=collapse_lanes,
                )
            else:
                assert coeffs is not None
                c_l = coeffs[l]
                if use_ckpt_a and not return_diagnostics:
                    if use_custom_synth:

                        def _ckpt_a_custom(st, hs, km, vm, cf):
                            wq, wo, wg, wu, wd = self.cheb_burrow.synthesize_layer(
                                cf, work_dtype, synth_backend=cheb_synth_b
                            )
                            return self._virtual_gear_a_step(
                                st,
                                hs,
                                km,
                                vm,
                                cos,
                                sin,
                                w_q=wq,
                                w_o=wo,
                                w_gate=wg,
                                w_up=wu,
                                w_down=wd,
                                dt_scale=dt_scale,
                                rmsnorm_backend=rmsnorm_b,
                                swiglu_backend=swiglu_b,
                                sinkhorn_backend=sinkhorn_b,
                                mhc_scatter_backend=mhc_sc_b,
                                mhc_mix_backend=mhc_mw_b,
                                block_mask=block_mask,
                                dense_mask=dense_mask,
                                is_cached=cache is not None,
                                start_pos=start_pos,
                                collapse_lanes=collapse_lanes,
                            )

                        lanes = checkpoint(
                            _ckpt_a_custom,
                            lanes,
                            h_sync,
                            k_mem_full,
                            v_mem_full,
                            c_l,
                            use_reentrant=False,
                        )
                    else:
                        assert basis_bank is not None

                        def _ckpt_a(st, hs, km, vm, cf, wqb, wob, wgb, wub, wdb):
                            wq, wo, wg, wu, wd = self.cheb_burrow.synthesize_layer(
                                cf,
                                work_dtype,
                                basis_bank=(wqb, wob, wgb, wub, wdb),
                            )
                            return self._virtual_gear_a_step(
                                st,
                                hs,
                                km,
                                vm,
                                cos,
                                sin,
                                w_q=wq,
                                w_o=wo,
                                w_gate=wg,
                                w_up=wu,
                                w_down=wd,
                                dt_scale=dt_scale,
                                rmsnorm_backend=rmsnorm_b,
                                swiglu_backend=swiglu_b,
                                sinkhorn_backend=sinkhorn_b,
                                mhc_scatter_backend=mhc_sc_b,
                                mhc_mix_backend=mhc_mw_b,
                                block_mask=block_mask,
                                dense_mask=dense_mask,
                                is_cached=cache is not None,
                                start_pos=start_pos,
                                collapse_lanes=collapse_lanes,
                            )

                        lanes = checkpoint(
                            _ckpt_a,
                            lanes,
                            h_sync,
                            k_mem_full,
                            v_mem_full,
                            c_l,
                            *basis_bank,
                            use_reentrant=False,
                        )
                else:
                    w_q_l, w_o_l, w_gate_l, w_up_l, w_down_l = self.cheb_burrow.synthesize_layer(
                        c_l,
                        work_dtype,
                        basis_bank=basis_bank,
                        synth_backend=cheb_synth_b,
                    )
                    lanes = self._virtual_gear_a_step(
                        lanes,
                        h_sync,
                        k_mem_full,
                        v_mem_full,
                        cos,
                        sin,
                        w_q=w_q_l,
                        w_o=w_o_l,
                        w_gate=w_gate_l,
                        w_up=w_up_l,
                        w_down=w_down_l,
                        dt_scale=dt_scale,
                        rmsnorm_backend=rmsnorm_b,
                        swiglu_backend=swiglu_b,
                        sinkhorn_backend=sinkhorn_b,
                        mhc_scatter_backend=mhc_sc_b,
                        mhc_mix_backend=mhc_mw_b,
                        block_mask=block_mask,
                        dense_mask=dense_mask,
                        is_cached=cache is not None,
                        start_pos=start_pos,
                        collapse_lanes=collapse_lanes,
                    )

            # --- Gear B (`CompareLanes`, ODE-scaled when dt_scale != 1.0) ---
            run_b = not (gear == "skip" or (gear == "skip_last" and l == c_req - 1))
            if run_b:
                lanes_pre_b = lanes
                if use_ckpt_b and not return_diagnostics:

                    def _ckpt_b(st):
                        out_b, _ = self.compare(
                            st,
                            mode=gear,
                            swiglu_backend=swiglu_b,
                            prep_backend=cmp_prep_b,
                            writeback_backend=cmp_wb_b,
                            decode_backend=cmp_dec_b,
                            return_stats=False,
                        )
                        return out_b

                    lanes_b = checkpoint(_ckpt_b, lanes_pre_b, use_reentrant=False)
                    stats_b = None
                else:
                    lanes_b, stats_b = self.compare(
                        lanes_pre_b,
                        mode=gear,
                        swiglu_backend=swiglu_b,
                        prep_backend=cmp_prep_b,
                        writeback_backend=cmp_wb_b,
                        decode_backend=cmp_dec_b,
                        return_stats=return_diagnostics,
                    )
                if dt_scale != 1.0:
                    if ode_lerp_b == "custom" and lanes_pre_b.is_cuda:
                        lanes = get_op("chameleon_ode_lerp", ode_lerp_b)(lanes_pre_b, lanes_b, dt_scale)  # type: ignore[arg-type]
                    else:
                        lanes = (lanes_pre_b.float() + dt_scale * (lanes_b.float() - lanes_pre_b.float())).to(
                            lanes_pre_b.dtype
                        )
                else:
                    lanes = lanes_b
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
        if ch_swiglu_b == "custom" and z.is_cuda:
            h_coda = x + coda.w_down(
                get_op("chameleon_swiglu", ch_swiglu_b)(coda.w_gate(z), coda.w_up(z))  # type: ignore[arg-type]
            )
        else:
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
                    "cheb_mode": cheb_mode,
                    "dt_scale": dt_scale,
                    "burrow_last_rel_delta": rel_deltas[-1] if rel_deltas else 0.0,
                    "lane_mean_offdiag_cos": float(gram[off_mask].mean().item()),
                    "lane_rms_min": float(lane_rms_per.min().item()),
                    "lane_rms_max": float(lane_rms_per.max().item()),
                    "h_sync_rms": float(h_sync.detach().float().pow(2).mean().sqrt().item()),
                    "pooled_rms": float(pooled.detach().float().pow(2).mean().sqrt().item()),
                    "compare_by_cycle": b_stats_list,
                    **self.cheb_burrow.basis_diagnostics(c_req, cheb_mode=cheb_mode),
                }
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
        cheb_mode: ChebMode = "normal",
        ode_scale: bool | None = None,
        normalize: bool | None = None,
        alpha: float | None = None,
        return_diagnostics: bool = False,
        collapse_lanes: bool = False,
        compare_options: Any = None,
        track_load: bool = False,
        active_mask: torch.Tensor | None = None,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
        use_materialized: bool | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any] | None]:
        h_out, _, diag = self.forward_hidden(
            input_ids,
            cycles=cycles,
            cache=cache,
            prefix_only=prefix_only,
            gear=gear,
            cheb_mode=cheb_mode,
            ode_scale=ode_scale,
            normalize=normalize,
            alpha=alpha,
            return_diagnostics=return_diagnostics,
            collapse_lanes=collapse_lanes,
            compare_options=compare_options,
            track_load=track_load,
            active_mask=active_mask,
            intra_doc_mask=intra_doc_mask,
            use_flex_mask=use_flex_mask,
            use_materialized=use_materialized,
        )
        if h_out is None:
            return None, None, diag
        logits = F.linear(h_out, self.tok_emb.weight)
        loss: torch.Tensor | None = None
        if targets is not None:
            ce_backend = self.kernels.backend_for("cross_entropy")
            ce_fn = get_op("cross_entropy", ce_backend)  # type: ignore[arg-type]
            if ce_backend == "ref":
                loss = ce_fn(logits, targets)
            else:
                loss = ce_fn(h_out, self.tok_emb.weight, targets)
        return logits, loss, diag

    @torch.no_grad()
    def routing_diagnostics(self, ids: torch.Tensor, active_mask: torch.Tensor) -> dict[str, Any]:
        del active_mask
        _, _, stats = self.forward_hidden(
            ids,
            cycles=self.cfg.default_eval_cycles,
            return_diagnostics=True,
            use_flex_mask=False,
        )
        assert stats is not None
        return {
            k: stats[k]
            for k in (
                "basis_down_mean_abs_cos",
                "basis_q_mean_abs_cos",
                "basis_gate_mean_abs_cos",
                "coeff_start_end_cos",
                "coeff_step_tv",
                "lane_mean_offdiag_cos",
                "burrow_last_rel_delta",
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
        cheb_mode: ChebMode = "normal",
        ode_scale: bool | None = None,
        compare_options: Any = None,
    ) -> torch.Tensor:
        b, p_len = prompt_ids.shape
        if not p_len or max_new_tokens < 0:
            raise ValueError("Expected a nonempty prompt and nonnegative generation length")
        if compare_options is not None:
            raise ValueError(f"Chameleon38Transformer does not support compare_options={compare_options!r}")
        if max_new_tokens == 0:
            return prompt_ids[:, :0]

        device = prompt_ids.device
        param_dtype = next(self.parameters()).dtype
        use_cuda_bf16 = device.type == "cuda" and param_dtype == torch.float32
        cache_dtype = torch.bfloat16 if use_cuda_bf16 else param_dtype
        c_ans = self.cfg.default_eval_cycles if cycles_answer is None else int(cycles_answer)
        cache = self.make_cache(batch_size=b, max_seq_len=p_len + max_new_tokens + 1, dtype=cache_dtype, device=device)

        step_kw = {"gear": gear, "cheb_mode": cheb_mode, "ode_scale": ode_scale}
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
