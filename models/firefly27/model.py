"""Firefly-27M (`27,144,888` params) — Kuramoto Phase-Synchronized Unitary Oscillator Loop.

Architecture:
  - Front End: Trapdoor-24M donor (`Prelude(1,024)` + shared `Sync(1,024) x 4` + `SyncAnchor` + `MemoryLatch`,
    fixed `12.0 MiB` BF16 KV cache @ `B=1, T=2,048`) with static entity phase rotation `phi_k` applied to the
    50% Content-NoPE slice `K_mem[..., 32:64]` before caching (`0` extra KV cache bytes).
  - Explicit Per-Cycle Ordering (`Gear A -> Gear B`):
      * Gear A (Phase-Modulated Fetch & Route): compute dynamic query phase `phi_q` from `sin(Theta).mean(lane)`,
        apply strictly unitary 2x2 planar rotation to `Q_burrow[..., 32:64]`, execute native SDPA over
        phase-rotated `(K_mem, V_mem)` (computing `sum_p r_{q,p} r_{k,p} cos(alpha_{q,p} - alpha_{k,p} + phi_{q,p} - phi_{k,p})`)
        + Trapdoor-24M 4-lane Sinkhorn `mHC` + `32+1` top-2 Micro-MoE.
      * Gear B (Rank-32 Kuramoto Synchronization & Unitary Rotation): evolve `4 x 256` FP32 oscillator phases
        via exact O(n_osc * R) trigonometric Kuramoto coupling, apply strictly unitary 2x2 planar rotation
        to all 4 lanes (`||L_rot||_2 == ||L||_2`), and refine with Phase-Gated SwiGLU (`d_ff_phase = 1,024`).
  - Exit: Weighted 4-lane readout -> `RMS(pool) + 0.1 * RMS(h_sync)` -> Coda SwiGLU (1,280) -> Final norm.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import nullcontext
from typing import Any, Literal, get_args

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import models.firefly27.kernels  # noqa: F401
import models.trapdoor24.kernels  # noqa: F401
from models.firefly27.config import FIREFLY27_ARCH, Firefly27ModelConfig
from models.mantis50.model import Mantis50Transformer
from models.mantis_turbo.model import _switch_rate, exit_boundary
from models.trapdoor24.model import (
    Trapdoor24KVCache,
    TrapdoorMemoryLatch,
    _cached_causal_sdpa,
    apply_partial_rope_single,
    intra_doc_sdpa,
    parameter_free_rms,
)
from shared.blocks import build_intra_doc_dense_mask, compute_doc_ids
from shared.kernels.registry import KernelConfig, get_op

PhaseMode = Literal["normal", "zero_nope_phase", "uncoupled", "scramble_theta"]


def apply_nope_phase_rotation(x: torch.Tensor, phi: torch.Tensor, rotary_dim: int) -> torch.Tensor:
    """Apply strictly unitary 2x2 planar phase rotations to the Content-NoPE slice `x[..., rotary_dim:]` in FP32.

    For 2D content pairs with polar representations `(r_q, alpha_q)` and `(r_k, alpha_k)`, rotating query and
    key slices by `phi_q` and `phi_k` yields phase-modulated content attention scores
    `sum_p r_{q,p} r_{k,p} cos(alpha_{q,p} - alpha_{k,p} + phi_{q,p} - phi_{k,p})`.

    Args:
        x: `[B, H, T, head_dim]` query or key tensor after positional partial RoPE on `0:rotary_dim`.
        phi: `[B, H, T, (head_dim - rotary_dim) // 2]` phase angles in radians.
        rotary_dim: index where the NoPE slice starts (32 for 50% partial RoPE with `head_dim=64`).
    """
    x_rope = x[..., :rotary_dim]
    x_nope = x[..., rotary_dim:]
    with torch.autocast(device_type=x.device.type, enabled=False):
        x_f = x_nope.float()
        phi_f = phi.float()
        c = torch.cos(phi_f)
        s = torch.sin(phi_f)
        x_even = x_f[..., 0::2]
        x_odd = x_f[..., 1::2]
        rot_even = x_even * c - x_odd * s
        rot_odd = x_even * s + x_odd * c
        x_nope_rot = torch.stack((rot_even, rot_odd), dim=-1).flatten(-2).to(x.dtype)
    return torch.cat((x_rope, x_nope_rot), dim=-1)


class KuramotoOscillatorGear(nn.Module):
    """Rank-32 Kuramoto oscillator network, Content-NoPE phase binding heads, and Phase-Gated SwiGLU."""

    def __init__(self, cfg: Firefly27ModelConfig) -> None:
        super().__init__()
        self.d_model = int(cfg.d_model)
        self.k_lanes = int(cfg.k_lanes)
        self.n_osc = int(cfg.n_osc)
        self.n_q_heads = int(cfg.n_q_heads)
        self.n_kv_heads = int(cfg.n_kv_heads)
        self.n_nope_pairs = int(cfg.n_nope_pairs)
        self.kuramoto_rank = int(cfg.kuramoto_rank)
        self.d_ff_phase = int(cfg.d_ff_phase)
        self.eps = float(cfg.rmsnorm_eps)
        self.omega_init_span = float(cfg.omega_init_span)
        self.g_lane_init_offdiag = float(cfg.g_lane_init_offdiag)

        # 1. Initial Phase Seeder: W_theta0 [K * n_osc, d_model]
        self.w_theta0 = nn.Linear(self.d_model, self.k_lanes * self.n_osc, bias=False)

        # 2. Content-NoPE Latch Key & Dynamic Query Phase Heads
        self.w_k_phase = nn.Linear(self.d_model, self.n_kv_heads * self.n_nope_pairs, bias=False)
        self.w_q_phase = nn.Linear(self.n_osc, self.n_q_heads * self.n_nope_pairs, bias=False)

        # 3. Natural Frequency Drive: W_omega [n_osc, d_model] + b_omega [K, n_osc]
        self.w_omega = nn.Linear(self.d_model, self.n_osc, bias=False)
        self.b_omega = nn.Parameter(torch.empty(self.k_lanes, self.n_osc))

        # 4. Rank-R Kuramoto Coupling: A_osc [n_osc, R], B_osc [n_osc, R], G_lane [K, K]
        self.a_osc = nn.Parameter(torch.empty(self.n_osc, self.kuramoto_rank))
        self.b_osc = nn.Parameter(torch.empty(self.n_osc, self.kuramoto_rank))
        self.g_lane = nn.Parameter(torch.empty(self.k_lanes, self.k_lanes))

        # 5. Phase-Gated SwiGLU (separate W_gate & W_up for Muon orthogonalization)
        self.w_gate = nn.Linear(self.d_model, self.d_ff_phase, bias=False)
        self.w_up = nn.Linear(self.d_model, self.d_ff_phase, bias=False)
        self.w_down = nn.Linear(self.d_ff_phase, self.d_model, bias=False)

        # Deterministic per-cycle permutations for `phase_mode="scramble_theta"` (non-persistent)
        self._scramble_cache: dict[tuple[int, torch.device], torch.Tensor] = {}

        self.reset_parameters(cfg.init_std, cfg.residual_init_std)

    def reset_parameters(self, init_std: float, resid_std: float) -> None:
        nn.init.normal_(self.w_theta0.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_k_phase.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_q_phase.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_omega.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.a_osc, mean=0.0, std=init_std)
        nn.init.normal_(self.b_osc, mean=0.0, std=init_std)
        nn.init.normal_(self.w_gate.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_up.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_down.weight, mean=0.0, std=resid_std)
        with torch.no_grad():
            # Uniformly spaced natural frequencies across [-0.15, 0.15] per lane/oscillator
            lin = torch.linspace(
                -self.omega_init_span,
                self.omega_init_span,
                self.k_lanes * self.n_osc,
                dtype=torch.float32,
            ).view(self.k_lanes, self.n_osc)
            self.b_omega.copy_(lin)
            eye = torch.eye(self.k_lanes, dtype=torch.float32)
            self.g_lane.copy_(self.g_lane_init_offdiag * (1.0 - eye))

    def _scramble_perm(self, cycle_idx: int, device: torch.device) -> torch.Tensor:
        key = (int(cycle_idx), device)
        perm = self._scramble_cache.get(key)
        if perm is None or perm.is_inference():
            # Build outside inference_mode so cached indices remain usable when returning to autograd.
            with torch.inference_mode(False), torch.no_grad():
                gen = torch.Generator(device="cpu")
                gen.manual_seed(1729 + 97 * int(cycle_idx))
                perm = torch.randperm(self.n_osc, generator=gen).to(device)
            self._scramble_cache[key] = perm
        return perm

    def key_phase_raw(self, z_mem: torch.Tensor) -> torch.Tensor:
        """Compute raw Latch key phase projections `[B, T, n_kv_heads, n_nope_pairs]` before `pi * tanh`."""
        b, t, _ = z_mem.shape
        return self.w_k_phase(z_mem).view(b, t, self.n_kv_heads, self.n_nope_pairs)

    def key_phase(self, z_mem: torch.Tensor) -> torch.Tensor:
        """Compute static Latch key entity phases `phi_k [B, n_kv_heads, T, n_nope_pairs]` in FP32."""
        raw = self.key_phase_raw(z_mem)
        with torch.autocast(device_type=z_mem.device.type, enabled=False):
            return (math.pi * torch.tanh(raw.float())).transpose(1, 2)

    def init_theta(self, h_sync: torch.Tensor, *, rms_free_backend: str = "torch") -> torch.Tensor:
        """Seed initial oscillator phases `Theta^{(0)} [B, T, K, n_osc]` in FP32 `(-pi, pi)`."""
        b, t, _ = h_sync.shape
        rms_free_fn = get_op("firefly_rms_free", rms_free_backend)  # type: ignore[arg-type]
        u_sync = rms_free_fn(h_sync, self.eps)
        raw = self.w_theta0(u_sync)
        with torch.autocast(device_type=h_sync.device.type, enabled=False):
            return (math.pi * torch.tanh(raw.float())).view(b, t, self.k_lanes, self.n_osc)

    def query_phase_raw(
        self,
        theta: torch.Tensor,
        *,
        dtype: torch.dtype,
        phase_mode: PhaseMode,
        theta_sin_mean_backend: str = "torch",
    ) -> torch.Tensor | None:
        """Compute dynamic Burrow query phases `[B, T, n_q_heads, n_nope_pairs]` for fused Q-norm/RoPE/phase."""
        if phase_mode == "zero_nope_phase":
            return None
        b, t = theta.shape[:2]
        sin_mean_fn = get_op("firefly_theta_sin_mean", theta_sin_mean_backend)  # type: ignore[arg-type]
        sin_mean = sin_mean_fn(theta, dtype)
        return self.w_q_phase(sin_mean).view(b, t, self.n_q_heads, self.n_nope_pairs)

    def query_phase(
        self, theta: torch.Tensor, *, dtype: torch.dtype, phase_mode: PhaseMode
    ) -> torch.Tensor | None:
        """Compute dynamic Burrow query phases `phi_q [B, n_q_heads, T, n_nope_pairs]` in FP32."""
        raw = self.query_phase_raw(theta, dtype=dtype, phase_mode=phase_mode)
        if raw is None:
            return None
        with torch.autocast(device_type=theta.device.type, enabled=False):
            return raw.float().transpose(1, 2)

    @staticmethod
    def unitary_rotate_lanes(lanes: torch.Tensor, d_theta: torch.Tensor) -> torch.Tensor:
        """Apply strictly unitary 2x2 planar rotation by `d_theta` to lane pairs in FP32."""
        with torch.autocast(device_type=lanes.device.type, enabled=False):
            l_f = lanes.float()
            d_f = d_theta.float()
            cd = torch.cos(d_f)
            sd = torch.sin(d_f)
            x_even = l_f[..., 0::2]
            x_odd = l_f[..., 1::2]
            return torch.stack((x_even * cd - x_odd * sd, x_even * sd + x_odd * cd), dim=-1).flatten(-2)

    @staticmethod
    def order_parameters(theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(r_sync_coh [B, T], r_cross_lane [B, T])` Kuramoto order parameters in `[0, 1]`."""
        with torch.autocast(device_type=theta.device.type, enabled=False):
            t_f = theta.float()
            c = torch.cos(t_f)
            s = torch.sin(t_f)
            r_global = (c.mean(dim=(-2, -1)).pow(2) + s.mean(dim=(-2, -1)).pow(2)).clamp_min(1e-12).sqrt()
            r_lane = (c.mean(dim=-2).pow(2) + s.mean(dim=-2).pow(2)).clamp_min(1e-12).sqrt().mean(dim=-1)
            return r_global, r_lane

    def step(
        self,
        lanes: torch.Tensor,
        theta: torch.Tensor,
        *,
        cycle_idx: int,
        phase_mode: PhaseMode,
        swiglu_backend: str,
        rms_free_backend: str = "torch",
        kuramoto_step_backend: str = "torch",
        unitary_rot_add_backend: str = "torch",
        phase_swiglu_backend: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute one rank-R Kuramoto phase update + unitary 2x2 rotation + Phase-Gated SwiGLU.

        Returns `(lanes_next [B,T,K,D], theta_next [B,T,K,n_osc] FP32, d_theta [B,T,K,n_osc] FP32)`.
        """
        rms_free_fn = get_op("firefly_rms_free", rms_free_backend)  # type: ignore[arg-type]
        u_lane = rms_free_fn(lanes, self.eps)
        omega_raw = self.w_omega(u_lane)

        theta_in = theta
        if phase_mode == "scramble_theta":
            perm = self._scramble_perm(cycle_idx, theta_in.device)
            theta_in = theta_in.index_select(-1, perm)

        kuramoto_fn = get_op("firefly_kuramoto_step", kuramoto_step_backend)  # type: ignore[arg-type]
        theta_next, d_theta, u_rot = kuramoto_fn(
            lanes,
            theta_in,
            omega_raw,
            self.b_omega,
            self.a_osc,
            self.b_osc,
            self.g_lane,
            eps=self.eps,
            uncoupled=(phase_mode == "uncoupled"),
        )

        # Phase-Gated SwiGLU runs under active autocast (BF16 Tensor Cores on CUDA)
        if phase_swiglu_backend is not None and phase_swiglu_backend != "torch":
            swiglu_fn = get_op("firefly_swiglu", phase_swiglu_backend)  # type: ignore[arg-type]
        else:
            swiglu_fn = get_op("swiglu", swiglu_backend)  # type: ignore[arg-type]
        delta = self.w_down(swiglu_fn(self.w_gate(u_rot), self.w_up(u_rot)))

        rot_add_fn = get_op("firefly_unitary_rot_add", unitary_rot_add_backend)  # type: ignore[arg-type]
        lanes_next = rot_add_fn(lanes, d_theta, delta)
        return lanes_next, theta_next, d_theta


class PhaseRotatedMemoryLatch(TrapdoorMemoryLatch):
    """Hookable TrapdoorMemoryLatch that applies static Content-NoPE key phase rotation inside `forward()`."""

    @classmethod
    def from_latch(cls, latch: TrapdoorMemoryLatch) -> PhaseRotatedMemoryLatch:
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.n_kv_heads = latch.n_kv_heads
        obj.head_dim = latch.head_dim
        obj.rotary_dim = latch.rotary_dim
        obj.norm = latch.norm
        obj.wk = latch.wk
        obj.wv = latch.wv
        obj.k_norm = latch.k_norm
        return obj

    def forward(
        self,
        h_sync: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        rmsnorm_backend: str,
        key_phase_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        key_phase_raw_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        qnorm_rope_phase_backend: str = "torch",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, _ = h_sync.shape
        z = self.norm(h_sync, rmsnorm_backend)
        v = self.wv(z).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if key_phase_raw_fn is not None:
            k_proj = self.wk(z).view(b, t, self.n_kv_heads, self.head_dim)
            phi_k_raw = key_phase_raw_fn(z)
            qnorm_fn = get_op("firefly_qnorm_rope_phase", qnorm_rope_phase_backend)  # type: ignore[arg-type]
            k = qnorm_fn(
                k_proj,
                self.k_norm.weight,
                cos,
                sin,
                phi_k_raw,
                self.rotary_dim,
                eps=self.k_norm.eps,
                apply_pi_tanh=True,
            )
            return k, v
        k = self.wk(z).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        k = apply_partial_rope_single(self.k_norm(k), cos, sin, self.rotary_dim)
        if key_phase_fn is not None:
            phi_k = key_phase_fn(z)
            k = apply_nope_phase_rotation(k, phi_k, self.rotary_dim)
        return k, v


class Firefly27Transformer(Mantis50Transformer):
    """Firefly-27M (`27,144,888` params) — Kuramoto Phase-Synchronized Unitary Oscillator Loop."""

    ARCH = FIREFLY27_ARCH
    prefix_cycles = 0

    def __init__(self, cfg: Firefly27ModelConfig, kernels: KernelConfig | None = None) -> None:
        super().__init__(cfg, kernels)
        assert self.base.burrow_core is not None and self.base.burrow_core.uses_mhc
        assert self.base.latch is not None
        # Wrap Trapdoor24's latch in-place (preserving exact state_dict keys) so hooks observe phase-rotated K_mem.
        self.base.latch = PhaseRotatedMemoryLatch.from_latch(self.base.latch)
        # Replace Mantis-Turbo's CompareLanes with Firefly-27M's Kuramoto Oscillator Gear.
        self.compare = None  # type: ignore[assignment]
        self.kuramoto = KuramotoOscillatorGear(cfg)

    def _moe_weight_cache(self, device: torch.device, *, n_tokens: int, cycles: int):
        assert self.base.burrow_core is not None
        if cycles <= 0 or n_tokens <= 1 or not (device.type == "cuda" and hasattr(F, "grouped_mm")):
            return nullcontext()
        mm_dtype = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else next(self.parameters()).dtype
        )
        return self.base.burrow_core.moe.grouped_weight_cache(mm_dtype, fuse_gate_up=True)

    def param_groups(
        self,
        weight_decay: float,
        *,
        use_muon: bool = False,
        muon_weight_decay: float = 0.05,
        core_lr_mult: float = 1.0,
    ) -> list[dict[str, Any]]:
        """Disjoint Muon/AdamW groups: Trapdoor24 trunk/MoE + Phase SwiGLU -> Muon; phase heads/Kuramoto -> AdamW (`G_lane`, `b_omega` no-decay)."""
        groups = self.base.param_groups(
            weight_decay,
            use_muon=use_muon,
            muon_weight_decay=muon_weight_decay,
            core_lr_mult=core_lr_mult,
        )

        kr = self.kuramoto
        muon_core: list[nn.Parameter] = [
            kr.w_gate.weight,
            kr.w_up.weight,
            kr.w_down.weight,
        ]
        adam_decay: list[nn.Parameter] = [
            kr.w_theta0.weight,
            kr.w_k_phase.weight,
            kr.w_q_phase.weight,
            kr.w_omega.weight,
            kr.a_osc,
            kr.b_osc,
        ]
        adam_nodecay: list[nn.Parameter] = [
            kr.b_omega,
            kr.g_lane,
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

    def _latch_with_key_phase(
        self,
        h_sync: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        rmsnorm_backend: str,
        qnorm_rope_phase_backend: str = "torch",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run PhaseRotatedMemoryLatch so module hooks observe the phase-rotated `(K_mem, V_mem)`."""
        latch = self.base.latch
        assert isinstance(latch, PhaseRotatedMemoryLatch)
        return latch(
            h_sync,
            cos,
            sin,
            rmsnorm_backend=rmsnorm_backend,
            key_phase_raw_fn=self.kuramoto.key_phase_raw,
            qnorm_rope_phase_backend=qnorm_rope_phase_backend,
        )

    def _mhc_weights(
        self,
        lanes: torch.Tensor,
        h_sync: torch.Tensor,
        *,
        collapse_lanes: bool,
        sinkhorn_backend: str,
        mhc_prep_backend: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bc = self.base.burrow_core
        assert bc is not None and bc.mhc is not None
        if collapse_lanes or mhc_prep_backend == "torch":
            return bc.mhc(lanes, h_sync, collapse_lanes=collapse_lanes, sinkhorn_backend=sinkhorn_backend)
        b, t, k, _ = lanes.shape
        prep_fn = get_op("firefly_mhc_prep", mhc_prep_backend)  # type: ignore[arg-type]
        lanes_rms, delta_rms = prep_fn(lanes, h_sync, bc.mhc.rmsnorm_eps)
        sig = bc.mhc.w_sig(lanes_rms).reshape(b, t, k * bc.mhc.w_sig.out_features)
        d_feat = bc.mhc.w_delta(delta_rms)
        raw = bc.mhc.w_out(F.silu(bc.mhc.w_h(torch.cat((sig, d_feat), dim=-1)))).float()
        m_log, aa_log, ba_log, am_log, bm_log, g_log = torch.split(raw, [k * k, k, k, k, k, k], dim=-1)
        sinkhorn_fn = get_op("trapdoor_sinkhorn", sinkhorn_backend)  # type: ignore[arg-type]
        m_mat = sinkhorn_fn(m_log.view(b, t, k, k), bc.mhc.sinkhorn_iters)
        return (
            m_mat,
            F.softmax(aa_log, dim=-1),
            torch.sigmoid(ba_log),
            F.softmax(am_log, dim=-1),
            torch.sigmoid(bm_log),
            torch.sigmoid(g_log),
        )

    def _burrow_phase_cross_attn(
        self,
        z_a: torch.Tensor,
        k_mem: torch.Tensor,
        v_mem: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        phi_q_raw: torch.Tensor | None,
        *,
        qnorm_rope_phase_backend: str,
        block_mask: Any,
        dense_mask: torch.Tensor | None,
        is_cached: bool,
        start_pos: int,
    ) -> torch.Tensor:
        bc = self.base.burrow_core
        assert bc is not None
        b, t, _ = z_a.shape
        q_proj = bc.wq(z_a).view(b, t, bc.n_q_heads, bc.head_dim)
        qnorm_fn = get_op("firefly_qnorm_rope_phase", qnorm_rope_phase_backend)  # type: ignore[arg-type]
        q = qnorm_fn(
            q_proj,
            bc.q_norm.weight,
            cos,
            sin,
            phi_q_raw,
            bc.rotary_dim,
            eps=bc.q_norm.eps,
            apply_pi_tanh=False,
        )
        if is_cached:
            attn_out = _cached_causal_sdpa(q, k_mem, v_mem, start_pos, dense_mask=dense_mask)
        else:
            attn_out = intra_doc_sdpa(q, k_mem, v_mem, block_mask=block_mask, dense_mask=dense_mask, is_causal=True)
        return bc.wo(attn_out.transpose(1, 2).contiguous().view(b, t, bc.n_q_heads * bc.head_dim))

    def _gear_a_step(
        self,
        lanes: torch.Tensor,
        theta: torch.Tensor,
        h_sync: torch.Tensor,
        k_mem: torch.Tensor,
        v_mem: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        phase_mode: PhaseMode,
        rmsnorm_backend: str,
        swiglu_backend: str,
        sinkhorn_backend: str,
        mhc_scatter_backend: str,
        mhc_mix_backend: str,
        moe_decode_backend: str,
        mhc_prep_backend: str = "torch",
        lane_combine_backend: str = "torch",
        qnorm_rope_phase_backend: str = "torch",
        theta_sin_mean_backend: str = "torch",
        block_mask: Any,
        dense_mask: torch.Tensor | None,
        is_cached: bool,
        start_pos: int,
        collapse_lanes: bool,
        frozen_idx: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gear A: Phase-Bound Latch Cross-Attention + 4-lane Sinkhorn mHC + 32+1 top-2 Micro-MoE."""
        bc = self.base.burrow_core
        assert bc is not None and bc.mhc is not None
        m_mat, alpha_a, beta_a, alpha_m, beta_m, gamma = self._mhc_weights(
            lanes,
            h_sync,
            collapse_lanes=collapse_lanes,
            sinkhorn_backend=sinkhorn_backend,
            mhc_prep_backend=mhc_prep_backend,
        )
        if lane_combine_backend != "torch":
            lc_fn = get_op("firefly_lane_combine_rmsnorm", lane_combine_backend)  # type: ignore[arg-type]
            z_a = lc_fn(lanes, alpha_a, bc.attn_norm.weight, bc.attn_norm.eps)
        else:
            u_a = (lanes.float() * alpha_a.unsqueeze(-1)).sum(dim=-2).to(lanes.dtype)
            z_a = bc.attn_norm(u_a, rmsnorm_backend)
        phi_q_raw = self.kuramoto.query_phase_raw(
            theta,
            dtype=lanes.dtype,
            phase_mode=phase_mode,
            theta_sin_mean_backend=theta_sin_mean_backend,
        )
        d_attn = self._burrow_phase_cross_attn(
            z_a,
            k_mem,
            v_mem,
            cos,
            sin,
            phi_q_raw,
            qnorm_rope_phase_backend=qnorm_rope_phase_backend,
            block_mask=block_mask,
            dense_mask=dense_mask,
            is_cached=is_cached,
            start_pos=start_pos,
        )
        sc_fn = get_op("trapdoor_mhc_scatter_combine", mhc_scatter_backend)  # type: ignore[arg-type]
        lanes_mid, u_m = sc_fn(lanes, d_attn, beta_a, alpha_m)

        z_m = bc.mlp_norm(u_m, rmsnorm_backend)
        d_moe, idx = bc.moe(
            z_m,
            u_m - h_sync,
            swiglu_backend=swiglu_backend,
            moe_decode_backend=moe_decode_backend,
            frozen_idx=frozen_idx,
            track_load=False,
        )
        mw_fn = get_op("trapdoor_mhc_mix_writeback", mhc_mix_backend)  # type: ignore[arg-type]
        lanes_a = mw_fn(lanes_mid, m_mat, h_sync, d_moe, gamma, beta_m)
        return lanes_a, idx

    def _gear_b_step(
        self,
        lanes: torch.Tensor,
        theta: torch.Tensor,
        *,
        cycle_idx: int,
        phase_mode: PhaseMode,
        swiglu_backend: str,
        rms_free_backend: str = "torch",
        kuramoto_step_backend: str = "torch",
        unitary_rot_add_backend: str = "torch",
        phase_swiglu_backend: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gear B: Rank-32 Kuramoto Synchronization + Unitary 2x2 Rotation + Phase-Gated SwiGLU."""
        return self.kuramoto.step(
            lanes,
            theta,
            cycle_idx=cycle_idx,
            phase_mode=phase_mode,
            swiglu_backend=swiglu_backend,
            rms_free_backend=rms_free_backend,
            kuramoto_step_backend=kuramoto_step_backend,
            unitary_rot_add_backend=unitary_rot_add_backend,
            phase_swiglu_backend=phase_swiglu_backend,
        )

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        cycles: int | None = None,
        cache: Trapdoor24KVCache | None = None,
        prefix_only: bool = False,
        phase_mode: PhaseMode = "normal",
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
    ) -> tuple[torch.Tensor | None, None, dict[str, Any] | None]:
        """Forward pass returning `(final_hidden, None, diagnostics)` (or `(None, None, None)` if `prefix_only`)."""
        if phase_mode not in get_args(PhaseMode):
            raise ValueError(f"Unknown phase_mode {phase_mode!r}")
        if compare_options is not None:
            raise ValueError(f"Firefly27Transformer does not support compare_options={compare_options!r}")

        b, t = input_ids.shape
        diag_mask: torch.Tensor | None = None
        if active_mask is not None:
            diag_mask = active_mask.to(device=input_ids.device, dtype=torch.bool)
            if diag_mask.shape != (b, t):
                raise ValueError(f"Expected active_mask shape {(b, t)}, got {tuple(diag_mask.shape)}")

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
        ff_kuramoto_b = self.kernels.backend_for("firefly_kuramoto_step")
        ff_rot_add_b = self.kernels.backend_for("firefly_unitary_rot_add")
        ff_qnorm_b = self.kernels.backend_for("firefly_qnorm_rope_phase")
        ff_sin_mean_b = self.kernels.backend_for("firefly_theta_sin_mean")
        ff_rms_free_b = self.kernels.backend_for("firefly_rms_free")
        ff_mhc_prep_b = self.kernels.backend_for("firefly_mhc_prep")
        ff_lane_comb_b = self.kernels.backend_for("firefly_lane_combine_rmsnorm")
        ff_swiglu_b = self.kernels.backend_for("firefly_swiglu")
        bc = m.burrow_core

        use_intra = self.cfg.intra_doc_mask if intra_doc_mask is None else bool(intra_doc_mask)
        block_mask = None
        dense_mask = None
        if cache is not None:
            all_doc_ids = cache.update_doc_ids(input_ids, self.cfg.eos_id, start_pos)
            if use_intra:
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

        # 3. Causal Memory Latch with Static Key Entity Phase Rotation on Content-NoPE slice
        k_mem, v_mem = self._latch_with_key_phase(
            h_sync,
            cos,
            sin,
            rmsnorm_backend=rmsnorm_b,
            qnorm_rope_phase_backend=ff_qnorm_b,
        )
        if cache is not None:
            k_mem_full, v_mem_full = cache.update(cache.latch_bank_idx, k_mem, v_mem, start_pos)
            cache.seq_len = end_pos
        else:
            k_mem_full, v_mem_full = k_mem, v_mem

        if prefix_only:
            return None, None, None

        # 4. Initialize 4 lanes + FP32 Oscillator Phases `Theta^{(0)}` and run `c_req` (Gear A -> Gear B) cycles
        lanes = h_sync.unsqueeze(-2) + bc.p_lane.to(h_sync.dtype).view(1, 1, self.cfg.k_lanes, self.cfg.d_model)
        theta = self.kuramoto.init_theta(h_sync, rms_free_backend=ff_rms_free_b)
        use_ckpt = self.cfg.grad_checkpoint_burrow and self.training and torch.is_grad_enabled()

        first_idx: torch.Tensor | None = None
        prev_idx: torch.Tensor | None = None
        switch_rates: list[float] = []
        rel_deltas: list[float] = []
        r_sync_hist: list[float] = []
        r_lane_hist: list[float] = []
        dtheta_abs_hist: list[float] = []
        has_active = True
        if return_diagnostics and diag_mask is not None:
            has_active = bool(diag_mask.any().item())

        with self._moe_weight_cache(input_ids.device, n_tokens=b * t, cycles=c_req):
            for cyc in range(c_req):
                prev_lanes = lanes if return_diagnostics else None
                frozen_for_step = first_idx if (freeze_burrow1_routing and cyc > 0) else None

                def _run_cycle(ln, th, hs, km, vm, frozen, _cyc=cyc):
                    ln_a, ix = self._gear_a_step(
                        ln,
                        th,
                        hs,
                        km,
                        vm,
                        cos,
                        sin,
                        phase_mode=phase_mode,
                        rmsnorm_backend=rmsnorm_b,
                        swiglu_backend=swiglu_b,
                        sinkhorn_backend=sinkhorn_b,
                        mhc_scatter_backend=mhc_sc_b,
                        mhc_mix_backend=mhc_mw_b,
                        moe_decode_backend=moe_dec_b,
                        mhc_prep_backend=ff_mhc_prep_b,
                        lane_combine_backend=ff_lane_comb_b,
                        qnorm_rope_phase_backend=ff_qnorm_b,
                        theta_sin_mean_backend=ff_sin_mean_b,
                        block_mask=block_mask,
                        dense_mask=dense_mask,
                        is_cached=cache is not None,
                        start_pos=start_pos,
                        collapse_lanes=collapse_lanes,
                        frozen_idx=frozen,
                    )
                    ln_b, th_n, dth = self._gear_b_step(
                        ln_a,
                        th,
                        cycle_idx=_cyc,
                        phase_mode=phase_mode,
                        swiglu_backend=swiglu_b,
                        rms_free_backend=ff_rms_free_b,
                        kuramoto_step_backend=ff_kuramoto_b,
                        unitary_rot_add_backend=ff_rot_add_b,
                        phase_swiglu_backend=ff_swiglu_b,
                    )
                    return ln_b, th_n, ix, dth

                if use_ckpt and not return_diagnostics:
                    lanes, theta, idx, d_theta = checkpoint(
                        _run_cycle,
                        lanes,
                        theta,
                        h_sync,
                        k_mem_full,
                        v_mem_full,
                        frozen_for_step,
                        use_reentrant=False,
                    )
                else:
                    lanes, theta, idx, d_theta = _run_cycle(
                        lanes, theta, h_sync, k_mem_full, v_mem_full, frozen_for_step
                    )

                if track_load:
                    bc.moe.record_load(idx, active_mask)
                if cyc == 0:
                    first_idx = idx.detach()
                if return_diagnostics:
                    with torch.no_grad():
                        if prev_idx is not None:
                            switch_rates.append(_switch_rate(prev_idx, idx, active_mask))
                        prev_idx = idx.detach()
                        if has_active:
                            r_g, r_l = self.kuramoto.order_parameters(theta.detach())
                            dth_abs = d_theta.detach().float().abs().mean(dim=(-2, -1))
                            if diag_mask is not None:
                                r_sync_hist.append(float(r_g[diag_mask].mean().item()))
                                r_lane_hist.append(float(r_l[diag_mask].mean().item()))
                                dtheta_abs_hist.append(float(dth_abs[diag_mask].mean().item()))
                            else:
                                r_sync_hist.append(float(r_g.mean().item()))
                                r_lane_hist.append(float(r_l.mean().item()))
                                dtheta_abs_hist.append(float(dth_abs.mean().item()))
                            if prev_lanes is not None:
                                cur_f = lanes.detach().float()
                                prev_f = prev_lanes.detach().float()
                                if diag_mask is not None:
                                    cur_f = cur_f[diag_mask]
                                    prev_f = prev_f[diag_mask]
                                delta_rms = (cur_f - prev_f).pow(2).mean().sqrt()
                                cur_rms = cur_f.pow(2).mean().sqrt().clamp_min(1e-6)
                                rel_deltas.append(float((delta_rms / cur_rms).item()))
                        else:
                            r_sync_hist.append(0.0)
                            r_lane_hist.append(0.0)
                            dtheta_abs_hist.append(0.0)
                            if prev_lanes is not None:
                                rel_deltas.append(0.0)

        # 5. Weighted 4-Lane Readout + Normalized Exit Boundary + Token-Wise Coda SwiGLU
        coda = m.coda
        assert coda.w_ro is not None and coda.b_ro is not None
        rms_free_fn = get_op("firefly_rms_free", ff_rms_free_b)  # type: ignore[arg-type]
        normed = rms_free_fn(lanes, self.cfg.rmsnorm_eps).float()
        scores = torch.einsum("btkd,kd->btk", normed, coda.w_ro.float()) + coda.b_ro.float()
        w_out = F.softmax(scores, dim=-1)
        pooled = (lanes.float() * w_out.unsqueeze(-1)).sum(dim=-2).to(lanes.dtype)

        eff_norm = self.cfg.exit_normalize if normalize is None else bool(normalize)
        eff_alpha = self.cfg.exit_sync_alpha if alpha is None else float(alpha)
        x = exit_boundary(pooled, h_sync, normalize=eff_norm, alpha=eff_alpha, eps=self.cfg.rmsnorm_eps)
        z = coda.coda_norm(x, rmsnorm_b)
        if ff_swiglu_b != "torch":
            swiglu_fn = get_op("firefly_swiglu", ff_swiglu_b)  # type: ignore[arg-type]
        else:
            swiglu_fn = get_op("swiglu", swiglu_b)  # type: ignore[arg-type]
        h_coda = x + coda.w_down(swiglu_fn(coda.w_gate(z), coda.w_up(z)))
        h_out = m.final_norm(h_coda, rmsnorm_b)

        diag: dict[str, Any] | None = None
        if return_diagnostics:
            with torch.no_grad():
                if has_active:
                    lf_full = lanes.detach().float()
                    hs_full = h_sync.detach().float()
                    pl_full = pooled.detach().float()
                    r_g_final, r_l_final = self.kuramoto.order_parameters(theta.detach())
                    if diag_mask is not None:
                        lf = lf_full[diag_mask]
                        hs_act = hs_full[diag_mask]
                        pl_act = pl_full[diag_mask]
                        r_g_act = r_g_final[diag_mask]
                        r_l_act = r_l_final[diag_mask]
                    else:
                        lf = lf_full.reshape(-1, self.cfg.k_lanes, self.cfg.d_model)
                        hs_act = hs_full.reshape(-1, self.cfg.d_model)
                        pl_act = pl_full.reshape(-1, self.cfg.d_model)
                        r_g_act = r_g_final.reshape(-1)
                        r_l_act = r_l_final.reshape(-1)
                    lnorm = F.normalize(lf, dim=-1)
                    gram = torch.einsum("nid,njd->nij", lnorm, lnorm).mean(dim=0)
                    off_mask = ~torch.eye(self.cfg.k_lanes, dtype=torch.bool, device=gram.device)
                    lane_rms = lf.pow(2).mean(dim=-1).sqrt().mean(dim=0)
                    lane_cos = float(gram[off_mask].mean().item()) if off_mask.any() else 0.0
                    lane_rms_min = float(lane_rms.min().item())
                    lane_rms_max = float(lane_rms.max().item())
                    r_sync_coh = float(r_g_act.mean().item())
                    r_cross_lane = float(r_l_act.mean().item())
                    h_sync_rms = float(hs_act.pow(2).mean().sqrt().item())
                    pooled_rms = float(pl_act.pow(2).mean().sqrt().item())
                else:
                    lane_cos = 0.0
                    lane_rms_min = 0.0
                    lane_rms_max = 0.0
                    r_sync_coh = 0.0
                    r_cross_lane = 0.0
                    h_sync_rms = 0.0
                    pooled_rms = 0.0
                diag = {
                    "r_sync": self.cfg.r_sync,
                    "cycles": c_req,
                    "phase_mode": phase_mode,
                    "burrow_last_rel_delta": rel_deltas[-1] if rel_deltas else 0.0,
                    "burrow_mean_switch_rate": sum(switch_rates) / max(1, len(switch_rates)) if switch_rates else 0.0,
                    "lane_mean_offdiag_cos": lane_cos,
                    "lane_rms_min": lane_rms_min,
                    "lane_rms_max": lane_rms_max,
                    "r_sync_coh": r_sync_coh,
                    "kuramoto_mean_r_sync_coh": sum(r_sync_hist) / max(1, len(r_sync_hist)) if r_sync_hist else r_sync_coh,
                    "kuramoto_cross_lane_coh": r_cross_lane,
                    "kuramoto_mean_abs_dtheta": sum(dtheta_abs_hist) / max(1, len(dtheta_abs_hist)) if dtheta_abs_hist else 0.0,
                    "h_sync_rms": h_sync_rms,
                    "pooled_rms": pooled_rms,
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
        phase_mode: PhaseMode = "normal",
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
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any] | None]:
        h_out, _, diag = self.forward_hidden(
            input_ids,
            cycles=cycles,
            cache=cache,
            prefix_only=prefix_only,
            phase_mode=phase_mode,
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
                "r_sync_coh",
                "kuramoto_mean_r_sync_coh",
                "kuramoto_cross_lane_coh",
                "kuramoto_mean_abs_dtheta",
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
        phase_mode: PhaseMode = "normal",
        collapse_lanes: bool = False,
        compare_options: Any = None,
    ) -> torch.Tensor:
        b, p_len = prompt_ids.shape
        if not p_len or max_new_tokens < 0:
            raise ValueError("Expected a nonempty prompt and nonnegative generation length")
        if compare_options is not None:
            raise ValueError(f"Firefly27Transformer does not support compare_options={compare_options!r}")
        if max_new_tokens == 0:
            return prompt_ids[:, :0]

        device = prompt_ids.device
        param_dtype = next(self.parameters()).dtype
        use_cuda_bf16 = device.type == "cuda" and param_dtype == torch.float32
        cache_dtype = torch.bfloat16 if use_cuda_bf16 else param_dtype
        c_ans = self.cfg.default_eval_cycles if cycles_answer is None else int(cycles_answer)
        cache = self.make_cache(batch_size=b, max_seq_len=p_len + max_new_tokens + 1, dtype=cache_dtype, device=device)

        step_kw = {"phase_mode": phase_mode, "collapse_lanes": collapse_lanes}
        stop_id = self.cfg.eos_id if eos_id is None else int(eos_id)
        out_tokens: list[torch.Tensor] = []

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda_bf16):
            if p_len > 1:
                self.forward(prompt_ids[:, :-1], cycles=0, cache=cache, prefix_only=True)
            logits, _, _ = self.forward(prompt_ids[:, -1:], cycles=c_ans, cache=cache, **step_kw)
            assert logits is not None
            next_tok = logits[:, -1].argmax(dim=-1, keepdim=True)
            out_tokens.append(next_tok)
            finished = next_tok.squeeze(-1) == stop_id
            for _ in range(max_new_tokens - 1):
                if bool(finished.all().item()):
                    break
                logits, _, _ = self.forward(next_tok, cycles=c_ans, cache=cache, **step_kw)
                assert logits is not None
                next_tok = logits[:, -1].argmax(dim=-1, keepdim=True)
                next_tok = torch.where(finished.unsqueeze(-1), next_tok.new_full((), stop_id), next_tok)
                out_tokens.append(next_tok)
                finished |= next_tok.squeeze(-1) == stop_id
        return torch.cat(out_tokens, dim=1)
