"""Configuration, exact parameter/FLOP accounting, and continuation recipe for Chameleon-38M."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from models.mantis50.continuation import Mantis50ContinuationConfig
from models.mantis50.model import Mantis50ModelConfig
from models.trapdoor24.config import Trapdoor24ModelConfig

CHAMELEON38_ARCH = "chameleon38"
CHAMELEON38_EXACT_PARAMS = 38_272_154


@dataclass
class Chameleon38ModelConfig(Mantis50ModelConfig):
    """Chameleon-38M (`38,272,154` params) — Continuous-Depth Chebyshev Weight-Manifold Network.

    Front End: Prelude (1,024) -> 4 independent Sync blocks (1,024) + SyncAnchor -> Causal Memory Latch (12 MiB KV @ T=2048)
    Virtual Burrow (Gear A): K=6 orthogonal Chebyshev basis blocks (`36.38 MiB` BF16, fits within RTX 5070 Ti `48 MiB` L2 capacity)
        synthesizing depth-specialized dense weights `W(tau_l) = sum_k c_k(tau_l) W^(k)` with `||c(tau_l)||_2 == 1`
        and shared Burrow RMSNorms (avoiding signed Chebyshev norm flips) + 4-lane mHC
    Gear B (Compare): Exact Mantis-Turbo `CompareLanes` (rank-32 peer attention + signed gated lane writeback)
    Exit: Weighted 4-lane readout -> RMS(pool) + 0.1 * RMS(h_sync) -> Token-wise Coda (1,280) -> Final norm -> Tied LM head
    """

    # Front-end & Coda widths (matching Trapdoor24 / Mantis-Turbo trunk with 4 untied Sync blocks)
    d_ff_prelude: int = 1_024
    d_ff_sync: int = 1_024
    d_ff_coda: int = 1_280

    # No sparse MoE in Chameleon-38M; replaced by K=6 dense Chebyshev basis blocks
    n_routed_experts: int = 0
    n_shared_experts: int = 0

    # Chebyshev Weight-Manifold hyperparameters
    n_cheb_bases: int = 6
    d_ff_burrow: int = 1_728
    use_ode_scaling: bool = True
    ode_ref_depth: int = 9
    ortho_reg_coeff: float = 1e-3
    cheb_lr_mult: float = 0.5

    # Default eval/train virtual depth (supports arbitrary L at test time, e.g. 4..24)
    default_eval_cycles: int = 9
    max_train_cycles: int = 12

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.n_routed_experts != 0 or self.n_shared_experts != 0:
            raise ValueError(
                f"Chameleon-38M is dense-basis (no MoE), got routed={self.n_routed_experts}, shared={self.n_shared_experts}"
            )
        if self.n_cheb_bases < 1:
            raise ValueError(f"n_cheb_bases must be >= 1, got {self.n_cheb_bases}")
        if self.d_ff_burrow < 1:
            raise ValueError(f"d_ff_burrow must be >= 1, got {self.d_ff_burrow}")
        if self.ode_ref_depth < 1:
            raise ValueError(f"ode_ref_depth must be >= 1, got {self.ode_ref_depth}")
        if self.ortho_reg_coeff < 0.0:
            raise ValueError(f"ortho_reg_coeff must be >= 0, got {self.ortho_reg_coeff}")

    @property
    def arch(self) -> str:
        return CHAMELEON38_ARCH

    @property
    def mode(self) -> str:
        if not self.use_ode_scaling:
            return "chameleon38_no_ode"
        return CHAMELEON38_ARCH

    def to_trapdoor_config(self) -> Trapdoor24ModelConfig:
        """Build the donor Trapdoor24 config with a minimal dummy MoE (immediately deleted in __init__)."""
        return Trapdoor24ModelConfig(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            n_q_heads=self.n_q_heads,
            n_kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
            rotary_pct=self.rotary_pct,
            d_ff_prelude=self.d_ff_prelude,
            d_ff_sync=self.d_ff_sync,
            d_ff_coda=self.d_ff_coda,
            anchor_bottleneck=self.anchor_bottleneck,
            n_routed_experts=1,
            n_shared_experts=0,
            d_expert=16,
            top_k=1,
            k_lanes=self.k_lanes,
            mhc_sig_dim=self.mhc_sig_dim,
            mhc_delta_dim=self.mhc_delta_dim,
            mhc_hidden_dim=self.mhc_hidden_dim,
            sinkhorn_iters=self.sinkhorn_iters,
            load_balance_clamp=self.load_balance_clamp,
            r_sync=self.r_sync,
            default_eval_burrow=self.default_eval_cycles,
            max_train_burrow=self.donor_max_train_burrow,
            max_seq_len=self.max_seq_len,
            rope_base=self.rope_base,
            rmsnorm_eps=self.rmsnorm_eps,
            eos_id=self.eos_id,
            dropout=self.dropout,
            init_std=self.init_std,
            init_sync_anchor_bias=self.init_sync_anchor_bias,
            mode="trapdoor24",
            slot_mode="none",
            intra_doc_mask=self.intra_doc_mask,
            grad_checkpoint_burrow=False,
        )

    def cheb_basis_param_count(self) -> int:
        """Exact parameter count of K Chebyshev basis matrices + spectral mixer."""
        d = self.d_model
        k = self.n_cheb_bases
        per_basis = 2 * d * d + 3 * d * self.d_ff_burrow
        mixer = k * k + k
        return k * per_basis + mixer

    def single_virtual_layer_params(self) -> int:
        """Dense weight count materialized per virtual depth `l`."""
        d = self.d_model
        return 2 * d * d + 3 * d * self.d_ff_burrow

    def expected_param_count(self) -> int:
        d = self.d_model
        kv = self.kv_dim
        hd = self.head_dim
        emb = self.vocab_size * d
        attn_full = 2 * d * d + 2 * d * kv
        qk_std = 2 * hd

        prelude = attn_full + qk_std + 3 * d * self.d_ff_prelude + 2 * d
        sync_blk = attn_full + qk_std + 3 * d * self.d_ff_sync + 2 * d
        sync_anchor = (2 * d) * self.anchor_bottleneck + self.anchor_bottleneck * d + d
        latch = d + 2 * d * kv + hd

        k = self.k_lanes
        mhc_out = k * k + 5 * k
        lane_init = k * d
        mhc = (
            d * self.mhc_sig_dim
            + d * self.mhc_delta_dim
            + (k * self.mhc_sig_dim + self.mhc_delta_dim) * self.mhc_hidden_dim
            + self.mhc_hidden_dim * mhc_out
            + mhc_out
        )
        coda_readout = k * d + k
        coda_ffn = 3 * d * self.d_ff_coda + d
        final_norm = d
        shared_burrow_norms = 2 * d + hd  # attn_norm, mlp_norm, q_norm

        return (
            emb
            + prelude
            + self.sync_blocks * sync_blk
            + sync_anchor
            + latch
            + lane_init
            + mhc
            + coda_readout
            + coda_ffn
            + final_norm
            + shared_burrow_norms
            + self.cheb_basis_param_count()
            + self.compare_param_count()
        )

    def ode_dt_scale(self, depth: int, *, ode_scale: bool | None = None) -> float:
        use_ode = self.use_ode_scaling if ode_scale is None else bool(ode_scale)
        if not use_ode or depth <= 0:
            return 1.0
        return min(1.0, float(self.ode_ref_depth) / float(depth))

    def training_flops_per_token(self, seq_len: int, cycles: int | None = None) -> float:
        """Exact Mantis-50M convention training FLOPs/token (6x active non-emb params + attention)."""
        c = self.default_eval_cycles if cycles is None else int(cycles)
        d = self.d_model
        kv = self.kv_dim
        hd = self.head_dim
        attn_full = 2 * d * d + 2 * d * kv
        qk_std = 2 * hd
        prelude = attn_full + qk_std + 3 * d * self.d_ff_prelude + 2 * d
        sync_blk = attn_full + qk_std + 3 * d * self.d_ff_sync + 2 * d
        sync_anchor = (2 * d) * self.anchor_bottleneck + self.anchor_bottleneck * d + d
        latch = (d + 2 * d * kv + hd) if c > 0 else 0

        k = self.k_lanes
        mhc_out = k * k + 5 * k
        mhc = (
            d * self.mhc_sig_dim
            + d * self.mhc_delta_dim
            + (k * self.mhc_sig_dim + self.mhc_delta_dim) * self.mhc_hidden_dim
            + self.mhc_hidden_dim * mhc_out
            + mhc_out
        )
        coda = (k * d + k) + 3 * d * self.d_ff_coda + d
        burrow_step = self.single_virtual_layer_params() + (2 * d + hd) + mhc

        active_non_emb = prelude + self.sync_blocks * sync_blk + (self.sync_blocks - 1) * sync_anchor + latch + c * burrow_step + coda
        # Causal attention FLOPs: 12 * seq_len * d_model per attention block (fwd+bwd = 6x * 2 * T * d)
        # Note: matches Trapdoor24ModelConfig.training_flops_per_token convention (6 * 2 * seq_len * d * n_attn_blocks / 2 for causal)
        n_attn_blocks = 1 + self.sync_blocks + c
        attn_flops = 6.0 * n_attn_blocks * seq_len * d
        # Tied LM head projection + embedding
        lm_head_flops = 6.0 * self.vocab_size * d
        total = 6.0 * active_non_emb + attn_flops + lm_head_flops
        if c > 0:
            total += c * self.compare_flops_per_token()
        return float(total)


@dataclass(frozen=True)
class Chameleon38TrainConfig(Mantis50ContinuationConfig):
    model: Chameleon38ModelConfig = field(default_factory=Chameleon38ModelConfig)
    runs_dir: str = "runs/chameleon38"
    zero_center_balance_bias: bool = False  # No MoE routers in Chameleon-38M

    @classmethod
    def resume(cls, path, name):
        return cls._resume(path, name, CHAMELEON38_ARCH, Chameleon38ModelConfig)
