"""Configuration, exact parameter/FLOP accounting, and continuation recipe for Archerfish-33M."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

from models.mantis50.continuation import Mantis50ContinuationConfig
from models.trapdoor24.config import Trapdoor24ModelConfig

ARCHERFISH33_ARCH = "archerfish33"
ARCHERFISH33_EXACT_PARAMS = 32_308_929


@dataclass
class Archerfish33ModelConfig:
    """Archerfish-33M (`32,308,929` params) — Latent SMC Particle Fork-and-Prune Tournament.

    Front End & Coda (`11,769,216` params): Trapdoor-24M donor (`Emb` + `Prelude(1,024)` + shared
        `Sync(1,024) x 4` + `SyncAnchor` + `MemoryLatch`, fixed `12.00 MiB` BF16 KV cache @ `B=1, T=2,048`,
        exact `R = 0` prefill!) + `BurrowAttn (525,376)` + token-wise `Coda(1,280) (1,967,104)`.
    Orthogonal Particle Seeder (`8,192` params): QR-orthogonalized `P_offsets [8, 512]` (`RMS = 0.25`)
        + input gate `W_seed_gain [8, 512]` launching `P = 8` competing world particles per token.
    Shared `48`-Expert Particle Core (`19,415,552` params): `Exp_256(E=48, S=1, top_k=2)` + `SyncAnchor`.
    Cross-Particle Repulsion (`328,192` params): `repel_norm [512]`, rank-64 `W_qk_repel [128, 512]`,
        `W_v_repel [512, 512]` subtracting peer overlap so forked siblings explore distinct branches.
    Latch Evidence Fitness Scorer (`524,609` params): `W_q_fit [512, 512]`, `Q_fit_norm [64]`,
        `W_fit1 [256, 1024]`, `W_fit2 [1, 256] + b_fit [1]` scoring factual consistency against `(K_mem, V_mem)`.
    Orthogonal Fork Generator (`263,168` params): `fork_norm [512]`, `W_fork1 [256, 512]`,
        `W_fork2 [512, 256]`, `exit_norm [512]`.

    Wave-4 Binding Fixes:
      - Sequential soft-masking STE top-4 parent selection (replacing static `rank_bias_4x8`).
      - Chunked `P*T x T` causal (+ intra-doc) Latch attention mask (`q_chunk_tokens = 256`).
      - Winner-Take-All Diversity Loss (`0.05 * min_p CE`) gated to `N_act <= 2,048` tokens (prioritizing `role==2`).
    """

    vocab_size: int = 8_192
    d_model: int = 512
    n_q_heads: int = 8
    n_kv_heads: int = 4
    head_dim: int = 64
    rotary_pct: float = 0.5

    # Front end & Coda widths (matching Trapdoor-24M donor)
    d_ff_prelude: int = 1_024
    d_ff_sync: int = 1_024
    d_ff_coda: int = 1_280
    r_sync: int = 4
    anchor_bottleneck: int = 64

    # Shared 48-expert particle MoE core
    n_routed_experts: int = 48
    n_shared_experts: int = 1
    d_expert: int = 256
    top_k: int = 2
    load_balance_clamp: float = 2.0

    # SMC Particle Tournament hyperparameters
    n_particles: int = 8
    repel_rank: int = 64
    fit_hidden: int = 256
    fork_hidden: int = 256
    fork_scale: float = 0.15
    p_offset_rms: float = 0.25
    tournament_every: int = 2
    tau_resample: float = 0.75
    fitness_bound: float = 4.0
    wta_loss_coeff: float = 0.05
    wta_max_tokens: int = 2_048
    q_chunk_tokens: int = 256

    # Exit boundary matching Mantis/Trapdoor24
    exit_normalize: bool = True
    exit_sync_alpha: float = 0.1

    # Native R = (4, 6, 8) depth triple (`R = 6` primary eval -> 2 tournaments at r=2,4 + readout at r=6)
    default_eval_cycles: int = 6
    max_train_cycles: int = 8

    # Context, norms & init
    max_seq_len: int = 2_048
    rope_base: float = 10_000.0
    rmsnorm_eps: float = 1e-6
    eos_id: int = 1
    init_std: float = 0.02
    fork_out_init_std: float = 0.01
    init_sync_anchor_bias: float = -2.1972245773362196  # sigmoid -> 0.10
    intra_doc_mask: bool = True
    grad_checkpoint_burrow: bool = True  # Heavy checkpointing default per Wave-4 binding (`mb=1 + heavy ckpt`)

    def __post_init__(self) -> None:
        if self.n_q_heads * self.head_dim != self.d_model:
            raise ValueError("n_q_heads * head_dim must equal d_model")
        if self.n_q_heads % self.n_kv_heads != 0:
            raise ValueError("n_q_heads must be divisible by n_kv_heads")
        if self.n_particles < 2 or self.n_particles % 2 != 0:
            raise ValueError(f"n_particles must be an even integer >= 2, got {self.n_particles}")
        if self.tournament_every < 1:
            raise ValueError(f"tournament_every must be >= 1, got {self.tournament_every}")
        if self.tau_resample <= 0.0:
            raise ValueError(f"tau_resample must be > 0, got {self.tau_resample}")
        if self.top_k > self.n_routed_experts:
            raise ValueError(f"top_k={self.top_k} > n_routed_experts={self.n_routed_experts}")
        if self.wta_loss_coeff < 0.0:
            raise ValueError(f"wta_loss_coeff must be >= 0, got {self.wta_loss_coeff}")
        if self.wta_max_tokens < 1 or self.q_chunk_tokens < 1:
            raise ValueError("wta_max_tokens and q_chunk_tokens must be >= 1")

    @property
    def arch(self) -> str:
        return ARCHERFISH33_ARCH

    @property
    def mode(self) -> str:
        return ARCHERFISH33_ARCH

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def rotary_dim(self) -> int:
        return round(self.head_dim * self.rotary_pct)

    @property
    def depth_triple(self) -> tuple[int, int, int]:
        """Native (shallow, mid, deep) depth triple `(4, 6, 8)`."""
        mid = int(self.default_eval_cycles)
        deep = max(mid, int(self.max_train_cycles))
        step = max(1, deep - mid) if deep > mid else 0
        shallow = max(1, mid - step) if step else mid
        return (shallow, mid, deep)

    @property
    def residual_init_std(self) -> float:
        max_executed_blocks = 1 + self.r_sync + self.max_train_cycles + 1
        return self.init_std / math.sqrt(float(2 * max_executed_blocks + 2))

    def to_trapdoor_moe_config(self) -> Trapdoor24ModelConfig:
        """Build a Trapdoor24ModelConfig view for donor front-end blocks and 48-expert `BurrowMicroMoEFFN`."""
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
            r_sync=self.r_sync,
            anchor_bottleneck=self.anchor_bottleneck,
            n_routed_experts=self.n_routed_experts,
            n_shared_experts=self.n_shared_experts,
            d_expert=self.d_expert,
            top_k=self.top_k,
            load_balance_clamp=self.load_balance_clamp,
            max_seq_len=self.max_seq_len,
            rope_base=self.rope_base,
            rmsnorm_eps=self.rmsnorm_eps,
            eos_id=self.eos_id,
            init_std=self.init_std,
            init_sync_anchor_bias=self.init_sync_anchor_bias,
            intra_doc_mask=self.intra_doc_mask,
            grad_checkpoint_burrow=self.grad_checkpoint_burrow,
        )

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "arch": self.arch}

    def expected_param_count(self) -> int:
        d = self.d_model
        kv = self.kv_dim
        hd = self.head_dim
        p = self.n_particles

        # Front, Burrow Attn & Coda (`11,769,216`)
        emb = self.vocab_size * d
        gqa = 2 * d * d + 2 * d * kv + 2 * hd
        prelude = gqa + 3 * d * self.d_ff_prelude + 2 * d
        sync_anchor = (2 * d) * self.anchor_bottleneck + self.anchor_bottleneck * d + d
        sync = gqa + 3 * d * self.d_ff_sync + 2 * d + sync_anchor
        latch = d + 2 * d * kv + hd
        t_front = emb + prelude + sync + latch
        t_burrow_attn = 2 * d * d + hd + 2 * d
        t_coda = d + 3 * d * self.d_ff_coda + d

        # Orthogonal Particle Seeder (`8,192`)
        seeder = p * d + p * d

        # Shared 48-Expert Particle Core (`19,415,552`)
        per_exp = 3 * d * self.d_expert
        moe = per_exp * (self.n_routed_experts + self.n_shared_experts) + (2 * d) * self.n_routed_experts
        particle_core = moe + sync_anchor

        # Cross-Particle Repulsion (`328,192`)
        repulsion = d + (2 * self.repel_rank) * d + d * d

        # Latch Evidence Fitness Scorer (`524,609`)
        fitness = d * d + hd + self.fit_hidden * (2 * d) + self.fit_hidden + 1

        # Orthogonal Fork Generator (`263,168`)
        fork = d + self.fork_hidden * d + d * self.fork_hidden + d

        return t_front + t_burrow_attn + t_coda + seeder + particle_core + repulsion + fitness + fork

    def persistent_kv_bytes(self, batch_size: int = 1, seq_len: int | None = None, dtype_bytes: int = 2) -> int:
        """Fixed 6-bank Trapdoor-24M BF16 KV cache (`12.00 MiB` @ `B=1, T=2,048`)."""
        t = self.max_seq_len if seq_len is None else int(seq_len)
        n_banks = 1 + self.r_sync + 1  # Prelude + 4 Sync passes + Latch = 6 banks
        return int(n_banks * 2 * batch_size * self.n_kv_heads * t * self.head_dim * dtype_bytes)

    def training_flops_per_token(self, seq_len: int, cycles: int | None = None) -> float:
        """Approximate forward+backward training FLOPs/token for `P` particles over `cycles` steps."""
        r = self.default_eval_cycles if cycles is None else int(cycles)
        d = self.d_model
        kv = self.kv_dim
        hd = self.head_dim
        p = self.n_particles
        gqa = 2 * d * d + 2 * d * kv + 2 * hd
        prelude = gqa + 3 * d * self.d_ff_prelude + 2 * d
        sync_anchor = (2 * d) * self.anchor_bottleneck + self.anchor_bottleneck * d + d
        sync = gqa + 3 * d * self.d_ff_sync + 2 * d + sync_anchor
        latch = d + 2 * d * kv + hd
        coda = d + 3 * d * self.d_ff_coda + d
        lm_head = self.vocab_size * d

        active_moe = (self.top_k + self.n_shared_experts) * (3 * d * self.d_expert) + (2 * d) * self.n_routed_experts
        per_particle_step = (2 * d * d) + active_moe + sync_anchor
        n_tourn = max(0, (r - 1) // self.tournament_every)
        fitness_ops = d * d + self.fit_hidden * (2 * d) + self.fit_hidden
        fork_repel_ops = 2 * self.fork_hidden * d + (2 * self.repel_rank) * d + d * d

        active_params = (
            prelude
            + self.r_sync * sync
            + latch
            + coda
            + lm_head
            + p * (r * per_particle_step + (n_tourn + 1) * fitness_ops + n_tourn * fork_repel_ops)
        )
        attn_ops = (1 + self.r_sync + p * (r + n_tourn + 1)) * (0.5 * float(seq_len) * float(d))
        # Gated WTA diversity loss: P no-grad forward passes (2*P) + 1 winner forward+backward pass (6)
        # across exit_norm + Coda + LM head, scaled by coverage min(1, wta_max_tokens / seq_len).
        wta_flops = 0.0
        if r > 0 and self.wta_loss_coeff > 0.0:
            wta_coverage = min(1.0, float(self.wta_max_tokens) / max(1.0, float(seq_len)))
            wta_unit_params = d + coda + lm_head
            wta_flops = wta_coverage * float(2 * p + 6) * float(wta_unit_params)
        return float(6.0 * (active_params + attn_ops) + wta_flops)


@dataclass(frozen=True)
class Archerfish33TrainConfig(Mantis50ContinuationConfig):
    model: Archerfish33ModelConfig = field(default_factory=Archerfish33ModelConfig)
    runs_dir: str = "runs/archerfish33"
    zero_center_balance_bias: bool = True

    @classmethod
    def resume(cls, path, name):
        return cls._resume(path, name, ARCHERFISH33_ARCH, Archerfish33ModelConfig)
