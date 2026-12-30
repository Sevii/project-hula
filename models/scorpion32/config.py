"""Configuration, exact parameter/FLOP accounting, and continuation recipe for Scorpion-32M."""

from __future__ import annotations

from dataclasses import dataclass, field

from models.mantis50.continuation import Mantis50ContinuationConfig
from models.mantis50.model import Mantis50ModelConfig
from models.trapdoor24.config import Trapdoor24ModelConfig

SCORPION32_ARCH = "scorpion32"
SCORPION32_EXACT_PARAMS = 32_191_977


@dataclass
class Scorpion32ModelConfig(Mantis50ModelConfig):
    """Scorpion-32M (`32,191,977` params) — Adversarial Thesis-Antithesis ("Devil's Advocate") Loop.

    Front End: Trapdoor-24M donor (`Prelude(1,024)` + shared `Sync(1,024) x 4` + `SyncAnchor` + `MemoryLatch`,
        fixed `12.0 MiB` BF16 KV cache @ `B=1, T=2,048`).
    Per-Cycle Adversarial Loop:
      1. Thesis Branch (`h+`): Trapdoor-24M 4-lane Sinkhorn `mHC` + Latch Cross-Attention + `32+1` top-2 MoE.
      2. Orthogonal Belief Projection: extracts provisional top-1 belief direction `v_belief` from tied
         vocabulary embeddings (under `no_grad`) and projects it OUT of `u_pos` (`u_orth = u_pos - Proj(u_pos)`).
      3. Antithesis / Skeptic Branch (`h-`): dedicated Latch Cross-Attention querying from `u_orth` +
         `16`-expert (`0` shared, `top_k=1`, `d_expert=256`) Micro-MoE to retrieve disconfirming evidence.
      4. Referee Reconciliation Gate: fuses `(u_pos, u_neg)` via learned sigmoid gate `g_thesis` (bias `+1.0`)
         and emits `conflict_logit`, supervised via BCE on all `role == 2` answer tokens during pretraining
         plus answer-only `Attn_neg` edit-span discovery loss on counterfactual twin domains.
    Exit: Weighted 4-lane readout -> `RMS(pool) + 0.1 * RMS(h_sync)` -> Coda SwiGLU (1,280) -> Final norm.
    """

    # Match Trapdoor-24M donor trunk & Thesis branch (1 shared Sync block looped r_sync=4, 32+1 top-2 MoE)
    d_ff_prelude: int = 1_024
    d_ff_sync: int = 1_024
    d_ff_coda: int = 1_280
    n_routed_experts: int = 32
    n_shared_experts: int = 1
    d_expert: int = 256
    top_k: int = 2

    # Antithesis / Skeptic branch hyperparameters (16 routed, 0 shared, top-1)
    skeptic_n_routed_experts: int = 16
    skeptic_d_expert: int = 256
    skeptic_top_k: int = 1

    # Referee Reconciliation Gate & auxiliary supervision hyperparameters
    referee_hidden: int = 256
    init_referee_bias: float = 1.0  # sigmoid(+1.0) = 0.731 favoring Thesis initially
    conflict_loss_coeff: float = 0.05
    edit_span_loss_coeff: float = 0.05

    # Native (6, 9, 12) cycle depth triple
    default_eval_cycles: int = 9
    max_train_cycles: int = 12

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.skeptic_n_routed_experts < 1 or self.skeptic_d_expert < 1:
            raise ValueError("skeptic_n_routed_experts and skeptic_d_expert must be >= 1")
        if self.skeptic_top_k < 1 or self.skeptic_top_k > self.skeptic_n_routed_experts:
            raise ValueError("skeptic_top_k must lie in [1, skeptic_n_routed_experts]")
        if self.referee_hidden < 1:
            raise ValueError("referee_hidden must be >= 1")
        if self.conflict_loss_coeff < 0.0 or self.edit_span_loss_coeff < 0.0:
            raise ValueError("conflict_loss_coeff and edit_span_loss_coeff must be >= 0")

    @property
    def depth_triple(self) -> tuple[int, int, int]:
        """Native (shallow, mid, deep) cycle triple aligned with `default_eval_cycles` and `max_train_cycles`."""
        mid = int(self.default_eval_cycles)
        deep = max(mid, int(self.max_train_cycles))
        step = max(1, deep - mid) if deep > mid else 0
        shallow = max(1, mid - step) if step else mid
        return (shallow, mid, deep)

    @property
    def arch(self) -> str:
        return SCORPION32_ARCH

    @property
    def mode(self) -> str:
        return SCORPION32_ARCH

    @property
    def sync_blocks(self) -> int:
        return 1

    def to_trapdoor_config(self) -> Trapdoor24ModelConfig:
        return super().to_trapdoor_config()

    def to_skeptic_moe_config(self) -> Trapdoor24ModelConfig:
        """Build a Trapdoor24ModelConfig snippet matching the Skeptic's `16`-expert `0`-shared top-1 MoE."""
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
            n_routed_experts=self.skeptic_n_routed_experts,
            n_shared_experts=0,
            d_expert=self.skeptic_d_expert,
            top_k=self.skeptic_top_k,
            k_lanes=1,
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
            mode="ctrl_single_lane",
            slot_mode="none",
            intra_doc_mask=self.intra_doc_mask,
            grad_checkpoint_burrow=False,
        )

    def skeptic_and_referee_param_count(self) -> int:
        d = self.d_model
        hd = self.head_dim
        skeptic_attn = 2 * d * d + hd + 2 * d
        skeptic_moe = (
            self.skeptic_n_routed_experts * 3 * d * self.skeptic_d_expert
            + self.skeptic_n_routed_experts * (2 * d)
        )
        referee = (3 * d) * self.referee_hidden + self.referee_hidden * d + d + self.referee_hidden + 1
        return skeptic_attn + skeptic_moe + referee

    def expected_param_count(self) -> int:
        return self.to_trapdoor_config().expected_param_count() + self.skeptic_and_referee_param_count()

    def belief_probe_flops_per_token(self, cycles: int) -> float:
        """Forward-only (`no_grad`) vocabulary projection FLOPs/token for provisional top-1 belief extraction."""
        if cycles <= 0:
            return 0.0
        return float(2.0 * cycles * self.vocab_size * self.d_model)

    def skeptic_flops_per_token(self, seq_len: int, cycles: int) -> float:
        """Exact Skeptic + Referee + Belief-probe training FLOPs/token."""
        if cycles <= 0:
            return 0.0
        d = self.d_model
        hd = self.head_dim
        skeptic_attn = 2 * d * d + hd + 2 * d
        skeptic_moe_active = (
            self.skeptic_top_k * 3 * d * self.skeptic_d_expert
            + self.skeptic_n_routed_experts * (2 * d)
        )
        referee = (3 * d) * self.referee_hidden + self.referee_hidden * d + d + self.referee_hidden + 1
        step_active = skeptic_attn + skeptic_moe_active + referee
        # Skeptic cross-attention over seq_len tokens each cycle
        attn_flops = 6.0 * cycles * seq_len * d
        # Forward-only provisional top-1 belief vocabulary projection (under torch.no_grad())
        belief_probe_flops = self.belief_probe_flops_per_token(cycles)
        return float(6.0 * cycles * step_active + attn_flops + belief_probe_flops)

    def training_flops_per_token(self, seq_len: int, cycles: int | None = None) -> float:
        c = self.default_eval_cycles if cycles is None else int(cycles)
        base_td = self.to_trapdoor_config().training_flops_per_token(seq_len, r_burrow=c)
        return float(base_td + self.skeptic_flops_per_token(seq_len, c))


@dataclass(frozen=True)
class Scorpion32TrainConfig(Mantis50ContinuationConfig):
    model: Scorpion32ModelConfig = field(default_factory=Scorpion32ModelConfig)
    runs_dir: str = "runs/scorpion32"
    zero_center_balance_bias: bool = True

    @classmethod
    def resume(cls, path, name):
        return cls._resume(path, name, SCORPION32_ARCH, Scorpion32ModelConfig)
