"""Exact configuration, parameter/FLOP accounting, and ordered/shuffled depth schedule for Mantis-Turbo."""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from models.trapdoor24.config import Trapdoor24ModelConfig
from shared.kernels.registry import KernelConfig
from shared.optim import wsd_lr_at_tokens

MantisTurboOptimizer = Literal["adamw", "muon"]
MantisTurboScheduleMode = Literal["ordered", "shuffled", "progressive"]
MantisTurboDataMix = Literal["v1", "v2_1b"]
MantisTurboStage = Literal[
    "mantis_turbo",
    "mantis_turbo_context_only",
    "mantis_turbo_orig_exit",
    "trapdoor24_paired",
]

MANTIS_TURBO_EXACT_PARAMS = 25_652_976
PAIRED_TRAPDOOR_MAP: dict[int, int] = {6: 8, 9: 12, 12: 16}

# Upgraded 1B pretraining mix (uses prose_dclm, finemath, lua_starcoder, loop_fuel, openfrontier)
MANTIS_V2_1B_DOMAIN_WEIGHTS: dict[str, float] = {
    "prose_dclm": 0.22,
    "prose": 0.12,
    "finemath": 0.14,
    "science": 0.06,
    "code": 0.12,
    "lua_starcoder": 0.075,
    "lua_oss": 0.015,
    "prontoqa": 0.09,
    "synth": 0.07,
    "lua_exec": 0.03,
    "lua_exec_pairs": 0.03,
    "loop_fuel": 0.03,
    "openfrontier": 0.0,  # Cooldown-only (activates at stable_end_tokens)
}
MANTIS_V2_1B_COOLDOWN_WEIGHTS: dict[str, float] = {
    "prose_dclm": 0.14,
    "prose": 0.08,
    "finemath": 0.18,
    "science": 0.04,
    "code": 0.08,
    "lua_starcoder": 0.06,
    "lua_oss": 0.01,
    "prontoqa": 0.10,
    "synth": 0.06,
    "lua_exec": 0.035,
    "lua_exec_pairs": 0.035,
    "loop_fuel": 0.12,
    "openfrontier": 0.06,
}


@dataclass
class MantisTurboModelConfig:
    """Mantis-Turbo (`25,652,976` params) — Two-Gear Alternating A/B Looped Micro-MoE.

    Front End: 1 dense Prelude + 1 dense Sync Core x R_sync (4) + Dedicated Memory Latch
    Gear A (Fetch & Route): Trapdoor24 32-expert Micro-MoE Burrow Core + 4-lane mHC
    Gear B (Compare & Write): Parameter-free lane RMS -> 4-lane peer attention -> gated signed write
    Exit: Weighted 4-lane collapse + normalized Sync injection + token-wise dense Coda SwiGLU
    """

    vocab_size: int = 8_192
    d_model: int = 512
    n_q_heads: int = 8
    n_kv_heads: int = 4
    head_dim: int = 64
    rotary_pct: float = 0.5

    # Dense stage widths
    d_ff_prelude: int = 1_024
    d_ff_sync: int = 1_024
    d_ff_coda: int = 1_280
    anchor_bottleneck: int = 64

    # Gear A (Burrow Micro-MoE & 4-Lane mHC)
    n_routed_experts: int = 32
    n_shared_experts: int = 1
    d_expert: int = 256
    top_k: int = 2
    k_lanes: int = 4
    mhc_sig_dim: int = 16
    mhc_delta_dim: int = 64
    mhc_hidden_dim: int = 64
    sinkhorn_iters: int = 12
    load_balance_clamp: float = 2.0

    # Gear B (Compare & Write)
    compare_rank: int = 32
    compare_context_only: bool = False
    compare_diff_floor: float = 0.01

    # Exit boundary: x = RMSNorm(p) + alpha * RMSNorm(h_sync)
    exit_normalize: bool = True
    exit_sync_alpha: float = 0.1

    # Loop depths
    r_sync: int = 4
    default_eval_cycles: int = 6
    max_train_cycles: int = 12

    # Context, norms, init (residual_init_std uses donor 0.02 / sqrt(44) scale)
    max_seq_len: int = 2_048
    rope_base: float = 10_000.0
    rmsnorm_eps: float = 1e-6
    eos_id: int = 1
    dropout: float = 0.0
    init_std: float = 0.02
    init_sync_anchor_bias: float = -2.1972245773362196  # sigmoid -> 0.10
    donor_max_train_burrow: int = 16

    intra_doc_mask: bool = True
    grad_checkpoint_compare: bool = False
    grad_checkpoint_burrow: bool = False

    def __post_init__(self) -> None:
        if self.k_lanes != 4:
            raise ValueError(f"Mantis-Turbo requires exactly 4 lanes, got k_lanes={self.k_lanes}")
        if self.n_q_heads * self.head_dim != self.d_model:
            raise ValueError("n_q_heads * head_dim must equal d_model")
        if self.n_q_heads % self.n_kv_heads != 0:
            raise ValueError("n_q_heads must be divisible by n_kv_heads")
        if self.rotary_dim % 2 != 0:
            raise ValueError(f"rotary_dim={self.rotary_dim} must be even")

    @property
    def arch(self) -> str:
        return "mantis_turbo"

    @property
    def mode(self) -> str:
        return "mantis_turbo_context_only" if self.compare_context_only else "mantis_turbo"

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def rotary_dim(self) -> int:
        return int(round(self.head_dim * self.rotary_pct))

    @property
    def residual_init_std(self) -> float:
        """Donor residual scale `0.02 / sqrt(44)` matching Trapdoor-24M."""
        max_branches = 2 * (1 + self.r_sync + self.donor_max_train_burrow + 1)
        return self.init_std / math.sqrt(float(max_branches))

    def to_trapdoor_config(self) -> Trapdoor24ModelConfig:
        """Build the exact slot-free Trapdoor-24M donor config for shared front-end / Gear A / Coda."""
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
            n_routed_experts=self.n_routed_experts,
            n_shared_experts=self.n_shared_experts,
            d_expert=self.d_expert,
            top_k=self.top_k,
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

    def compare_param_count(self) -> int:
        d = self.d_model
        rk = self.compare_rank
        k = self.k_lanes
        # qk (d * 2*rk) + read/write vectors (2*rk) + read/write biases (2*k) + gate/up/down (3*d*d)
        return d * (2 * rk) + 2 * rk + 2 * k + 3 * d * d

    def expected_param_count(self) -> int:
        return self.to_trapdoor_config().expected_param_count() + self.compare_param_count()

    def compare_flops_per_token(self) -> float:
        """Exact Gear B training FLOPs/token (fwd+bwd = 6x) matching `scripts/check_mantis_turbo.py`."""
        k, d, rk = self.k_lanes, self.d_model, self.compare_rank
        per_lane = d * (2 * rk) + 2 * rk
        active = k * per_lane + 2 * k + 3 * d * d
        return float(6 * (active + k * k * (rk + 1) + 2 * k * d))

    def training_flops_per_token(self, seq_len: int, cycles: int | None = None) -> float:
        c = self.default_eval_cycles if cycles is None else int(cycles)
        base_flops = self.to_trapdoor_config().training_flops_per_token(seq_len, r_burrow=c)
        return float(base_flops + c * self.compare_flops_per_token())

    def apply_data_mix(self, mix: MantisTurboDataMix) -> None:
        self.data_mix = mix
        if mix == "v2_1b":
            self.domain_weights = dict(MANTIS_V2_1B_DOMAIN_WEIGHTS)
            self.cooldown_domain_weights = dict(MANTIS_V2_1B_COOLDOWN_WEIGHTS)
        elif mix != "v1":
            raise ValueError(f"Unknown data_mix {mix!r}; expected 'v1' or 'v2_1b'")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["arch"] = self.arch
        return d


class MantisTurboDepthSchedule:
    """Deterministic ordered/shuffled exit-depth schedule with exact block-token matching and resume.

    Matches `scripts/check_mantis_turbo.py:pilot_depths()` bit-for-bit on the 0.1-scale 100M pilot:
      - 0-65M: 6 cycles (or 8 paired Trapdoor steps)
      - 65-80M: 12 cycles (or 16 paired Trapdoor steps) -> 229 peak-rate deep updates
      - 80-100M (cooldown): shuffled 30/40/30% over {6, 9, 12} (or {8, 12, 16}) -> {6: 92, 9: 121, 12: 92}
      - In `shuffled` mode, equal-token pre-cooldown blocks (65,536 tok each; 2 updates before batch ramp,
        1 update after) are shuffled with identical cooldown tail.
    """

    def __init__(
        self,
        *,
        total_tokens: int,
        growth_tokens: int,
        stable_end_tokens: int,
        initial_batch_tokens: int,
        batch_tokens: int,
        batch_ramp_tokens: int,
        mode: MantisTurboScheduleMode = "ordered",
        seed: int = 1729,
        paired_trapdoor: bool = False,
        shallow_cycles: int = 6,
        mid_cycles: int = 9,
        deep_cycles: int = 12,
    ) -> None:
        if mode not in ("ordered", "shuffled", "progressive"):
            raise ValueError(f"Unknown schedule mode {mode!r}")
        self.mode = mode
        self.seed = int(seed)
        self.paired_trapdoor = bool(paired_trapdoor)
        self.shallow_cycles = int(shallow_cycles)
        self.mid_cycles = int(mid_cycles)
        self.deep_cycles = int(deep_cycles)

        # Build equal-token blocks of size `batch_tokens`
        has_half_ramp = (batch_ramp_tokens > 0) and (batch_tokens == 2 * initial_batch_tokens)
        ramp_blocks = math.ceil(batch_ramp_tokens / batch_tokens) if has_half_ramp else 0
        growth_blocks = math.ceil(growth_tokens / batch_tokens)
        cooldown_blocks = math.ceil(stable_end_tokens / batch_tokens)
        end_blocks = math.ceil(total_tokens / batch_tokens)

        n_tail = max(0, end_blocks - cooldown_blocks)
        side = round(0.30 * n_tail)
        tail_blocks = (
            [self.shallow_cycles] * side
            + [self.mid_cycles] * max(0, n_tail - 2 * side)
            + [self.deep_cycles] * side
        )

        rng = random.Random(self.seed)
        rng.shuffle(tail_blocks)
        if self.mode == "progressive":
            # pretrain_v2 progressive schedule:
            #   0-40%: C=6
            #  40-65%: shuffled 50/50 C=6 / C=9
            #  65-80%: shuffled 25/45/30 C=6 / C=9 / C=12
            # 80-100%: shuffled 30/40/30 C=6 / C=9 / C=12
            pre_growth_blocks = min(
                growth_blocks, math.ceil((total_tokens * 0.40) / batch_tokens)
            )
            n_mid = max(0, growth_blocks - pre_growth_blocks)
            mid_shallow = n_mid // 2
            mid_phase = [self.shallow_cycles] * mid_shallow + [self.mid_cycles] * (
                n_mid - mid_shallow
            )
            rng.shuffle(mid_phase)

            n_late = max(0, cooldown_blocks - growth_blocks)
            late_shallow = round(0.25 * n_late)
            late_deep = round(0.30 * n_late)
            late_mid = max(0, n_late - late_shallow - late_deep)
            late_phase = (
                [self.shallow_cycles] * late_shallow
                + [self.mid_cycles] * late_mid
                + [self.deep_cycles] * late_deep
            )
            rng.shuffle(late_phase)
            pre_blocks = [self.shallow_cycles] * pre_growth_blocks + mid_phase + late_phase
        else:
            pre_growth_blocks = growth_blocks
            early_blocks = [self.shallow_cycles] * growth_blocks + [self.deep_cycles] * max(
                0, cooldown_blocks - growth_blocks
            )
            if self.mode == "shuffled":
                pre_blocks = early_blocks.copy()
                rng.shuffle(pre_blocks)
            else:
                pre_blocks = early_blocks

        if has_half_ramp:
            pre_updates = [d for d in pre_blocks[:ramp_blocks] for _ in range(2)] + pre_blocks[ramp_blocks:]
            self.pre_growth_step = (
                2 * pre_growth_blocks
                if pre_growth_blocks <= ramp_blocks
                else ramp_blocks + pre_growth_blocks
            )
            self.growth_step = (
                2 * growth_blocks if growth_blocks <= ramp_blocks else ramp_blocks + growth_blocks
            )
            self.cooldown_step = (
                2 * cooldown_blocks if cooldown_blocks <= ramp_blocks else ramp_blocks + cooldown_blocks
            )
        else:
            pre_updates = pre_blocks
            self.pre_growth_step = pre_growth_blocks
            self.growth_step = growth_blocks
            self.cooldown_step = cooldown_blocks

        raw_depths = pre_updates + tail_blocks
        if self.paired_trapdoor:
            self.depths: list[int] = [PAIRED_TRAPDOOR_MAP[d] for d in raw_depths]
        else:
            self.depths = raw_depths

        self.cursor: int = 0
        self.deep_pre_cooldown_updates: int = max(0, cooldown_blocks - growth_blocks)
        self.cooldown_counts: dict[int, int] = dict(sorted(Counter(self.depths[self.cooldown_step :]).items()))

    def __len__(self) -> int:
        return len(self.depths)

    def depth_for_step(self, step: int) -> int:
        if step < len(self.depths):
            return self.depths[step]
        return self.depths[-1]

    def next_depth(self) -> int:
        d = self.depth_for_step(self.cursor)
        self.cursor += 1
        return d

    def state_dict(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "mode": self.mode,
            "seed": self.seed,
            "paired_trapdoor": self.paired_trapdoor,
            "cursor": self.cursor,
            "total_updates": len(self.depths),
            "growth_step": self.growth_step,
            "cooldown_step": self.cooldown_step,
        }
        if (self.shallow_cycles, self.mid_cycles, self.deep_cycles) != (6, 9, 12):
            state["depth_triple"] = [self.shallow_cycles, self.mid_cycles, self.deep_cycles]
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.cursor = int(state["cursor"])


@dataclass
class MantisTurboTrainConfig:
    """Training config for Mantis-Turbo and paired Trapdoor-24M pilot controls."""

    model: MantisTurboModelConfig = field(default_factory=MantisTurboModelConfig)
    kernels: KernelConfig = field(default_factory=KernelConfig)

    stage: MantisTurboStage = "mantis_turbo"
    run_name: str = "mantis_turbo_1B"
    runs_dir: str = "runs/mantis_turbo"
    data_dir: str = "/home/nsledgianowski/Projects/hula_shards/shards_8k"
    init_from: str | None = None
    resume_from: str | None = None

    # Token horizon & WSD + growth schedule (strictly token-driven)
    seq_len: int = 2_048
    total_tokens: int = 1_000_000_000
    warmup_tokens: int = 30_000_000
    growth_tokens: int = 650_000_000
    stable_end_tokens: int = 800_000_000
    easy_split_end_tokens: int = 200_000_000

    # Depth schedule mode ("ordered" = grow 6->12 at 65% then 6/9/12 cooldown; "shuffled" = control)
    schedule_mode: MantisTurboScheduleMode = "ordered"
    schedule_seed: int = 1729
    paired_trapdoor: bool = False

    # Batch-size warmup: 32,768 tok/step for first 30% -> 65,536 tok/step thereafter
    micro_batch_size: int = 4
    initial_batch_tokens: int = 32_768
    batch_tokens: int = 65_536
    batch_ramp_tokens: int = 300_000_000

    # Optimizer & regularization
    optimizer: MantisTurboOptimizer = "muon"
    peak_lr: float = 4e-4
    muon_lr: float = 0.003
    core_lr_mult: float = 0.7
    min_lr_ratio: float = 0.01
    wsd_decay_shape: str = "1-sqrt"
    beta1: float = 0.9
    beta2: float = 0.95
    adam_eps: float = 1e-8
    weight_decay: float = 0.1
    muon_weight_decay: float = 0.05
    grad_clip: float = 1.0
    z_loss_coeff: float = 1e-4

    # Aux-loss-free load balancing
    load_balance_eta: float = 1e-3

    # Decay-tail EMA (activates at stable_end_tokens)
    use_ema: bool = True
    ema_decay: float = 0.995

    # 4-role reasoning answer weighting
    reasoning_w_prompt: float = 0.25
    reasoning_w_answer: float = 6.0
    reasoning_w_eos: float = 1.0
    trace_w_prompt: float = 0.25
    trace_w_answer: float = 1.5
    trace_w_eos: float = 1.0
    mask_eos_transitions: bool = True

    data_mix: MantisTurboDataMix = "v1"

    # Domain mixes (stable vs cooldown — matched to Trapdoor24)
    domain_weights: dict[str, float] = field(
        default_factory=lambda: {
            "prose": 0.375,
            "code": 0.1875,
            "science": 0.09375,
            "lua_oss": 0.0625,
            "lua_exec": 0.03125,
            "lua_exec_pairs": 0.03125,
            "prontoqa": 0.125,
            "synth": 0.09375,
        }
    )
    cooldown_domain_weights: dict[str, float] = field(
        default_factory=lambda: {
            "prose": 0.3125,
            "code": 0.15625,
            "science": 0.125,
            "lua_oss": 0.0625,
            "lua_exec": 0.046875,
            "lua_exec_pairs": 0.046875,
            "prontoqa": 0.15625,
            "synth": 0.09375,
        }
    )

    # Logging, eval & runtime
    seed: int = 1729
    device: str = "cuda"
    compile_model: bool = True
    log_every: int = 20
    val_every: int = 500
    val_batches: int = 12
    ckpt_every: int = 2_000

    def lr_at_tokens(self, tokens_seen: int) -> tuple[float, float]:
        adam_lr = wsd_lr_at_tokens(
            tokens_seen,
            self.warmup_tokens,
            self.stable_end_tokens,
            self.total_tokens,
            self.peak_lr,
            min_lr_ratio=self.min_lr_ratio,
            decay_shape=self.wsd_decay_shape,
        )
        muon_lr = wsd_lr_at_tokens(
            tokens_seen,
            self.warmup_tokens,
            self.stable_end_tokens,
            self.total_tokens,
            self.muon_lr,
            min_lr_ratio=self.min_lr_ratio,
            decay_shape=self.wsd_decay_shape,
        )
        return adam_lr, muon_lr

    def current_batch_tokens(self, tokens_seen: int) -> int:
        if self.batch_ramp_tokens > 0 and tokens_seen < self.batch_ramp_tokens:
            return self.initial_batch_tokens
        return self.batch_tokens

    def build_depth_schedule(self) -> MantisTurboDepthSchedule:
        return MantisTurboDepthSchedule(
            total_tokens=self.total_tokens,
            growth_tokens=self.growth_tokens,
            stable_end_tokens=self.stable_end_tokens,
            initial_batch_tokens=self.initial_batch_tokens,
            batch_tokens=self.batch_tokens,
            batch_ramp_tokens=self.batch_ramp_tokens,
            mode=self.schedule_mode,
            seed=self.schedule_seed,
            paired_trapdoor=self.paired_trapdoor,
        )

    def load_balance_eta_at_tokens(self, tokens_seen: int) -> float:
        decay_start = int(0.90 * self.total_tokens)
        if tokens_seen < decay_start:
            return self.load_balance_eta
        rem = max(0.0, 1.0 - (tokens_seen - decay_start) / float(max(1, self.total_tokens - decay_start)))
        return self.load_balance_eta * rem

    def apply_pilot_scale(self, scale: float) -> None:
        self.total_tokens = max(self.batch_tokens * 4, int(round(self.total_tokens * scale)))
        self.warmup_tokens = max(self.initial_batch_tokens * 2, int(round(self.warmup_tokens * scale)))
        self.growth_tokens = int(round(self.growth_tokens * scale))
        self.stable_end_tokens = int(round(self.stable_end_tokens * scale))
        self.easy_split_end_tokens = int(round(self.easy_split_end_tokens * scale))
        self.batch_ramp_tokens = int(round(self.batch_ramp_tokens * scale))

    def apply_data_mix(self, mix: MantisTurboDataMix) -> None:
        self.data_mix = mix
        if mix == "v2_1b":
            self.domain_weights = dict(MANTIS_V2_1B_DOMAIN_WEIGHTS)
            self.cooldown_domain_weights = dict(MANTIS_V2_1B_COOLDOWN_WEIGHTS)
        elif mix != "v1":
            raise ValueError(f"Unknown data_mix {mix!r}; expected 'v1' or 'v2_1b'")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def for_stage(cls, stage: MantisTurboStage = "mantis_turbo", pilot_scale: float = 1.0) -> "MantisTurboTrainConfig":
        if stage == "mantis_turbo":
            cfg = cls(stage=stage, run_name="mantis_turbo_1B")
        elif stage == "mantis_turbo_context_only":
            cfg = cls(
                model=MantisTurboModelConfig(compare_context_only=True),
                stage=stage,
                run_name="mantis_turbo_ctxonly_1B",
            )
        elif stage == "mantis_turbo_orig_exit":
            cfg = cls(
                model=MantisTurboModelConfig(exit_normalize=False, exit_sync_alpha=0.0),
                stage=stage,
                run_name="mantis_turbo_origexit_1B",
            )
        elif stage == "trapdoor24_paired":
            cfg = cls(
                stage=stage,
                run_name="trapdoor24_paired_1B",
                paired_trapdoor=True,
            )
        else:
            raise ValueError(f"Unknown Mantis-Turbo stage {stage!r}")

        if pilot_scale != 1.0:
            cfg.apply_pilot_scale(pilot_scale)
            pct = int(round(cfg.total_tokens / 1e6))
            cfg.run_name = f"pilot_{stage}_{pct}M"
            cfg.log_every = 10
            cfg.val_every = 200
            cfg.ckpt_every = 500
        return cfg
