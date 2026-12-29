"""Configuration, exact parameter/FLOP accounting, and WSD+growth schedule for Kestrel-25M."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from models.mantis_turbo.config import (
    MANTIS_V2_1B_COOLDOWN_WEIGHTS,
    MANTIS_V2_1B_DOMAIN_WEIGHTS,
    MantisTurboDepthSchedule,
)
from models.trapdoor24.config import Trapdoor24ModelConfig
from shared.kernels.registry import KernelConfig
from shared.optim import wsd_lr_at_tokens

Kestrel25Optimizer = Literal["adamw", "muon"]
Kestrel25ScheduleMode = Literal["ordered", "shuffled"]
Kestrel25DataMix = Literal["v1", "v2_1b", "v3_1b"]
V2_ROOT = "/home/nsledgianowski/Projects/hula_shards/shards_8k"
V3_ROOT = V2_ROOT + "_kestrel_v3"

KESTREL25_EXACT_PARAMS = 25_210_552


@dataclass
class Kestrel25ModelConfig:
    """Kestrel-25M (`25,210,552` params) — Once-per-token top-4 specialist FiLM looped transformer.

    Front End: Prelude -> Sync x 4 -> h_sync -> Causal Memory Latch (12 MiB KV @ T=2048)
    Specialist Setup (once per active token when R > 0): top-4 of 32 width-256 SwiGLU specialists -> 4 basis vectors
    Recurrent Burrow (R steps): Trapdoor cross-attn + 4-lane mHC + L2-resident dense SwiGLU modulated via gate-basis FiLM
    Exit: Weighted 4-lane readout -> Token-wise dense Coda SwiGLU -> Tied output head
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

    # 4-lane mHC
    k_lanes: int = 4
    mhc_sig_dim: int = 16
    mhc_delta_dim: int = 64
    mhc_hidden_dim: int = 64
    sinkhorn_iters: int = 12

    # Kestrel once-per-token specialist pool + dense recurrent FiLM FFN
    n_experts: int = 32
    d_expert: int = 256
    top_k: int = 4
    d_ff_burrow: int = 512
    group_size: int = 64
    prior_bound: float = 2.0
    init_gain: float = 0.1
    load_balance_clamp: float = 2.0
    mid_refresh: bool = False  # Optional Step 2 mitigation: refresh specialists once at step = R // 2

    # Loop depths
    r_sync: int = 4
    default_eval_burrow: int = 12
    max_train_burrow: int = 16

    # Context, norms, init
    max_seq_len: int = 2_048
    rope_base: float = 10_000.0
    rmsnorm_eps: float = 1e-6
    eos_id: int = 1
    dropout: float = 0.0
    init_std: float = 0.02
    init_sync_anchor_bias: float = -2.1972245773362196  # sigmoid -> 0.10
    donor_max_train_burrow: int = 16

    intra_doc_mask: bool = True
    grad_checkpoint_burrow: bool = False

    def __post_init__(self) -> None:
        if self.n_q_heads * self.head_dim != self.d_model:
            raise ValueError("n_q_heads * head_dim must equal d_model")
        if self.n_q_heads % self.n_kv_heads != 0:
            raise ValueError("n_q_heads must be divisible by n_kv_heads")
        if self.d_ff_burrow % self.group_size != 0:
            raise ValueError(f"d_ff_burrow={self.d_ff_burrow} must be divisible by group_size={self.group_size}")
        if self.top_k > self.n_experts:
            raise ValueError(f"top_k={self.top_k} > n_experts={self.n_experts}")

    @property
    def arch(self) -> str:
        return "kestrel25"

    @property
    def mode(self) -> str:
        return "kestrel25_mid_refresh" if self.mid_refresh else "kestrel25"

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def rotary_dim(self) -> int:
        return round(self.head_dim * self.rotary_pct)

    @property
    def n_groups(self) -> int:
        return self.d_ff_burrow // self.group_size

    @property
    def residual_init_std(self) -> float:
        max_branches = 2 * (1 + self.r_sync + self.donor_max_train_burrow + 1)
        return self.init_std / math.sqrt(float(max_branches))

    def to_trapdoor_config(self) -> Trapdoor24ModelConfig:
        """Build the exact slot-free Trapdoor-24M donor config for shared front-end / attention / mHC / Coda."""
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
            n_routed_experts=32,
            n_shared_experts=1,
            d_expert=256,
            top_k=2,
            k_lanes=self.k_lanes,
            mhc_sig_dim=self.mhc_sig_dim,
            mhc_delta_dim=self.mhc_delta_dim,
            mhc_hidden_dim=self.mhc_hidden_dim,
            sinkhorn_iters=self.sinkhorn_iters,
            load_balance_clamp=self.load_balance_clamp,
            r_sync=self.r_sync,
            default_eval_burrow=self.default_eval_burrow,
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

    def kestrel_ffn_param_count(self) -> int:
        d = self.d_model
        e = self.n_experts
        de = self.d_expert
        df = self.d_ff_burrow
        router = e * d
        experts = e * (de * d + de * d + df * de)
        dense_ffn = 3 * d * df
        gains = 2 * self.n_groups
        return router + experts + dense_ffn + gains

    def expected_param_count(self) -> int:
        td = self.to_trapdoor_config()
        # Trapdoor BurrowMicroMoEFFN params: router(32*2d) + shared(3*d*256) + 32 routed(3*d*256)
        old_moe = (
            td.n_routed_experts * (2 * td.d_model)
            + 3 * td.d_model * td.d_expert * (td.n_shared_experts + td.n_routed_experts)
        )
        return td.expected_param_count() - old_moe + self.kestrel_ffn_param_count()

    def training_flops_per_token(self, seq_len: int, r_burrow: int | None = None) -> float:
        r = self.default_eval_burrow if r_burrow is None else int(r_burrow)
        td = self.to_trapdoor_config()
        base = td.training_flops_per_token(seq_len, r_burrow=r)
        if r <= 0:
            return float(base)
        old_ffn = td.n_routed_experts * (2 * td.d_model) + 3 * td.d_model * td.d_expert * (
            td.n_shared_experts + td.top_k
        )
        n_prep = 2 if (self.mid_refresh and r >= 2) else 1
        setup = n_prep * (
            self.n_experts * self.d_model
            + self.top_k * (2 * self.d_expert * self.d_model + self.d_ff_burrow * self.d_expert)
        )
        new_ffn = 3 * self.d_model * self.d_ff_burrow + 2 * self.n_groups
        saved = r * (old_ffn - new_ffn) - setup
        return float(base - 6 * saved)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["arch"] = self.arch
        return d


@dataclass
class Kestrel25TrainConfig:
    """Training config for Kestrel-25M 100M pilot & 1B full runs (matched to Mantis-Turbo / Trapdoor24)."""

    model: Kestrel25ModelConfig = field(default_factory=Kestrel25ModelConfig)
    kernels: KernelConfig = field(default_factory=KernelConfig)

    run_name: str = "kestrel25_1B_v3"
    runs_dir: str = "runs/kestrel25"
    data_dir: str = V3_ROOT
    init_from: str | None = None
    resume_from: str | None = None
    spectral_init: str | None = None
    spectral_sha256: str | None = None

    seq_len: int = 2_048
    total_tokens: int = 1_000_000_000
    warmup_tokens: int = 30_000_000
    growth_tokens: int = 650_000_000
    stable_end_tokens: int = 800_000_000
    easy_split_end_tokens: int = 200_000_000

    schedule_mode: Kestrel25ScheduleMode = "ordered"
    schedule_seed: int = 1729

    micro_batch_size: int = 4
    initial_batch_tokens: int = 32_768
    batch_tokens: int = 65_536
    batch_ramp_tokens: int = 300_000_000

    optimizer: Kestrel25Optimizer = "muon"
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

    load_balance_eta: float = 1e-3

    use_ema: bool = True
    ema_decay: float = 0.995

    reasoning_w_prompt: float = 0.25
    reasoning_w_answer: float = 6.0
    reasoning_w_eos: float = 1.0
    trace_w_prompt: float = 0.25
    trace_w_answer: float = 1.5
    trace_w_eos: float = 1.0
    mask_eos_transitions: bool = True

    data_mix: Kestrel25DataMix = "v3_1b"
    domain_weights: dict[str, float] = field(default_factory=lambda: dict(MANTIS_V2_1B_DOMAIN_WEIGHTS))
    cooldown_domain_weights: dict[str, float] = field(default_factory=lambda: dict(MANTIS_V2_1B_COOLDOWN_WEIGHTS))

    seed: int = 1729
    device: str = "cuda"
    compile_model: bool = True
    log_every: int = 20
    val_every: int | None = None  # v3 token milestones, or explicit step interval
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

    def domain_weights_at(self, seen: int) -> dict[str, float]:
        return self.domain_weights if seen < self.stable_end_tokens else self.cooldown_domain_weights

    def build_depth_schedule(self) -> MantisTurboDepthSchedule:
        """Ordered/shuffled Burrow schedule: 8 -> 16 at 65% -> {8, 12, 16} cooldown (paired to Mantis 6/9/12)."""
        return MantisTurboDepthSchedule(
            total_tokens=self.total_tokens,
            growth_tokens=self.growth_tokens,
            stable_end_tokens=self.stable_end_tokens,
            initial_batch_tokens=self.initial_batch_tokens,
            batch_tokens=self.batch_tokens,
            batch_ramp_tokens=self.batch_ramp_tokens,
            mode=self.schedule_mode,
            seed=self.schedule_seed,
            paired_trapdoor=True,
        )

    def load_balance_eta_at_tokens(self, tokens_seen: int) -> float:
        decay_start = int(0.90 * self.total_tokens)
        if tokens_seen < decay_start:
            return self.load_balance_eta
        rem = max(0.0, 1.0 - (tokens_seen - decay_start) / float(max(1, self.total_tokens - decay_start)))
        return self.load_balance_eta * rem

    def apply_pilot_scale(self, scale: float) -> None:
        self.total_tokens = max(self.batch_tokens * 4, round(self.total_tokens * scale))
        self.warmup_tokens = max(self.initial_batch_tokens * 2, round(self.warmup_tokens * scale))
        self.growth_tokens = round(self.growth_tokens * scale)
        self.stable_end_tokens = round(self.stable_end_tokens * scale)
        self.easy_split_end_tokens = round(self.easy_split_end_tokens * scale)
        self.batch_ramp_tokens = round(self.batch_ramp_tokens * scale)

    def apply_data_mix(self, mix: Kestrel25DataMix) -> None:
        self.data_mix = mix
        if self.data_dir in (V2_ROOT, V3_ROOT):
            self.data_dir = V3_ROOT if mix == "v3_1b" else V2_ROOT
        if mix in ("v2_1b", "v3_1b"):
            self.domain_weights = dict(MANTIS_V2_1B_DOMAIN_WEIGHTS)
            self.cooldown_domain_weights = dict(MANTIS_V2_1B_COOLDOWN_WEIGHTS)
        elif mix == "v1":
            self.domain_weights = {
                "prose": 0.375,
                "code": 0.1875,
                "science": 0.09375,
                "lua_oss": 0.0625,
                "lua_exec": 0.03125,
                "lua_exec_pairs": 0.03125,
                "prontoqa": 0.125,
                "synth": 0.09375,
            }
            self.cooldown_domain_weights = {
                "prose": 0.3125,
                "code": 0.15625,
                "science": 0.125,
                "lua_oss": 0.0625,
                "lua_exec": 0.046875,
                "lua_exec_pairs": 0.046875,
                "prontoqa": 0.15625,
                "synth": 0.09375,
            }
        else:
            raise ValueError(f"Unknown data_mix {mix!r}")

    @classmethod
    def from_checkpoint(cls, state: dict[str, Any]) -> Kestrel25TrainConfig:
        raw = dict(state["train_config"])
        raw["model"] = Kestrel25ModelConfig(**raw["model"])
        raw["kernels"] = KernelConfig(**raw["kernels"])
        return cls(**raw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
