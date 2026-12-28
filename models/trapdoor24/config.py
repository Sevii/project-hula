"""Exact configuration, parameter/FLOP accounting, and pilot/full presets for Trapdoor Spider (`trapdoor24`)."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from shared.kernels.registry import KernelConfig
from shared.optim import wsd_lr_at_tokens

Trapdoor24Mode = Literal["trapdoor24", "ctrl_single_lane", "ctrl_dense_1pass"]
Trapdoor24SlotMode = Literal["none", "readonly", "writable", "mlp_ctrl"]
Trapdoor24Optimizer = Literal["adamw", "muon"]

TRAPDOOR24_EXACT_PARAMS = 24_833_704
TRAPDOOR24_CTRL_SINGLE_LANE_PARAMS = 24_876_928
TRAPDOOR24_CTRL_1PASS_PARAMS = 24_651_264


@dataclass
class Trapdoor24ModelConfig:
    """Trapdoor Spider v0.3 (`24,833,704` params) 2-Stage Deep-Burrow Looped Micro-MoE.

    Above Ground: 1 dense Prelude + 1 dense Sync Core x R_sync (4) + Dedicated Memory Latch
    Below Ground: 1 32-expert Micro-MoE Burrow Core with Sub-Layer Lane-Aware 4-lane mHC x R_burrow
    Trapdoor Exit: Token-wise per-lane readout + dense Coda SwiGLU (no Coda self-attention!)
    """

    vocab_size: int = 8_192
    d_model: int = 512
    n_q_heads: int = 8
    n_kv_heads: int = 4
    head_dim: int = 64
    rotary_pct: float = 0.5  # 50% Partial RoPE: 32 positional dims + 32 Content-NoPE dims

    # Dense stage widths
    d_ff_prelude: int = 1_024
    d_ff_sync: int = 1_024
    d_ff_coda: int = 1_280
    anchor_bottleneck: int = 64

    # Burrow Micro-MoE & 4-Lane mHC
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

    # Non-looped 1-pass control params (when mode == "ctrl_dense_1pass")
    ctrl_1pass_layers: int = 8
    ctrl_1pass_ff: int = 1_152

    # Loop depths
    r_sync: int = 4
    default_eval_burrow: int = 12  # R_total = 4 + 12 = 16 primary eval depth
    max_train_burrow: int = 16     # R_total = 4 + 16 = 20 max train depth

    # Context, norms, init
    max_seq_len: int = 2_048
    rope_base: float = 10_000.0
    rmsnorm_eps: float = 1e-6
    eos_id: int = 1
    dropout: float = 0.0
    init_std: float = 0.02
    init_sync_anchor_bias: float = -2.1972245773362196  # sigmoid -> 0.10

    mode: Trapdoor24Mode = "trapdoor24"
    slot_mode: Trapdoor24SlotMode = "none"
    n_slots: int = 8
    n_slot_heads: int = 4
    slot_head_dim: int = 32
    slot_init_rank: int = 64
    slot_ctrl_ff: int = 280
    intra_doc_mask: bool = True
    grad_checkpoint_burrow: bool = False
    exit_normalize: bool = False
    exit_sync_alpha: float = 0.0

    def __post_init__(self) -> None:
        if self.n_q_heads * self.head_dim != self.d_model:
            raise ValueError("n_q_heads * head_dim must equal d_model")
        if self.n_q_heads % self.n_kv_heads != 0:
            raise ValueError("n_q_heads must be divisible by n_kv_heads")
        if self.rotary_dim % 2 != 0:
            raise ValueError(f"rotary_dim={self.rotary_dim} must be even")
        if self.mode == "ctrl_single_lane":
            self.k_lanes = 1
        if self.mode == "ctrl_dense_1pass":
            self.r_sync = 0
            self.default_eval_burrow = 0

    @property
    def arch(self) -> str:
        return "trapdoor24"

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def rotary_dim(self) -> int:
        return int(round(self.head_dim * self.rotary_pct))

    @property
    def uses_mhc(self) -> bool:
        return self.mode == "trapdoor24" and self.k_lanes > 1

    @property
    def slot_dim(self) -> int:
        return self.n_slot_heads * self.slot_head_dim

    def extra_slot_params(self) -> int:
        if self.slot_mode == "none" or self.mode == "ctrl_dense_1pass":
            return 0
        d = self.d_model
        if self.slot_mode == "mlp_ctrl":
            return d + 3 * d * self.slot_ctrl_ff
        sd = self.slot_dim
        s = self.n_slots
        shd = self.slot_head_dim
        rk = self.slot_init_rank
        init_p = d + d * rk + 2 * (rk * s * sd + s * sd) + shd
        read_p = d * sd + shd + sd * d
        if self.slot_mode == "readonly":
            return init_p + read_p
        write_p = d + d * sd + shd + d * sd + (d * self.n_slot_heads + self.n_slot_heads)
        return init_p + read_p + write_p

    @property
    def residual_init_std(self) -> float:
        """Scale residual outputs by 0.02 / sqrt(2 * max_executed_blocks + 2)."""
        if self.mode == "ctrl_dense_1pass":
            return self.init_std / math.sqrt(2.0 * self.ctrl_1pass_layers)
        # 1 prelude + 4 sync + 16 burrow + 1 coda = 22 blocks -> 44 residual branches
        max_branches = 2 * (1 + self.r_sync + self.max_train_burrow + 1)
        return self.init_std / math.sqrt(float(max_branches))

    def expected_param_count(self) -> int:
        d = self.d_model
        kv = self.kv_dim
        hd = self.head_dim
        emb = self.vocab_size * d
        attn_full = 2 * d * d + 2 * d * kv
        qk_std = 2 * hd
        final_norm = d

        if self.mode == "ctrl_dense_1pass":
            blk = attn_full + qk_std + 3 * d * self.ctrl_1pass_ff + 2 * d
            return emb + self.ctrl_1pass_layers * blk + final_norm

        pre = attn_full + qk_std + 3 * d * self.d_ff_prelude + 2 * d
        sync_anchor = (2 * d) * self.anchor_bottleneck + self.anchor_bottleneck * d + d
        sync_blk = attn_full + qk_std + 3 * d * self.d_ff_sync + 2 * d + sync_anchor
        latch = d + 2 * d * kv + hd  # RMSNorm_mem + W_k_latch, W_v_latch + K_latch_norm

        burrow_attn = 2 * d * d + hd  # W_q_burrow, W_o_burrow, Q_burrow_norm
        burrow_sh = self.n_shared_experts * 3 * d * self.d_expert
        burrow_rt = self.n_routed_experts * 3 * d * self.d_expert
        burrow_rtr = (2 * d) * self.n_routed_experts
        burrow_norms = 2 * d

        if self.uses_mhc:
            k = self.k_lanes
            lane_init = k * d
            mhc_out = k * k + 5 * k
            mhc = (
                d * self.mhc_sig_dim
                + d * self.mhc_delta_dim
                + (k * self.mhc_sig_dim + self.mhc_delta_dim) * self.mhc_hidden_dim
                + self.mhc_hidden_dim * mhc_out
                + mhc_out
            )
            coda_readout = k * d + k
        else:
            lane_init = 0
            mhc = (2 * d) * self.anchor_bottleneck + self.anchor_bottleneck * d + d
            coda_readout = 0

        coda_ffn = 3 * d * self.d_ff_coda + d
        return (
            emb
            + pre
            + sync_blk
            + latch
            + burrow_attn
            + burrow_sh
            + burrow_rt
            + burrow_rtr
            + burrow_norms
            + lane_init
            + mhc
            + coda_readout
            + coda_ffn
            + final_norm
            + self.extra_slot_params()
        )

    def active_non_emb_params(self, r_burrow: int | None = None) -> int:
        if self.mode == "ctrl_dense_1pass":
            return self.expected_param_count() - self.vocab_size * self.d_model
        rb = self.default_eval_burrow if r_burrow is None else int(r_burrow)
        d = self.d_model
        kv = self.kv_dim
        hd = self.head_dim
        attn_full = 2 * d * d + 2 * d * kv
        qk_std = 2 * hd
        pre = attn_full + qk_std + 3 * d * self.d_ff_prelude + 2 * d
        sync_anchor = (2 * d) * self.anchor_bottleneck + self.anchor_bottleneck * d + d
        act_sync = attn_full + qk_std + 3 * d * self.d_ff_sync + 2 * d + sync_anchor
        latch = (d + 2 * d * kv + hd) if rb > 0 else 0
        if self.uses_mhc:
            k = self.k_lanes
            mhc_out = k * k + 5 * k
            mhc = (
                d * self.mhc_sig_dim
                + d * self.mhc_delta_dim
                + (k * self.mhc_sig_dim + self.mhc_delta_dim) * self.mhc_hidden_dim
                + self.mhc_hidden_dim * mhc_out
                + mhc_out
            )
            coda_ro = k * d + k
        else:
            mhc = (2 * d) * self.anchor_bottleneck + self.anchor_bottleneck * d + d
            coda_ro = 0
        act_burrow = (
            (2 * d * d + hd)
            + (self.n_shared_experts + self.top_k) * 3 * d * self.d_expert
            + (2 * d) * self.n_routed_experts
            + 2 * d
            + mhc
        )
        coda = coda_ro + 3 * d * self.d_ff_coda + d
        return pre + self.r_sync * act_sync + latch + rb * act_burrow + coda

    def training_flops_per_token(self, seq_len: int, r_burrow: int | None = None) -> float:
        emb = self.vocab_size * self.d_model
        if self.mode == "ctrl_dense_1pass":
            n_non_emb = self.active_non_emb_params(0)
            return float(6 * (n_non_emb + emb) + 6 * self.ctrl_1pass_layers * seq_len * self.d_model)
        rb = self.default_eval_burrow if r_burrow is None else int(r_burrow)
        n_non_emb = self.active_non_emb_params(rb)
        attn_layers = 1 + self.r_sync + rb
        return float(6 * (n_non_emb + emb) + 6 * attn_layers * seq_len * self.d_model)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["arch"] = self.arch
        return d


@dataclass
class Trapdoor24TrainConfig:
    """Training configuration supporting WSD token schedules, batch-size warmup, 4-role weighting,
    AdamW or MuonAdamW, decay-tail EMA, and cumulative Pilots A-G."""

    model: Trapdoor24ModelConfig = field(default_factory=Trapdoor24ModelConfig)
    kernels: KernelConfig = field(default_factory=KernelConfig)

    stage: str = "trapdoor24"
    run_name: str = "trapdoor24_1B"
    runs_dir: str = "runs/trapdoor24"
    data_dir: str = "/home/nsledgianowski/Projects/hula_shards/shards_8k"
    init_from: str | None = None
    resume_from: str | None = None

    # Token horizon & WSD schedule (strictly token-driven!)
    seq_len: int = 2_048
    total_tokens: int = 1_000_000_000
    warmup_tokens: int = 30_000_000
    stable_end_tokens: int = 800_000_000
    burrow_warmup_tokens: int = 100_000_000
    easy_split_end_tokens: int = 200_000_000

    # Batch-size warmup: 32,768 tok/step for first 300M -> 65,536 tok/step thereafter
    micro_batch_size: int = 4
    initial_batch_tokens: int = 32_768
    batch_tokens: int = 65_536
    batch_ramp_tokens: int = 300_000_000

    # Optimizer & regularization (Moonlight-scaled Muon: RMS(scale*O)=0.2, so muon_lr=0.003 -> RMS 6e-4!)
    optimizer: Trapdoor24Optimizer = "adamw"
    peak_lr: float = 4e-4
    muon_lr: float = 0.003
    core_lr_mult: float = 1.0
    min_lr_ratio: float = 0.01
    wsd_decay_shape: str = "1-sqrt"
    beta1: float = 0.9
    beta2: float = 0.95
    adam_eps: float = 1e-8
    weight_decay: float = 0.1
    muon_weight_decay: float = 0.1
    grad_clip: float = 1.0
    z_loss_coeff: float = 1e-4

    # Aux-loss-free load balancing
    load_balance_eta: float = 1e-3

    # Decay-tail EMA (activates at stable_end_tokens)
    use_ema: bool = True
    ema_decay: float = 0.995

    # Stopgrad shallow-difficulty focusing (Pilot G; 0.0 = off)
    difficulty_focus_alpha: float = 0.0

    # 4-role reasoning answer weighting (applied to prontoqa, lua_exec, lua_exec_pairs, synth)
    reasoning_w_prompt: float = 0.25
    reasoning_w_answer: float = 6.0
    reasoning_w_eos: float = 1.0
    mask_eos_transitions: bool = True

    # Domain mixes (stable vs cooldown)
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
    seed: int = 20261224
    device: str = "cuda"
    compile_model: bool = True
    log_every: int = 20
    val_every: int = 500
    val_batches: int = 12
    ckpt_every: int = 2_000

    def lr_at_tokens(self, tokens_seen: int) -> tuple[float, float]:
        """Return `(adam_lr, muon_lr)` driven strictly by cumulative `tokens_seen`."""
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

    def sample_r_burrow(self, tokens_seen: int, rng: random.Random) -> int:
        if self.model.mode == "ctrl_dense_1pass":
            return 0
        if tokens_seen < self.burrow_warmup_tokens:
            return rng.choice((0, 4, 8))
        if tokens_seen >= self.stable_end_tokens:
            r = rng.random()
            if r < 0.30:
                return 8
            if r < 0.70:
                return 12
            return 16
        r = rng.random()
        if r < 0.20:
            return 4
        if r < 0.50:
            return 8
        if r < 0.80:
            return 12
        return 16

    def load_balance_eta_at_tokens(self, tokens_seen: int) -> float:
        decay_start = int(0.90 * self.total_tokens)
        if tokens_seen < decay_start:
            return self.load_balance_eta
        rem = max(0.0, 1.0 - (tokens_seen - decay_start) / float(max(1, self.total_tokens - decay_start)))
        return self.load_balance_eta * rem

    def apply_pilot_scale(self, scale: float) -> None:
        """Scale all token milestones proportionally (e.g. 0.1 -> 100M pilot with 10M burrow warmup!)."""
        self.total_tokens = max(self.batch_tokens * 4, int(round(self.total_tokens * scale)))
        self.warmup_tokens = max(self.initial_batch_tokens * 2, int(round(self.warmup_tokens * scale)))
        self.stable_end_tokens = int(round(self.stable_end_tokens * scale))
        self.burrow_warmup_tokens = int(round(self.burrow_warmup_tokens * scale))
        self.easy_split_end_tokens = int(round(self.easy_split_end_tokens * scale))
        self.batch_ramp_tokens = int(round(self.batch_ramp_tokens * scale))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def for_stage(cls, stage: str, pilot_scale: float = 1.0) -> "Trapdoor24TrainConfig":
        if stage == "trapdoor24":
            cfg = cls(stage="trapdoor24", run_name="trapdoor24_1B")
        elif stage == "ctrl_single_lane":
            cfg = cls(
                model=Trapdoor24ModelConfig(mode="ctrl_single_lane", k_lanes=1),
                stage="ctrl_single_lane",
                run_name="ctrl_single_lane_1B",
            )
        elif stage == "ctrl_dense_1pass":
            cfg = cls(
                model=Trapdoor24ModelConfig(mode="ctrl_dense_1pass"),
                stage="ctrl_dense_1pass",
                run_name="ctrl_dense_1pass_1.56B",
                total_tokens=1_564_000_000,
                stable_end_tokens=1_251_200_000,
                warmup_tokens=46_920_000,
                batch_ramp_tokens=469_200_000,
            )
        else:
            raise ValueError(f"Unknown stage {stage!r}; expected 'trapdoor24', 'ctrl_single_lane', or 'ctrl_dense_1pass'")

        if pilot_scale != 1.0:
            cfg.apply_pilot_scale(pilot_scale)
            pct = int(round(cfg.total_tokens / 1e6))
            cfg.run_name = f"pilot_{stage}_{pct}M"
            cfg.log_every = 10
            cfg.val_every = 150
            cfg.ckpt_every = 500
        return cfg
