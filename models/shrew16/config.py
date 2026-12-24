"""Exact configuration, parameter/FLOP accounting, and stochastic-depth curriculum for Shrew-16M."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from typing import Literal

from shared.kernels.registry import KernelConfig
from shared.optim import cosine_lr_at_step

Shrew16Mode = Literal["shrew16", "ctrl_dense_loop", "ctrl_dense_1pass"]
Shrew16KVPolicy = Literal["per_loop", "loop1_shared"]

SHREW16_EXACT_PARAMS = 16_617_216
SHREW16_CTRL_DENSE_LOOP_PARAMS = 16_592_640
SHREW16_CTRL_DENSE_1PASS_PARAMS = 16_670_592
SHREW16_INIT_ANCHOR_BIAS = -2.1972245773362196  # logit(0.10) -> sigmoid = 0.10


@dataclass
class Shrew16ModelConfig:
    """Shrew-16M (RouteLoop-16M) spec from docs/model_concepts/routeloop16_concept.md.

    1 dense prelude -> 2 shared micro-MoE core blocks x R loops (with bounded convex anchor) -> 1 dense coda.
    Exact trainable parameters: 16,617,216 (31.7 MiB BF16 total, 20.7 MiB core, 2.66M active params/loop).
    """

    vocab_size: int = 8_192
    d_model: int = 384
    d_ff: int = 768
    d_expert: int = 256
    n_routed_experts: int = 16
    top_k: int = 2
    n_shared_experts: int = 1
    anchor_bottleneck: int = 64

    n_q_heads: int = 6
    n_kv_heads: int = 2
    head_dim: int = 64

    n_prelude_blocks: int = 1
    n_core_blocks: int = 2
    n_coda_blocks: int = 1

    max_seq_len: int = 2_048
    rope_base: float = 10_000.0
    rmsnorm_eps: float = 1e-6
    dropout: float = 0.0

    mode: Shrew16Mode = "shrew16"
    d_ff_core_dense: int | None = None
    max_train_passes: int = 8
    default_eval_passes: int = 6
    kv_policy: Shrew16KVPolicy = "per_loop"
    grad_checkpoint_loops: bool = False

    init_std: float = 0.02
    init_anchor_bias: float = SHREW16_INIT_ANCHOR_BIAS
    load_balance_clamp: float = 2.0

    def __post_init__(self) -> None:
        if self.n_q_heads * self.head_dim != self.d_model:
            raise ValueError("n_q_heads * head_dim must equal d_model")
        if self.n_q_heads % self.n_kv_heads != 0:
            raise ValueError("n_q_heads must be divisible by n_kv_heads")
        if self.dropout != 0.0:
            raise ValueError("Shrew-16M spec fixes dropout = 0.0")
        if self.max_train_passes < 1:
            raise ValueError("max_train_passes must be >= 1")
        if self.mode == "shrew16" and (self.top_k < 1 or self.top_k > self.n_routed_experts):
            raise ValueError("top_k must be in [1, n_routed_experts]")
        if self.mode == "ctrl_dense_loop" and self.d_ff_core_dense is None:
            # Exact stored-expert param match: (1 shared + 16 routed) * 256 = 4,352
            self.d_ff_core_dense = (self.n_shared_experts + self.n_routed_experts) * self.d_expert
        if self.mode == "ctrl_dense_1pass":
            self.max_train_passes = 1
            self.default_eval_passes = 1

    @property
    def arch(self) -> str:
        return "shrew16"

    @property
    def uses_anchor(self) -> bool:
        return self.mode in ("shrew16", "ctrl_dense_loop") and self.n_core_blocks > 0

    @property
    def uses_moe(self) -> bool:
        return self.mode == "shrew16"

    @property
    def resolved_core_dense_ff(self) -> int:
        if self.d_ff_core_dense is not None:
            return self.d_ff_core_dense
        return self.d_ff

    @property
    def n_distinct_blocks(self) -> int:
        return self.n_prelude_blocks + self.n_core_blocks + self.n_coda_blocks

    def n_executed_blocks(self, n_passes: int | None = None) -> int:
        p = self.default_eval_passes if n_passes is None else n_passes
        if self.mode == "ctrl_dense_1pass":
            p = 1
        return self.n_prelude_blocks + p * self.n_core_blocks + self.n_coda_blocks

    @property
    def residual_init_std(self) -> float:
        """Output projection init scale: 0.02 / sqrt(2 * max_executed_blocks)."""
        max_exec = self.n_executed_blocks(self.max_train_passes)
        return self.init_std / math.sqrt(2.0 * max_exec)

    def _attn_params_per_block(self) -> int:
        kv_dim = self.n_kv_heads * self.head_dim
        return self.d_model * self.d_model * 2 + self.d_model * kv_dim * 2

    def _dense_block_params(self, d_ff: int) -> int:
        return self._attn_params_per_block() + 3 * self.d_model * d_ff + 2 * self.d_model

    def _anchor_params(self) -> int:
        if not self.uses_anchor:
            return 0
        return (2 * self.d_model) * self.anchor_bottleneck + self.anchor_bottleneck * self.d_model + self.d_model

    def expected_param_count(self) -> int:
        """Exact analytical distinct parameter count (16,617,216 for default Shrew-16M)."""
        embed = self.vocab_size * self.d_model
        prelude_coda = (self.n_prelude_blocks + self.n_coda_blocks) * self._dense_block_params(self.d_ff)
        if self.uses_moe:
            attn = self._attn_params_per_block()
            experts = (self.n_shared_experts + self.n_routed_experts) * (3 * self.d_model * self.d_expert)
            router = (2 * self.d_model) * self.n_routed_experts
            norms = 2 * self.d_model
            core = self.n_core_blocks * (attn + experts + router + norms)
        elif self.mode == "ctrl_dense_loop":
            core = self.n_core_blocks * self._dense_block_params(self.resolved_core_dense_ff)
        else:
            core = self.n_core_blocks * self._dense_block_params(self.d_ff)
        return embed + prelude_coda + core + self._anchor_params() + self.d_model

    def active_block_param_count(self, n_passes: int | None = None) -> int:
        """Active non-embedding block + anchor parameters executed for a given loop count R."""
        p = self.default_eval_passes if n_passes is None else n_passes
        if self.mode == "ctrl_dense_1pass":
            p = 1
        prelude_coda = (self.n_prelude_blocks + self.n_coda_blocks) * self._dense_block_params(self.d_ff)
        if self.uses_moe:
            active_experts = (self.n_shared_experts + self.top_k) * (3 * self.d_model * self.d_expert)
            per_core = self._attn_params_per_block() + active_experts + (2 * self.d_model) * self.n_routed_experts + 2 * self.d_model
        elif self.mode == "ctrl_dense_loop":
            per_core = self._dense_block_params(self.resolved_core_dense_ff)
        else:
            per_core = self._dense_block_params(self.d_ff)
        per_loop = self.n_core_blocks * per_core + self._anchor_params()
        return prelude_coda + p * per_loop

    def persistent_kv_bytes(
        self,
        seq_len: int | None = None,
        batch_size: int = 1,
        n_passes: int | None = None,
        kv_policy: Shrew16KVPolicy | None = None,
        dtype_bytes: int = 2,
    ) -> int:
        """Exact decoding KV cache footprint in bytes."""
        t = self.max_seq_len if seq_len is None else seq_len
        policy = self.kv_policy if kv_policy is None else kv_policy
        if policy == "loop1_shared" or self.mode == "ctrl_dense_1pass":
            n_layers = self.n_distinct_blocks
        else:
            n_layers = self.n_executed_blocks(n_passes)
        per_tok_layer = self.n_kv_heads * self.head_dim * 2 * dtype_bytes
        return batch_size * n_layers * t * per_tok_layer

    def training_flops_per_token(
        self,
        seq_len: int | None = None,
        n_passes: float | None = None,
        include_dual_exit: bool = False,
    ) -> float:
        """Analytical fwd+bwd training FLOPs per token (6N active matmuls + 6TD causal attn/layer)."""
        t = self.max_seq_len if seq_len is None else seq_len
        if n_passes is None:
            # Curriculum average: 10% uniform{1,2,4} (avg 2.333) + 90% {2:15%,4:25%,6:35%,8:25%} (avg 5.4) = 5.093
            p = 1.0 if self.mode == "ctrl_dense_1pass" else (0.10 * (7.0 / 3.0) + 0.90 * 5.4)
        else:
            p = float(n_passes)

        attn_m = self._attn_params_per_block()
        dense_m = attn_m + 3 * self.d_model * self.d_ff
        prelude_coda_m = (self.n_prelude_blocks + self.n_coda_blocks) * dense_m
        if self.uses_moe:
            core_ffn_m = (self.n_shared_experts + self.top_k) * (3 * self.d_model * self.d_expert)
            core_router_m = (2 * self.d_model) * self.n_routed_experts
            core_m = self.n_core_blocks * (attn_m + core_ffn_m + core_router_m)
        elif self.mode == "ctrl_dense_loop":
            core_m = self.n_core_blocks * (attn_m + 3 * self.d_model * self.resolved_core_dense_ff)
        else:
            core_m = self.n_core_blocks * dense_m
        anchor_m = (2 * self.d_model) * self.anchor_bottleneck + self.anchor_bottleneck * self.d_model if self.uses_anchor else 0
        lm_head_m = self.vocab_size * self.d_model

        active_matmuls = prelude_coda_m + p * (core_m + anchor_m) + lm_head_m
        exec_blocks = float(self.n_prelude_blocks + self.n_coda_blocks) + p * float(self.n_core_blocks)
        if include_dual_exit and p >= 2.0 and self.n_coda_blocks > 0:
            # Extra coda + LM head application for the intermediate-loop exit
            active_matmuls += self.n_coda_blocks * dense_m + lm_head_m
            exec_blocks += float(self.n_coda_blocks)

        matmul_flops = 6.0 * active_matmuls
        attn_flops = exec_blocks * 6.0 * float(t) * float(self.d_model)
        return matmul_flops + attn_flops

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Shrew16TrainConfig:
    """Training recipe for Shrew-16M (1B stochastic-depth curriculum) and FLOP-matched controls."""

    arch: str = "shrew16"
    run_name: str = "shrew16_1B"
    runs_dir: str = "runs/shrew16"
    # Reuses existing 8,192-vocab Loop30 shards on popos with zero extra data prep
    data_dir: str = "/home/nsledgianowski/Projects/trainingdata/loop30_shards"
    tokenizer_path: str = "/home/nsledgianowski/Projects/trainingdata/loop30_tokenizer/tokenizer.json"

    stage: Literal["shrew16", "ctrl_dense_loop", "ctrl_dense_1pass", "custom"] = "shrew16"
    init_from: str | None = None

    total_tokens: int = 1_000_000_000
    batch_tokens: int = 65_536
    micro_batch_size: int = 8
    seq_len: int = 2_048
    data_token_offset: int = 0

    # 3-domain Loop30 mixture (60% prose / 30% code / 10% synthetic state-tracking)
    mix_prose: float = 0.60
    mix_code: float = 0.30
    mix_synth: float = 0.10

    # Stochastic depth curriculum (first 10% warmup in {1,2,4}; remaining 90% weighted {2,4,6,8})
    curriculum_warmup_frac: float = 0.10
    warmup_depths: tuple[int, ...] = (1, 2, 4)
    main_depths: tuple[int, ...] = (2, 4, 6, 8)
    main_depth_probs: tuple[float, ...] = (0.15, 0.25, 0.35, 0.25)

    # Dual-exit trajectory supervision (0.85 final + 0.15 sampled intermediate pass when R >= 2)
    dual_exit_weight: float = 0.15

    # Aux-loss-free pooled load balancing for MoE routers
    load_balance_eta: float = 1e-3
    load_balance_decay_frac: float = 0.10

    peak_lr: float = 4e-4
    min_lr_ratio: float = 0.10
    warmup_steps: int = 300
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    adam_eps: float = 1e-8
    grad_clip: float = 1.0

    seed: int = 1337
    compile_model: bool = True
    log_every: int = 10
    val_every: int = 250
    val_batches: int = 16
    ckpt_every: int = 3_815  # ~250M tokens at 65,536 tok/step
    enable_tensorboard: bool = False
    device: str = "cuda"

    model: Shrew16ModelConfig = field(default_factory=Shrew16ModelConfig)
    kernels: KernelConfig = field(default_factory=KernelConfig)

    @property
    def domain_weights(self) -> dict[str, float]:
        weights = {
            "prose": self.mix_prose,
            "code": self.mix_code,
            "synth": self.mix_synth,
        }
        return {k: v for k, v in weights.items() if v > 0.0}

    @property
    def tokens_per_micro_step(self) -> int:
        return self.micro_batch_size * self.seq_len

    @property
    def grad_accum_steps(self) -> int:
        if self.batch_tokens % self.tokens_per_micro_step != 0:
            raise ValueError(
                f"batch_tokens ({self.batch_tokens}) must be divisible by "
                f"micro_batch_size * seq_len ({self.tokens_per_micro_step})"
            )
        return self.batch_tokens // self.tokens_per_micro_step

    @property
    def total_steps(self) -> int:
        return math.ceil(self.total_tokens / self.batch_tokens)

    @property
    def min_lr(self) -> float:
        return self.peak_lr * self.min_lr_ratio

    def lr_at_step(self, step: int) -> float:
        return cosine_lr_at_step(step, self.warmup_steps, self.total_steps, self.peak_lr, self.min_lr_ratio)

    def load_balance_eta_at_step(self, step: int) -> float:
        """Constant eta until final load_balance_decay_frac of training, then linear decay to 0."""
        if not self.model.uses_moe or self.load_balance_eta <= 0.0:
            return 0.0
        frac = step / float(max(1, self.total_steps))
        if frac >= 1.0:
            return 0.0
        decay_start = 1.0 - self.load_balance_decay_frac
        if frac <= decay_start:
            return self.load_balance_eta
        rem = max(0.0, 1.0 - (frac - decay_start) / max(1e-8, self.load_balance_decay_frac))
        return self.load_balance_eta * rem

    def passes_for_step(self, step: int, rng: random.Random) -> int:
        """Stochastic loop depth sampled once per optimizer update."""
        if self.model.mode == "ctrl_dense_1pass":
            return 1
        frac = step / float(max(1, self.total_steps))
        if frac < self.curriculum_warmup_frac:
            return rng.choice(self.warmup_depths)
        return rng.choices(self.main_depths, weights=self.main_depth_probs, k=1)[0]

    def mid_pass_for_step(self, n_passes: int, rng: random.Random) -> int | None:
        """Sample an intermediate exit pass in {1..R-1} for dual-exit supervision."""
        if self.model.mode == "ctrl_dense_1pass" or n_passes < 2 or self.dual_exit_weight <= 0.0:
            return None
        return rng.randint(1, n_passes - 1)

    @classmethod
    def for_stage(
        cls,
        stage: Literal["shrew16", "ctrl_dense_loop", "ctrl_dense_1pass"],
        pilot_scale: float = 1.0,
        **overrides,
    ) -> Shrew16TrainConfig:
        """Build spec-accurate configs for Shrew-16M (1B) and FLOP-matched dense controls."""
        ref_shrew = Shrew16ModelConfig(mode="shrew16")
        ref_flops = ref_shrew.training_flops_per_token(2_048, include_dual_exit=True)

        if stage == "shrew16":
            total_tokens = round(1_000_000_000 * pilot_scale)
            run_name = "shrew16_1B" if pilot_scale == 1.0 else f"pilot_shrew16_{round(pilot_scale * 1000)}M"
            cfg = cls(
                run_name=run_name,
                stage="shrew16",
                total_tokens=total_tokens,
                warmup_steps=max(20, round(300 * pilot_scale)),
                ckpt_every=max(250, math.ceil(total_tokens / 65_536 / 4)),
                model=Shrew16ModelConfig(mode="shrew16", default_eval_passes=6),
            )
        elif stage == "ctrl_dense_loop":
            # Same 16.6M stored params, dense core MLP (no routing), FLOP-matched to Shrew-16M
            m_ctrl = Shrew16ModelConfig(mode="ctrl_dense_loop", default_eval_passes=6)
            ctrl_flops = m_ctrl.training_flops_per_token(2_048, include_dual_exit=True)
            flop_ratio = ref_flops / ctrl_flops
            total_tokens = round(1_000_000_000 * flop_ratio * pilot_scale)
            run_name = (
                f"shrew16_ctrl_denseloop_{round(total_tokens / 1e6)}M"
                if pilot_scale == 1.0
                else f"pilot_shrew16_ctrl_denseloop_{round(total_tokens / 1e6)}M"
            )
            cfg = cls(
                run_name=run_name,
                stage="ctrl_dense_loop",
                total_tokens=total_tokens,
                warmup_steps=max(20, round(300 * pilot_scale)),
                ckpt_every=max(250, math.ceil(total_tokens / 65_536 / 4)),
                model=m_ctrl,
            )
        elif stage == "ctrl_dense_1pass":
            # Non-looped 10-layer 16.67M dense decoder, FLOP-matched to Shrew-16M
            m_ctrl = Shrew16ModelConfig(
                mode="ctrl_dense_1pass",
                d_ff=832,
                n_prelude_blocks=0,
                n_core_blocks=10,
                n_coda_blocks=0,
                max_train_passes=1,
                default_eval_passes=1,
            )
            ctrl_flops = m_ctrl.training_flops_per_token(2_048, n_passes=1.0, include_dual_exit=False)
            flop_ratio = ref_flops / ctrl_flops
            total_tokens = round(1_000_000_000 * flop_ratio * pilot_scale)
            run_name = (
                f"shrew16_ctrl_1pass_{round(total_tokens / 1e6)}M"
                if pilot_scale == 1.0
                else f"pilot_shrew16_ctrl_1pass_{round(total_tokens / 1e6)}M"
            )
            cfg = cls(
                run_name=run_name,
                stage="ctrl_dense_1pass",
                total_tokens=total_tokens,
                dual_exit_weight=0.0,
                warmup_steps=max(20, round(300 * pilot_scale)),
                ckpt_every=max(250, math.ceil(total_tokens / 65_536 / 4)),
                model=m_ctrl,
            )
        else:
            raise ValueError(f"Unknown Shrew-16M stage: {stage}")

        for k, v in overrides.items():
            if v is not None:
                setattr(cfg, k, v)
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)
