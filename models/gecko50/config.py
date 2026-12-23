"""Exact configuration, parameter/FLOP accounting, and curriculum presets for Gecko-50M (Loop-50)."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from typing import Literal

from shared.kernels.registry import KernelConfig
from shared.optim import cosine_lr_at_step

Gecko50Mode = Literal["gecko50", "ctrl_nonlooped"]

GECKO50_EXACT_PARAMS = 49_162_880

# Reserved special token layout aligned with PrOntoQA 100K & Latent50 (IDs 0..10)
GECKO50_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|pad|>",       # 0
    "<|bos|>",       # 1
    "<|eos|>",       # 2
    "<|user|>",      # 3
    "<|assistant|>", # 4
    "<|reason|>",    # 5
    "<|direct|>",    # 6
    "<think>",       # 7
    "</think>",      # 8
    "<answer>",      # 9
    "</answer>",     # 10
)


@dataclass
class Gecko50ModelConfig:
    """Gecko-50M (Loop-50) specification from docs/model_concepts/loop50_concept.md.

    1 stem + 6 shared core blocks (1 or 2 passes) + 1 output block = 8 distinct / 8 or 14 executed blocks.
    Exact trainable parameters: 49,162,880.
    """

    vocab_size: int = 16_384
    d_model: int = 640
    d_ff: int = 1_664
    n_q_heads: int = 10
    n_kv_heads: int = 10
    head_dim: int = 64
    n_stem_blocks: int = 1
    n_core_blocks: int = 6
    n_output_blocks: int = 1
    max_seq_len: int = 1_024
    rope_base: float = 10_000.0
    rmsnorm_eps: float = 1e-6
    dropout: float = 0.0

    mode: Gecko50Mode = "gecko50"
    max_train_passes: int = 2
    default_eval_passes: int = 2
    grad_checkpoint_blocks: bool = False
    init_std: float = 0.02

    def __post_init__(self) -> None:
        if self.n_q_heads * self.head_dim != self.d_model:
            raise ValueError("n_q_heads * head_dim must equal d_model")
        if self.n_q_heads % self.n_kv_heads != 0:
            raise ValueError("n_q_heads must be divisible by n_kv_heads")
        if self.dropout != 0.0:
            raise ValueError("Gecko-50M spec fixes dropout = 0.0")
        if self.max_train_passes < 1:
            raise ValueError("max_train_passes must be >= 1")
        if self.mode == "ctrl_nonlooped":
            self.default_eval_passes = 1

    @property
    def arch(self) -> str:
        return "gecko50"

    @property
    def n_distinct_blocks(self) -> int:
        return self.n_stem_blocks + self.n_core_blocks + self.n_output_blocks

    def n_executed_blocks(self, n_passes: int | None = None) -> int:
        p = self.default_eval_passes if n_passes is None else n_passes
        return self.n_stem_blocks + p * self.n_core_blocks + self.n_output_blocks

    @property
    def residual_init_std(self) -> float:
        """Output projection init scale: 0.02 / sqrt(2 * max_executed_blocks) = 0.02 / sqrt(28)."""
        max_exec = self.n_executed_blocks(self.max_train_passes)
        return self.init_std / math.sqrt(2.0 * max_exec)

    def expected_param_count(self) -> int:
        """Exact analytical distinct parameter count (49,162,880 for default spec)."""
        embed = self.vocab_size * self.d_model
        kv_dim = self.n_kv_heads * self.head_dim
        attn = self.d_model * self.d_model * 2 + self.d_model * kv_dim * 2
        mlp = self.d_model * self.d_ff * 3
        norms_per_block = 2 * self.d_model
        blocks = self.n_distinct_blocks * (attn + mlp + norms_per_block)
        final_norm = self.d_model
        return embed + blocks + final_norm

    def persistent_kv_bytes(
        self,
        seq_len: int | None = None,
        batch_size: int = 1,
        n_passes: int | None = None,
        dtype_bytes: int = 2,
    ) -> int:
        """Exact decoding KV cache footprint (separate bank per logical executed layer)."""
        t = self.max_seq_len if seq_len is None else seq_len
        n_layers = self.n_executed_blocks(n_passes)
        per_tok_layer = self.n_kv_heads * self.head_dim * 2 * dtype_bytes
        return batch_size * n_layers * t * per_tok_layer

    def training_flops_per_token(self, seq_len: int | None = None, n_passes: float | None = None) -> float:
        """Analytical fwd+bwd training FLOPs per token (6N matmuls + 6TD causal attention per layer)."""
        t = self.max_seq_len if seq_len is None else seq_len
        if n_passes is None:
            # Curriculum average: 10% 1-pass + 80% 50/50 + 10% 2-pass = 1.5 passes (11.0 blocks)
            p = 1.0 if self.mode == "ctrl_nonlooped" else 1.5
        else:
            p = float(n_passes)

        kv_dim = self.n_kv_heads * self.head_dim
        block_matmul_params = (
            self.d_model * self.d_model * 2
            + self.d_model * kv_dim * 2
            + self.d_model * self.d_ff * 3
        )
        lm_head_params = self.vocab_size * self.d_model
        exec_blocks = float(self.n_stem_blocks + self.n_output_blocks) + p * float(self.n_core_blocks)
        matmul_flops = 6.0 * (exec_blocks * block_matmul_params + lm_head_params)
        attn_flops = exec_blocks * 6.0 * float(t) * float(self.d_model)
        return matmul_flops + attn_flops

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Gecko50TrainConfig:
    """Training recipe for Gecko-50M (1B curriculum) and FLOP-matched 1.303B non-looped control."""

    arch: str = "gecko50"
    run_name: str = "gecko50_1B"
    runs_dir: str = "runs/gecko50"
    data_dir: str = "/home/nsledgianowski/Projects/trainingdata/gecko50_shards"
    tokenizer_path: str = "/home/nsledgianowski/Projects/trainingdata/gecko50_tokenizer/tokenizer.json"

    stage: Literal["gecko50", "ctrl_nonlooped", "custom"] = "gecko50"
    init_from: str | None = None

    total_tokens: int = 1_000_000_000
    batch_tokens: int = 65_536
    micro_batch_size: int = 8
    seq_len: int = 1_024
    data_token_offset: int = 0

    # Exact 5-domain stratified mixture (64 sequences/update: 35 / 13 / 3 / 9 / 4)
    mix_prose: float = 35.0 / 64.0
    mix_code: float = 13.0 / 64.0
    mix_lua: float = 3.0 / 64.0
    mix_math_synth: float = 9.0 / 64.0
    mix_prontoqa: float = 4.0 / 64.0

    # Pass-count curriculum fractions (10% 1-pass -> 80% 50/50 1-or-2-pass -> 10% 2-pass)
    curriculum_p1_frac: float = 0.10
    curriculum_p2_frac: float = 0.10

    peak_lr: float = 3e-4
    min_lr_ratio: float = 0.10
    warmup_steps: int = 500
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

    model: Gecko50ModelConfig = field(default_factory=Gecko50ModelConfig)
    kernels: KernelConfig = field(default_factory=KernelConfig)

    @property
    def domain_weights(self) -> dict[str, float]:
        weights = {
            "prose": self.mix_prose,
            "code": self.mix_code,
            "lua": self.mix_lua,
            "math_synth": self.mix_math_synth,
            "prontoqa": self.mix_prontoqa,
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

    def passes_for_step(self, step: int, rng: random.Random) -> int:
        """Exact Gecko-50M pass curriculum: 10% 1-pass -> 80% 50/50 1-or-2-pass -> 10% 2-pass."""
        if self.model.mode == "ctrl_nonlooped":
            return 1
        frac = step / float(max(1, self.total_steps))
        if frac < self.curriculum_p1_frac:
            return 1
        if frac >= (1.0 - self.curriculum_p2_frac):
            return self.model.max_train_passes
        return rng.choice((1, self.model.max_train_passes))

    @classmethod
    def for_stage(
        cls,
        stage: Literal["gecko50", "ctrl_nonlooped"],
        pilot_scale: float = 1.0,
        **overrides,
    ) -> "Gecko50TrainConfig":
        """Build spec-accurate configs for Gecko-50M (1B) and FLOP-matched non-looped control (1.303B)."""
        if stage == "gecko50":
            total_tokens = int(1_000_000_000 * pilot_scale)
            run_name = "gecko50_1B" if pilot_scale == 1.0 else f"pilot_gecko50_{int(round(pilot_scale * 1000))}M"
            cfg = cls(
                run_name=run_name,
                stage="gecko50",
                total_tokens=total_tokens,
                warmup_steps=max(20, int(round(500 * pilot_scale))),
                ckpt_every=max(250, math.ceil(total_tokens / 65_536 / 4)),
                model=Gecko50ModelConfig(mode="gecko50", default_eval_passes=2),
            )
        elif stage == "ctrl_nonlooped":
            # Exact FLOP match: 425.16 MF/tok / 326.37 MF/tok = 1.30270x -> 1,302.7M tokens
            m_tmp = Gecko50ModelConfig(mode="gecko50")
            flop_ratio = m_tmp.training_flops_per_token(1_024, 1.5) / m_tmp.training_flops_per_token(1_024, 1.0)
            total_tokens = int(round(1_000_000_000 * flop_ratio * pilot_scale))
            run_name = (
                "gecko50_ctrl_1.3B"
                if pilot_scale == 1.0
                else f"pilot_gecko50_ctrl_{int(round(total_tokens / 1e6))}M"
            )
            cfg = cls(
                run_name=run_name,
                stage="ctrl_nonlooped",
                total_tokens=total_tokens,
                warmup_steps=max(20, int(round(500 * pilot_scale))),
                ckpt_every=max(250, math.ceil(total_tokens / 65_536 / 4)),
                model=Gecko50ModelConfig(mode="ctrl_nonlooped", default_eval_passes=1),
            )
        else:
            raise ValueError(f"Unknown Gecko-50M stage: {stage}")

        for k, v in overrides.items():
            if v is not None:
                setattr(cfg, k, v)
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)
