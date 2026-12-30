"""Exact configuration and FLOP/parameter accounting for Loop30."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Literal

from shared.kernels.registry import KernelBackend, KernelConfig
from shared.optim import cosine_lr_at_step

ModelMode = Literal["one_pass", "two_pass_gated"]

LOOP30_STAGE1_EXACT_PARAMS = 29_368_832
LOOP30_STAGE2_EXACT_PARAMS = 29_377_040
LOOP30_INIT_GATE_BIAS_P1 = 4.59511985013459  # logit(0.99) -> sigmoid = 0.99
LOOP30_INIT_GATE_BIAS_P2 = -4.59511985013459  # logit(0.01) -> sigmoid = 0.01


@dataclass
class Loop30ModelConfig:
    """Loop30 GLM-inspired architecture specification (v0.1 + v0.2 ablations)."""

    vocab_size: int = 8_192
    d_model: int = 512
    d_ff: int = 1_536
    n_q_heads: int = 8
    n_kv_heads: int = 4
    head_dim: int = 64
    n_input_blocks: int = 2
    n_core_blocks: int = 4
    n_output_blocks: int = 2
    max_seq_len: int = 4_096
    rope_base: float = 10_000.0
    rmsnorm_eps: float = 1e-6
    eos_id: int = 1
    intra_doc_mask: bool = False
    local_window: int = 256
    dropout: float = 0.0
    mode: ModelMode = "one_pass"
    init_std: float = 0.02
    # Optional v0.2 ablations
    init_gate_bias_p1: float = LOOP30_INIT_GATE_BIAS_P1
    init_gate_bias_p2: float = LOOP30_INIT_GATE_BIAS_P2
    unshare_pass2_norms: bool = False  # +4,096 params: dedicated Pass-2 RMSNorm scales on core blocks
    use_local_kv_head_bias: bool = False  # +32 params: learned per-head bias on Pass-2 local KV scores

    def __post_init__(self) -> None:
        if self.n_q_heads * self.head_dim != self.d_model:
            raise ValueError("n_q_heads * head_dim must equal d_model")
        if self.n_q_heads % self.n_kv_heads != 0:
            raise ValueError("n_q_heads must be divisible by n_kv_heads")
        if self.dropout != 0.0:
            raise ValueError("Loop30 spec fixes dropout = 0.0")

    @property
    def arch(self) -> str:
        return "loop30"

    @property
    def n_distinct_blocks(self) -> int:
        return self.n_input_blocks + self.n_core_blocks + self.n_output_blocks

    @property
    def n_executed_blocks(self) -> int:
        passes = 2 if self.mode == "two_pass_gated" else 1
        return self.n_input_blocks + passes * self.n_core_blocks + self.n_output_blocks

    def expected_param_count(self) -> int:
        """Exact analytical distinct parameter count."""
        embed = self.vocab_size * self.d_model
        kv_dim = self.n_kv_heads * self.head_dim
        attn = self.d_model * self.d_model * 2 + self.d_model * kv_dim * 2
        mlp = self.d_model * self.d_ff * 3
        norms_per_block = 2 * self.d_model
        blocks = self.n_distinct_blocks * (attn + mlp + norms_per_block)
        final_norm = self.d_model
        gates = (
            self.n_core_blocks * 2 * 2 * (self.d_model + 1)
            if self.mode == "two_pass_gated"
            else 0
        )
        local_bias = (
            self.n_core_blocks * self.n_q_heads
            if (self.mode == "two_pass_gated" and self.use_local_kv_head_bias)
            else 0
        )
        p2_norms = (
            self.n_core_blocks * 2 * self.d_model
            if (self.mode == "two_pass_gated" and self.unshare_pass2_norms)
            else 0
        )
        return embed + blocks + final_norm + gates + local_bias + p2_norms

    def persistent_kv_bytes(self, seq_len: int | None = None, batch_size: int = 1, dtype_bytes: int = 2) -> int:
        """Exact persistent KV cache footprint in bytes."""
        t = self.max_seq_len if seq_len is None else seq_len
        bytes_per_tok_layer = self.n_kv_heads * self.head_dim * 2 * dtype_bytes
        global_layers = self.n_distinct_blocks
        global_bytes = batch_size * global_layers * t * bytes_per_tok_layer
        local_bytes = (
            batch_size * self.n_core_blocks * min(t, self.local_window) * bytes_per_tok_layer
            if self.mode == "two_pass_gated"
            else 0
        )
        return global_bytes + local_bytes

    def training_flops_per_token(self, seq_len: int | None = None) -> float:
        """Analytical fwd+bwd training FLOPs per token (matmuls + attention)."""
        t = self.max_seq_len if seq_len is None else seq_len
        kv_dim = self.n_kv_heads * self.head_dim
        block_matmul_params = (
            self.d_model * self.d_model * 2
            + self.d_model * kv_dim * 2
            + self.d_model * self.d_ff * 3
        )
        lm_head_params = self.vocab_size * self.d_model
        exec_matmul_params = self.n_executed_blocks * block_matmul_params + lm_head_params
        matmul_flops = 6.0 * exec_matmul_params

        causal_layers = self.n_distinct_blocks
        attn_flops = causal_layers * 6.0 * t * self.d_model
        if self.mode == "two_pass_gated":
            w = min(t, self.local_window)
            attn_flops += self.n_core_blocks * 6.0 * (t + 2.0 * w) * self.d_model
        return matmul_flops + attn_flops

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TrainConfig:
    """Training recipe matching Loop30 Stage 1 / Stage 2A / Stage 2B / optional 2C."""

    arch: str = "loop30"
    run_name: str = "stage1_base"
    runs_dir: str = "runs/loop30"
    data_dir: str = "/home/nsledgianowski/Projects/hula_shards/shards_8k"
    tokenizer_path: str = "/home/nsledgianowski/Projects/trainingdata/loop30_tokenizer/tokenizer.json"

    stage: Literal["stage1", "stage2a", "stage2b", "stage2c", "custom"] = "stage1"
    init_from: str | None = None

    total_tokens: int = 1_000_000_000
    batch_tokens: int = 131_072
    micro_batch_size: int = 4
    seq_len: int = 4_096
    data_token_offset: int = 0

    mix_prose: float = 0.60
    mix_code: float = 0.30
    mix_synth: float = 0.10

    peak_lr: float = 3e-4
    min_lr_ratio: float = 0.10
    warmup_steps: int = 200
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    adam_eps: float = 1e-8
    grad_clip: float = 1.0
    gate_lr_mult: float = 1.0
    gate_bias_lr_mult: float | None = None

    seed: int = 1337
    compile_model: bool = True
    log_every: int = 10
    val_every: int = 250
    val_batches: int = 16
    diag_every: int = 100
    ckpt_every: int = 1_000
    enable_tensorboard: bool = False
    device: str = "cuda"

    model: Loop30ModelConfig = field(default_factory=Loop30ModelConfig)
    kernels: KernelConfig = field(default_factory=KernelConfig)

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

    @classmethod
    def for_stage(
        cls,
        stage: Literal["stage1", "stage2a", "stage2b", "stage2c"],
        init_from: str | None = None,
        pilot_scale: float = 1.0,
        **overrides,
    ) -> "TrainConfig":
        """Build a spec-accurate TrainConfig for Stage 1, 2A, 2B, or optional 2C."""
        if stage == "stage1":
            cfg = cls(
                run_name="stage1_base" if pilot_scale == 1.0 else f"pilot_stage1_{int(pilot_scale*1000)}M",
                stage="stage1",
                total_tokens=int(1_000_000_000 * pilot_scale),
                data_token_offset=0,
                peak_lr=3e-4,
                warmup_steps=max(10, int(200 * pilot_scale)),
                model=Loop30ModelConfig(mode="one_pass"),
            )
        elif stage == "stage2a":
            cfg = cls(
                run_name="stage2a_loop30" if pilot_scale == 1.0 else f"pilot_stage2a_{int(pilot_scale*200)}M",
                stage="stage2a",
                init_from=init_from,
                total_tokens=int(200_000_000 * pilot_scale),
                data_token_offset=int(1_000_000_000 * pilot_scale),
                peak_lr=1e-4,
                warmup_steps=max(5, int(50 * pilot_scale)),
                model=Loop30ModelConfig(mode="two_pass_gated"),
            )
        elif stage == "stage2b":
            m1 = Loop30ModelConfig(mode="one_pass")
            m2 = Loop30ModelConfig(mode="two_pass_gated")
            ratio = m2.training_flops_per_token() / m1.training_flops_per_token()
            matched_tokens = int(round(200_000_000 * ratio * pilot_scale))
            cfg = cls(
                run_name="stage2b_ctrl_flop" if pilot_scale == 1.0 else f"pilot_stage2b_{int(matched_tokens/1e6)}M",
                stage="stage2b",
                init_from=init_from,
                total_tokens=matched_tokens,
                data_token_offset=int(1_000_000_000 * pilot_scale),
                peak_lr=1e-4,
                warmup_steps=max(5, int(50 * pilot_scale)),
                model=m1,
            )
        elif stage == "stage2c":
            cfg = cls(
                run_name="stage2c_ctrl_tok" if pilot_scale == 1.0 else f"pilot_stage2c_{int(pilot_scale*200)}M",
                stage="stage2c",
                init_from=init_from,
                total_tokens=int(200_000_000 * pilot_scale),
                data_token_offset=int(1_000_000_000 * pilot_scale),
                peak_lr=1e-4,
                warmup_steps=max(5, int(50 * pilot_scale)),
                model=Loop30ModelConfig(mode="one_pass"),
            )
        else:
            raise ValueError(f"Unknown stage: {stage}")

        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)


__all__ = [
    "KernelBackend",
    "KernelConfig",
    "LOOP30_INIT_GATE_BIAS_P1",
    "LOOP30_INIT_GATE_BIAS_P2",
    "LOOP30_STAGE1_EXACT_PARAMS",
    "LOOP30_STAGE2_EXACT_PARAMS",
    "Loop30ModelConfig",
    "ModelMode",
    "TrainConfig",
]
