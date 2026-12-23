"""Exact configuration, parameter scaling P(d), FLOP accounting, and stage presets for ProbeLoop-50M."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Literal

from shared.kernels.registry import KernelBackend, KernelConfig
from shared.optim import cosine_lr_at_step

ProbeLoopMode = Literal["warmstart", "probe", "ordinary_recurrence", "random_probe", "mean_only"]

PROBELOOP50_WARMSTART_EXACT_PARAMS = 49_491_200
PROBELOOP50_EXACT_PARAMS = 50_054_400


def probeloop_param_formula(d_model: int) -> int:
    """Exact scaling formula from docs/probeloop50_spec.md: P(d) = 109.375*d^2 + 8210*d."""
    if d_model % 128 != 0:
        raise ValueError(f"Size sweep requires d_model to be a multiple of 128, got {d_model}")
    return int(round(109.375 * d_model * d_model + 8210 * d_model))


@dataclass
class ProbeLoop50ModelConfig:
    """ProbeLoop-50M architecture specification (v0.2, 50,054,400 params)."""

    vocab_size: int = 8_192
    d_model: int = 640
    d_ff: int = 2_240
    n_q_heads: int = 10
    n_kv_heads: int = 5
    head_dim: int = 64
    n_input_blocks: int = 2
    n_core_blocks: int = 4
    n_output_blocks: int = 2
    max_seq_len: int = 4_096
    rope_base: float = 10_000.0
    rmsnorm_eps: float = 1e-6
    dropout: float = 0.0

    # ProbeLoop-specific controllers & round schedule
    probe_bottleneck: int = 80    # d / 8: P is 2d -> d/8 -> d
    update_bottleneck: int = 160  # d / 4: U is 3d -> d/4 -> d
    probe_scale: float = 0.1      # a = 0.1 * max(RMS(h), 1e-3)
    update_scale: float = 0.1     # h_new = midpoint + 0.1 * U(...)
    response_clip: float = 5.0    # s_new = d * min(1, 5 / max(RMS(d), 1e-6))
    rms_eps: float = 1e-6
    h_min_rms: float = 1e-3

    mode: ProbeLoopMode = "probe"
    min_rounds: int = 2
    max_rounds: int = 4
    eval_rounds: int = 4
    round_step: int = 1  # 1 for probe ({2,3,4}); 2 for ordinary_recurrence ({4,6,8})

    # Precision & activation memory controls
    strict_fp32_core: bool = True      # Lock strict IEEE FP32 (allow_tf32=False) in paired core & subtraction
    grad_checkpoint_core: bool = True  # Checkpoint each round during training to stay well within 16 GB VRAM
    init_std: float = 0.02

    def __post_init__(self) -> None:
        if self.n_q_heads * self.head_dim != self.d_model:
            raise ValueError("n_q_heads * head_dim must equal d_model")
        if self.n_q_heads % self.n_kv_heads != 0:
            raise ValueError("n_q_heads must be divisible by n_kv_heads")
        if self.dropout != 0.0:
            raise ValueError("ProbeLoop-50M spec fixes dropout = 0.0")
        if self.min_rounds < 1 or self.max_rounds < self.min_rounds:
            raise ValueError("Invalid min_rounds / max_rounds")

    @classmethod
    def for_width(cls, d_model: int, mode: ProbeLoopMode = "probe", **overrides) -> "ProbeLoop50ModelConfig":
        """Construct a size-sweep ProbeLoop config following P(d) = 109.375d^2 + 8210d."""
        if d_model % 128 != 0:
            raise ValueError(f"d_model must be a multiple of 128 for size sweep, got {d_model}")
        return cls(
            d_model=d_model,
            d_ff=(7 * d_model) // 2,
            n_q_heads=d_model // 64,
            n_kv_heads=d_model // 128,
            head_dim=64,
            probe_bottleneck=d_model // 8,
            update_bottleneck=d_model // 4,
            mode=mode,
            **overrides,
        )

    @property
    def arch(self) -> str:
        return "probeloop50"

    @property
    def n_distinct_blocks(self) -> int:
        return self.n_input_blocks + self.n_core_blocks + self.n_output_blocks

    @property
    def has_probe_controller(self) -> bool:
        return self.mode in ("probe", "mean_only")

    @property
    def has_update_controller(self) -> bool:
        return self.mode in ("probe", "random_probe")

    @property
    def valid_train_rounds(self) -> tuple[int, ...]:
        if self.mode == "warmstart":
            return (1,)
        return tuple(range(self.min_rounds, self.max_rounds + 1, self.round_step))

    def expected_param_count(self) -> int:
        """Exact analytical distinct parameter count."""
        embed = self.vocab_size * self.d_model
        kv_dim = self.n_kv_heads * self.head_dim
        attn = self.d_model * self.d_model * 2 + self.d_model * kv_dim * 2
        mlp = self.d_model * self.d_ff * 3
        norms_per_block = 2 * self.d_model
        blocks = self.n_distinct_blocks * (attn + mlp + norms_per_block)
        mem_and_final_norms = 2 * self.d_model
        probe_p = (2 * self.d_model * self.probe_bottleneck + self.probe_bottleneck * self.d_model) if self.has_probe_controller else 0
        update_u = (3 * self.d_model * self.update_bottleneck + self.update_bottleneck * self.d_model) if self.has_update_controller else 0
        return embed + blocks + mem_and_final_norms + probe_p + update_u

    def persistent_kv_bytes(
        self,
        seq_len: int | None = None,
        batch_size: int = 1,
        inout_dtype_bytes: int = 2,
        core_dtype_bytes: int | None = None,
    ) -> int:
        """Exact persistent KV cache footprint in bytes (8 global banks; no sliding window)."""
        t = self.max_seq_len if seq_len is None else seq_len
        c_bytes = (4 if self.strict_fp32_core else inout_dtype_bytes) if core_dtype_bytes is None else core_dtype_bytes
        per_tok_elems = self.n_kv_heads * self.head_dim * 2
        inout_layers = self.n_input_blocks + self.n_output_blocks
        return batch_size * t * per_tok_elems * (inout_layers * inout_dtype_bytes + self.n_core_blocks * c_bytes)

    def training_flops_per_token(self, seq_len: int | None = None, n_rounds: float | None = None) -> float:
        """Analytical fwd+bwd training FLOPs per token (matmuls + causal attention).

        Core K,V are projected once from frozen memory C and cached across all branches/rounds.
        """
        t = self.max_seq_len if seq_len is None else seq_len
        kv_dim = self.n_kv_heads * self.head_dim
        kv_proj_params = self.d_model * kv_dim * 2
        q_o_mlp_params = self.d_model * self.d_model * 2 + self.d_model * self.d_ff * 3
        full_block_params = kv_proj_params + q_o_mlp_params
        lm_head_params = self.vocab_size * self.d_model

        inout_layers = self.n_input_blocks + self.n_output_blocks
        fixed_matmul_params = inout_layers * full_block_params + self.n_core_blocks * kv_proj_params + lm_head_params
        attn_per_layer = 6.0 * t * self.d_model

        if self.mode == "warmstart":
            core_evals = 1.0
            ctrl_params = 0.0
        elif self.mode == "ordinary_recurrence":
            r = float(sum(self.valid_train_rounds)) / len(self.valid_train_rounds) if n_rounds is None else float(n_rounds)
            core_evals = r
            ctrl_params = 0.0
        else:
            r = float(sum(self.valid_train_rounds)) / len(self.valid_train_rounds) if n_rounds is None else float(n_rounds)
            core_evals = 2.0 * r
            p_params = (2 * self.d_model * self.probe_bottleneck + self.probe_bottleneck * self.d_model) if self.has_probe_controller else 0
            u_params = (3 * self.d_model * self.update_bottleneck + self.update_bottleneck * self.d_model) if self.has_update_controller else 0
            ctrl_params = r * float(p_params + u_params)

        total_matmul_params = fixed_matmul_params + core_evals * (self.n_core_blocks * q_o_mlp_params) + ctrl_params
        total_attn_layers = inout_layers + core_evals * self.n_core_blocks
        return 6.0 * total_matmul_params + total_attn_layers * attn_per_layer

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ProbeLoop50TrainConfig:
    """Training recipe matching ProbeLoop-50M warm-start, paired-probe, and controls."""

    arch: str = "probeloop50"
    run_name: str = "stage1_warmstart"
    runs_dir: str = "runs/probeloop50"
    data_dir: str = "/home/nsledgianowski/Projects/trainingdata/probeloop50_shards"
    tokenizer_path: str = "/home/nsledgianowski/Projects/trainingdata/loop30_tokenizer/tokenizer.json"

    stage: Literal["warmstart", "probe", "ctrl_recurrence", "ctrl_random_probe", "ctrl_mean_only", "custom"] = "warmstart"
    init_from: str | None = None

    total_tokens: int = 1_000_000_000
    batch_tokens: int = 131_072
    micro_batch_size: int = 2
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

    seed: int = 1337
    compile_model: bool = True
    log_every: int = 10
    val_every: int = 200
    val_batches: int = 12
    ckpt_every: int = 1_000
    enable_tensorboard: bool = False
    device: str = "cuda"

    model: ProbeLoop50ModelConfig = field(default_factory=lambda: ProbeLoop50ModelConfig(mode="warmstart"))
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
        stage: Literal["warmstart", "probe", "ctrl_recurrence", "ctrl_random_probe", "ctrl_mean_only"],
        init_from: str | None = None,
        pilot_scale: float = 1.0,
        **overrides,
    ) -> "ProbeLoop50TrainConfig":
        """Build a spec-accurate TrainConfig for Stage 1 warm-start, ProbeLoop, or controls."""
        if stage == "warmstart":
            cfg = cls(
                run_name="stage1_warmstart" if pilot_scale == 1.0 else f"pilot_warmstart_{int(pilot_scale*1000)}M",
                stage="warmstart",
                total_tokens=int(1_000_000_000 * pilot_scale),
                data_token_offset=0,
                micro_batch_size=4,
                peak_lr=3e-4,
                warmup_steps=max(10, int(200 * pilot_scale)),
                model=ProbeLoop50ModelConfig(mode="warmstart", strict_fp32_core=False, grad_checkpoint_core=False),
            )
        elif stage == "probe":
            cfg = cls(
                run_name="stage2a_probeloop50" if pilot_scale == 1.0 else f"pilot_probeloop50_{int(pilot_scale*200)}M",
                stage="probe",
                init_from=init_from,
                total_tokens=int(200_000_000 * pilot_scale),
                data_token_offset=int(1_000_000_000 * pilot_scale),
                micro_batch_size=2,
                peak_lr=1e-4,
                warmup_steps=max(5, int(50 * pilot_scale)),
                model=ProbeLoop50ModelConfig(mode="probe", min_rounds=2, max_rounds=4, eval_rounds=4, round_step=1),
            )
        elif stage == "ctrl_recurrence":
            # FLOP-matched ordinary recurrence (same memory C, K in {4,6,8} core evals, accounting for P+U overhead)
            m_probe = ProbeLoop50ModelConfig(mode="probe", min_rounds=2, max_rounds=4, eval_rounds=4, round_step=1)
            m_ctrl = ProbeLoop50ModelConfig(mode="ordinary_recurrence", min_rounds=4, max_rounds=8, eval_rounds=8, round_step=2)
            ratio = m_probe.training_flops_per_token() / m_ctrl.training_flops_per_token()
            matched_tokens = int(round(200_000_000 * ratio * pilot_scale))
            cfg = cls(
                run_name="stage2b_ctrl_recurrence" if pilot_scale == 1.0 else f"pilot_ctrl_recurrence_{int(matched_tokens/1e6)}M",
                stage="ctrl_recurrence",
                init_from=init_from,
                total_tokens=matched_tokens,
                data_token_offset=int(1_000_000_000 * pilot_scale),
                micro_batch_size=2,
                peak_lr=1e-4,
                warmup_steps=max(5, int(50 * pilot_scale)),
                model=m_ctrl,
            )
        elif stage == "ctrl_random_probe":
            cfg = cls(
                run_name="stage2c_ctrl_random_probe" if pilot_scale == 1.0 else f"pilot_ctrl_random_probe_{int(pilot_scale*200)}M",
                stage="ctrl_random_probe",
                init_from=init_from,
                total_tokens=int(200_000_000 * pilot_scale),
                data_token_offset=int(1_000_000_000 * pilot_scale),
                micro_batch_size=2,
                peak_lr=1e-4,
                warmup_steps=max(5, int(50 * pilot_scale)),
                model=ProbeLoop50ModelConfig(mode="random_probe", min_rounds=2, max_rounds=4, eval_rounds=4, round_step=1),
            )
        elif stage == "ctrl_mean_only":
            cfg = cls(
                run_name="stage2d_ctrl_mean_only" if pilot_scale == 1.0 else f"pilot_ctrl_mean_only_{int(pilot_scale*200)}M",
                stage="ctrl_mean_only",
                init_from=init_from,
                total_tokens=int(200_000_000 * pilot_scale),
                data_token_offset=int(1_000_000_000 * pilot_scale),
                micro_batch_size=2,
                peak_lr=1e-4,
                warmup_steps=max(5, int(50 * pilot_scale)),
                model=ProbeLoop50ModelConfig(mode="mean_only", min_rounds=2, max_rounds=4, eval_rounds=4, round_step=1),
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
    "PROBELOOP50_EXACT_PARAMS",
    "PROBELOOP50_WARMSTART_EXACT_PARAMS",
    "ProbeLoop50ModelConfig",
    "ProbeLoop50TrainConfig",
    "ProbeLoopMode",
    "probeloop_param_formula",
]
