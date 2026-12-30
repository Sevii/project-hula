"""Exact configuration, parameter/KV/FLOP accounting, and donor constants for Gemma-48M."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

GEMMA48_EXACT_PARAMS = 47_980_548
GEMMA48_COPIED_EMBED_PARAMS = 10_294_272  # 6,702 * 1,536
GEMMA48_COPIED_BLOCK_PARAMS = 35_396_096  # 7,077,888 attn + 28,311,552 FFN + 6,656 norms
GEMMA48_COPIED_TOTAL_PARAMS = 45_690_368  # 95.23% of 47,980,548
GEMMA48_MATCHED_VOCAB_ROWS = 6_702

GEMMA48_DONOR_ID = "google/gemma-4-E2B"
GEMMA48_DONOR_REVISION = "433813a669639fd7eaa83155828e9000ed357d53"
GEMMA48_DONOR_PREFIX = "model.language_model.layers.0."
GEMMA48_DONOR_LAYER_SCALAR = 0.0185546875

GEMMA48_DEFAULT_REPEAT_GATE = 0.10
GEMMA48_DEFAULT_LOGIT_SCALE = 0.25
GEMMA48_DEFAULT_LOGIT_SOFTCAP = 30.0
GEMMA48_FRESH_QK_NORM_GAIN = 0.25
GEMMA48_FRESH_LAYER_SCALAR = 1.0


@dataclass
class Gemma48ModelConfig:
    """Gemma-48M (`47,980,548` params) — One Gemma 4 E2B layer-0 local block, four shared passes.

    Width 1,536, gated GELU (tanh) FFN 6,144, GQA 8Q/1KV with head_dim 256 (Q/O projection width
    2,048 != d_model), Q/K gained RMSNorm + gain-free V RMSNorm, half-split RoPE base 10,000,
    explicit attention logit scale 1.0, sliding window 512 with document-boundary position reset,
    fixed block scalar buffer, 4 shared passes with 3 scalar repeat gates, fresh final RMSNorm,
    tied 8,192-vocab table (scaled by sqrt(d_model) on input, unscaled E^T on output), learned
    positive logit multiplier and final tanh softcap of 30.
    """

    vocab_size: int = 8_192
    d_model: int = 1_536
    d_ff: int = 6_144
    n_q_heads: int = 8
    n_kv_heads: int = 1
    head_dim: int = 256
    sliding_window: int = 512
    n_passes: int = 4
    max_seq_len: int = 2_048

    rope_base: float = 10_000.0
    rmsnorm_eps: float = 1e-6
    attn_scale: float = 1.0
    logit_softcap: float = GEMMA48_DEFAULT_LOGIT_SOFTCAP

    init_repeat_gate: float = GEMMA48_DEFAULT_REPEAT_GATE
    init_logit_scale: float = GEMMA48_DEFAULT_LOGIT_SCALE
    init_qk_norm_gain: float = GEMMA48_FRESH_QK_NORM_GAIN
    init_layer_scalar: float = GEMMA48_FRESH_LAYER_SCALAR
    init_seed: int | None = 1729

    eos_id: int = 1
    intra_doc_mask: bool = True
    grad_checkpoint_passes: bool = False
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.vocab_size <= 0 or self.d_model <= 0 or self.d_ff <= 0:
            raise ValueError("vocab_size, d_model, and d_ff must be positive")
        if self.n_q_heads <= 0 or self.n_kv_heads <= 0 or self.head_dim <= 0:
            raise ValueError("n_q_heads, n_kv_heads, and head_dim must be positive")
        if self.n_q_heads % self.n_kv_heads != 0:
            raise ValueError("n_q_heads must be divisible by n_kv_heads")
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if self.sliding_window < 1:
            raise ValueError("sliding_window must be >= 1")
        if self.n_passes < 1:
            raise ValueError("n_passes must be >= 1")
        if self.max_seq_len < 1:
            raise ValueError("max_seq_len must be >= 1")
        if not (0.0 < self.init_repeat_gate < 1.0):
            raise ValueError("init_repeat_gate must lie strictly in (0, 1)")
        if self.init_logit_scale <= 0.0:
            raise ValueError("init_logit_scale must be positive")
        if self.logit_softcap <= 0.0:
            raise ValueError("logit_softcap must be positive")
        if self.dropout != 0.0:
            raise ValueError("Gemma-48M spec fixes dropout = 0.0")

    @property
    def arch(self) -> str:
        return "gemma48"

    @property
    def q_dim(self) -> int:
        return self.n_q_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def embed_scale(self) -> float:
        return math.sqrt(float(self.d_model))

    @property
    def init_gate_logit(self) -> float:
        p = float(self.init_repeat_gate)
        return math.log(p / (1.0 - p))

    @property
    def init_logit_log_scale(self) -> float:
        return math.log(float(self.init_logit_scale))

    @property
    def max_receptive_field(self) -> int:
        """Maximum tokens reachable across all passes including the current position."""
        return 1 + self.n_passes * (self.sliding_window - 1)

    def expected_param_count(self) -> int:
        """Exact analytical trainable parameter count (tied table and shared block counted once)."""
        embed = self.vocab_size * self.d_model
        attn = 2 * self.q_dim * self.d_model + 2 * self.kv_dim * self.d_model
        ffn = 3 * self.d_ff * self.d_model
        norms_inside = 4 * self.d_model + 2 * self.head_dim
        readout_norm = self.d_model
        scalars = (self.n_passes - 1) + 1
        return embed + attn + ffn + norms_inside + readout_norm + scalars

    def persistent_kv_bytes(
        self,
        batch_size: int = 1,
        dtype_bytes: int = 2,
        passes: int | None = None,
    ) -> int:
        """Exact persistent rolling KV cache footprint in bytes across all active passes."""
        p = self.n_passes if passes is None else int(passes)
        return p * batch_size * self.n_kv_heads * self.sliding_window * self.head_dim * 2 * dtype_bytes

    def forward_flops_per_token(
        self,
        seq_len: int | None = None,
        passes: int | None = None,
    ) -> float:
        """Analytical forward FLOPs/token (2 FLOPs/MAC; matmuls + sliding-window attention)."""
        t = self.max_seq_len if seq_len is None else int(seq_len)
        p = self.n_passes if passes is None else int(passes)
        block_matmul_params = (
            2 * self.q_dim * self.d_model
            + 2 * self.kv_dim * self.d_model
            + 3 * self.d_ff * self.d_model
        )
        readout_params = self.vocab_size * self.d_model
        w = min(t, self.sliding_window)
        # Q@K^T + P@V: 2 * (2 * q_dim * w) FLOPs per pass at a full local window w
        attn_flops = p * 4.0 * self.q_dim * w
        matmul_flops = 2.0 * (p * block_matmul_params + readout_params)
        return matmul_flops + attn_flops

    def training_flops_per_token(
        self,
        seq_len: int | None = None,
        passes: int | None = None,
    ) -> float:
        """Analytical forward+backward training FLOPs/token (3x forward MACs)."""
        return 3.0 * self.forward_flops_per_token(seq_len=seq_len, passes=passes)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["arch"] = self.arch
        return d


__all__ = [
    "GEMMA48_COPIED_BLOCK_PARAMS",
    "GEMMA48_COPIED_EMBED_PARAMS",
    "GEMMA48_COPIED_TOTAL_PARAMS",
    "GEMMA48_DEFAULT_LOGIT_SCALE",
    "GEMMA48_DEFAULT_LOGIT_SOFTCAP",
    "GEMMA48_DEFAULT_REPEAT_GATE",
    "GEMMA48_DONOR_ID",
    "GEMMA48_DONOR_LAYER_SCALAR",
    "GEMMA48_DONOR_PREFIX",
    "GEMMA48_DONOR_REVISION",
    "GEMMA48_EXACT_PARAMS",
    "GEMMA48_FRESH_LAYER_SCALAR",
    "GEMMA48_FRESH_QK_NORM_GAIN",
    "GEMMA48_MATCHED_VOCAB_ROWS",
    "Gemma48ModelConfig",
]
