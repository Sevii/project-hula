"""Configuration, exact parameter/FLOP accounting, and continuation recipe for Sidewinder-36M."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

from models.mantis50.continuation import Mantis50ContinuationConfig
from models.trapdoor24.config import Trapdoor24ModelConfig

SIDEWINDER36_ARCH = "sidewinder36"
SIDEWINDER36_EXACT_PARAMS = 36_281_216


@dataclass
class Sidewinder36ModelConfig:
    """Sidewinder-36M (`36,281,216` params) — Diagonal Space-Time Wavefront Pipeline + Retro-Splice Rollback.

    Front End: Tied `Emb (8,192 x 512)` + `1 x Prelude (Blk_1024)` + Stage tags `E_stage [4, 512]`
        + `SyncAnchor (64-dim convex anchor)` (`6,655,616` params).
    Shared 2-Block MoE Core `(C0, C1)`: 2 distinct causal GQA (`8Q/4KV`, 50% Partial RoPE, QK-RMSNorm)
        + `Exp_256(E=32, S=1, top_k=2)` blocks shared across `S = 4` wavefront stages (`27,592,960` params,
        `8` executed MoE core blocks total).
    Stage-1 Fast Draft Adapter: Residual bottleneck `W_d1 [64, 512]`, `W_d2 [512, 64]` (`65,536` params)
        aligning shallow Stage-1 hidden states to the shared Exit Coda.
    Shared Exit Coda: `coda_norm + SwiGLU(1,280) + final_norm` (`1,967,104` params).
    Persistent KV Cache (`B=1, T=2,048` BF16): `1` Prelude bank + `4 stages x 2 core blocks = 8` core banks
        = `9 x 2.00 MiB = 18.00 MiB` with `O(1)` integer cursor rewind on rare retro-splice rollbacks.
    Joint Training Objective:
        `0.75 * CE(z_4, y) + 0.15 * CE(z_1, y) + 0.10 * T^2 * KL(softmax(z_4.detach()/T) || softmax(z_1/T))`,
        with `T = 2.0`.
    """

    vocab_size: int = 8_192
    d_model: int = 512
    n_q_heads: int = 8
    n_kv_heads: int = 4
    head_dim: int = 64
    rotary_pct: float = 0.5

    # Front end, core & exit widths
    d_ff_prelude: int = 1_024
    d_ff_coda: int = 1_280
    anchor_bottleneck: int = 64
    draft_bottleneck: int = 64

    # Shared 2-block MoE core (C0, C1)
    n_core_blocks: int = 2
    n_stages: int = 4
    n_routed_experts: int = 32
    n_shared_experts: int = 1
    d_expert: int = 256
    top_k: int = 2
    load_balance_clamp: float = 2.0

    # Fixed S = 4 stage depth contract (`R = 8` executed MoE core blocks)
    default_eval_cycles: int = 4
    max_train_cycles: int = 4

    # Self-aligning Stage-4 / Stage-1 dual-loss hyperparameters
    loss_w_stage4: float = 0.75
    loss_w_stage1: float = 0.15
    loss_w_kl: float = 0.10
    kl_temp: float = 2.0

    # Context, norms & init
    max_seq_len: int = 2_048
    rope_base: float = 10_000.0
    rmsnorm_eps: float = 1e-6
    eos_id: int = 1
    init_std: float = 0.02
    draft_adapter_init_std: float = 1e-4
    init_sync_anchor_bias: float = -2.1972245773362196  # sigmoid -> 0.10
    intra_doc_mask: bool = True
    grad_checkpoint_burrow: bool = False

    def __post_init__(self) -> None:
        if self.n_q_heads * self.head_dim != self.d_model:
            raise ValueError("n_q_heads * head_dim must equal d_model")
        if self.n_q_heads % self.n_kv_heads != 0:
            raise ValueError("n_q_heads must be divisible by n_kv_heads")
        if self.n_stages < 2:
            raise ValueError(f"n_stages must be >= 2, got {self.n_stages}")
        if self.n_core_blocks < 1:
            raise ValueError(f"n_core_blocks must be >= 1, got {self.n_core_blocks}")
        if not (1 <= self.default_eval_cycles <= self.n_stages):
            raise ValueError(
                f"default_eval_cycles={self.default_eval_cycles} must lie in [1, {self.n_stages}]"
            )
        if not (1 <= self.max_train_cycles <= self.n_stages):
            raise ValueError(
                f"max_train_cycles={self.max_train_cycles} must lie in [1, {self.n_stages}]"
            )
        if self.top_k > self.n_routed_experts:
            raise ValueError(f"top_k={self.top_k} > n_routed_experts={self.n_routed_experts}")
        if self.kl_temp <= 0.0:
            raise ValueError(f"kl_temp must be > 0, got {self.kl_temp}")
        if self.loss_w_stage4 < 0.0 or self.loss_w_stage1 < 0.0 or self.loss_w_kl < 0.0:
            raise ValueError("Dual-loss weights must be non-negative")

    @property
    def arch(self) -> str:
        return SIDEWINDER36_ARCH

    @property
    def mode(self) -> str:
        return SIDEWINDER36_ARCH

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def rotary_dim(self) -> int:
        return round(self.head_dim * self.rotary_pct)

    @property
    def n_kv_banks(self) -> int:
        return 1 + self.n_stages * self.n_core_blocks

    @property
    def depth_triple(self) -> tuple[int, int, int]:
        """Fixed S = 4 stage depth triple (`4` stages x `2` MoE core blocks = `R = 8`)."""
        s = int(self.default_eval_cycles)
        return (s, s, int(self.max_train_cycles))

    @property
    def residual_init_std(self) -> float:
        max_executed_blocks = 1 + self.n_stages * self.n_core_blocks + 1
        return self.init_std / math.sqrt(float(2 * max_executed_blocks + 2))

    def to_trapdoor_moe_config(self) -> Trapdoor24ModelConfig:
        """Build a minimal Trapdoor24ModelConfig view for donor `DensePartialRoPEBlock` & `BurrowMicroMoEFFN`."""
        return Trapdoor24ModelConfig(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            n_q_heads=self.n_q_heads,
            n_kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
            rotary_pct=self.rotary_pct,
            d_ff_prelude=self.d_ff_prelude,
            d_ff_sync=self.d_ff_prelude,
            d_ff_coda=self.d_ff_coda,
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

        emb = self.vocab_size * d
        gqa = 2 * d * d + 2 * d * kv + 2 * hd
        prelude = gqa + 3 * d * self.d_ff_prelude + 2 * d
        stage_tags = self.n_stages * d
        sync_anchor = (2 * d) * self.anchor_bottleneck + self.anchor_bottleneck * d + d
        front_end = emb + prelude + stage_tags + sync_anchor

        per_exp = 3 * d * self.d_expert
        moe = per_exp * (self.n_routed_experts + self.n_shared_experts) + (2 * d) * self.n_routed_experts
        core_block = gqa + 2 * d + moe
        core_total = self.n_core_blocks * core_block

        draft_adapter = d * self.draft_bottleneck + self.draft_bottleneck * d
        coda = d + 3 * d * self.d_ff_coda + d
        return front_end + core_total + draft_adapter + coda

    def persistent_kv_bytes(self, batch_size: int = 1, seq_len: int | None = None, dtype_bytes: int = 2) -> int:
        t = self.max_seq_len if seq_len is None else int(seq_len)
        return int(self.n_kv_banks * 2 * batch_size * self.n_kv_heads * t * self.head_dim * dtype_bytes)

    def training_flops_per_token(self, seq_len: int, cycles: int | None = None) -> float:
        """Exact forward+backward (6N + 12*attn) training FLOPs/token for `cycles` wavefront stages."""
        s = self.default_eval_cycles if cycles is None else int(cycles)
        d = self.d_model
        kv = self.kv_dim
        hd = self.head_dim
        gqa = 2 * d * d + 2 * d * kv + 2 * hd
        prelude = gqa + 3 * d * self.d_ff_prelude + 2 * d
        sync_anchor = (2 * d) * self.anchor_bottleneck + self.anchor_bottleneck * d + d
        active_moe = (self.top_k + self.n_shared_experts) * (3 * d * self.d_expert) + (2 * d) * self.n_routed_experts
        core_block = gqa + 2 * d + active_moe
        coda = d + 3 * d * self.d_ff_coda + d
        draft_adapter = 2 * d * self.draft_bottleneck
        lm_head = self.vocab_size * d

        # Stage-4 exit + Stage-1 draft exit (when s >= 4) + Prelude + s stages x n_core_blocks
        active_params = prelude + s * (sync_anchor + self.n_core_blocks * core_block) + coda + lm_head
        if s >= 1:
            active_params += draft_adapter + coda + lm_head
        n_attn_layers = 1 + s * self.n_core_blocks
        # Causal self-attention dot-products: 0.5 * seq_len * d per attention layer (forward+backward ~= 6x)
        attn_flops = 6.0 * n_attn_layers * (0.5 * float(seq_len) * float(d))
        return float(6.0 * active_params + attn_flops)


@dataclass(frozen=True)
class Sidewinder36TrainConfig(Mantis50ContinuationConfig):
    model: Sidewinder36ModelConfig = field(default_factory=Sidewinder36ModelConfig)
    runs_dir: str = "runs/sidewinder36"
    zero_center_balance_bias: bool = True

    @classmethod
    def resume(cls, path, name):
        return cls._resume(path, name, SIDEWINDER36_ARCH, Sidewinder36ModelConfig)
