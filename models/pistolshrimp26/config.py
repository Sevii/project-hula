"""Configuration, exact parameter/FLOP accounting, and continuation recipe for PistolShrimp-26M."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

from models.mantis50.continuation import Mantis50ContinuationConfig
from models.trapdoor24.config import Trapdoor24ModelConfig

PISTOLSHRIMP26_ARCH = "pistolshrimp26"
PISTOLSHRIMP26_EXACT_PARAMS = 26_355_776


@dataclass
class PistolShrimp26ModelConfig:
    """PistolShrimp-26M (`26,355,776` params) — "Inverted Trapdoor" 32-Piston World-Model Prefill Loop.

    Stage 1 (Token Encoder, `13,898,816` params): Tied `Emb (8,192 x 512)` + `4` untied dense causal
        blocks (`Blk_1024`) + raw verification `Latch (262,720)` (evicted right after prefill!).
    Piston Compressor (`541,248` params): `P_seed [32, 512]` + `PistonInitCrossAttn` over `(K_raw, V_raw)`.
    Stage 2 (Shared `PistonLoopCore`, `8,374,464` params, `R_piston in {8, 12, 16}` at prefill):
        Bidirectional `32x32` Piston Self-Attn (`8Q/8KV`) + Raw-Latch Verification Cross-Attn +
        `Exp_256(E=16, S=1, top_k=2)` Micro-MoE + `SyncAnchor` to `P^{(0)}`.
    Stage 3 (`1`-Layer Fast Answer Decoder, `3,541,248` params, `0` loops per decoded token):
        `128`-tok Local Sliding Causal Self-Attn + `32`-Piston World Cross-Attn + SwiGLU(`1,280`) + `final_norm`.

    Pretraining Causality & Binding Fixes:
      - Segment-boundary piston folding: cuts strictly at `<|eos|>` doc boundaries, `.role.bin` prompt-end
        triggers (`role == 2` starts) on structured/twin domains, and `256`-token chunks on plain streams.
      - Detaches `P_prev` across `256`-token chunk folds (`O(1)` BPTT memory while keeping full gradients
        from Chunk `c+1`'s Stage-3 decoder into Chunk `c`'s Stage-1/Stage-2 pistons).
      - Zero-extra-parameter Stage-1 auxiliary LM loss (`stage1_aux_loss_coeff = 0.10`) via tied `tok_emb`.
    """

    vocab_size: int = 8_192
    d_model: int = 512
    n_q_heads: int = 8
    n_kv_heads: int = 4
    head_dim: int = 64
    rotary_pct: float = 0.5

    # Stage 1 Token Encoder
    n_enc_blocks: int = 4
    d_ff_enc: int = 1_024

    # Stage 2 Piston Loop Core
    n_pistons: int = 32
    anchor_bottleneck: int = 64
    n_routed_experts: int = 16
    n_shared_experts: int = 1
    d_expert: int = 256
    top_k: int = 2
    load_balance_clamp: float = 2.0

    # Stage 3 Fast Answer Decoder
    local_window: int = 128
    d_ff_dec: int = 1_280

    # Segment-boundary folding & Stage-1 auxiliary LM supervision
    chunk_size: int = 256
    stage1_aux_loss_coeff: float = 0.10

    # Native R_piston = (8, 12, 16) depth triple (`R = 12` primary eval, deep-only ckpt at `R = 16`)
    default_eval_cycles: int = 12
    max_train_cycles: int = 16

    # Context, norms & init
    max_seq_len: int = 2_048
    rope_base: float = 10_000.0
    rmsnorm_eps: float = 1e-6
    eos_id: int = 1
    init_std: float = 0.02
    init_sync_anchor_bias: float = -2.1972245773362196  # sigmoid -> 0.10
    intra_doc_mask: bool = True
    grad_checkpoint_burrow: bool = False

    def __post_init__(self) -> None:
        if self.n_q_heads * self.head_dim != self.d_model:
            raise ValueError("n_q_heads * head_dim must equal d_model")
        if self.n_q_heads % self.n_kv_heads != 0:
            raise ValueError("n_q_heads must be divisible by n_kv_heads")
        if self.n_enc_blocks < 1:
            raise ValueError(f"n_enc_blocks must be >= 1, got {self.n_enc_blocks}")
        if self.n_pistons < 1:
            raise ValueError(f"n_pistons must be >= 1, got {self.n_pistons}")
        if self.local_window < 1:
            raise ValueError(f"local_window must be >= 1, got {self.local_window}")
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {self.chunk_size}")
        if self.top_k > self.n_routed_experts:
            raise ValueError(f"top_k={self.top_k} > n_routed_experts={self.n_routed_experts}")
        if self.stage1_aux_loss_coeff < 0.0:
            raise ValueError(f"stage1_aux_loss_coeff must be >= 0, got {self.stage1_aux_loss_coeff}")

    @property
    def arch(self) -> str:
        return PISTOLSHRIMP26_ARCH

    @property
    def mode(self) -> str:
        return PISTOLSHRIMP26_ARCH

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def rotary_dim(self) -> int:
        return round(self.head_dim * self.rotary_pct)

    @property
    def depth_triple(self) -> tuple[int, int, int]:
        """Native (shallow, mid, deep) `R_piston` triple aligned with `default_eval_cycles` and `max_train_cycles`."""
        mid = int(self.default_eval_cycles)
        deep = max(mid, int(self.max_train_cycles))
        step = max(1, deep - mid) if deep > mid else 0
        shallow = max(1, mid - step) if step else mid
        return (shallow, mid, deep)

    @property
    def residual_init_std(self) -> float:
        max_executed_blocks = self.n_enc_blocks + self.max_train_cycles + 1
        return self.init_std / math.sqrt(float(2 * max_executed_blocks + 2))

    def to_trapdoor_moe_config(self) -> Trapdoor24ModelConfig:
        """Build a Trapdoor24ModelConfig view for donor `DensePartialRoPEBlock`, `TrapdoorMemoryLatch`, and `BurrowMicroMoEFFN`."""
        return Trapdoor24ModelConfig(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            n_q_heads=self.n_q_heads,
            n_kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
            rotary_pct=self.rotary_pct,
            d_ff_prelude=self.d_ff_enc,
            d_ff_sync=self.d_ff_enc,
            d_ff_coda=self.d_ff_dec,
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

        # Stage 1: Emb + 4 untied Blk_1024 + Latch
        emb = self.vocab_size * d
        gqa = 2 * d * d + 2 * d * kv + 2 * hd
        enc_blk = gqa + 3 * d * self.d_ff_enc + 2 * d
        latch = d + 2 * d * kv + hd
        stage1 = emb + self.n_enc_blocks * enc_blk + latch

        # Piston Compressor: P_seed + PistonInitCrossAttn
        xattn_raw = d + 2 * d * d + hd
        compressor = self.n_pistons * d + xattn_raw

        # Stage 2: Shared PistonLoopCore
        piston_self_attn = d + 4 * d * d + 2 * hd
        piston_verify = xattn_raw
        per_exp = 3 * d * self.d_expert
        moe_and_norm = d + per_exp * (self.n_routed_experts + self.n_shared_experts) + (2 * d) * self.n_routed_experts
        sync_anchor = (2 * d) * self.anchor_bottleneck + self.anchor_bottleneck * d + d
        stage2 = piston_self_attn + piston_verify + moe_and_norm + sync_anchor

        # Stage 3: 1-Layer Fast Answer Decoder
        dec_local_attn = d + gqa
        dec_world_xattn = d + gqa
        dec_ffn = d + 3 * d * self.d_ff_dec
        final_norm = d
        stage3 = dec_local_attn + dec_world_xattn + dec_ffn + final_norm

        return stage1 + compressor + stage2 + stage3

    def persistent_decode_kv_bytes(self, batch_size: int = 1, dtype_bytes: int = 2) -> int:
        """Persistent live generation state after evicting raw Stage-1 KV: 128-tok local ring + 32 world pistons."""
        local_kv = 2 * batch_size * self.n_kv_heads * self.local_window * self.head_dim * dtype_bytes
        piston_kv = 2 * batch_size * self.n_kv_heads * self.n_pistons * self.head_dim * dtype_bytes
        return int(local_kv + piston_kv)

    def training_flops_per_token(self, seq_len: int, cycles: int | None = None) -> float:
        """Forward+backward training FLOPs/token for `cycles` piston prefill ticks across `chunk_size` chunks."""
        r = self.default_eval_cycles if cycles is None else int(cycles)
        d = self.d_model
        kv = self.kv_dim
        hd = self.head_dim
        gqa = 2 * d * d + 2 * d * kv + 2 * hd
        enc_blk = gqa + 3 * d * self.d_ff_enc + 2 * d
        latch = d + 2 * d * kv + hd
        dec_blk = 2 * (d + gqa) + d + 3 * d * self.d_ff_dec + d
        lm_head = self.vocab_size * d

        # Stage 2 runs over `n_pistons` rows per `chunk_size` tokens -> amortized factor `n_pistons / chunk_size`
        piston_ratio = float(self.n_pistons) / float(max(1, self.chunk_size))
        xattn_raw = d + 2 * d * d + hd
        piston_self_attn = d + 4 * d * d + 2 * hd
        active_moe = d + (self.top_k + self.n_shared_experts) * (3 * d * self.d_expert) + (2 * d) * self.n_routed_experts
        sync_anchor = (2 * d) * self.anchor_bottleneck + self.anchor_bottleneck * d + d
        stage2_per_tok = piston_ratio * (xattn_raw + r * (piston_self_attn + xattn_raw + active_moe + sync_anchor))

        active_params = self.n_enc_blocks * enc_blk + latch + dec_blk + lm_head + stage2_per_tok
        if self.stage1_aux_loss_coeff > 0.0:
            active_params += lm_head

        # Attention dot-products: Stage 1 causal (4 x 0.5*T*d) + Stage 3 local (min(T,W)*d) + world (M*d)
        attn_ops = (
            self.n_enc_blocks * (0.5 * float(seq_len) * float(d))
            + min(float(seq_len), float(self.local_window)) * float(d)
            + float(self.n_pistons) * float(d)
            + piston_ratio * float(r) * (float(self.n_pistons) + float(self.chunk_size)) * float(d)
        )
        return float(6.0 * (active_params + attn_ops))


@dataclass(frozen=True)
class PistolShrimp26TrainConfig(Mantis50ContinuationConfig):
    model: PistolShrimp26ModelConfig = field(default_factory=PistolShrimp26ModelConfig)
    runs_dir: str = "runs/pistolshrimp26"
    zero_center_balance_bias: bool = True

    @classmethod
    def resume(cls, path, name):
        return cls._resume(path, name, PISTOLSHRIMP26_ARCH, PistolShrimp26ModelConfig)
