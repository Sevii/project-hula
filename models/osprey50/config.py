"""Configuration, token contract, ROLM settings, and training schedule specs for Osprey-50M."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from models.mantis_raptor.config import MANTIS_RAPTOR_EXACT_PARAMS, MantisRaptorModelConfig

OSPREY_ARCH = "osprey50"
OSPREY50_EXACT_PARAMS = MANTIS_RAPTOR_EXACT_PARAMS  # 50,068,592

# Reserved special token ID contract on the 8,192-vocab Hula BPE tokenizer.
BOS_ID = 0
EOS_ID = 1
PAD_ID = 2
REASON_ID = 3
DIRECT_ID = 4
OPEN_ID = 5
CLOSE_ID = 6
ANSWER_ID = 7

CONTROL_TOKEN_IDS: dict[str, int] = {
    "BOS": BOS_ID,
    "EOS": EOS_ID,
    "PAD": PAD_ID,
    "REASON": REASON_ID,
    "DIRECT": DIRECT_ID,
    "OPEN": OPEN_ID,
    "CLOSE": CLOSE_ID,
    "ANSWER": ANSWER_ID,
}

SPECIAL_TOKEN_LITERALS: tuple[str, ...] = (
    "<|bos|>",
    "<|eos|>",
    "<|pad|>",
    "<|rsv0|>",
    "<|rsv1|>",
    "<|rsv2|>",
    "<|rsv3|>",
    "<|rsv4|>",
)

# Segment IDs stored in packed Osprey datasets.
SEG_PAD = 0
SEG_PROMPT = 1
SEG_WORK = 2
SEG_ANSWER = 3
SEG_REPLAY = 4

# ROLM defaults (docs/model_concepts/osprey50_concept.md).
ROLM_HEADER = 128
ROLM_TAIL = 256
ROLM_MAX_CHUNKS = 128
ROLM_MIN_ROUTE_LEN = 2048
ROLM_REFRESH_C9_4READ: tuple[int, ...] = (1, 2, 4, 7)
ROLM_REFRESH_C9_3READ: tuple[int, ...] = (1, 2, 4)
ROLM_REFRESH_C12_4READ: tuple[int, ...] = (1, 3, 6, 10)
ROLM_REFRESH_C12_3READ: tuple[int, ...] = (1, 3, 7)

ROLMMode = Literal["exact", "rolm", "frozen_reuse"]


@dataclass(frozen=True)
class ROLMConfig:
    """Inference-time Read Once, Loop Many (ROLM) settings for eligible work tokens."""

    enabled: bool = True
    mode: ROLMMode = "rolm"
    header: int = ROLM_HEADER
    tail: int = ROLM_TAIL
    max_chunks: int = ROLM_MAX_CHUNKS
    min_route_len: int = ROLM_MIN_ROUTE_LEN
    refresh_c9: tuple[int, ...] = ROLM_REFRESH_C9_4READ
    refresh_c12: tuple[int, ...] = ROLM_REFRESH_C12_4READ
    summary_fp16: bool = True
    fallback_to_exact: bool = True

    def __post_init__(self) -> None:
        if self.mode not in ("exact", "rolm", "frozen_reuse"):
            raise ValueError(f"Unknown ROLM mode: {self.mode!r}")
        if self.header < 1 or self.tail < 1 or self.max_chunks < 1:
            raise ValueError("ROLM header, tail, and max_chunks must be positive")
        if self.min_route_len <= self.header + self.tail:
            raise ValueError("min_route_len must exceed header + tail")
        for label, sched in (("refresh_c9", self.refresh_c9), ("refresh_c12", self.refresh_c12)):
            if not sched or sched[0] != 1 or any(a >= b for a, b in zip(sched, sched[1:])):
                raise ValueError(f"{label} must be strictly increasing and start at cycle 1, got {sched}")

    @classmethod
    def exact(cls) -> ROLMConfig:
        return cls(enabled=False, mode="exact")

    @classmethod
    def four_read(cls) -> ROLMConfig:
        return cls(
            enabled=True,
            mode="rolm",
            refresh_c9=ROLM_REFRESH_C9_4READ,
            refresh_c12=ROLM_REFRESH_C12_4READ,
        )

    @classmethod
    def three_read(cls) -> ROLMConfig:
        return cls(
            enabled=True,
            mode="rolm",
            refresh_c9=ROLM_REFRESH_C9_3READ,
            refresh_c12=ROLM_REFRESH_C12_3READ,
        )

    @classmethod
    def frozen_reuse(cls) -> ROLMConfig:
        return cls(
            enabled=True,
            mode="frozen_reuse",
            refresh_c9=ROLM_REFRESH_C9_4READ,
            refresh_c12=ROLM_REFRESH_C12_4READ,
        )

    @classmethod
    def upstream_spans(cls) -> ROLMConfig:
        """Upstream ROLM protected spans (4 initial sink tokens + 61 recent tokens)."""
        return cls(
            enabled=True,
            mode="rolm",
            header=4,
            tail=61,
            max_chunks=128,
            min_route_len=ROLM_MIN_ROUTE_LEN,
            refresh_c9=ROLM_REFRESH_C9_3READ,
            refresh_c12=ROLM_REFRESH_C12_3READ,
        )

    def refresh_cycles_for(self, cycles: int) -> tuple[int, ...] | None:
        if not self.enabled or self.mode == "exact":
            return None
        if cycles == 9:
            return self.refresh_c9
        if cycles == 12:
            return self.refresh_c12
        return None

    def is_eligible(self, live_len: int, cycles: int, *, in_work: bool) -> bool:
        if not in_work or not self.enabled or self.mode == "exact":
            return False
        if live_len < self.min_route_len or live_len <= self.header + self.tail:
            return False
        return self.refresh_cycles_for(cycles) is not None

    def needs_summary_save(self, cycle: int, total_cycles: int, refresh_cycles: tuple[int, ...]) -> bool:
        """Skip writing anchor summaries on a refresh cycle if the next cycle also refreshes."""
        return cycle < total_cycles and (cycle + 1) not in refresh_cycles

    def traffic_budget_kib(
        self,
        length: int,
        cycles: int,
        *,
        local_window: int = 1024,
        n_q_heads: int = 8,
        n_kv_heads: int = 4,
        head_dim: int = 64,
    ) -> tuple[float, float, float]:
        """Return `(persistent_kv_kib, exact_traffic_kib, rolm_traffic_kib)` in BF16 per work token."""
        kv_kib_per_pos = (2 * n_kv_heads * head_dim * 2) / 1024.0
        local = 5 * min(local_window, length) * kv_kib_per_pos
        persistent = local + length * kv_kib_per_pos
        exact = local + cycles * length * kv_kib_per_pos
        reads = self.refresh_cycles_for(cycles)
        if reads is None or length < self.min_route_len or length <= self.header + self.tail:
            return persistent, exact, exact
        builds = sum(1 for c in reads if self.needs_summary_save(c, cycles, reads))
        reuse = cycles - len(reads)
        width = math.ceil((length - self.header - self.tail) / self.max_chunks)
        # FP16 outputs + gradients, FP32 log masses, BF16 reference query.
        state_bytes = n_q_heads * self.max_chunks * (2 * head_dim * 2 + 4) + n_q_heads * head_dim * 2
        state_kib = state_bytes / 1024.0
        gqa_ratio = max(1, n_q_heads // n_kv_heads)
        extra_chunks = 0 if self.mode == "frozen_reuse" else gqa_ratio * width
        moved = local + (len(reads) * length + reuse * (self.header + self.tail + extra_chunks)) * kv_kib_per_pos
        return persistent, exact, moved + (2 * builds + reuse) * state_kib


@dataclass
class Osprey50ModelConfig(MantisRaptorModelConfig):
    """Osprey-50M (`50,068,592` stored params): 32K global latch, 1K local front end, 6/9/12 loop."""

    max_seq_len: int = 32_768
    local_window: int = 1_024
    rope_base: float = 10_000.0
    global_rope_base: float = 1_000_000.0
    default_eval_cycles: int = 12
    depth_triple: tuple[int, int, int] = (6, 9, 12)
    grad_checkpoint_frontend: bool = False
    grad_checkpoint_tile: bool = False
    query_tile_size: int = 256

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.local_window < 1:
            raise ValueError("local_window must be positive")
        if self.global_rope_base <= 1.0:
            raise ValueError("global_rope_base must exceed 1.0")
        if self.query_tile_size < 1:
            raise ValueError("query_tile_size must be positive")
        if self.rotary_dim <= 0 or self.rotary_dim > self.head_dim or self.rotary_dim % 2 != 0:
            raise ValueError("Osprey requires an even positive rotary_dim <= head_dim")
        if len(self.depth_triple) != 3 or any(c < 1 for c in self.depth_triple):
            raise ValueError("depth_triple must be three positive cycle counts")

    @property
    def arch(self) -> str:
        return OSPREY_ARCH

    def expected_param_count(self) -> int:
        # Exact same parameter tensors as Mantis-Raptor (50,068,592 at default width).
        return super().expected_param_count()

    def training_flops_per_token(
        self,
        seq_len: int,
        cycles: int,
        *,
        active_query_frac: float = 1.0,
    ) -> float:
        """Approximate forward+backward FLOPs per scheduled position with local window & compacted core."""
        d = self.d_model
        loc_span = min(seq_len, self.local_window)
        # Front end (Prelude + 4 Sync blocks) runs on all scheduled positions.
        local_attn_proj = 2 * d * (d + self.kv_dim)
        local_attn_sdpa = 2 * self.n_q_heads * self.head_dim * loc_span
        prelude_ffn = 3 * d * self.d_ff_prelude
        sync_ffn = 3 * d * self.d_ff_sync
        front_end = (
            (local_attn_proj + prelude_ffn)
            + self.sync_blocks * (local_attn_proj + sync_ffn)
            + (1 + self.sync_blocks) * local_attn_sdpa
            + 2 * d * self.kv_dim  # Latch K/V
        )
        # Recurrent core + Coda + Vocab head runs on active supervised positions.
        frac = max(0.0, min(1.0, float(active_query_frac)))
        gear_a_proj = 2 * d * d + 2 * d * self.n_routed_experts + (self.n_shared_experts + self.top_k) * 3 * d * self.d_expert
        gear_a_sdpa = 2 * self.n_q_heads * self.head_dim * seq_len
        gear_b_proj = (
            2 * d * self.compare_rank
            + 3 * d * d
            + 2 * d * self.n_routed_experts
            + self.top_k * 3 * d * self.d_expert
        )
        exit_proj = 3 * d * self.d_ff_coda + d * self.vocab_size
        core = cycles * (gear_a_proj + gear_a_sdpa + gear_b_proj) + exit_proj
        return 6.0 * (front_end + frac * core)

    def to_dict(self) -> dict[str, Any]:
        return dict(asdict(self), arch=self.arch)


@dataclass(frozen=True)
class OspreyStageSpec:
    """One context-length stage in an Osprey-50M training curriculum."""

    name: str
    seq_len: int
    updates: int
    micro_batch_size: int
    grad_accum: int
    work_cap: int
    answer_cap: int
    cycle_probs: dict[int, float]
    mix_weights: dict[str, float]
    grad_checkpoint_frontend: bool = False
    grad_checkpoint_burrow: bool = False
    grad_checkpoint_tile: bool = False
    query_tile_size: int = 256
    progressive_depth: bool = False

    def __post_init__(self) -> None:
        if self.seq_len < 16 or self.updates < 1:
            raise ValueError(f"Invalid stage {self.name}: seq_len={self.seq_len}, updates={self.updates}")
        if self.micro_batch_size < 1 or self.grad_accum < 1:
            raise ValueError(f"Invalid batch geometry in stage {self.name}")
        if self.max_reasoning_prompt < 1:
            raise ValueError(f"Caps exceed seq_len in stage {self.name}")
        if abs(sum(self.cycle_probs.values()) - 1.0) > 1e-6:
            raise ValueError(f"cycle_probs must sum to 1.0 in stage {self.name}")
        if abs(sum(self.mix_weights.values()) - 1.0) > 1e-6:
            raise ValueError(f"mix_weights must sum to 1.0 in stage {self.name}")

    @property
    def global_batch_seqs(self) -> int:
        return self.micro_batch_size * self.grad_accum

    @property
    def batch_positions(self) -> int:
        return self.global_batch_seqs * self.seq_len

    @property
    def scheduled_positions(self) -> int:
        return self.updates * self.batch_positions

    @property
    def max_reasoning_prompt(self) -> int:
        # 4 completion markers: REASON, OPEN, CLOSE, ANSWER (EOS counted in answer_cap or reserve:
        # spec: 32768 = 28156 prompt + 4096 work + 512 answer + 4 markers, BOS inside prompt).
        return self.seq_len - self.work_cap - self.answer_cap - 4
