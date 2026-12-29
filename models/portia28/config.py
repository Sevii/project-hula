"""Configuration, exact parameter/FLOP accounting, and continuation recipe for Portia-28M."""

from __future__ import annotations

from dataclasses import dataclass, field

from models.mantis50.continuation import Mantis50ContinuationConfig
from models.mantis50.model import Mantis50ModelConfig
from models.trapdoor24.config import Trapdoor24ModelConfig

PORTIA28_ARCH = "portia28"
PORTIA28_EXACT_PARAMS = 28_247_401


@dataclass
class Portia28ModelConfig(Mantis50ModelConfig):
    """Portia-28M (`28,247,401` params) — Bidirectional `W = 8` Future-Canvas Block Looper.

    Front End: Trapdoor-24M donor (`Prelude(1,024)` + shared `Sync(1,024) x 4` + `SyncAnchor` + `MemoryLatch`,
        fixed `12.0 MiB` BF16 KV cache @ `B=1, T=2,048`).
    Future-Canvas Partitioning (`1.0x` training memory):
      - Plain streams: random phase `u in {0..W-1}` disjoint `W=8` blocks (cut at `<|eos|>` doc boundaries).
      - Binpack reasoning/twin domains: anchors `a_m` pinned to exact `role == 2` (`ROLE_ANSWER`) starts.
      - Strict block-causal Latch mask: all `W=8` canvas slots of block `m` attend ONLY to `j <= a_m`
        within `doc_ids[j] == doc_ids[a_m]`, with zero future target leakage.
    Per-Cycle Loop (`C in {4, 6, 8}`, `C = 6` primary):
      - Gear A: Trapdoor-24M 4-lane Sinkhorn `mHC` + block-causal Latch Cross-Attention + `32+1` top-2 MoE.
      - Gear B (Future-to-Past Canvas Sync): unmasked bidirectional `8x8` self-attention with relative horizon
        bias `B_rel [8, 8]`, centered acausal finite difference `p'_{w+1} - p'_{w-1}`, and SwiGLU (`1,024`)
        broadcast back to all 4 lanes.
    Exit: Weighted 4-lane readout -> `RMS(pool) + 0.1 * RMS(h_sync)` -> Coda SwiGLU (1,280) -> Final norm
        + calibrated Block Acceptance Gate (`W_accept [1, 512] + b_accept [1]`) for lossless block decode.
    """

    # Match Trapdoor-24M donor trunk (1 shared Sync block looped r_sync=4, 32+1 top-2 Micro-MoE)
    d_ff_prelude: int = 1_024
    d_ff_sync: int = 1_024
    d_ff_coda: int = 1_280
    n_routed_experts: int = 32
    n_shared_experts: int = 1
    d_expert: int = 256
    top_k: int = 2

    # Bidirectional Future-Canvas hyperparameters
    canvas_width: int = 8
    d_ff_canvas: int = 1_024
    horizon_gamma: float = 0.92
    accept_loss_coeff: float = 0.05
    eval_chunk_tokens: int = 256  # Chunked full-sequence eval keeps transient VRAM bounded

    # Native (4, 6, 8) cycle depth triple (C = 6 primary eval, deep-only checkpointing at C = 8)
    default_eval_cycles: int = 6
    max_train_cycles: int = 8

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.canvas_width < 2:
            raise ValueError(f"canvas_width must be >= 2, got {self.canvas_width}")
        if self.d_ff_canvas < 1:
            raise ValueError(f"d_ff_canvas must be >= 1, got {self.d_ff_canvas}")
        if not (0.0 < self.horizon_gamma <= 1.0):
            raise ValueError(f"horizon_gamma must lie in (0, 1], got {self.horizon_gamma}")
        if self.accept_loss_coeff < 0.0:
            raise ValueError(f"accept_loss_coeff must be >= 0, got {self.accept_loss_coeff}")
        if self.eval_chunk_tokens < 1:
            raise ValueError(f"eval_chunk_tokens must be >= 1, got {self.eval_chunk_tokens}")

    @property
    def depth_triple(self) -> tuple[int, int, int]:
        """Native (shallow, mid, deep) cycle triple aligned with `default_eval_cycles` and `max_train_cycles`."""
        mid = int(self.default_eval_cycles)
        deep = max(mid, int(self.max_train_cycles))
        step = max(1, deep - mid) if deep > mid else 0
        shallow = max(1, mid - step) if step else mid
        return (shallow, mid, deep)

    @property
    def arch(self) -> str:
        return PORTIA28_ARCH

    @property
    def mode(self) -> str:
        return PORTIA28_ARCH

    @property
    def sync_blocks(self) -> int:
        return 1

    def to_trapdoor_config(self) -> Trapdoor24ModelConfig:
        return super().to_trapdoor_config()

    def canvas_param_count(self) -> int:
        d = self.d_model
        w = self.canvas_width
        hd = self.head_dim
        seeder = w * d + d * d
        bidir_attn = 4 * d * d + w * w + 2 * hd + d
        neighbor_ffn = d + self.d_ff_canvas * (2 * d) + self.d_ff_canvas * d + d * self.d_ff_canvas
        accept_gate = d + 1
        return seeder + bidir_attn + neighbor_ffn + accept_gate

    def expected_param_count(self) -> int:
        return self.to_trapdoor_config().expected_param_count() + self.canvas_param_count()

    def canvas_flops_per_token(self, cycles: int) -> float:
        """Exact Gear B training FLOPs/token under 1.0x strided block partitioning."""
        if cycles <= 0:
            return 0.0
        d = self.d_model
        w = self.canvas_width
        hd = self.head_dim
        seeder = d * d + w * d
        accept_gate = d + 1
        per_cycle_params = (
            4 * d * d
            + w * w
            + 2 * hd
            + d
            + d
            + self.d_ff_canvas * (2 * d)
            + 2 * d * self.d_ff_canvas
        )
        # 8x8 bidirectional attention dot products per slot: W * d
        canvas_attn_ops = w * d
        return float(6.0 * (seeder + accept_gate + cycles * (per_cycle_params + canvas_attn_ops)))

    def training_flops_per_token(self, seq_len: int, cycles: int | None = None) -> float:
        c = self.default_eval_cycles if cycles is None else int(cycles)
        base_td = self.to_trapdoor_config().training_flops_per_token(seq_len, r_burrow=c)
        return float(base_td + self.canvas_flops_per_token(c))


@dataclass(frozen=True)
class Portia28TrainConfig(Mantis50ContinuationConfig):
    model: Portia28ModelConfig = field(default_factory=Portia28ModelConfig)
    runs_dir: str = "runs/portia28"
    zero_center_balance_bias: bool = True

    @classmethod
    def resume(cls, path, name):
        return cls._resume(path, name, PORTIA28_ARCH, Portia28ModelConfig)
