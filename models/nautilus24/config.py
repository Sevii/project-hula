"""Configuration, exact parameter/FLOP accounting, and continuation recipe for Nautilus-24M."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

from models.mantis50.continuation import Mantis50ContinuationConfig
from models.mantis50.model import Mantis50ModelConfig
from models.trapdoor24.config import Trapdoor24ModelConfig

NAUTILUS24_ARCH = "nautilus24"
NAUTILUS24_EXACT_PARAMS = 24_681_352


@dataclass
class Nautilus24ModelConfig(Mantis50ModelConfig):
    """Nautilus-24M (`24,681,352` params) — Chambered Dual-Stack Pushdown Burrow.

    Parameter-matched (`-0.61%`) to Trapdoor-24M (`24.83M`), replacing unordered Sinkhorn 4-lane `mHC`
    with a Differentiable Dual-Stack Pushdown Automaton (`2` stacks x `D = 12` chambers x `d_stack = 256`
    = `12.0 KiB` BF16/token):
      - Front End: Trapdoor-24M donor (`Prelude(1,024)` + shared `Sync(1,024) x 4` + `SyncAnchor` + `MemoryLatch`,
        fixed `12.0 MiB` BF16 KV cache @ `B=1, T=2,048`)
      - Chambered Pointer Stack: explicit FP32 pointer distribution `alpha in Delta^D` with pointer-derived
        live occupancy `occ[d] = sum_{k>=d} alpha_next[k]` (popped chambers vacate immediately, zero
        empty-chamber write attenuation, zero deep-chamber Sinkhorn mixing!)
      - Top-of-Stack Burrow Core: Latch Cross-Attention + `32`-expert `d_expert=240` (`top_k=3`, `0` shared)
        Micro-MoE (`15x16` Tensor-Core aligned for `F.grouped_mm`)
      - Pushdown Controller: emits `{PUSH, POP, REPLACE, NOOP}` per stack with checkpointed temperature
        annealing (`tau: 1.0 -> 0.25`), keeping smooth soft ops through cooldown (`cooldown_ste_ops=False` by default;
        hard cooldown STE caused a `8.7e8` grad spike and stack collapse at 800M)
      - Exit: `W_stack_exit` on final `concat(top_A, top_B)` -> `RMS(p) + 0.1 * RMS(h_sync)` -> Coda (1,280).
    """

    # Match Trapdoor-24M trunk (1 shared Sync block looped r_sync=4)
    d_ff_prelude: int = 1_024
    d_ff_sync: int = 1_024
    d_ff_coda: int = 1_280

    # Top-of-Stack Micro-MoE: E=32 routed, S=0 shared, d_expert=240 (15x16 TC-aligned), top_k=3 (720 active width)
    n_routed_experts: int = 32
    n_shared_experts: int = 0
    d_expert: int = 240
    top_k: int = 3

    # Dual-Stack Pushdown Automaton hyperparameters
    n_stacks: int = 2
    stack_depth: int = 12
    stack_ctrl_hidden: int = 64
    op_tau_start: float = 1.0
    op_tau_end: float = 0.25
    ste_ops: bool = False  # Always-on Straight-Through discrete one-hot ops
    cooldown_ste_ops: bool = False  # Opt-in Straight-Through hard ops in cooldown (default False: soft tau=0.25 avoids 800M STE shock)

    # Primary eval/train loop depth triple: (8, 12, 16) -> R=12 primary eval
    default_eval_cycles: int = 12
    max_train_cycles: int = 16

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.n_shared_experts != 0:
            raise ValueError(f"Nautilus-24M uses 0 shared experts (top-3 of 32), got {self.n_shared_experts}")
        if self.n_stacks < 1 or self.d_model % self.n_stacks != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_stacks={self.n_stacks}")
        if self.stack_depth < 2:
            raise ValueError(f"stack_depth must be >= 2, got {self.stack_depth}")
        if self.op_tau_start <= 0.0 or self.op_tau_end <= 0.0:
            raise ValueError("op_tau_start and op_tau_end must be > 0")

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
        return NAUTILUS24_ARCH

    @property
    def mode(self) -> str:
        return "nautilus24_ste" if self.ste_ops else NAUTILUS24_ARCH

    @property
    def sync_blocks(self) -> int:
        return 1

    @property
    def d_stack(self) -> int:
        return self.d_model // self.n_stacks

    def to_trapdoor_config(self) -> Trapdoor24ModelConfig:
        """Build Trapdoor24 donor config with exact Nautilus MoE (`E=32, S=0, d_expert=240, top_k=3`) and no mHC."""
        return Trapdoor24ModelConfig(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            n_q_heads=self.n_q_heads,
            n_kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
            rotary_pct=self.rotary_pct,
            d_ff_prelude=self.d_ff_prelude,
            d_ff_sync=self.d_ff_sync,
            d_ff_coda=self.d_ff_coda,
            anchor_bottleneck=self.anchor_bottleneck,
            n_routed_experts=self.n_routed_experts,
            n_shared_experts=self.n_shared_experts,
            d_expert=self.d_expert,
            top_k=self.top_k,
            k_lanes=1,
            mhc_sig_dim=self.mhc_sig_dim,
            mhc_delta_dim=self.mhc_delta_dim,
            mhc_hidden_dim=self.mhc_hidden_dim,
            sinkhorn_iters=self.sinkhorn_iters,
            load_balance_clamp=self.load_balance_clamp,
            r_sync=self.r_sync,
            default_eval_burrow=self.default_eval_cycles,
            max_train_burrow=self.donor_max_train_burrow,
            max_seq_len=self.max_seq_len,
            rope_base=self.rope_base,
            rmsnorm_eps=self.rmsnorm_eps,
            eos_id=self.eos_id,
            dropout=self.dropout,
            init_std=self.init_std,
            init_sync_anchor_bias=self.init_sync_anchor_bias,
            mode="ctrl_single_lane",  # Cleanly omits mHC, p_lane, w_ro, b_ro!
            slot_mode="none",
            intra_doc_mask=self.intra_doc_mask,
            grad_checkpoint_burrow=False,
        )

    def pushdown_param_count(self) -> int:
        d = self.d_model
        ds = self.d_stack
        ns = self.n_stacks
        h = self.stack_ctrl_hidden
        seed = ds * d + ns * ds
        top_bridge = d * d + (2 * d * self.anchor_bottleneck + self.anchor_bottleneck * d + d)
        ctrl = h * (2 * d) + (ns * 4) * h + (ns * 4) + d * d
        exit_proj = d * d
        return seed + top_bridge + ctrl + exit_proj

    def expected_param_count(self) -> int:
        d = self.d_model
        kv = self.kv_dim
        hd = self.head_dim
        emb = self.vocab_size * d
        attn_full = 2 * d * d + 2 * d * kv
        qk_std = 2 * hd

        prelude = attn_full + qk_std + 3 * d * self.d_ff_prelude + 2 * d
        sync_anchor = (2 * d) * self.anchor_bottleneck + self.anchor_bottleneck * d + d
        sync_blk = attn_full + qk_std + 3 * d * self.d_ff_sync + 2 * d + sync_anchor
        latch = d + 2 * d * kv + hd
        burrow_attn = 2 * d * d + hd + 2 * d
        coda = d + 3 * d * self.d_ff_coda + d
        moe = self.n_routed_experts * 3 * d * self.d_expert + self.n_routed_experts * (2 * d)

        return emb + prelude + sync_blk + latch + burrow_attn + coda + moe + self.pushdown_param_count()

    def training_flops_per_token(self, seq_len: int, cycles: int | None = None) -> float:
        """Exact Mantis-50M convention training FLOPs/token (6x active non-emb params + attention)."""
        c = self.default_eval_cycles if cycles is None else int(cycles)
        d = self.d_model
        kv = self.kv_dim
        hd = self.head_dim
        ds = self.d_stack
        ns = self.n_stacks
        h = self.stack_ctrl_hidden

        attn_full = 2 * d * d + 2 * d * kv
        qk_std = 2 * hd
        prelude = attn_full + qk_std + 3 * d * self.d_ff_prelude + 2 * d
        sync_anchor = (2 * d) * self.anchor_bottleneck + self.anchor_bottleneck * d + d
        sync_blk = attn_full + qk_std + 3 * d * self.d_ff_sync + 2 * d + sync_anchor
        latch = (d + 2 * d * kv + hd) if c > 0 else 0
        coda = d + 3 * d * self.d_ff_coda + d

        seed = ds * d + ns * ds
        exit_proj = d * d
        top_bridge = d * d + sync_anchor
        burrow_attn = 2 * d * d + hd + 2 * d
        moe_active = self.top_k * 3 * d * self.d_expert + self.n_routed_experts * (2 * d)
        ctrl = h * (2 * d) + (ns * 4) * h + (ns * 4) + d * d
        stack_rw = 2 * ns * self.stack_depth * ds  # pointer read + chamber write
        step_active = top_bridge + burrow_attn + moe_active + ctrl + stack_rw

        active_non_emb = prelude + self.r_sync * sync_blk + latch + seed + c * step_active + exit_proj + coda
        n_attn_blocks = 1 + self.r_sync + c
        attn_flops = 6.0 * n_attn_blocks * seq_len * d
        lm_head_flops = 6.0 * self.vocab_size * d
        return float(6.0 * active_non_emb + attn_flops + lm_head_flops)


@dataclass(frozen=True)
class Nautilus24TrainConfig(Mantis50ContinuationConfig):
    model: Nautilus24ModelConfig = field(default_factory=Nautilus24ModelConfig)
    runs_dir: str = "runs/nautilus24"
    zero_center_balance_bias: bool = True

    @classmethod
    def resume(cls, path, name, *, cooldown_ste_ops: bool | None = None):
        cfg = cls._resume(path, name, NAUTILUS24_ARCH, Nautilus24ModelConfig)
        if cooldown_ste_ops is not None:
            cfg = replace(cfg, model=replace(cfg.model, cooldown_ste_ops=bool(cooldown_ste_ops)))
        return cfg

    def restore_checkpoint(self, state, model, opt, loader, schedule, device):
        saved_cd_ste = bool(state["train_config"]["model"].get("cooldown_ste_ops", False))
        if self.model.cooldown_ste_ops != saved_cd_ste:
            if state.get("curriculum_state", {}).get("cooldown", False) or bool(
                state["model_state_dict"]["stacks.ste_ops_active"].item()
            ):
                raise ValueError(
                    "Cannot override cooldown_ste_ops on a checkpoint that already entered cooldown/STE"
                )
            if (
                self.resume_from
                and Path(self.resume_from).resolve().parent
                == (Path(self.runs_dir) / self.run_name).resolve()
            ):
                raise ValueError(
                    "Use a fresh --run-name when branching with a different cooldown_ste_ops setting"
                )
            prefix = replace(self, model=replace(self.model, cooldown_ste_ops=saved_cd_ste))
            flags, ema = super(Nautilus24TrainConfig, prefix).restore_checkpoint(
                state, model, opt, loader, schedule, device
            )
            model.cfg = self.model
            model.set_ste_ops(bool(self.model.ste_ops))
            return flags, ema
        return super().restore_checkpoint(state, model, opt, loader, schedule, device)
