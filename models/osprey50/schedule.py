"""Deterministic multi-length training schedules for Osprey-50M (`pilot_8k`, `scratch_32k`, `adapt_32k`).

Run as a module to print a full schedule audit:
  python -m models.osprey50.schedule --recipe pilot_8k
  python -m models.osprey50.schedule --recipe scratch_32k
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from typing import Any

from models.osprey50.config import OspreyStageSpec

PILOT_MIX: dict[str, float] = {"work": 0.60, "direct": 0.20, "replay": 0.20}
SCRATCH_2K_MIX: dict[str, float] = {"replay": 0.80, "work": 0.15, "direct": 0.05}
LONG_CYCLE_PROBS: dict[int, float] = {6: 0.20, 9: 0.30, 12: 0.50}


@dataclass(frozen=True)
class OspreyRecipeSpec:
    """Complete optimization and multi-length curriculum specification for one Osprey-50M recipe."""

    name: str
    description: str
    stages: tuple[OspreyStageSpec, ...]
    peak_lr: float
    muon_lr: float
    min_lr_ratio: float
    warmup_updates: int
    hold_end_update: int
    core_lr_mult: float = 0.7
    weight_decay: float = 0.1
    muon_weight_decay: float = 0.05
    grad_clip: float = 1.0
    ema_decay: float = 0.995
    load_balance_eta: float = 1e-3
    zero_center_balance_bias: bool = True
    z_loss_coeff: float = 1e-4
    requires_donor: bool = False

    def __post_init__(self) -> None:
        if not self.stages:
            raise ValueError("Recipe must define at least one stage")
        if not (0 <= self.warmup_updates <= self.hold_end_update <= self.total_updates):
            raise ValueError(
                f"Invalid LR boundaries in {self.name}: warmup={self.warmup_updates}, "
                f"hold_end={self.hold_end_update}, total={self.total_updates}"
            )

    @property
    def total_updates(self) -> int:
        return sum(s.updates for s in self.stages)

    @property
    def total_scheduled_positions(self) -> int:
        return sum(s.scheduled_positions for s in self.stages)

    @property
    def lengths(self) -> tuple[int, ...]:
        return tuple(dict.fromkeys(s.seq_len for s in self.stages))

    def stage_boundaries(self) -> list[tuple[int, int, OspreyStageSpec]]:
        """Return 0-indexed `[start_step, end_step)` intervals for every stage."""
        out: list[tuple[int, int, OspreyStageSpec]] = []
        cursor = 0
        for st in self.stages:
            out.append((cursor, cursor + st.updates, st))
            cursor += st.updates
        return out

    def stage_at_step(self, step_idx: int) -> tuple[OspreyStageSpec, int]:
        """Return `(stage, local_step_in_stage)` for 0-indexed `step_idx`."""
        cursor = 0
        for st in self.stages:
            if step_idx < cursor + st.updates:
                return st, step_idx - cursor
            cursor += st.updates
        raise IndexError(f"step_idx={step_idx} out of range [0, {self.total_updates})")

    def lr_scale_at_update(self, update_num: int) -> float:
        """1-indexed update number LR multiplier: linear warmup -> constant hold -> linear decay."""
        u = max(1, min(self.total_updates, int(update_num)))
        if self.warmup_updates > 0 and u <= self.warmup_updates:
            return float(u) / float(self.warmup_updates)
        if u <= self.hold_end_update:
            return 1.0
        decay_span = max(1, self.total_updates - self.hold_end_update)
        progress = min(1.0, max(0.0, float(u - self.hold_end_update) / float(decay_span)))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * (1.0 - progress)

    def learning_rates_at_update(self, update_num: int) -> tuple[float, float]:
        scale = self.lr_scale_at_update(update_num)
        return self.peak_lr * scale, self.muon_lr * scale

    def balance_eta_at_update(self, update_num: int) -> float:
        """Keep balance_eta constant through 90% of updates, then anneal linearly to 0."""
        u = max(0, int(update_num))
        tail_start = int(0.90 * self.total_updates)
        if u <= tail_start:
            return self.load_balance_eta
        tail_span = max(1, self.total_updates - tail_start)
        rem = max(0.0, float(self.total_updates - u) / float(tail_span))
        return self.load_balance_eta * rem

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "requires_donor": self.requires_donor,
            "total_updates": self.total_updates,
            "total_scheduled_positions": self.total_scheduled_positions,
            "peak_lr": self.peak_lr,
            "muon_lr": self.muon_lr,
            "min_lr_ratio": self.min_lr_ratio,
            "warmup_updates": self.warmup_updates,
            "hold_end_update": self.hold_end_update,
            "core_lr_mult": self.core_lr_mult,
            "ema_decay": self.ema_decay,
            "stages": [
                {
                    "name": st.name,
                    "start_update": start + 1,
                    "end_update": end,
                    "updates": st.updates,
                    "seq_len": st.seq_len,
                    "micro_batch_size": st.micro_batch_size,
                    "grad_accum": st.grad_accum,
                    "batch_positions": st.batch_positions,
                    "scheduled_positions": st.scheduled_positions,
                    "work_cap": st.work_cap,
                    "answer_cap": st.answer_cap,
                    "max_reasoning_prompt": st.max_reasoning_prompt,
                    "cycle_probs": st.cycle_probs,
                    "progressive_depth": st.progressive_depth,
                    "mix_weights": st.mix_weights,
                    "grad_checkpoint_frontend": st.grad_checkpoint_frontend,
                    "grad_checkpoint_burrow": st.grad_checkpoint_burrow,
                    "grad_checkpoint_tile": st.grad_checkpoint_tile,
                    "query_tile_size": st.query_tile_size,
                }
                for start, end, st in self.stage_boundaries()
            ],
        }


def pilot_8k_recipe() -> OspreyRecipeSpec:
    """Raptor-initialized 8K adaptation pilot (1,526 updates = 100,007,936 scheduled positions)."""
    return OspreyRecipeSpec(
        name="pilot_8k",
        description="8K adaptation pilot initialized from raw 1B Mantis-Raptor EMA (2K -> 4K -> 8K, ~100M positions)",
        stages=(
            OspreyStageSpec(
                name="2k",
                seq_len=2048,
                updates=382,
                micro_batch_size=4,
                grad_accum=8,
                work_cap=256,
                answer_cap=64,
                cycle_probs={6: 1.0},
                mix_weights=PILOT_MIX,
                grad_checkpoint_frontend=False,
                grad_checkpoint_burrow=False,
                grad_checkpoint_tile=False,
                query_tile_size=512,
            ),
            OspreyStageSpec(
                name="4k",
                seq_len=4096,
                updates=381,
                micro_batch_size=2,
                grad_accum=8,
                work_cap=512,
                answer_cap=128,
                cycle_probs={9: 1.0},
                mix_weights=PILOT_MIX,
                grad_checkpoint_frontend=False,
                grad_checkpoint_burrow=True,
                grad_checkpoint_tile=False,
                query_tile_size=1024,
            ),
            OspreyStageSpec(
                name="8k",
                seq_len=8192,
                updates=763,
                micro_batch_size=1,
                grad_accum=8,
                work_cap=512,
                answer_cap=128,
                cycle_probs=LONG_CYCLE_PROBS,
                mix_weights=PILOT_MIX,
                grad_checkpoint_frontend=True,
                grad_checkpoint_burrow=True,
                grad_checkpoint_tile=False,
                query_tile_size=1024,
            ),
        ),
        peak_lr=1e-4,
        muon_lr=7.5e-4,
        min_lr_ratio=0.1,
        warmup_updates=75,
        hold_end_update=1220,
        core_lr_mult=0.7,
        grad_clip=1.0,
        ema_decay=0.995,
        requires_donor=True,
    )


def scratch_32k_recipe() -> OspreyRecipeSpec:
    """From-scratch 1B-position LoopLong-style ladder (15,259 updates = 1,000,013,824 scheduled positions)."""
    return OspreyRecipeSpec(
        name="scratch_32k",
        description="From-scratch 1B-position length ladder (2K -> 8K -> 16K -> 32K, 1,000,013,824 positions)",
        stages=(
            OspreyStageSpec(
                name="2k",
                seq_len=2048,
                updates=10_681,
                micro_batch_size=4,
                grad_accum=8,
                work_cap=256,
                answer_cap=64,
                cycle_probs=LONG_CYCLE_PROBS,
                mix_weights=SCRATCH_2K_MIX,
                grad_checkpoint_frontend=False,
                grad_checkpoint_burrow=False,
                grad_checkpoint_tile=False,
                query_tile_size=512,
                progressive_depth=True,
            ),
            OspreyStageSpec(
                name="8k",
                seq_len=8192,
                updates=1_526,
                micro_batch_size=1,
                grad_accum=8,
                work_cap=512,
                answer_cap=128,
                cycle_probs=LONG_CYCLE_PROBS,
                mix_weights=PILOT_MIX,
                grad_checkpoint_frontend=True,
                grad_checkpoint_burrow=True,
                grad_checkpoint_tile=True,
                query_tile_size=1024,
            ),
            OspreyStageSpec(
                name="16k",
                seq_len=16384,
                updates=1_526,
                micro_batch_size=1,
                grad_accum=4,
                work_cap=2048,
                answer_cap=256,
                cycle_probs=LONG_CYCLE_PROBS,
                mix_weights=PILOT_MIX,
                grad_checkpoint_frontend=True,
                grad_checkpoint_burrow=True,
                grad_checkpoint_tile=True,
                query_tile_size=1024,
            ),
            OspreyStageSpec(
                name="32k",
                seq_len=32768,
                updates=1_526,
                micro_batch_size=1,
                grad_accum=2,
                work_cap=4096,
                answer_cap=512,
                cycle_probs=LONG_CYCLE_PROBS,
                mix_weights=PILOT_MIX,
                grad_checkpoint_frontend=True,
                grad_checkpoint_burrow=True,
                grad_checkpoint_tile=True,
                query_tile_size=512,
            ),
        ),
        peak_lr=4e-4,
        muon_lr=3e-3,
        min_lr_ratio=0.1,
        warmup_updates=458,
        hold_end_update=12_207,
        core_lr_mult=0.7,
        grad_clip=1.0,
        ema_decay=0.995,
        requires_donor=False,
    )


def adapt_32k_recipe() -> OspreyRecipeSpec:
    """Donor-adapted 32K continuation from a passing 8K Osprey pilot (8K -> 16K -> 32K, ~250M pos)."""
    return OspreyRecipeSpec(
        name="adapt_32k",
        description="Donor-adapted 32K ladder continuing from a passing 8K pilot (8K -> 16K -> 32K, ~250M positions)",
        stages=(
            OspreyStageSpec(
                name="8k",
                seq_len=8192,
                updates=763,
                micro_batch_size=1,
                grad_accum=8,
                work_cap=512,
                answer_cap=128,
                cycle_probs=LONG_CYCLE_PROBS,
                mix_weights=PILOT_MIX,
                grad_checkpoint_frontend=True,
                grad_checkpoint_burrow=True,
                grad_checkpoint_tile=False,
                query_tile_size=1024,
            ),
            OspreyStageSpec(
                name="16k",
                seq_len=16384,
                updates=1_526,
                micro_batch_size=1,
                grad_accum=4,
                work_cap=2048,
                answer_cap=256,
                cycle_probs=LONG_CYCLE_PROBS,
                mix_weights=PILOT_MIX,
                grad_checkpoint_frontend=True,
                grad_checkpoint_burrow=True,
                grad_checkpoint_tile=True,
                query_tile_size=1024,
            ),
            OspreyStageSpec(
                name="32k",
                seq_len=32768,
                updates=1_526,
                micro_batch_size=1,
                grad_accum=2,
                work_cap=4096,
                answer_cap=512,
                cycle_probs=LONG_CYCLE_PROBS,
                mix_weights=PILOT_MIX,
                grad_checkpoint_frontend=True,
                grad_checkpoint_burrow=True,
                grad_checkpoint_tile=True,
                query_tile_size=512,
            ),
        ),
        peak_lr=1e-4,
        muon_lr=7.5e-4,
        min_lr_ratio=0.1,
        warmup_updates=100,
        hold_end_update=3_052,
        core_lr_mult=0.7,
        grad_clip=1.0,
        ema_decay=0.995,
        requires_donor=True,
    )


RECIPES: dict[str, OspreyRecipeSpec] = {
    "pilot_8k": pilot_8k_recipe(),
    "scratch_32k": scratch_32k_recipe(),
    "adapt_32k": adapt_32k_recipe(),
}


def get_recipe(name: str) -> OspreyRecipeSpec:
    if name not in RECIPES:
        raise ValueError(f"Unknown Osprey recipe {name!r}; expected one of {sorted(RECIPES)}")
    return RECIPES[name]


class OspreyDepthSchedule:
    """Deterministic precomputed per-update depth sequence (one sampled depth per update)."""

    def __init__(self, recipe: OspreyRecipeSpec, *, seed: int = 1729) -> None:
        self.recipe_name = recipe.name
        self.seed = int(seed)
        self.cursor = 0
        self.depths: list[int] = []
        rng = random.Random(self.seed)

        for st in recipe.stages:
            if st.progressive_depth:
                # 0..40% C6, 40..65% 50/50 C6/C9, 65..100% stage cycle_probs (20/30/50 C6/C9/C12).
                p1 = int(st.updates * 0.40)
                p2 = int(st.updates * 0.65)
                for local in range(st.updates):
                    if local < p1:
                        self.depths.append(6)
                    elif local < p2:
                        self.depths.append(6 if rng.random() < 0.5 else 9)
                    else:
                        self.depths.append(self._draw(rng, st.cycle_probs))
            else:
                for _ in range(st.updates):
                    self.depths.append(self._draw(rng, st.cycle_probs))

    @staticmethod
    def _draw(rng: random.Random, probs: dict[int, float]) -> int:
        r = rng.random()
        acc = 0.0
        items = sorted(probs.items())
        for depth, p in items:
            acc += p
            if r <= acc:
                return int(depth)
        return int(items[-1][0])

    def __len__(self) -> int:
        return len(self.depths)

    def next_depth(self) -> int:
        if self.cursor >= len(self.depths):
            raise StopIteration("Depth schedule exhausted")
        d = self.depths[self.cursor]
        self.cursor += 1
        return d

    def state_dict(self) -> dict[str, Any]:
        return {
            "recipe_name": self.recipe_name,
            "seed": self.seed,
            "cursor": self.cursor,
            "total": len(self.depths),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state["recipe_name"] != self.recipe_name or int(state["seed"]) != self.seed:
            raise ValueError("Incompatible OspreyDepthSchedule state")
        if int(state["total"]) != len(self.depths):
            raise ValueError("Depth schedule length mismatch")
        self.cursor = int(state["cursor"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", choices=sorted(RECIPES), default="pilot_8k")
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args(argv)
    spec = get_recipe(args.recipe)
    sched = OspreyDepthSchedule(spec, seed=args.seed)
    counts: dict[int, int] = {}
    for d in sched.depths:
        counts[d] = counts.get(d, 0) + 1
    out = spec.to_audit_dict()
    out["sampled_depth_counts"] = {str(k): v for k, v in sorted(counts.items())}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
