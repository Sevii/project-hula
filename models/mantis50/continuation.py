"""Extend a completed Mantis-50M pilot without replaying any training rows."""

from dataclasses import dataclass, replace
from functools import cached_property
from math import ceil
from typing import ClassVar

from models.mantis50.data import HORIZONS
from models.mantis50.training import Mantis50TrainConfig


@dataclass(frozen=True)
class Mantis50ContinuationConfig(Mantis50TrainConfig):
    horizons: ClassVar[dict[str, int]] = {
        **HORIZONS,
        "continue_1b": 1_000_000_000,
        "continue_2b": 2_000_000_000,
    }
    pre_growth_branch: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.stage in ("continue_1b", "continue_2b") and not self.resume_from:
            raise ValueError(f"The {self.stage} continuation requires a checkpoint")

    @classmethod
    def continue_from_pilot(cls, path, name):
        pilot = cls.resume(path, name)
        if pilot.stage != "pilot":
            raise ValueError("Expected a completed pilot")
        return replace(pilot, stage="continue_1b", ckpt_every=1000, pre_growth_branch=False)

    @classmethod
    def continue_from_pre_growth(cls, path, name, *, target_stage: str = "continue_1b"):
        """Branch a 1B or 2B continuation from a pilot's pre-growth stable checkpoint (no cooldown shock)."""
        if target_stage not in ("continue_1b", "full"):
            raise ValueError(f"Unsupported target_stage={target_stage!r}")
        pilot = cls.resume(path, name)
        if pilot.stage != "pilot":
            raise ValueError("Pre-growth continuation requires a pilot checkpoint")
        return replace(
            pilot,
            stage=target_stage,
            ckpt_every=1000 if target_stage == "continue_1b" else 2000,
            pre_growth_branch=True,
        )

    @classmethod
    def continue_from_1b_stable(cls, path, name):
        """Branch a 2B continuation from a fresh 1B run's 800M ckpt_stable.pt (zero cooldown shock, zero repeats)."""
        from models.mantis50 import training as m50_training

        base = cls.resume(path, name)
        if base.stage != "1b":
            raise ValueError(
                "Extending to 2B from ckpt_stable.pt requires a fresh stage='1b' checkpoint "
                "(pilot-continued 1B runs exceed single-pass v3 capacity at 2B)"
            )
        state = m50_training.load_checkpoint(path, arch=base.model.arch)
        prefix = base.build_depth_schedule()
        if "step" in state and state["step"] != prefix.cooldown_step:
            raise ValueError(
                f"1B->2B branch requires 800M ckpt_stable.pt at step {prefix.cooldown_step}, got {state['step']}"
            )
        return replace(base, stage="continue_2b", ckpt_every=2000, pre_growth_branch=False)

    @cached_property
    def _pilot(self):
        if self.stage == "continue_1b" or self.pre_growth_branch:
            return replace(self, stage="pilot", pre_growth_branch=False)
        return None

    @cached_property
    def _base_1b(self):
        if self.stage == "continue_2b":
            return replace(self, stage="1b", pre_growth_branch=False)
        return None

    @property
    def _pilot_end(self):
        return ceil(self._pilot.total_tokens / self.batch_tokens) * self.batch_tokens

    # The budget planner replays the full history, including the original
    # batch ramp, easy split switch and (for pilot continuation) cooldown mixture.
    @property
    def easy_split_end_tokens(self):
        if self._pilot:
            return self._pilot.easy_split_end_tokens
        if self._base_1b:
            return self._base_1b.easy_split_end_tokens
        return super().easy_split_end_tokens

    @property
    def batch_ramp_tokens(self):
        if self._pilot:
            return self._pilot.batch_ramp_tokens
        if self._base_1b:
            return self._base_1b.batch_ramp_tokens
        return super().batch_ramp_tokens

    def domain_weights_at(self, seen):
        if self._pilot and not self.pre_growth_branch and seen < self._pilot_end:
            return self._pilot.domain_weights_at(seen)
        return super().domain_weights_at(seen)

    def build_depth_schedule(self):
        schedule = super().build_depth_schedule()
        if self._pilot and not self.pre_growth_branch:
            prefix = self._pilot.build_depth_schedule()
            schedule.depths[: len(prefix)] = prefix.depths
        elif self._base_1b:
            prefix = self._base_1b.build_depth_schedule()
            schedule.depths[: prefix.cooldown_step] = prefix.depths[: prefix.cooldown_step]
        return schedule

    @property
    def warmup_tokens(self):
        if self._pilot and not self.pre_growth_branch:
            return self._pilot_end + (self.total_tokens - self._pilot_end) * 3 // 100
        if self._pilot and self.pre_growth_branch:
            return self._pilot.warmup_tokens
        if self._base_1b:
            return self._base_1b.warmup_tokens
        return super().warmup_tokens

    def learning_rates(self, seen):
        if self._base_1b or self.pre_growth_branch or not self._pilot or seen >= self.warmup_tokens:
            return super().learning_rates(seen)
        if seen < self._pilot_end:
            return self._pilot.learning_rates(seen)
        adam, muon = self._pilot.learning_rates(self._pilot_end - self.batch_tokens)
        frac = (seen - self._pilot_end) / (self.warmup_tokens - self._pilot_end)
        return adam + frac * (self.peak_lr - adam), muon + frac * (self.muon_lr - muon)

    def restore_checkpoint(self, state, model, opt, loader, schedule, device):
        if self._base_1b and state["train_config"]["stage"] == "1b":
            prefix = self._base_1b.build_depth_schedule()
            if state["step"] != prefix.cooldown_step:
                raise ValueError(
                    f"1B->2B branch requires 800M ckpt_stable.pt at step {prefix.cooldown_step}, got {state['step']}"
                )
            flags, _ = self._base_1b.restore_checkpoint(
                state, model, opt, loader, prefix, device
            )
            schedule.cursor = prefix.cursor
            return {**flags, "cooldown": False}, None

        if not self._pilot or state["train_config"]["stage"] != "pilot":
            return super().restore_checkpoint(
                state, model, opt, loader, schedule, device
            )

        prefix = self._pilot.build_depth_schedule()
        if self.pre_growth_branch:
            if state["step"] != prefix.pre_growth_step:
                raise ValueError(
                    f"Pre-growth branch requires step {prefix.pre_growth_step}, got {state['step']}"
                )
            flags, _ = self._pilot.restore_checkpoint(
                state, model, opt, loader, prefix, device
            )
            schedule.cursor = prefix.cursor
            return {**flags, "cooldown": False}, None

        if state["step"] != len(prefix) or state["tokens_seen"] != self._pilot_end:
            raise ValueError(
                "Continuation requires the completed pilot's raw checkpoint"
            )
        # Validate and restore the complete pilot before moving its cursor.
        # The continuation starts a fresh EMA at its own cooldown boundary.
        flags, _ = self._pilot.restore_checkpoint(
            state, model, opt, loader, prefix, device
        )
        schedule.cursor = prefix.cursor
        return {**flags, "cooldown": False}, None
