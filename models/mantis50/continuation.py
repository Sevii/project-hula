"""Extend a completed Mantis-50M pilot without replaying any training rows."""

from dataclasses import dataclass, replace
from functools import cached_property
from math import ceil
from typing import ClassVar

from models.mantis50.data import HORIZONS
from models.mantis50.training import Mantis50TrainConfig


@dataclass(frozen=True)
class Mantis50ContinuationConfig(Mantis50TrainConfig):
    horizons: ClassVar[dict[str, int]] = {**HORIZONS, "continue_1b": 1_000_000_000}

    def __post_init__(self):
        super().__post_init__()
        if self.stage == "continue_1b" and not self.resume_from:
            raise ValueError("The 1B continuation requires a checkpoint")

    @classmethod
    def continue_from_pilot(cls, path, name):
        pilot = cls.resume(path, name)
        if pilot.stage != "pilot":
            raise ValueError("Expected a completed pilot")
        return replace(pilot, stage="continue_1b", ckpt_every=1000)

    @cached_property
    def _pilot(self):
        return replace(self, stage="pilot") if self.stage == "continue_1b" else None

    @property
    def _pilot_end(self):
        return ceil(self._pilot.total_tokens / self.batch_tokens) * self.batch_tokens

    # The budget planner replays the full history, including the original
    # batch ramp, easy split switch and the pilot's cooldown mixture.
    @property
    def easy_split_end_tokens(self):
        if self._pilot:
            return self._pilot.easy_split_end_tokens
        return super().easy_split_end_tokens

    @property
    def batch_ramp_tokens(self):
        if self._pilot:
            return self._pilot.batch_ramp_tokens
        return super().batch_ramp_tokens

    def domain_weights_at(self, seen):
        if self._pilot and seen < self._pilot_end:
            return self._pilot.domain_weights_at(seen)
        return super().domain_weights_at(seen)

    def build_depth_schedule(self):
        schedule = super().build_depth_schedule()
        if self._pilot:
            prefix = self._pilot.build_depth_schedule()
            schedule.depths[: len(prefix)] = prefix.depths
        return schedule

    @property
    def warmup_tokens(self):
        if self._pilot:
            return self._pilot_end + (self.total_tokens - self._pilot_end) * 3 // 100
        return super().warmup_tokens

    def learning_rates(self, seen):
        if not self._pilot or seen >= self.warmup_tokens:
            return super().learning_rates(seen)
        if seen < self._pilot_end:
            return self._pilot.learning_rates(seen)
        adam, muon = self._pilot.learning_rates(self._pilot_end - self.batch_tokens)
        frac = (seen - self._pilot_end) / (self.warmup_tokens - self._pilot_end)
        return adam + frac * (self.peak_lr - adam), muon + frac * (self.muon_lr - muon)

    def restore_checkpoint(self, state, model, opt, loader, schedule, device):
        if not self._pilot or state["train_config"]["stage"] != "pilot":
            return super().restore_checkpoint(
                state, model, opt, loader, schedule, device
            )

        prefix = self._pilot.build_depth_schedule()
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
