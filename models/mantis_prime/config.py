"""Prime defaults and capacity controls on the shared Mantis-50M recipe."""

from dataclasses import dataclass, field, replace
from functools import cached_property
from math import ceil
from typing import ClassVar

from models.mantis50.data import HORIZONS
from models.mantis50.model import Mantis50ModelConfig
from models.mantis50.training import Mantis50TrainConfig

PRIME_ARCH = "mantis_prime"
MANTIS_PRIME_EXACT_PARAMS = 50_068_592


@dataclass
class MantisPrimeModelConfig(Mantis50ModelConfig):
    tie_sync: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.top_k not in (2, 4) or self.top_k > self.n_routed_experts:
            raise ValueError("Prime requires two or four distinct routed experts")
        if self.n_shared_experts != 1 or self.compare_context_only:
            raise ValueError("Prime requires one shared expert and signed comparison")

    @property
    def arch(self):
        return PRIME_ARCH

    @property
    def sync_blocks(self):
        # The tied control still executes four passes with separate KV banks.
        return 1 if self.tie_sync else self.r_sync


@dataclass(frozen=True)
class MantisPrimeTrainConfig(Mantis50TrainConfig):
    horizons: ClassVar[dict[str, int]] = {**HORIZONS, "continue_1b": 1_000_000_000}
    model: MantisPrimeModelConfig = field(default_factory=MantisPrimeModelConfig)
    runs_dir: str = "runs/mantis_prime"

    def __post_init__(self):
        super().__post_init__()
        if self.stage == "continue_1b" and not self.resume_from:
            raise ValueError("The 1B continuation requires a checkpoint")

    @classmethod
    def resume(cls, path, name):
        return cls._resume(path, name, PRIME_ARCH, MantisPrimeModelConfig)

    @classmethod
    def continue_from_pilot(cls, path, name):
        pilot = cls.resume(path, name)
        if pilot.stage != "pilot":
            raise ValueError("Expected a completed Prime pilot")
        return replace(pilot, stage="continue_1b", ckpt_every=1000)

    @cached_property
    def _pilot(self):
        if self.stage == "continue_1b":
            return replace(self, stage="pilot")
        return None

    @property
    def _pilot_end(self):
        return ceil(self._pilot.total_tokens / self.batch_tokens) * self.batch_tokens

    # Keep the original batch ramp and split switches. Replaying the prefix
    # must reproduce every physical pool cursor and fractional row quota.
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
        if self._pilot and seen < self.warmup_tokens:
            if seen < self._pilot_end:
                return self._pilot.learning_rates(seen)
            # Restart at the last rate actually used, then rise to the original peaks.
            adam, muon = self._pilot.learning_rates(self._pilot_end - self.batch_tokens)
            frac = (seen - self._pilot_end) / (self.warmup_tokens - self._pilot_end)
            return adam + frac * (self.peak_lr - adam), muon + frac * (
                self.muon_lr - muon
            )
        return super().learning_rates(seen)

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
        # Validate the unmodified pilot state under its own schedule. The next
        # batch selects the base mix and a new EMA starts at the 1B cooldown.
        flags, _ = self._pilot.restore_checkpoint(
            state, model, opt, loader, prefix, device
        )
        schedule.cursor = prefix.cursor
        return {**flags, "cooldown": False}, None
