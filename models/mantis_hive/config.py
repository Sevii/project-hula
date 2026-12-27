"""Model dimensions and cost accounting for Mantis-Hive."""

from dataclasses import dataclass, field

from models.mantis50.continuation import Mantis50ContinuationConfig
from models.mantis50.model import Mantis50ModelConfig

HIVE_ARCH = "mantis_hive"
MANTIS_HIVE_EXACT_PARAMS = 50_331_312
SNAPSHOT_CYCLE = 3
MEMORY_MODES = ("hive", "original", "self", "sync")


@dataclass
class MantisHiveModelConfig(Mantis50ModelConfig):
    memory_mode: str = "hive"

    def __post_init__(self):
        super().__post_init__()
        if self.memory_mode not in MEMORY_MODES:
            raise ValueError(f"Invalid Hive memory mode {self.memory_mode!r}")

    @property
    def arch(self):
        return HIVE_ARCH

    def latch_parameters(self):
        return self.d_model * (1 + 2 * self.kv_dim) + self.head_dim

    def expected_param_count(self):
        return super().expected_param_count() + self.latch_parameters()

    def training_flops_per_token(self, seq_len, cycles=None):
        c = self.default_eval_cycles if cycles is None else cycles
        extra = 6 * self.latch_parameters() if c >= SNAPSHOT_CYCLE else 0
        return super().training_flops_per_token(seq_len, c) + extra


@dataclass(frozen=True)
class MantisHiveTrainConfig(Mantis50ContinuationConfig):
    model: MantisHiveModelConfig = field(default_factory=MantisHiveModelConfig)
    runs_dir: str = "runs/mantis_hive"

    @classmethod
    def resume(cls, path, name):
        return cls._resume(path, name, HIVE_ARCH, MantisHiveModelConfig)
