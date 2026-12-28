"""Configuration and exact parameter accounting for Mantis-Raptor-Memory."""

from dataclasses import dataclass, field

from models.mantis_raptor.config import MantisRaptorModelConfig, MantisRaptorTrainConfig

RAPTOR_MEMORY_ARCH = "mantis_raptor_memory"

# Raptor (50,068,592) + 4*512*64 (131,072) + QK-RMSNorm (32) + null keys (64)
# + smooth recency (8) + 3 cycle gates (3) = 50,199,771
MANTIS_RAPTOR_MEMORY_EXACT_PARAMS = 50_199_771


@dataclass
class MantisRaptorMemoryModelConfig(MantisRaptorModelConfig):
    memory_max_events: int = 64
    memory_n_heads: int = 4
    memory_head_dim: int = 16
    memory_read_cycles: tuple[int, ...] = (2, 5, 8)
    memory_zero_content_recency: bool = False

    def __post_init__(self):
        super().__post_init__()
        if isinstance(self.memory_read_cycles, list):
            self.memory_read_cycles = tuple(int(c) for c in self.memory_read_cycles)
        if self.memory_max_events < 1:
            raise ValueError("memory_max_events must be >= 1")
        if self.memory_n_heads != 4:
            raise ValueError(
                f"Raptor-Memory uses four typed retrieval heads, got {self.memory_n_heads}"
            )
        if self.memory_head_dim < 1:
            raise ValueError("memory_head_dim must be >= 1")
        if not self.memory_read_cycles or any(c < 1 for c in self.memory_read_cycles):
            raise ValueError("memory_read_cycles must contain positive cycle numbers")
        if len(set(self.memory_read_cycles)) != len(self.memory_read_cycles):
            raise ValueError("memory_read_cycles must not contain duplicates")

    @property
    def arch(self):
        return RAPTOR_MEMORY_ARCH

    @property
    def memory_dim(self) -> int:
        return self.memory_n_heads * self.memory_head_dim

    def memory_param_count(self) -> int:
        proj = 4 * self.d_model * self.memory_dim
        qk_norm = 2 * self.memory_head_dim
        null_keys = self.memory_n_heads * self.memory_head_dim
        recency = 2 * self.memory_n_heads
        gates = len(self.memory_read_cycles)
        return proj + qk_norm + null_keys + recency + gates

    def expected_param_count(self):
        return super().expected_param_count() + self.memory_param_count()


@dataclass(frozen=True)
class MantisRaptorMemoryTrainConfig(MantisRaptorTrainConfig):
    model: MantisRaptorMemoryModelConfig = field(
        default_factory=MantisRaptorMemoryModelConfig
    )
    runs_dir: str = "runs/mantis_raptor_memory"

    @classmethod
    def resume(cls, path, name):
        return cls._resume(
            path, name, RAPTOR_MEMORY_ARCH, MantisRaptorMemoryModelConfig
        )
