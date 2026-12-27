"""Prime defaults and capacity controls on the shared Mantis-50M recipe."""

from dataclasses import dataclass, field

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
    model: MantisPrimeModelConfig = field(default_factory=MantisPrimeModelConfig)
    runs_dir: str = "runs/mantis_prime"

    @classmethod
    def resume(cls, path, name):
        return cls._resume(path, name, PRIME_ARCH, MantisPrimeModelConfig)
