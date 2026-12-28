"""Configuration and exact parameter/FLOP accounting for Mantis-Raptor-Split."""

from dataclasses import dataclass, field
from typing import Literal, get_args

from models.mantis_raptor.config import MantisRaptorModelConfig, MantisRaptorTrainConfig

RAPTOR_SPLIT_ARCH = "mantis_raptor_split"
SplitForm = Literal["gain", "bias", "key", "qk", "full"]
SPLIT_FORMS: tuple[SplitForm, ...] = get_args(SplitForm)

# Default Full Expert Split: 50,068,592 (Raptor) + 32 (Q) + 32 (K) + 4 (bias) + 32*4 (expert)
MANTIS_RAPTOR_SPLIT_EXACT_PARAMS = 50_068_788


@dataclass
class MantisRaptorSplitModelConfig(MantisRaptorModelConfig):
    split_form: SplitForm = "full"
    split_lr_mult: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        if self.split_form not in SPLIT_FORMS:
            raise ValueError(
                f"Unknown split_form={self.split_form!r}; expected one of {SPLIT_FORMS}"
            )
        if self.split_lr_mult <= 0.0:
            raise ValueError(f"split_lr_mult must be positive, got {self.split_lr_mult}")

    @property
    def arch(self):
        return RAPTOR_SPLIT_ARCH

    def split_param_count(self) -> int:
        k = self.k_lanes
        rk = self.compare_rank
        if self.split_form in ("gain", "bias"):
            return k
        if self.split_form == "key":
            return rk + k
        if self.split_form == "qk":
            return 2 * rk + k
        # Full Expert Split: Q + K + shared lane bias + per-expert 4-lane biases
        return 2 * rk + k + self.n_routed_experts * k

    def compare_param_count(self):
        return super().compare_param_count() + self.split_param_count()

    def compare_flops_per_token(self):
        k, d, rk = self.k_lanes, self.d_model, self.compare_rank
        if self.split_form in ("gain", "bias"):
            extra = k + k * d
        elif self.split_form == "key":
            extra = k * rk + k + k * d
        elif self.split_form == "qk":
            extra = 2 * k * rk + k + k * d
        else:
            extra = 2 * k * rk + self.top_k * k + self.top_k * k * d
        return super().compare_flops_per_token() + float(6 * extra)


@dataclass(frozen=True)
class MantisRaptorSplitTrainConfig(MantisRaptorTrainConfig):
    model: MantisRaptorSplitModelConfig = field(
        default_factory=MantisRaptorSplitModelConfig
    )
    runs_dir: str = "runs/mantis_raptor_split"

    @classmethod
    def resume(cls, path, name):
        return cls._resume(path, name, RAPTOR_SPLIT_ARCH, MantisRaptorSplitModelConfig)
