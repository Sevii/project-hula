"""Shared four-block Sync front end and single-memory control for Mantis-50M."""

from dataclasses import dataclass

from torch import nn

from models.mantis_turbo.config import MantisTurboModelConfig
from models.mantis_turbo.model import MantisTurboTransformer
from models.trapdoor24.model import DensePartialRoPEBlock
from shared.blocks import CompiledFlexAttention
from shared.kernels.registry import KernelConfig


@dataclass
class Mantis50ModelConfig(MantisTurboModelConfig):
    d_ff_prelude: int = 1536
    d_ff_sync: int = 1536
    d_ff_coda: int = 1792
    n_routed_experts: int = 64
    default_eval_cycles: int = 9

    def __post_init__(self):
        super().__post_init__()
        if self.r_sync != 4:
            raise ValueError("Mantis-50M requires four Sync passes")

    @property
    def arch(self):
        return "mantis50"

    @property
    def mode(self):
        return self.arch

    @property
    def sync_blocks(self):
        return self.r_sync

    def expected_param_count(self):
        d = self.d_model
        attention = 2 * d * (d + self.kv_dim) + 2 * self.head_dim
        sync = attention + 3 * d * self.d_ff_sync + 2 * d
        return super().expected_param_count() + (self.sync_blocks - 1) * sync


class Mantis50Transformer(MantisTurboTransformer):
    ARCH = "mantis50"

    def __init__(self, cfg: Mantis50ModelConfig, kernels: KernelConfig | None = None):
        super().__init__(cfg, kernels)
        # Keep the sync_core namespace for the core Muon learning-rate multiplier.
        blocks = nn.ModuleList([self.base.sync_core])
        for _ in range(1, cfg.sync_blocks):
            block = DensePartialRoPEBlock(self.base.cfg, cfg.d_ff_sync)
            self.base._init_dense_blk(block)
            blocks.append(block)
        self.base.sync_core = blocks

    def _document_mask(self, doc_ids):
        return CompiledFlexAttention(super()._document_mask(doc_ids))

    def _sync_block(self, index):
        return self.base.sync_core[0 if self.cfg.sync_blocks == 1 else index]
