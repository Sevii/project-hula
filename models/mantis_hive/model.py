"""Dual causal memory for Mantis-Hive."""

import torch
from torch import nn

from models.mantis50.model import Mantis50Transformer
from models.mantis_hive.config import HIVE_ARCH, SNAPSHOT_CYCLE, MantisHiveModelConfig
from models.trapdoor24.model import Trapdoor24KVCache, TrapdoorMemoryLatch
from shared.kernels.registry import KernelConfig


class MantisHiveKVCache(Trapdoor24KVCache):
    """One committed prefix for Prelude, four Sync blocks and both memories."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.snapshot_bank_idx = self.n_banks
        self.n_banks += 1
        self.k_banks.append(torch.empty_like(self.k_banks[0]))
        self.v_banks.append(torch.empty_like(self.v_banks[0]))
        self.bank_lengths = [0] * self.n_banks

    @property
    def seq_len(self):
        return self._length

    @seq_len.setter
    def seq_len(self, length):
        # The base constructor sets length zero before allocating any banks.
        if hasattr(self, "bank_lengths"):
            if not 0 <= length <= min(self.bank_lengths):
                raise ValueError("Cannot advance past an incomplete Hive prefix")
            self.bank_lengths[:] = [length] * self.n_banks
        self._length = length

    def update(self, bank_idx, k, v, start_pos):
        if start_pos != self.seq_len:
            raise ValueError("Hive banks must append at the same committed offset")
        kv = super().update(bank_idx, k, v, start_pos)
        self.bank_lengths[bank_idx] = start_pos + k.size(2)
        return kv


class MantisHiveTransformer(Mantis50Transformer):
    ARCH = HIVE_ARCH
    prefix_cycles = SNAPSHOT_CYCLE

    def __init__(self, cfg: MantisHiveModelConfig, kernels: KernelConfig | None = None):
        super().__init__(cfg, kernels)
        self.base.snapshot_latch = TrapdoorMemoryLatch(self.base.cfg)
        for proj in (self.base.snapshot_latch.wk, self.base.snapshot_latch.wv):
            nn.init.normal_(proj.weight, std=cfg.init_std)

    def make_cache(
        self,
        batch_size=1,
        max_seq_len=None,
        dtype=torch.bfloat16,
        device="cuda",
        **kwargs,
    ):
        return MantisHiveKVCache(self.base.cfg, batch_size, max_seq_len, dtype, device)

    def _validate_cache(self, cache, b, cycles):
        if not isinstance(cache, MantisHiveKVCache) or cache.batch_size != b:
            raise ValueError("Hive requires a matching seven-bank cache")
        if cycles < self.prefix_cycles:
            raise ValueError("Cached Hive writes require at least three cycles")
        if any(length != cache.seq_len for length in cache.bank_lengths):
            raise ValueError("Incomplete Hive prefix. Rewind all banks before reuse")

    def _publish_snapshot(self, lanes, h_sync, cos, sin, backend, cache, start_pos):
        state = h_sync if self.cfg.memory_mode == "sync" else self._pool_lanes(lanes)
        k, v = self.base.snapshot_latch(state, cos, sin, rmsnorm_backend=backend)
        if cache is not None:
            k, v = cache.update(cache.snapshot_bank_idx, k, v, start_pos)
            cache.seq_len = start_pos + lanes.size(1)
        if self.cfg.memory_mode == "self":
            return k[:, :, start_pos:], v[:, :, start_pos:]
        return k, v

    def _cycle_memory(self, cycle, original, snapshot):
        if snapshot is None or cycle % 2 or self.cfg.memory_mode == "original":
            return original[0], original[1], False
        return snapshot[0], snapshot[1], self.cfg.memory_mode == "self"
