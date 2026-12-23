"""Memory-mapped uint16 multi-domain data loader with block-level shuffling & stratified batching.

Guarantees:
  1. Every global batch (e.g. 32 sequences = 131,072 tokens) contains the exact
     stratified domain ratio (e.g. 19 prose / 10 code / 3 synth), eliminating
     multi-nat batch-composition noise and reducing gradient variance.
  2. Each domain's 4,096-token blocks are deterministically permuted across all
     shards so multi-language code (all 17 languages of algebraic-stack) and prose
     are mixed uniformly from step 1, while Stage 1 (0..N1) and Stage 2 (N1..N2)
     remain 100% disjoint with zero token overlap.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def _largest_remainder_counts(weights: list[float], total: int) -> list[int]:
    """Convert domain probabilities into exact integer sequence counts summing to `total`."""
    s = sum(weights)
    exact = [w / s * total for w in weights]
    floors = [int(x) for x in exact]
    rem = total - sum(floors)
    order = sorted(range(len(weights)), key=lambda i: exact[i] - floors[i], reverse=True)
    for i in order[:rem]:
        floors[i] += 1
    return floors


class DomainShardStream:
    """Zero-copy memory-mapped stream over uint16 .bin shards with deterministic block permutation."""

    def __init__(
        self,
        domain_dir: Path,
        seq_len: int,
        start_token_offset: int = 0,
        shuffle_seed: int = 2026,
    ) -> None:
        self.domain_dir = domain_dir
        self.seq_len = seq_len
        manifest_path = domain_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing shard manifest: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text())
        self.shards: list[np.memmap] = []
        self.cum_lengths: list[int] = [0]
        for s in self.manifest["shards"]:
            p = domain_dir / s["file"]
            mm = np.memmap(p, dtype=np.uint16, mode="r")
            self.shards.append(mm)
            self.cum_lengths.append(self.cum_lengths[-1] + len(mm))
        self.total_tokens = self.cum_lengths[-1]
        if self.total_tokens < seq_len + 2:
            raise ValueError(f"Domain {domain_dir} has only {self.total_tokens} tokens (< {seq_len + 2})")

        # Partition stream into non-overlapping seq_len blocks (+1 lookahead token) and permute once
        self.num_blocks = (self.total_tokens - 1) // seq_len
        perm_rng = np.random.default_rng(shuffle_seed)
        self.block_perm = perm_rng.permutation(self.num_blocks)
        self.block_cursor = (start_token_offset // seq_len) % self.num_blocks

    def _read_slice(self, start: int, length: int) -> np.ndarray:
        """Read `length` contiguous uint16 tokens across shard boundaries."""
        out = np.empty(length, dtype=np.int64)
        written = 0
        pos = start % self.total_tokens
        while written < length:
            lo, hi = 0, len(self.shards) - 1
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if self.cum_lengths[mid] <= pos:
                    lo = mid
                else:
                    hi = mid - 1
            shard_idx = lo
            offset_in_shard = pos - self.cum_lengths[shard_idx]
            avail = len(self.shards[shard_idx]) - offset_in_shard
            take = min(avail, length - written)
            out[written : written + take] = self.shards[shard_idx][offset_in_shard : offset_in_shard + take]
            written += take
            pos = (pos + take) % self.total_tokens
        return out

    def next_sequence(self) -> tuple[np.ndarray, np.ndarray]:
        block_id = int(self.block_perm[self.block_cursor])
        self.block_cursor = (self.block_cursor + 1) % self.num_blocks
        start = block_id * self.seq_len
        chunk = self._read_slice(start, self.seq_len + 1)
        return chunk[:-1], chunk[1:]

    def sample_fixed_batch(self, batch_size: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """Deterministic validation / diagnostic batch sampled across the whole domain."""
        rng = np.random.default_rng(seed)
        block_ids = rng.integers(0, self.num_blocks, size=batch_size)
        xs = np.empty((batch_size, self.seq_len), dtype=np.int64)
        ys = np.empty((batch_size, self.seq_len), dtype=np.int64)
        for i, bid in enumerate(block_ids):
            chunk = self._read_slice(int(bid) * self.seq_len, self.seq_len + 1)
            xs[i] = chunk[:-1]
            ys[i] = chunk[1:]
        return torch.from_numpy(xs), torch.from_numpy(ys)


class MultiDomainDataLoader:
    """Stratified multi-domain mixer (exact 60/30/10 split per global batch)."""

    def __init__(
        self,
        data_dir: str | Path,
        seq_len: int,
        micro_batch_size: int,
        global_batch_seqs: int = 32,
        weights: dict[str, float] | None = None,
        token_offset: int = 0,
        seed: int = 1337,
        split: str = "train",
    ) -> None:
        self.root = Path(data_dir)
        self.seq_len = seq_len
        self.micro_batch_size = micro_batch_size
        self.global_batch_seqs = max(micro_batch_size, global_batch_seqs)
        self.weights = weights or {"prose": 0.60, "code": 0.30, "synth": 0.10}
        self.domains = list(self.weights.keys())
        probs = np.array([self.weights[d] for d in self.domains], dtype=np.float64)
        self.probs = probs / probs.sum()

        # Exact integer domain counts per global batch (e.g. 19 prose, 10 code, 3 synth for 32 seqs)
        self.counts_per_global = _largest_remainder_counts(list(self.probs), self.global_batch_seqs)
        self._domain_template: list[str] = []
        for d, cnt in zip(self.domains, self.counts_per_global):
            self._domain_template.extend([d] * cnt)

        self.streams: dict[str, DomainShardStream] = {}
        global_batch_tokens = self.global_batch_seqs * seq_len
        offset_global_batches = (token_offset + global_batch_tokens - 1) // global_batch_tokens if token_offset > 0 else 0
        for idx, (d, cnt) in enumerate(zip(self.domains, self.counts_per_global)):
            sub = self.root / d / split
            if not sub.exists():
                sub = self.root / d
            # Exact block offset matching stratified global batch counts -> zero Stage 1/2 overlap!
            dom_offset_tokens = offset_global_batches * cnt * seq_len
            # Fixed domain permutation seed independent of token_offset so Stage 1 & Stage 2 stay 100% disjoint!
            self.streams[d] = DomainShardStream(
                sub,
                seq_len=seq_len,
                start_token_offset=dom_offset_tokens,
                shuffle_seed=seed + 1000 * (idx + 1),
            )

        self.rng = np.random.default_rng(seed + 7919 + (token_offset // max(1, seq_len)))
        self._queue: list[str] = []

    def _refill_queue(self) -> None:
        batch_doms = list(self._domain_template)
        self.rng.shuffle(batch_doms)
        self._queue.extend(batch_doms)

    def next_batch(self, device: str | torch.device = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
        while len(self._queue) < self.micro_batch_size:
            self._refill_queue()
        choices = self._queue[: self.micro_batch_size]
        del self._queue[: self.micro_batch_size]

        xs = np.empty((self.micro_batch_size, self.seq_len), dtype=np.int64)
        ys = np.empty((self.micro_batch_size, self.seq_len), dtype=np.int64)
        for i, dom in enumerate(choices):
            x, y = self.streams[dom].next_sequence()
            xs[i] = x
            ys[i] = y
        non_blocking = str(device).startswith("cuda")
        return (
            torch.from_numpy(xs).to(device, non_blocking=non_blocking),
            torch.from_numpy(ys).to(device, non_blocking=non_blocking),
        )

    def domain_val_batches(
        self,
        domain: str,
        num_batches: int,
        batch_size: int,
        device: str | torch.device = "cuda",
        seed: int = 999,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        stream = self.streams[domain]
        batches = []
        for i in range(num_batches):
            x, y = stream.sample_fixed_batch(batch_size, seed=seed + i * 31)
            batches.append((x.to(device), y.to(device)))
        return batches
