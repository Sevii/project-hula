"""Memory-mapped uint16 multi-domain data loader with block-level shuffling, binpack role masks,
counterfactual twin-pair batching, dynamic curriculum schedules, and deterministic full-state resume.

Guarantees:
  1. Legacy `stream` shards and `next_batch()` remain 100% backward-compatible with Loop30,
     ProbeLoop-50M, Gecko-50M, and Shrew-16M.
  2. `binpack` shards pack whole documents at stride `seq_len + 1` with optional uint8 4-role
     sidecars (0=pad, 1=prompt, 2=answer_body, 3=trailing_eos) and zero split puzzles.
  3. `PairedDomainShardStream` keeps counterfactual Twin A and Twin B in adjacent rows of the
     exact same microbatch (never in the same sequence context).
  4. `next_step_batch()` computes exact global-step weight normalization across all accumulated
     microbatches and masks `<|eos|> -> next_doc` transitions on binpack domains.
"""

from __future__ import annotations

import difflib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROLE_PAD = 0
ROLE_PROMPT = 1
ROLE_ANSWER = 2
ROLE_EOS = 3


@dataclass(frozen=True)
class RoleWeights:
    """Per-role training loss multipliers (ROLE_PAD is always weighted 0.0)."""

    w_prompt: float = 1.0
    w_answer: float = 1.0
    w_eos: float = 1.0


DEFAULT_UNIFORM_WEIGHTS = RoleWeights(w_prompt=1.0, w_answer=1.0, w_eos=1.0)
TRAPDOOR_REASONING_WEIGHTS = RoleWeights(w_prompt=0.25, w_answer=6.0, w_eos=1.0)


@dataclass
class Microbatch:
    """One microbatch with token-level loss weights, target-aligned roles, and optional input-aligned edit mask."""

    input_ids: torch.Tensor
    targets: torch.Tensor
    token_weights: torch.Tensor
    roles: torch.Tensor
    domains: list[str]
    valid_mask: torch.Tensor
    edit_mask: torch.Tensor | None = None


def diff_token_sequences(
    seq_a: Sequence[int],
    seq_b: Sequence[int],
) -> tuple[list[int], list[int]]:
    """Return sorted indices of unmatched tokens in `(seq_a, seq_b)` via prefix/suffix trim + exact LCS."""
    na, nb = len(seq_a), len(seq_b)
    prefix = 0
    while prefix < na and prefix < nb and seq_a[prefix] == seq_b[prefix]:
        prefix += 1
    suffix = 0
    while suffix < na - prefix and suffix < nb - prefix and seq_a[na - 1 - suffix] == seq_b[nb - 1 - suffix]:
        suffix += 1

    mid_a = seq_a[prefix : na - suffix]
    mid_b = seq_b[prefix : nb - suffix]
    ma, mb = len(mid_a), len(mid_b)
    if ma == 0 and mb == 0:
        return [], []
    if ma == 0:
        return [], [prefix + j for j in range(mb)]
    if mb == 0:
        return [prefix + i for i in range(ma)], []

    matched_a = [False] * ma
    matched_b = [False] * mb
    if ma * mb <= 250_000:
        cols = mb + 1
        dp = [0] * ((ma + 1) * cols)
        for i in range(ma - 1, -1, -1):
            row_cur = i * cols
            row_nxt = (i + 1) * cols
            ta = mid_a[i]
            for j in range(mb - 1, -1, -1):
                if ta == mid_b[j]:
                    dp[row_cur + j] = dp[row_nxt + j + 1] + 1
                else:
                    down = dp[row_nxt + j]
                    right = dp[row_cur + j + 1]
                    dp[row_cur + j] = down if down >= right else right
        i = j = 0
        while i < ma and j < mb:
            if mid_a[i] == mid_b[j]:
                matched_a[i] = True
                matched_b[j] = True
                i += 1
                j += 1
            elif dp[(i + 1) * cols + j] >= dp[i * cols + j + 1]:
                i += 1
            else:
                j += 1
    else:
        sm = difflib.SequenceMatcher(a=mid_a, b=mid_b, autojunk=False)
        for block in sm.get_matching_blocks():
            for k in range(block.size):
                matched_a[block.a + k] = True
                matched_b[block.b + k] = True

    unmatched_a = [prefix + i for i in range(ma) if not matched_a[i]]
    unmatched_b = [prefix + j for j in range(mb) if not matched_b[j]]
    return unmatched_a, unmatched_b


def compute_pair_prompt_edits(
    tokens_a: Sequence[int] | np.ndarray,
    roles_a: Sequence[int] | np.ndarray,
    tokens_b: Sequence[int] | np.ndarray,
    roles_b: Sequence[int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute document-local, token-aligned prompt edit masks for one counterfactual twin pair.

    Matches the exact Rust `hula-pack` LCS alignment:
      - Returns all-zero uint8 masks unless both sides have non-empty answer spans that differ (`ans_a != ans_b`).
      - Trims common prompt prefix/suffix, then runs exact token-level LCS (falling back to SequenceMatcher
        only on huge windows) so moved tokens like `not` or length-changing substitutions never mark unchanged
        intervening words.
      - Marks ONLY `ROLE_PROMPT` tokens (`1` = edited, `0` = unchanged/non-prompt).
    """
    la, lb = len(tokens_a), len(tokens_b)
    edits_a = np.zeros(la, dtype=np.uint8)
    edits_b = np.zeros(lb, dtype=np.uint8)
    if len(roles_a) != la or len(roles_b) != lb:
        return edits_a, edits_b

    ans_a = [int(tokens_a[i]) for i in range(la) if int(roles_a[i]) == ROLE_ANSWER]
    ans_b = [int(tokens_b[j]) for j in range(lb) if int(roles_b[j]) == ROLE_ANSWER]
    if not ans_a or not ans_b or ans_a == ans_b:
        return edits_a, edits_b

    pa_idx = [i for i in range(la) if int(roles_a[i]) == ROLE_PROMPT]
    pb_idx = [j for j in range(lb) if int(roles_b[j]) == ROLE_PROMPT]
    pa = [int(tokens_a[i]) for i in pa_idx]
    pb = [int(tokens_b[j]) for j in pb_idx]

    unmatched_a, unmatched_b = diff_token_sequences(pa, pb)
    for i in unmatched_a:
        edits_a[pa_idx[i]] = 1
    for j in unmatched_b:
        edits_b[pb_idx[j]] = 1
    return edits_a, edits_b


def _split_raw_block_docs(chunk: np.ndarray, rchunk: np.ndarray, eos_id: int) -> list[tuple[int, int]]:
    """Split a raw `seq_len + 1` binpack block into `(start, end)` document spans, skipping `ROLE_PAD` tails."""
    n = len(chunk)
    docs: list[tuple[int, int]] = []
    start = 0
    while start < n:
        if int(rchunk[start]) == ROLE_PAD:
            break
        end = start
        while end < n and int(rchunk[end]) != ROLE_PAD:
            is_eos = int(rchunk[end]) == ROLE_EOS or int(chunk[end]) == eos_id
            end += 1
            if is_eos:
                break
        if end > start:
            docs.append((start, end))
        start = end
    return docs


def compute_paired_block_edit_masks(
    chunk_a: np.ndarray,
    rchunk_a: np.ndarray | None,
    chunk_b: np.ndarray,
    rchunk_b: np.ndarray | None,
    *,
    eos_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute input-aligned `[seq_len]` bool edit masks from raw `seq_len + 1` lockstep twin blocks."""
    seq_len = len(chunk_a) - 1
    if rchunk_a is None or rchunk_b is None or seq_len <= 0:
        return np.zeros(max(0, seq_len), dtype=bool), np.zeros(max(0, seq_len), dtype=bool)
    raw_a = np.zeros(len(chunk_a), dtype=np.uint8)
    raw_b = np.zeros(len(chunk_b), dtype=np.uint8)
    docs_a = _split_raw_block_docs(chunk_a, rchunk_a, eos_id)
    docs_b = _split_raw_block_docs(chunk_b, rchunk_b, eos_id)
    for (sa, ea), (sb, eb) in zip(docs_a, docs_b):
        ed_a, ed_b = compute_pair_prompt_edits(chunk_a[sa:ea], rchunk_a[sa:ea], chunk_b[sb:eb], rchunk_b[sb:eb])
        raw_a[sa:ea] = ed_a
        raw_b[sb:eb] = ed_b
    return raw_a[:-1].astype(bool), raw_b[:-1].astype(bool)


class MaskedValBatch(tuple):
    """3-tuple `(input_ids, targets, valid_mask)` carrying optional target-aligned `.roles` for validation."""

    roles: torch.Tensor | None

    def __new__(
        cls,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: torch.Tensor,
        roles: torch.Tensor | None = None,
    ) -> MaskedValBatch:
        obj = super().__new__(cls, (input_ids, targets, valid_mask))
        obj.roles = roles
        return obj


@dataclass
class StepBatch:
    """All microbatches belonging to one optimizer step with global-step denominators."""

    microbatches: list[Microbatch]
    global_weight_sum: float
    global_valid_tokens: int
    role_weight_sums: dict[int, float]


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


def _ensure_even_paired_counts(
    domains: list[str],
    counts: list[int],
    paired_domains: set[str],
) -> list[int]:
    """Adjust counts by at most +-1 so every paired domain receives an even sequence count."""
    out = list(counts)
    odd_paired = [i for i, d in enumerate(domains) if d in paired_domains and out[i] % 2 == 1]
    if not odd_paired:
        return out
    non_paired = [i for i, d in enumerate(domains) if d not in paired_domains]
    for idx in odd_paired:
        if out[idx] >= 3 and non_paired:
            # Prefer decrementing paired by 1 and incrementing the largest non-paired domain
            donor = max(non_paired, key=lambda j: out[j])
            out[idx] -= 1
            out[donor] += 1
        elif non_paired:
            donor = max(non_paired, key=lambda j: out[j])
            if out[donor] > 1:
                out[idx] += 1
                out[donor] -= 1
    return out


def cumulative_counts(
    weights: dict[str, float], paired: set[str], rows: int, debt: dict[str, float]
) -> dict[str, int]:
    """Allocate whole rows against cumulative quota. Twins are indivisible units.

    For each available unit, use the largest average outstanding deficit per
    row (the second twin has one less than the first). Keep fractional debt
    across changes in batch size, splits and weights.
    """
    total = sum(weights.values())
    if not 0 < total < math.inf or any(w < 0 for w in weights.values()):
        raise ValueError("Expected finite nonnegative domain weights with a positive sum")
    if rows <= 0 or (rows % 2 and not any(w and d not in paired for d, w in weights.items())):
        raise ValueError("Cannot fill batch with the requested row units")
    remaining = {d: debt.get(d, 0.0) + rows * w / total for d, w in weights.items()}
    counts = dict.fromkeys(weights, 0)
    units = [(d, 2 if d in paired else 1) for d, w in weights.items() if w > 0]
    while rows:
        best = -math.inf
        for domain, unit in units:
            score = remaining[domain] - (unit - 1) * 0.5
            if unit <= rows and score > best:
                chosen, cost, best = domain, unit, score
        remaining[chosen] -= cost
        counts[chosen] += cost
        rows -= cost
    debt.update(remaining)
    return counts


class DomainShardStream:
    """Zero-copy memory-mapped stream over uint16 .bin shards (stream or binpack + optional roles)."""

    def __init__(
        self,
        domain_dir: Path,
        seq_len: int,
        start_token_offset: int = 0,
        shuffle_seed: int = 2026,
    ) -> None:
        self.domain_dir = Path(domain_dir)
        self.seq_len = int(seq_len)
        self.shuffle_seed = int(shuffle_seed)
        manifest_path = self.domain_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing shard manifest: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text())

        self.pack_mode: str = str(self.manifest.get("pack_mode", "stream"))
        self.eos_id: int = int(self.manifest.get("eos_id", 1))
        self.pad_id: int | None = (
            int(self.manifest["pad_id"]) if self.manifest.get("pad_id") is not None else None
        )
        self.has_roles: bool = bool(self.manifest.get("has_roles", False))
        self.has_edits: bool = bool(self.manifest.get("has_edits", False))
        self.block_stride: int = (
            int(self.manifest["block_stride"])
            if self.manifest.get("block_stride") is not None
            else (self.seq_len + 1 if self.pack_mode == "binpack" else self.seq_len)
        )
        if self.pack_mode == "binpack" and self.block_stride != self.seq_len + 1:
            raise ValueError(
                f"Binpack shard {self.domain_dir} has block_stride={self.block_stride}, "
                f"expected seq_len + 1 = {self.seq_len + 1}"
            )

        self.shards: list[np.memmap] = []
        self.role_shards: list[np.memmap] = []
        self.edit_shards: list[np.memmap] = []
        self.cum_lengths: list[int] = [0]
        for s in self.manifest["shards"]:
            p = self.domain_dir / s["file"]
            mm = np.memmap(p, dtype=np.uint16, mode="r")
            self.shards.append(mm)
            if self.has_roles:
                rname = s.get("role_file")
                if not rname:
                    raise FileNotFoundError(f"Manifest declares has_roles=true but shard {s['file']} lacks role_file")
                rmm = np.memmap(self.domain_dir / rname, dtype=np.uint8, mode="r")
                if len(rmm) != len(mm):
                    raise ValueError(f"Role shard length {len(rmm)} != token shard length {len(mm)} for {rname}")
                self.role_shards.append(rmm)
            if self.has_edits:
                ename = s.get("edit_file")
                if not ename:
                    raise FileNotFoundError(f"Manifest declares has_edits=true but shard {s['file']} lacks edit_file")
                emm = np.memmap(self.domain_dir / ename, dtype=np.uint8, mode="r")
                if len(emm) != len(mm):
                    raise ValueError(f"Edit shard length {len(emm)} != token shard length {len(mm)} for {ename}")
                self.edit_shards.append(emm)
            self.cum_lengths.append(self.cum_lengths[-1] + len(mm))

        self.total_tokens = self.cum_lengths[-1]
        if self.pack_mode == "binpack":
            if self.total_tokens < self.block_stride:
                raise ValueError(f"Binpack domain {self.domain_dir} has fewer than 1 full block")
            self.num_blocks = self.total_tokens // self.block_stride
            offset_blocks = start_token_offset // self.seq_len
        else:
            if self.total_tokens < self.seq_len + 2:
                raise ValueError(f"Domain {self.domain_dir} has only {self.total_tokens} tokens (< {self.seq_len + 2})")
            self.num_blocks = (self.total_tokens - 1) // self.seq_len
            offset_blocks = start_token_offset // self.seq_len

        perm_rng = np.random.default_rng(self.shuffle_seed)
        self.block_perm = perm_rng.permutation(self.num_blocks)
        self.block_cursor = offset_blocks % self.num_blocks

    def _read_slice_from(self, shards: list[np.memmap], start: int, length: int, dtype: Any) -> np.ndarray:
        out = np.empty(length, dtype=dtype)
        written = 0
        pos = start % self.total_tokens
        while written < length:
            lo, hi = 0, len(shards) - 1
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if self.cum_lengths[mid] <= pos:
                    lo = mid
                else:
                    hi = mid - 1
            shard_idx = lo
            offset_in_shard = pos - self.cum_lengths[shard_idx]
            avail = len(shards[shard_idx]) - offset_in_shard
            take = min(avail, length - written)
            out[written : written + take] = shards[shard_idx][offset_in_shard : offset_in_shard + take]
            written += take
            pos = (pos + take) % self.total_tokens
        return out

    def _read_slice(self, start: int, length: int) -> np.ndarray:
        return self._read_slice_from(self.shards, start, length, np.int64)

    def _read_block_raw(self, block_id: int) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        start = block_id * self.block_stride
        chunk = self._read_slice_from(self.shards, start, self.seq_len + 1, np.int64)
        rchunk = (
            self._read_slice_from(self.role_shards, start, self.seq_len + 1, np.uint8)
            if self.has_roles
            else None
        )
        echunk = (
            self._read_slice_from(self.edit_shards, start, self.seq_len + 1, np.uint8)
            if self.has_edits
            else None
        )
        return chunk, rchunk, echunk

    def _read_block_by_id(self, block_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        chunk, rchunk, _ = self._read_block_raw(block_id)
        roles = rchunk[1:] if rchunk is not None else None
        return chunk[:-1], chunk[1:], roles

    def next_sequence_with_roles(self) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        block_id = int(self.block_perm[self.block_cursor])
        self.block_cursor = (self.block_cursor + 1) % self.num_blocks
        return self._read_block_by_id(block_id)

    def next_sequence(self) -> tuple[np.ndarray, np.ndarray]:
        x, y, _ = self.next_sequence_with_roles()
        return x, y

    def sample_fixed_batch(self, batch_size: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """Deterministic validation / diagnostic batch sampled across the whole domain."""
        x, y, _ = self.sample_fixed_batch_with_roles(batch_size, seed=seed)
        return x, y

    def sample_fixed_batch_with_roles(
        self, batch_size: int, seed: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Deterministic validation / diagnostic batch preserving target-aligned role sidecars when present."""
        rng = np.random.default_rng(seed)
        block_ids = rng.integers(0, self.num_blocks, size=batch_size)
        xs = np.empty((batch_size, self.seq_len), dtype=np.int64)
        ys = np.empty((batch_size, self.seq_len), dtype=np.int64)
        rs = np.empty((batch_size, self.seq_len), dtype=np.uint8) if self.has_roles else None
        for i, bid in enumerate(block_ids):
            x, y, r = self._read_block_by_id(int(bid))
            xs[i] = x
            ys[i] = y
            if rs is not None and r is not None:
                rs[i] = r
        return torch.from_numpy(xs), torch.from_numpy(ys), (torch.from_numpy(rs) if rs is not None else None)

    def state_dict(self) -> dict[str, Any]:
        return {
            "type": "single",
            "domain_dir": str(self.domain_dir),
            "shuffle_seed": self.shuffle_seed,
            "block_cursor": int(self.block_cursor),
            "num_blocks": int(self.num_blocks),
            "pack_mode": self.pack_mode,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if int(state["shuffle_seed"]) != self.shuffle_seed or int(state["num_blocks"]) != self.num_blocks:
            self.shuffle_seed = int(state["shuffle_seed"])
            self.block_perm = np.random.default_rng(self.shuffle_seed).permutation(self.num_blocks)
        self.block_cursor = int(state["block_cursor"]) % self.num_blocks


class PairedDomainShardStream:
    """Lockstep twin-pair stream yielding (Twin A, Twin B) from identical permuted block indices."""

    def __init__(
        self,
        paired_dir: Path,
        seq_len: int,
        start_token_offset: int = 0,
        shuffle_seed: int = 2026,
    ) -> None:
        self.paired_dir = Path(paired_dir)
        self.seq_len = int(seq_len)
        self.shuffle_seed = int(shuffle_seed)
        meta_path = self.paired_dir / "paired_manifest.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing paired_manifest.json in {self.paired_dir}")
        self.paired_manifest = json.loads(meta_path.read_text())

        dir_a = self.paired_dir / self.paired_manifest.get("twin_a", "twin_a")
        dir_b = self.paired_dir / self.paired_manifest.get("twin_b", "twin_b")
        pair_offset = start_token_offset // 2
        self.twin_a = DomainShardStream(dir_a, seq_len=seq_len, start_token_offset=pair_offset, shuffle_seed=shuffle_seed)
        self.twin_b = DomainShardStream(dir_b, seq_len=seq_len, start_token_offset=pair_offset, shuffle_seed=shuffle_seed)
        if self.twin_a.num_blocks != self.twin_b.num_blocks:
            raise ValueError(
                f"Paired twins in {self.paired_dir} have mismatched block counts: "
                f"{self.twin_a.num_blocks} vs {self.twin_b.num_blocks}"
            )
        self.pack_mode = self.twin_a.pack_mode
        self.eos_id = self.twin_a.eos_id
        self.pad_id = self.twin_a.pad_id
        self.has_roles = self.twin_a.has_roles
        self.has_edits = self.twin_a.has_edits and self.twin_b.has_edits
        self.num_blocks = self.twin_a.num_blocks

    def next_pair_with_roles(
        self,
    ) -> tuple[
        tuple[np.ndarray, np.ndarray, np.ndarray | None],
        tuple[np.ndarray, np.ndarray, np.ndarray | None],
    ]:
        assert self.twin_a.block_cursor == self.twin_b.block_cursor, "Twin cursors diverged!"
        a = self.twin_a.next_sequence_with_roles()
        b = self.twin_b.next_sequence_with_roles()
        return a, b

    def next_pair_with_masks(
        self,
    ) -> tuple[
        tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray],
        tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray],
    ]:
        """Return lockstep twin pair with target-aligned roles and input-aligned boolean edit masks."""
        assert self.twin_a.block_cursor == self.twin_b.block_cursor, "Twin cursors diverged!"
        bid_a = int(self.twin_a.block_perm[self.twin_a.block_cursor])
        bid_b = int(self.twin_b.block_perm[self.twin_b.block_cursor])
        self.twin_a.block_cursor = (self.twin_a.block_cursor + 1) % self.twin_a.num_blocks
        self.twin_b.block_cursor = (self.twin_b.block_cursor + 1) % self.twin_b.num_blocks

        chunk_a, rchunk_a, echunk_a = self.twin_a._read_block_raw(bid_a)
        chunk_b, rchunk_b, echunk_b = self.twin_b._read_block_raw(bid_b)
        if echunk_a is not None and echunk_b is not None:
            edit_a = echunk_a[:-1] != 0
            edit_b = echunk_b[:-1] != 0
        else:
            edit_a, edit_b = compute_paired_block_edit_masks(
                chunk_a, rchunk_a, chunk_b, rchunk_b, eos_id=self.eos_id
            )
        ra = rchunk_a[1:] if rchunk_a is not None else None
        rb = rchunk_b[1:] if rchunk_b is not None else None
        return (chunk_a[:-1], chunk_a[1:], ra, edit_a), (chunk_b[:-1], chunk_b[1:], rb, edit_b)

    def next_sequence_with_roles(self) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        return self.twin_a.next_sequence_with_roles()

    def next_sequence(self) -> tuple[np.ndarray, np.ndarray]:
        return self.twin_a.next_sequence()

    def sample_fixed_batch(self, batch_size: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """Deterministic validation batch sampling lockstep pairs (A, B, A, B, ...)."""
        x, y, _ = self.sample_fixed_batch_with_roles(batch_size, seed=seed)
        return x, y

    def sample_fixed_batch_with_roles(
        self, batch_size: int, seed: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Deterministic paired validation batch preserving target-aligned role sidecars when present."""
        rng = np.random.default_rng(seed)
        n_pairs = max(1, (batch_size + 1) // 2)
        block_ids = rng.integers(0, self.num_blocks, size=n_pairs)
        xs = np.empty((batch_size, self.seq_len), dtype=np.int64)
        ys = np.empty((batch_size, self.seq_len), dtype=np.int64)
        rs = np.empty((batch_size, self.seq_len), dtype=np.uint8) if self.has_roles else None
        row = 0
        for bid in block_ids:
            xa, ya, ra = self.twin_a._read_block_by_id(int(bid))
            xs[row], ys[row] = xa, ya
            if rs is not None and ra is not None:
                rs[row] = ra
            row += 1
            if row < batch_size:
                xb, yb, rb = self.twin_b._read_block_by_id(int(bid))
                xs[row], ys[row] = xb, yb
                if rs is not None and rb is not None:
                    rs[row] = rb
                row += 1
        return torch.from_numpy(xs), torch.from_numpy(ys), (torch.from_numpy(rs) if rs is not None else None)

    def state_dict(self) -> dict[str, Any]:
        return {
            "type": "paired",
            "paired_dir": str(self.paired_dir),
            "twin_a": self.twin_a.state_dict(),
            "twin_b": self.twin_b.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.twin_a.load_state_dict(state["twin_a"])
        self.twin_b.load_state_dict(state["twin_b"])


def resolve_domain_dir(root: Path, domain: str, seq_len: int, prefer_binpack: bool = False) -> Path:
    """Resolve a domain directory inside a flat or unified mega shard pool.

    Supports both flat layouts (`root/<domain>`) and unified pools where sequence-length-specific
    binpacked domains live alongside stream domains as `root/<domain>_<seq_len>` (e.g. `synth/`
    stream + `synth_2048/`, `prontoqa_2048/`).
    """
    sized = root / f"{domain}_{int(seq_len)}"
    plain = root / domain
    if prefer_binpack and sized.exists():
        return sized
    if plain.exists():
        return plain
    if sized.exists():
        return sized
    return plain


def _open_stream(
    domain_root: Path,
    split: str,
    seq_len: int,
    start_token_offset: int,
    shuffle_seed: int,
) -> DomainShardStream | PairedDomainShardStream:
    sub = domain_root / split
    if not sub.exists() and split.startswith("train") and (domain_root / "train").exists():
        sub = domain_root / "train"
    if not sub.exists():
        sub = domain_root
    if (sub / "paired_manifest.json").exists():
        return PairedDomainShardStream(
            sub, seq_len=seq_len, start_token_offset=start_token_offset, shuffle_seed=shuffle_seed
        )
    return DomainShardStream(
        sub, seq_len=seq_len, start_token_offset=start_token_offset, shuffle_seed=shuffle_seed
    )


def _compute_row_weights(
    x: np.ndarray,
    y: np.ndarray,
    roles: np.ndarray | None,
    rw: RoleWeights,
    eos_id: int,
    pad_id: int | None,
    mask_eos_transitions: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (weights[T] float32, roles_out[T] uint8, valid_mask[T] bool)."""
    seq_len = len(x)
    if roles is not None:
        roles_out = roles.astype(np.uint8, copy=True)
        w = np.zeros(seq_len, dtype=np.float32)
        w[roles_out == ROLE_PROMPT] = float(rw.w_prompt)
        w[roles_out == ROLE_ANSWER] = float(rw.w_answer)
        w[roles_out == ROLE_EOS] = float(rw.w_eos)
        valid = roles_out != ROLE_PAD
    else:
        roles_out = np.full(seq_len, ROLE_PROMPT, dtype=np.uint8)
        w = np.full(seq_len, float(rw.w_prompt), dtype=np.float32)
        valid = np.ones(seq_len, dtype=bool)
        if pad_id is not None:
            is_pad = y == pad_id
            roles_out[is_pad] = ROLE_PAD
            w[is_pad] = 0.0
            valid &= ~is_pad

    if mask_eos_transitions:
        # Position t with x[t] == eos_id predicts the first token of the NEXT unrelated document.
        is_trans = x == eos_id
        w[is_trans] = 0.0
        valid &= ~is_trans
        roles_out[is_trans] = ROLE_PAD

    return w, roles_out, valid


class MultiDomainDataLoader:
    """Stratified multi-domain mixer supporting legacy streams, binpack roles, twin pairing,
    dynamic schedules (domain weights, global batch size, split switching), and atomic resume."""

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
        role_weights: dict[str, RoleWeights] | None = None,
        mask_eos_transitions: bool = True,
        mask_all_eos_transitions: bool = False,
        prefer_binpack: bool = False,
        cumulative: bool = False,
        single_pass: bool = False,
    ) -> None:
        self.root = Path(data_dir)
        self.seq_len = int(seq_len)
        self.micro_batch_size = int(micro_batch_size)
        self.global_batch_seqs = max(self.micro_batch_size, int(global_batch_seqs))
        self.seed = int(seed)
        self.default_split = split
        self.mask_eos_transitions = bool(mask_eos_transitions)
        self.mask_all_eos_transitions = bool(mask_all_eos_transitions)
        self.prefer_binpack = bool(prefer_binpack)
        self.cumulative = cumulative
        self.single_pass = single_pass
        self.row_debt: dict[str, float] = {}
        self.rows_used: dict[str, int] = {}
        if cumulative or single_pass:
            if token_offset:
                raise ValueError("Restore loader state instead of estimating a token offset")
            if global_batch_seqs < micro_batch_size or global_batch_seqs % micro_batch_size:
                raise ValueError("Expected a whole number of microbatches")
        self.role_weights: dict[str, RoleWeights] = dict(role_weights or {})

        init_weights = weights or {"prose": 0.60, "code": 0.30, "synth": 0.10}
        self.weights: dict[str, float] = {k: float(v) for k, v in init_weights.items()}
        self.domains: list[str] = list(self.weights.keys())
        self.active_splits: dict[str, str] = {d: split for d in self.domains}

        self.streams: dict[str, DomainShardStream | PairedDomainShardStream] = {}
        self.paired_domains: set[str] = set()

        # Open streams first so we know which domains are paired
        tmp_probs = np.array([self.weights[d] for d in self.domains], dtype=np.float64)
        tmp_counts = _largest_remainder_counts(list(tmp_probs / tmp_probs.sum()), self.global_batch_seqs)
        global_batch_tokens = self.global_batch_seqs * self.seq_len
        offset_global_batches = (
            (token_offset + global_batch_tokens - 1) // global_batch_tokens if token_offset > 0 else 0
        )

        for idx, (d, cnt) in enumerate(zip(self.domains, tmp_counts)):
            dom_offset_tokens = offset_global_batches * cnt * self.seq_len
            stream = _open_stream(
                resolve_domain_dir(self.root, d, self.seq_len, prefer_binpack=self.prefer_binpack),
                split=self.active_splits[d],
                seq_len=self.seq_len,
                start_token_offset=dom_offset_tokens,
                shuffle_seed=self.seed + 1000 * (idx + 1),
            )
            self.streams[d] = stream
            if isinstance(stream, PairedDomainShardStream):
                self.paired_domains.add(d)

        if self.paired_domains and self.micro_batch_size < 2:
            raise ValueError(
                f"Paired domains {sorted(self.paired_domains)} require micro_batch_size >= 2 "
                f"(got {self.micro_batch_size})"
            )
        if self.cumulative and self.paired_domains and self.micro_batch_size % 2:
            raise ValueError("Cumulative paired sampling requires even microbatches")

        self.rng = np.random.default_rng(self.seed + 7919 + (token_offset // max(1, self.seq_len)))
        self._queue: list[str] = []
        self._rebuild_domain_template()

    def _rebuild_domain_template(self) -> None:
        probs = np.array([self.weights[d] for d in self.domains], dtype=np.float64)
        self.probs = probs / probs.sum()
        raw_counts = _largest_remainder_counts(list(self.probs), self.global_batch_seqs)
        self.counts_per_global = _ensure_even_paired_counts(self.domains, raw_counts, self.paired_domains)
        self._domain_template: list[str] = []
        for d, cnt in zip(self.domains, self.counts_per_global):
            self._domain_template.extend([d] * cnt)

    def set_domain_weights(self, new_weights: dict[str, float], clear_queue: bool = True) -> None:
        """Update stratified domain weights dynamically (e.g. for WSD cooldown)."""
        missing = set(new_weights.keys()) - set(self.streams.keys())
        if missing:
            raise ValueError(f"Unknown domains in new_weights: {sorted(missing)}")
        self.weights = {d: float(new_weights.get(d, 0.0)) for d in self.domains}
        self._rebuild_domain_template()
        if clear_queue:
            self._queue.clear()

    def set_global_batch_seqs(self, new_global_batch_seqs: int, clear_queue: bool = True) -> None:
        """Update global batch sequence count dynamically (e.g. 32k -> 65k batch-size warmup)."""
        if new_global_batch_seqs < self.micro_batch_size or new_global_batch_seqs % self.micro_batch_size != 0:
            raise ValueError(
                f"new_global_batch_seqs={new_global_batch_seqs} must be a positive multiple of "
                f"micro_batch_size={self.micro_batch_size}"
            )
        self.global_batch_seqs = int(new_global_batch_seqs)
        self._rebuild_domain_template()
        if clear_queue:
            self._queue.clear()

    def switch_domain_split(self, domain: str, split_name: str, shuffle_seed: int | None = None) -> None:
        """Swap an active domain to a new split directory (e.g. 'train_easy' -> 'train')."""
        if domain not in self.streams:
            raise ValueError(f"Unknown domain: {domain}")
        idx = self.domains.index(domain)
        seed = self.seed + 1000 * (idx + 1) if shuffle_seed is None else int(shuffle_seed)
        stream = _open_stream(
            resolve_domain_dir(self.root, domain, self.seq_len, prefer_binpack=self.prefer_binpack),
            split=split_name,
            seq_len=self.seq_len,
            start_token_offset=0,
            shuffle_seed=seed,
        )
        self.streams[domain] = stream
        self.active_splits[domain] = split_name
        if isinstance(stream, PairedDomainShardStream):
            self.paired_domains.add(domain)
        else:
            self.paired_domains.discard(domain)
        self._rebuild_domain_template()

    def _refill_queue(self) -> None:
        """Refill one global batch while keeping every paired domain's Twin A/B adjacent inside a microbatch."""
        debt = self.row_debt.copy()
        if self.cumulative:
            counts = cumulative_counts(self.weights, self.paired_domains, self.global_batch_seqs, debt)
            self.counts_per_global = [counts[d] for d in self.domains]
            self._domain_template = [d for d in self.domains for _ in range(counts[d])]
        if self.single_pass:
            proposed = self.rows_used.copy()
            for d, count in zip(self.domains, self.counts_per_global, strict=True):
                stream = self.streams[d]
                paired = isinstance(stream, PairedDomainShardStream)
                path = stream.paired_dir if paired else stream.domain_dir
                key = path.relative_to(self.root).as_posix()
                limit = stream.num_blocks * (2 if paired else 1)
                proposed[key] = proposed.get(key, 0) + count
                if proposed[key] > limit:
                    raise RuntimeError(f"Repetition budget exceeded for {key}: {proposed[key]} > {limit} rows")
            self.rows_used = proposed
        self.row_debt = debt
        if not self.paired_domains:
            batch_doms = list(self._domain_template)
            self.rng.shuffle(batch_doms)
            self._queue.extend(batch_doms)
            return

        # Build microbatches of size micro_batch_size, placing each twin pair into 2 adjacent slots
        n_mbs = self.global_batch_seqs // self.micro_batch_size
        pairs: list[str] = []
        singles: list[str] = []
        for d, cnt in zip(self.domains, self.counts_per_global):
            if d in self.paired_domains:
                assert cnt % 2 == 0, f"Paired domain {d!r} has odd count {cnt}"
                pairs.extend([d] * (cnt // 2))
            else:
                singles.extend([d] * cnt)

        self.rng.shuffle(pairs)
        self.rng.shuffle(singles)

        mbs: list[list[str]] = [[] for _ in range(n_mbs)]
        mb_order = list(range(n_mbs))
        self.rng.shuffle(mb_order)

        # Place pairs into microbatches with >= 2 free slots
        p_idx = 0
        for d in pairs:
            placed = False
            for _ in range(n_mbs):
                m = mb_order[p_idx % n_mbs]
                p_idx += 1
                if len(mbs[m]) + 2 <= self.micro_batch_size:
                    mbs[m].append(f"__PAIR_A__:{d}")
                    mbs[m].append(f"__PAIR_B__:{d}")
                    placed = True
                    break
            if not placed:
                raise RuntimeError(
                    f"Could not place twin pair for {d!r} into microbatches of size {self.micro_batch_size}"
                )

        # Fill remaining slots with singles
        s_cursor = 0
        for m in range(n_mbs):
            need = self.micro_batch_size - len(mbs[m])
            mbs[m].extend(singles[s_cursor : s_cursor + need])
            s_cursor += need

        for m in mbs:
            self._queue.extend(m)

    def _draw_microbatch_arrays(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
        while len(self._queue) < self.micro_batch_size:
            self._refill_queue()
        choices = self._queue[: self.micro_batch_size]
        del self._queue[: self.micro_batch_size]

        bsz = self.micro_batch_size
        xs = np.empty((bsz, self.seq_len), dtype=np.int64)
        ys = np.empty((bsz, self.seq_len), dtype=np.int64)
        ws = np.empty((bsz, self.seq_len), dtype=np.float32)
        rs = np.empty((bsz, self.seq_len), dtype=np.uint8)
        vm = np.empty((bsz, self.seq_len), dtype=bool)
        em = np.zeros((bsz, self.seq_len), dtype=bool)
        dom_labels: list[str] = []

        i = 0
        while i < bsz:
            tok = choices[i]
            if tok.startswith("__PAIR_A__:"):
                dom = tok.split(":", 1)[1]
                assert i + 1 < bsz and choices[i + 1] == f"__PAIR_B__:{dom}", (
                    f"Broken twin-pair alignment in microbatch: {choices}"
                )
                stream = self.streams[dom]
                assert isinstance(stream, PairedDomainShardStream)
                (xa, ya, ra, ea), (xb, yb, rb, eb) = stream.next_pair_with_masks()
                rw = self.role_weights.get(dom, DEFAULT_UNIFORM_WEIGHTS)
                mask_eos = self.mask_eos_transitions and (
                    self.mask_all_eos_transitions or stream.pack_mode == "binpack"
                )
                wa, rao, vma = _compute_row_weights(xa, ya, ra, rw, stream.eos_id, stream.pad_id, mask_eos)
                wb, rbo, vmb = _compute_row_weights(xb, yb, rb, rw, stream.eos_id, stream.pad_id, mask_eos)
                xs[i], ys[i], ws[i], rs[i], vm[i], em[i] = xa, ya, wa, rao, vma, ea
                xs[i + 1], ys[i + 1], ws[i + 1], rs[i + 1], vm[i + 1], em[i + 1] = xb, yb, wb, rbo, vmb, eb
                dom_labels.extend([dom, dom])
                i += 2
            else:
                dom = tok
                stream = self.streams[dom]
                x, y, r = stream.next_sequence_with_roles()
                rw = self.role_weights.get(dom, DEFAULT_UNIFORM_WEIGHTS)
                mask_eos = self.mask_eos_transitions and (
                    self.mask_all_eos_transitions or stream.pack_mode == "binpack"
                )
                w, ro, v = _compute_row_weights(x, y, r, rw, stream.eos_id, stream.pad_id, mask_eos)
                xs[i], ys[i], ws[i], rs[i], vm[i] = x, y, w, ro, v
                dom_labels.append(dom)
                i += 1
        return xs, ys, ws, rs, vm, em, dom_labels

    def next_batch(self, device: str | torch.device = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
        """Legacy interface returning (input_ids, targets) for existing trainers."""
        xs, ys, _, _, _, _, _ = self._draw_microbatch_arrays()
        non_blocking = str(device).startswith("cuda")
        return (
            torch.from_numpy(xs).to(device, non_blocking=non_blocking),
            torch.from_numpy(ys).to(device, non_blocking=non_blocking),
        )

    def next_step_batch(
        self,
        grad_accum_steps: int | None = None,
        device: str | torch.device = "cpu",
    ) -> StepBatch:
        """Fetch all microbatches for one optimizer step and compute global-step weight denominators."""
        accum = (
            self.global_batch_seqs // self.micro_batch_size
            if grad_accum_steps is None
            else int(grad_accum_steps)
        )
        non_blocking = str(device).startswith("cuda")
        mbs: list[Microbatch] = []
        global_weight_sum = 0.0
        global_valid_tokens = 0
        role_weight_sums: dict[int, float] = {ROLE_PAD: 0.0, ROLE_PROMPT: 0.0, ROLE_ANSWER: 0.0, ROLE_EOS: 0.0}

        for _ in range(accum):
            xs, ys, ws, rs, vm, em, doms = self._draw_microbatch_arrays()
            global_weight_sum += float(ws.sum(dtype=np.float64))
            global_valid_tokens += int(vm.sum())
            for rid in (ROLE_PROMPT, ROLE_ANSWER, ROLE_EOS):
                role_weight_sums[rid] += float(ws[rs == rid].sum(dtype=np.float64))

            mbs.append(
                Microbatch(
                    input_ids=torch.from_numpy(xs).to(device, non_blocking=non_blocking),
                    targets=torch.from_numpy(ys).to(device, non_blocking=non_blocking),
                    token_weights=torch.from_numpy(ws).to(device, non_blocking=non_blocking),
                    roles=torch.from_numpy(rs).to(device, non_blocking=non_blocking),
                    domains=doms,
                    valid_mask=torch.from_numpy(vm).to(device, non_blocking=non_blocking),
                    edit_mask=torch.from_numpy(em).to(device, non_blocking=non_blocking),
                )
            )
        return StepBatch(
            microbatches=mbs,
            global_weight_sum=max(global_weight_sum, 1e-8),
            global_valid_tokens=global_valid_tokens,
            role_weight_sums=role_weight_sums,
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

    def domain_val_batches_masked(
        self,
        domain: str,
        num_batches: int,
        batch_size: int,
        device: str | torch.device = "cuda",
        seed: int = 999,
        block_ids: list[int] | None = None,
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Unweighted validation batches with exact valid-token mask (excludes pad & EOS transitions)."""
        stream = self.streams[domain]
        mask_eos = self.mask_eos_transitions and (
            self.mask_all_eos_transitions or stream.pack_mode == "binpack"
        )
        parts = (stream.twin_a, stream.twin_b) if isinstance(stream, PairedDomainShardStream) else (stream,)
        if block_ids is not None:
            count = batch_size * num_batches
            if (count % len(parts) or len(block_ids) * len(parts) != count
                    or len(set(block_ids)) != len(block_ids)
                    or any(i < 0 or i >= stream.num_blocks for i in block_ids)):
                raise ValueError(f"Invalid validation block IDs for {domain}")
            rows = iter(part._read_block_by_id(bid) for bid in block_ids for part in parts)
        batches = []
        for i in range(num_batches):
            if block_ids is None:
                x_t, y_t, r_t = stream.sample_fixed_batch_with_roles(batch_size, seed=seed + i * 31)
            else:
                batch = [next(rows) for _ in range(batch_size)]
                x_t, y_t = (torch.from_numpy(np.stack([row[j] for row in batch])) for j in (0, 1))
                r_t = (
                    torch.from_numpy(np.stack([row[2] for row in batch]))
                    if all(row[2] is not None for row in batch)
                    else None
                )
            valid = torch.ones_like(y_t, dtype=torch.bool)
            if stream.pad_id is not None:
                valid &= y_t != stream.pad_id
            if mask_eos:
                valid &= x_t != stream.eos_id
            batches.append(
                MaskedValBatch(
                    x_t.to(device),
                    y_t.to(device),
                    valid.to(device),
                    roles=r_t.to(device) if r_t is not None else None,
                )
            )
        return batches

    def state_dict(self) -> dict[str, Any]:
        """Serialize complete loader state for exact deterministic mid-run resume."""
        return {
            "cumulative": self.cumulative,
            "single_pass": self.single_pass,
            "row_debt": self.row_debt.copy(),
            "rows_used": self.rows_used.copy(),
            "weights": dict(self.weights),
            "global_batch_seqs": int(self.global_batch_seqs),
            "active_splits": dict(self.active_splits),
            "streams": {d: s.state_dict() for d, s in self.streams.items()},
            "rng_state": self.rng.bit_generator.state,
            "queue": list(self._queue),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore complete loader state across dynamic splits, weights, and batch sizes."""
        if state.get("cumulative", False) != self.cumulative or state.get("single_pass", False) != self.single_pass:
            raise ValueError("Checkpoint sampling policy differs from loader")
        if self.cumulative or self.single_pass:
            if list(state["streams"]) != self.domains:
                raise ValueError("Checkpoint domains or their ordering changed")
            self.row_debt = state["row_debt"].copy()
            self.rows_used = state["rows_used"].copy()
        for d, split_name in state["active_splits"].items():
            if d in self.streams and self.active_splits.get(d) != split_name:
                self.switch_domain_split(d, split_name)
        for d, st in state["streams"].items():
            if d in self.streams:
                self.streams[d].load_state_dict(st)
        self.weights = {k: float(v) for k, v in state["weights"].items() if k in self.streams}
        for d in self.streams:
            self.weights.setdefault(d, 0.0)
        self.global_batch_seqs = int(state["global_batch_seqs"])
        self._rebuild_domain_template()
        self.rng.bit_generator.state = state["rng_state"]
        self._queue = list(state["queue"])
