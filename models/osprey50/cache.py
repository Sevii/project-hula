"""Production bounded ring-buffer KV cache and ROLM summary state for Osprey-50M."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class ROLMSummaryState:
    """Temporary per-request ROLM chunk summaries (~261 KiB at B=1, C=128, FP16/FP32/BF16)."""

    q0: torch.Tensor  # [B, H_q, D] (BF16 on GPU, FP32 on CPU)
    m0: torch.Tensor  # [B, H_q, C] FP32 log-sum-exp mass per chunk
    v0: torch.Tensor  # [B, H_q, C, D] FP16 (or FP32) value summary per chunk
    g0: torch.Tensor  # [B, H_q, C, D] FP16 (or FP32) key gradient summary per chunk
    header: int
    tail: int
    n_chunks: int
    chunk_width: int
    live_len: int

    def state_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.q0, self.m0, self.v0, self.g0))


class Osprey50KVCache:
    """Bounded local sliding-window ring buffers (5 banks) + full-length global latch bank (1 bank).

    At T=32,768, local_window=1,024, B=1, BF16:
      - 5 local banks @ 1,024 positions: 5 * 1,024 KiB = 5.0 MiB
      - 1 global bank @ 32,768 positions: 32,768 KiB = 32.0 MiB
      - Total persistent KV = 37.0 MiB (38,797,312 bytes).

    Positions count strictly from document start (`seq_len`) and never wrap with local storage.
    """

    def __init__(
        self,
        *,
        batch_size: int = 1,
        max_seq_len: int = 32_768,
        local_window: int = 1_024,
        n_local_banks: int = 5,
        n_kv_heads: int = 4,
        head_dim: int = 64,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
    ) -> None:
        if batch_size < 1 or max_seq_len < 1 or local_window < 1:
            raise ValueError("Cache dimensions must be positive")
        self.batch_size = int(batch_size)
        self.max_seq_len = int(max_seq_len)
        self.local_window = int(local_window)
        self.local_capacity = min(self.max_seq_len, self.local_window)
        self.n_local_banks = int(n_local_banks)
        self.n_banks = self.n_local_banks + 1
        self.latch_bank_idx = self.n_local_banks
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.device = torch.device(device)
        self.seq_len = 0

        local_shape = (self.batch_size, self.n_kv_heads, self.local_capacity, self.head_dim)
        global_shape = (self.batch_size, self.n_kv_heads, self.max_seq_len, self.head_dim)
        self.local_k = [torch.empty(local_shape, dtype=dtype, device=self.device) for _ in range(self.n_local_banks)]
        self.local_v = [torch.empty(local_shape, dtype=dtype, device=self.device) for _ in range(self.n_local_banks)]
        self.global_k = torch.empty(global_shape, dtype=dtype, device=self.device)
        self.global_v = torch.empty(global_shape, dtype=dtype, device=self.device)

        # Compatibility aliases for shared cache inspection utilities.
        self.k_banks = [*self.local_k, self.global_k]
        self.v_banks = [*self.local_v, self.global_v]
        self.rolm_state: ROLMSummaryState | None = None

    def persistent_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (*self.local_k, *self.local_v, self.global_k, self.global_v))

    def reset(self) -> None:
        """Reset all position pointers and transient ROLM summaries for a new request."""
        self.seq_len = 0
        self.rolm_state = None

    def clear_rolm(self) -> None:
        self.rolm_state = None

    def _gather_chronological_tail(
        self,
        bank_idx: int,
        start_pos: int,
        tail_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Read the `tail_len` most recent chronological entries ending at `start_pos - 1`."""
        if tail_len <= 0:
            empty = self.local_k[bank_idx][:, :, :0, :]
            return empty, empty
        cap = self.local_capacity
        first_pos = start_pos - tail_len
        start_slot = first_pos % cap
        end_slot = start_pos % cap
        kb = self.local_k[bank_idx]
        vb = self.local_v[bank_idx]
        if start_slot < end_slot:
            return kb[:, :, start_slot:end_slot, :], vb[:, :, start_slot:end_slot, :]
        if end_slot == 0:
            return kb[:, :, start_slot:cap, :], vb[:, :, start_slot:cap, :]
        return (
            torch.cat((kb[:, :, start_slot:cap, :], kb[:, :, :end_slot, :]), dim=2),
            torch.cat((vb[:, :, start_slot:cap, :], vb[:, :, :end_slot, :]), dim=2),
        )

    def _write_local_ring(
        self,
        bank_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
    ) -> None:
        """Overwrite the ring buffer with the trailing `min(t, local_capacity)` incoming tokens."""
        t = k.shape[2]
        cap = self.local_capacity
        if t >= cap:
            src_k = k[:, :, -cap:, :].to(self.dtype)
            src_v = v[:, :, -cap:, :].to(self.dtype)
            write_start = start_pos + t - cap
            write_len = cap
        else:
            src_k = k.to(self.dtype)
            src_v = v.to(self.dtype)
            write_start = start_pos
            write_len = t

        slot = write_start % cap
        first = min(write_len, cap - slot)
        self.local_k[bank_idx][:, :, slot : slot + first, :] = src_k[:, :, :first, :]
        self.local_v[bank_idx][:, :, slot : slot + first, :] = src_v[:, :, :first, :]
        rem = write_len - first
        if rem > 0:
            self.local_k[bank_idx][:, :, :rem, :] = src_k[:, :, first:, :]
            self.local_v[bank_idx][:, :, :rem, :] = src_v[:, :, first:, :]

    def update(
        self,
        bank_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Attend-before-evict update for both local ring banks (0..4) and global latch bank (5).

        Returns `(k_attend, v_attend)`:
          - For bank `latch_bank_idx`: full chronological prefix `[0, start_pos + t)`.
          - For local banks with `t == 1`: zero-copy slice of the ring buffer containing the
            exact set `{max(0, start_pos - window + 1) .. start_pos}` (softmax-invariant order).
          - For local banks with `t > 1`: chronological `[old_tail, incoming]` of length
            `min(start_pos, local_window - 1) + t` gathered BEFORE evicting old entries.
        """
        t = k.shape[2]
        end_pos = start_pos + t
        if start_pos != self.seq_len or end_pos > self.max_seq_len:
            raise ValueError(
                f"Cache out of bounds or out of order: start_pos={start_pos}, seq_len={self.seq_len}, "
                f"end_pos={end_pos}, max_seq_len={self.max_seq_len}"
            )
        if bank_idx == self.latch_bank_idx:
            self.global_k[:, :, start_pos:end_pos, :] = k.to(self.dtype)
            self.global_v[:, :, start_pos:end_pos, :] = v.to(self.dtype)
            return self.global_k[:, :, :end_pos, :], self.global_v[:, :, :end_pos, :]

        if not (0 <= bank_idx < self.n_local_banks):
            raise IndexError(f"Invalid bank_idx={bank_idx} (expected 0..{self.latch_bank_idx})")

        if t == 1:
            slot = start_pos % self.local_capacity
            self.local_k[bank_idx][:, :, slot : slot + 1, :] = k.to(self.dtype)
            self.local_v[bank_idx][:, :, slot : slot + 1, :] = v.to(self.dtype)
            live = min(end_pos, self.local_capacity)
            return self.local_k[bank_idx][:, :, :live, :], self.local_v[bank_idx][:, :, :live, :]

        prev_len = min(start_pos, self.local_window - 1)
        prev_k, prev_v = self._gather_chronological_tail(bank_idx, start_pos, prev_len)
        k_in = k.to(self.dtype)
        v_in = v.to(self.dtype)
        if prev_len > 0:
            k_full = torch.cat((prev_k, k_in), dim=2)
            v_full = torch.cat((prev_v, v_in), dim=2)
        else:
            k_full, v_full = k_in, v_in
        self._write_local_ring(bank_idx, k_in, v_in, start_pos)
        return k_full, v_full

    def global_memory(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return currently latched global `(k_mem, v_mem)` without modifying cache state."""
        return self.global_k[:, :, : self.seq_len, :], self.global_v[:, :, : self.seq_len, :]

    def local_tail_for_debug(self, bank_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the chronological tail of a local bank (for parity tests and diagnostics)."""
        live = min(self.seq_len, self.local_capacity)
        return self._gather_chronological_tail(bank_idx, self.seq_len, live)


def chunk_partition(live_len: int, header: int, tail: int, max_chunks: int) -> tuple[int, int]:
    """Return `(chunk_width, n_chunks)` partitioning `[header, live_len - tail)`."""
    middle = live_len - header - tail
    if middle <= 0:
        raise ValueError(f"Protected spans touch or overlap: live_len={live_len}, header={header}, tail={tail}")
    width = math.ceil(middle / max_chunks)
    n_chunks = math.ceil(middle / width)
    return width, n_chunks
