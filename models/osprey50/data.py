"""Versioned multi-length packed data format (`osprey_packed_v1`) and paired loader for Osprey-50M.

Implements the data contract from `docs/model_concepts/osprey50_concept.md`:
  - Reserved control IDs: BOS=0, EOS=1, PAD=2, REASON=3, DIRECT=4, OPEN=5, CLOSE=6, ANSWER=7.
  - Literal special strings escaped before encoding text segments; control IDs injected explicitly.
  - Separate per-example means: OPEN..CLOSE sums to 0.5 and ANSWER..EOS sums to 0.5 (reasoning);
    ANSWER..EOS sums to 1.0 (direct); prompt, padding, and cross-document transitions masked to 0.
  - Explicit document offsets (`doc_ids`), segment IDs, and paired-example update alignment.
  - Independent tracking of scheduled positions, useful input tokens, and supervised tokens.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from models.osprey50.config import (
    ANSWER_ID,
    BOS_ID,
    CLOSE_ID,
    CONTROL_TOKEN_IDS,
    DIRECT_ID,
    EOS_ID,
    OPEN_ID,
    PAD_ID,
    REASON_ID,
    SEG_ANSWER,
    SEG_PAD,
    SEG_PROMPT,
    SEG_REPLAY,
    SEG_WORK,
    SPECIAL_TOKEN_LITERALS,
)
from models.osprey50.dataset import OspreyWorldExample

DATA_SCHEMA_VERSION = "osprey_packed_v1"
DEFAULT_TOKENIZER_PATH = Path("data/lua_sft/tokenizer.json")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_osprey_tokenizer(path: Path | str = DEFAULT_TOKENIZER_PATH) -> tuple[Any, str]:
    """Load the 8,192-vocab Hula BPE tokenizer and validate control IDs 0..7."""
    from tokenizers import Tokenizer

    tok_path = Path(path)
    tok = Tokenizer.from_file(str(tok_path))
    tok.no_padding()
    tok.no_truncation()
    if tok.get_vocab_size() != 8192:
        raise ValueError(f"Expected 8,192-vocab tokenizer, got {tok.get_vocab_size()}")
    expected = {
        "<|bos|>": BOS_ID,
        "<|eos|>": EOS_ID,
        "<|pad|>": PAD_ID,
        "<|rsv0|>": REASON_ID,
        "<|rsv1|>": DIRECT_ID,
        "<|rsv2|>": OPEN_ID,
        "<|rsv3|>": CLOSE_ID,
        "<|rsv4|>": ANSWER_ID,
    }
    for literal, tid in expected.items():
        actual = tok.token_to_id(literal)
        if actual != tid:
            raise ValueError(f"Tokenizer control ID mismatch for {literal}: expected {tid}, got {actual}")
    return tok, file_sha256(tok_path)


def escape_special_literals(text: str) -> str:
    """Escape any literal special-token strings in raw text so they never inject control IDs."""
    out = text
    for literal in SPECIAL_TOKEN_LITERALS:
        if literal in out:
            out = out.replace(literal, literal.replace("<|", "<\\|").replace("|>", "|\\>"))
    return out


def encode_text_clean(tokenizer: Any, text: str) -> list[int]:
    """Escape special literals and encode text with `add_special_tokens=False`."""
    safe = escape_special_literals(text)
    ids = [int(i) for i in tokenizer.encode(safe, add_special_tokens=False).ids]
    if any(i < 8 for i in ids):
        raise ValueError("Encoded text unexpectedly contained reserved control token IDs 0..7")
    return ids


@dataclass(frozen=True)
class EncodedExample:
    """One unpadded example with token IDs `[L+1]` (including BOS..EOS) and target-aligned weights `[L]`."""

    tokens: list[int]  # length N (input=tokens[:-1], target=tokens[1:])
    target_weights: list[float]  # length N - 1
    target_segments: list[int]  # length N - 1
    world_id: str
    mode: str  # "work" | "direct" | "replay"


def encode_world_example(
    example: OspreyWorldExample,
    tokenizer: Any,
    *,
    mode: str,
    max_seq_len: int,
    work_cap: int,
    answer_cap: int,
) -> EncodedExample:
    """Encode a world example into exact control-ID layout with per-example normalized loss weights.

    Layout:
      - reason ("work"):  BOS prompt REASON OPEN work CLOSE ANSWER answer EOS
      - direct ("direct"): BOS prompt DIRECT ANSWER answer EOS

    Target-aligned weights (for input `tokens[i]` predicting `tokens[i+1]`):
      - prompt targets (including REASON/DIRECT): weight 0.0
      - work targets (OPEN..CLOSE inclusive): each `0.5 / n_work`, summing to 0.5
      - answer targets (ANSWER..EOS inclusive): each `0.5 / n_answer` (reason) or `1.0 / n_answer` (direct)
    """
    if mode not in ("work", "direct"):
        raise ValueError(f"Expected mode 'work' or 'direct', got {mode!r}")

    prompt_ids = encode_text_clean(tokenizer, example.prompt_text)
    ans_ids = encode_text_clean(tokenizer, example.answer_text)
    if len(ans_ids) > answer_cap:
        raise ValueError(f"Answer ({len(ans_ids)} tok) exceeds answer_cap={answer_cap}")

    if mode == "work":
        work_ids = encode_text_clean(tokenizer, example.work_text)
        if len(work_ids) > work_cap:
            raise ValueError(f"Work ({len(work_ids)} tok) exceeds work_cap={work_cap}")
        tokens = [BOS_ID, *prompt_ids, REASON_ID, OPEN_ID, *work_ids, CLOSE_ID, ANSWER_ID, *ans_ids, EOS_ID]
        # Need seq_len >= len(tokens) - 1 so input=tokens[:-1], target=tokens[1:] fits in seq_len.
        if len(tokens) - 1 > max_seq_len:
            raise ValueError(f"Reasoning example length {len(tokens) - 1} exceeds max_seq_len={max_seq_len}")
        n_prompt_targets = len(prompt_ids) + 1  # targets: prompt_ids + REASON_ID
        n_work_targets = 1 + len(work_ids) + 1  # targets: OPEN_ID + work_ids + CLOSE_ID
        n_ans_targets = 1 + len(ans_ids) + 1  # targets: ANSWER_ID + ans_ids + EOS_ID
        weights = (
            [0.0] * n_prompt_targets
            + [0.5 / n_work_targets] * n_work_targets
            + [0.5 / n_ans_targets] * n_ans_targets
        )
        segments = (
            [SEG_PROMPT] * n_prompt_targets
            + [SEG_WORK] * n_work_targets
            + [SEG_ANSWER] * n_ans_targets
        )
    else:
        tokens = [BOS_ID, *prompt_ids, DIRECT_ID, ANSWER_ID, *ans_ids, EOS_ID]
        if len(tokens) - 1 > max_seq_len:
            raise ValueError(f"Direct example length {len(tokens) - 1} exceeds max_seq_len={max_seq_len}")
        n_prompt_targets = len(prompt_ids) + 1  # targets: prompt_ids + DIRECT_ID
        n_ans_targets = 1 + len(ans_ids) + 1  # targets: ANSWER_ID + ans_ids + EOS_ID
        weights = [0.0] * n_prompt_targets + [1.0 / n_ans_targets] * n_ans_targets
        segments = [SEG_PROMPT] * n_prompt_targets + [SEG_ANSWER] * n_ans_targets

    assert len(weights) == len(segments) == len(tokens) - 1
    return EncodedExample(
        tokens=tokens,
        target_weights=weights,
        target_segments=segments,
        world_id=example.world_id,
        mode=mode,
    )


def pack_examples_into_rows(
    examples: list[EncodedExample],
    *,
    seq_len: int,
    pack_multiple: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[list[str]]]:
    """Pack whole `EncodedExample`s into fixed `seq_len` rows with explicit `doc_ids` and zero cross-doc leakage.

    Never truncates or splits an example. Returns:
      `(inputs[N,T] u16, targets[N,T] u16, weights[N,T] f32, segments[N,T] u8, doc_ids[N,T] u16, row_worlds)`.
    """
    rows_inp: list[np.ndarray] = []
    rows_tgt: list[np.ndarray] = []
    rows_w: list[np.ndarray] = []
    rows_seg: list[np.ndarray] = []
    rows_doc: list[np.ndarray] = []
    row_worlds: list[list[str]] = []

    cur_inp = np.full(seq_len, PAD_ID, dtype=np.uint16)
    cur_tgt = np.full(seq_len, PAD_ID, dtype=np.uint16)
    cur_w = np.zeros(seq_len, dtype=np.float32)
    cur_seg = np.full(seq_len, SEG_PAD, dtype=np.uint8)
    cur_doc = np.zeros(seq_len, dtype=np.uint16)
    cur_worlds: list[str] = []
    cursor = 0
    doc_counter = 1

    def _flush() -> None:
        nonlocal cur_inp, cur_tgt, cur_w, cur_seg, cur_doc, cur_worlds, cursor, doc_counter
        if cursor == 0:
            return
        # Give each trailing PAD slot an isolated doc_id beyond all real docs so PAD never mixes.
        if cursor < seq_len:
            cur_doc[cursor:] = doc_counter
        rows_inp.append(cur_inp)
        rows_tgt.append(cur_tgt)
        rows_w.append(cur_w)
        rows_seg.append(cur_seg)
        rows_doc.append(cur_doc)
        row_worlds.append(cur_worlds)
        cur_inp = np.full(seq_len, PAD_ID, dtype=np.uint16)
        cur_tgt = np.full(seq_len, PAD_ID, dtype=np.uint16)
        cur_w = np.zeros(seq_len, dtype=np.float32)
        cur_seg = np.full(seq_len, SEG_PAD, dtype=np.uint8)
        cur_doc = np.zeros(seq_len, dtype=np.uint16)
        cur_worlds = []
        cursor = 0
        doc_counter = 1

    for ex in examples:
        # We store the example as `len(ex.tokens)` positions if followed by another doc (so EOS sits
        # cleanly at end of doc with target masked to 0), OR `len(ex.tokens) - 1` when it fills the row.
        ex_span = len(ex.tokens) - 1  # input=tokens[:-1], target=tokens[1:]
        # Reserve +1 slot if packing multiple docs so EOS token doesn't collide with next BOS.
        needed = ex_span if (not pack_multiple or ex_span == seq_len) else ex_span
        if needed > seq_len:
            raise ValueError(f"Example span {needed} exceeds seq_len={seq_len}")
        if cursor > 0 and (not pack_multiple or cursor + needed > seq_len):
            _flush()

        end = cursor + ex_span
        cur_inp[cursor:end] = np.asarray(ex.tokens[:-1], dtype=np.uint16)
        cur_tgt[cursor:end] = np.asarray(ex.tokens[1:], dtype=np.uint16)
        cur_w[cursor:end] = np.asarray(ex.target_weights, dtype=np.float32)
        cur_seg[cursor:end] = np.asarray(ex.target_segments, dtype=np.uint8)
        cur_doc[cursor:end] = doc_counter
        cur_worlds.append(ex.world_id)
        cursor = end
        doc_counter += 1
        if not pack_multiple:
            _flush()

    _flush()
    if not rows_inp:
        return (
            np.zeros((0, seq_len), dtype=np.uint16),
            np.zeros((0, seq_len), dtype=np.uint16),
            np.zeros((0, seq_len), dtype=np.float32),
            np.zeros((0, seq_len), dtype=np.uint8),
            np.zeros((0, seq_len), dtype=np.uint16),
            [],
        )
    return (
        np.stack(rows_inp, axis=0),
        np.stack(rows_tgt, axis=0),
        np.stack(rows_w, axis=0),
        np.stack(rows_seg, axis=0),
        np.stack(rows_doc, axis=0),
        row_worlds,
    )


def build_replay_rows_from_stream(
    token_stream: np.ndarray,
    *,
    seq_len: int,
    max_rows: int,
    eos_id: int = EOS_ID,
    pad_id: int = PAD_ID,
    per_row_weight: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Slice a flat `uint16` pretraining shard into `seq_len` replay rows with masked EOS transitions."""
    stride = seq_len + 1
    avail = len(token_stream) // stride
    n_rows = min(max_rows, avail)
    if n_rows <= 0:
        return (
            np.zeros((0, seq_len), dtype=np.uint16),
            np.zeros((0, seq_len), dtype=np.uint16),
            np.zeros((0, seq_len), dtype=np.float32),
            np.zeros((0, seq_len), dtype=np.uint8),
            np.zeros((0, seq_len), dtype=np.uint16),
        )

    raw = np.asarray(token_stream[: n_rows * stride], dtype=np.uint16).reshape(n_rows, stride)
    inp = raw[:, :-1].copy()
    tgt = raw[:, 1:].copy()

    # Document IDs: `<|eos|>` belongs to the document it terminates; transitions FROM `<|eos|>` are masked.
    is_eos = (inp == eos_id).astype(np.int32)
    doc_ids = (np.cumsum(is_eos, axis=1) - is_eos + 1).astype(np.uint16)
    valid = (inp != eos_id) & (inp != pad_id) & (tgt != pad_id)

    segments = np.where(valid, SEG_REPLAY, SEG_PAD).astype(np.uint8)
    counts = valid.sum(axis=1, keepdims=True).astype(np.float32)
    row_w = np.where(counts > 0.0, np.float32(per_row_weight) / np.maximum(counts, np.float32(1.0)), np.float32(0.0))
    weights = np.where(valid, row_w, np.float32(0.0)).astype(np.float32)
    return inp, tgt, weights, segments, doc_ids


def write_packed_pool(
    pool_dir: Path,
    inputs: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    segments: np.ndarray,
    doc_ids: np.ndarray,
    row_worlds: list[list[str]] | None = None,
) -> dict[str, Any]:
    """Persist one packed Osprey pool as memory-mappable binary arrays."""
    pool_dir.mkdir(parents=True, exist_ok=True)
    n_rows, seq_len = inputs.shape
    inputs.astype(np.uint16, copy=False).tofile(pool_dir / "inputs.bin")
    targets.astype(np.uint16, copy=False).tofile(pool_dir / "targets.bin")
    weights.astype(np.float32, copy=False).tofile(pool_dir / "weights.bin")
    segments.astype(np.uint8, copy=False).tofile(pool_dir / "segments.bin")
    doc_ids.astype(np.uint16, copy=False).tofile(pool_dir / "doc_ids.bin")

    useful = int((inputs != PAD_ID).sum())
    supervised = int((weights > 0).sum())
    work_tok = int((segments == SEG_WORK).sum())
    ans_tok = int((segments == SEG_ANSWER).sum())
    replay_tok = int((segments == SEG_REPLAY).sum())

    meta: dict[str, Any] = {
        "rows": int(n_rows),
        "seq_len": int(seq_len),
        "scheduled_positions": int(n_rows * seq_len),
        "useful_input_tokens": useful,
        "supervised_tokens": supervised,
        "work_tokens": work_tok,
        "answer_tokens": ans_tok,
        "replay_tokens": replay_tok,
        "weight_sum": float(weights.sum()),
    }
    if row_worlds is not None:
        (pool_dir / "row_worlds.json").write_text(json.dumps(row_worlds), encoding="utf-8")
        unique_worlds = sorted({w for row in row_worlds for w in row})
        meta["unique_worlds"] = len(unique_worlds)
        meta["worlds_sha256"] = hashlib.sha256("\n".join(unique_worlds).encode("utf-8")).hexdigest()

    (pool_dir / "pool.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


class PackedPoolReader:
    """Zero-copy memory-mapped reader for one Osprey pool (`work`, `direct`, or `replay`)."""

    def __init__(self, pool_dir: Path, *, seed: int = 1729, shuffle: bool = True) -> None:
        self.pool_dir = Path(pool_dir)
        self.meta = json.loads((self.pool_dir / "pool.json").read_text(encoding="utf-8"))
        self.n_rows = int(self.meta["rows"])
        self.seq_len = int(self.meta["seq_len"])
        if self.n_rows <= 0:
            raise ValueError(f"Empty Osprey pool at {pool_dir}")

        shape = (self.n_rows, self.seq_len)
        self.inputs = np.memmap(self.pool_dir / "inputs.bin", dtype=np.uint16, mode="r", shape=shape)
        self.targets = np.memmap(self.pool_dir / "targets.bin", dtype=np.uint16, mode="r", shape=shape)
        self.weights = np.memmap(self.pool_dir / "weights.bin", dtype=np.float32, mode="r", shape=shape)
        self.segments = np.memmap(self.pool_dir / "segments.bin", dtype=np.uint8, mode="r", shape=shape)
        self.doc_ids = np.memmap(self.pool_dir / "doc_ids.bin", dtype=np.uint16, mode="r", shape=shape)

        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.epoch = 0
        self.cursor = 0
        self.rows_drawn = 0
        self._order = self._make_order(0)

    def _make_order(self, epoch: int) -> np.ndarray:
        if not self.shuffle:
            return np.arange(self.n_rows, dtype=np.int64)
        rng = np.random.default_rng(self.seed + 100_003 * epoch)
        return rng.permutation(self.n_rows)

    def next_indices(self, count: int) -> np.ndarray:
        out = np.empty(count, dtype=np.int64)
        filled = 0
        while filled < count:
            if self.cursor >= self.n_rows:
                self.epoch += 1
                self.cursor = 0
                self._order = self._make_order(self.epoch)
            take = min(count - filled, self.n_rows - self.cursor)
            out[filled : filled + take] = self._order[self.cursor : self.cursor + take]
            self.cursor += take
            filled += take
        self.rows_drawn += count
        return out

    def fetch_rows(self, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.array(self.inputs[indices], dtype=np.int64),
            np.array(self.targets[indices], dtype=np.int64),
            np.array(self.weights[indices], dtype=np.float32),
            np.array(self.segments[indices], dtype=np.uint8),
            np.array(self.doc_ids[indices], dtype=np.int64),
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "shuffle": self.shuffle,
            "epoch": self.epoch,
            "cursor": self.cursor,
            "rows_drawn": self.rows_drawn,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.seed = int(state["seed"])
        self.shuffle = bool(state["shuffle"])
        self.epoch = int(state["epoch"])
        self.cursor = int(state["cursor"])
        self.rows_drawn = int(state["rows_drawn"])
        self._order = self._make_order(self.epoch)


@dataclass
class OspreyMicrobatch:
    input_ids: torch.Tensor  # [B, T] long
    targets: torch.Tensor  # [B, T] long
    token_weights: torch.Tensor  # [B, T] float32
    valid_mask: torch.Tensor  # [B, T] bool
    segments: torch.Tensor  # [B, T] uint8
    doc_ids: torch.Tensor  # [B, T] long
    sources: list[str]


@dataclass
class OspreyStepBatch:
    """All microbatches for one optimizer step with global denominators & independent token counters."""

    microbatches: list[OspreyMicrobatch]
    seq_len: int
    global_weight_sum: float
    scheduled_positions: int
    useful_input_tokens: int
    supervised_tokens: int
    work_tokens: int
    answer_tokens: int
    replay_tokens: int


def _allocate_counts(weights: dict[str, float], total: int) -> dict[str, int]:
    """Largest-remainder integer allocation summing exactly to `total`."""
    keys = list(weights.keys())
    s = sum(weights.values())
    exact = [weights[k] / s * total for k in keys]
    floors = [int(x) for x in exact]
    rem = total - sum(floors)
    order = sorted(range(len(keys)), key=lambda i: exact[i] - floors[i], reverse=True)
    for i in order[:rem]:
        floors[i] += 1
    return {k: floors[i] for i, k in enumerate(keys)}


class OspreyStageLoader:
    """Multi-length Osprey loader keeping paired `work`/`direct` rows together within each update."""

    def __init__(
        self,
        data_dir: Path | str,
        *,
        lengths: tuple[int, ...],
        seed: int = 1729,
        split: str = "train",
    ) -> None:
        self.data_dir = Path(data_dir)
        self.manifest = json.loads((self.data_dir / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("schema") != DATA_SCHEMA_VERSION:
            raise ValueError(
                f"Expected Osprey dataset schema {DATA_SCHEMA_VERSION!r}, got {self.manifest.get('schema')!r}"
            )
        self.split = split
        self.seed = int(seed)
        self.pools: dict[int, dict[str, PackedPoolReader]] = {}
        for seq_len in sorted(set(lengths)):
            tier = self.data_dir / f"len_{seq_len}" / split
            # Keep `work` and `direct` on the SAME shuffle seed when they have equal row counts
            # so lockstep paired world examples stay aligned within the same update!
            work_pool = PackedPoolReader(tier / "work", seed=self.seed + seq_len * 3 + 1, shuffle=(split == "train"))
            direct_pool = PackedPoolReader(tier / "direct", seed=self.seed + seq_len * 3 + 1, shuffle=(split == "train"))
            replay_pool = PackedPoolReader(tier / "replay", seed=self.seed + seq_len * 3 + 2, shuffle=(split == "train"))
            self.pools[seq_len] = {"work": work_pool, "direct": direct_pool, "replay": replay_pool}

    def next_step_batch(
        self,
        *,
        seq_len: int,
        micro_batch_size: int,
        grad_accum: int,
        mix_weights: dict[str, float],
        device: torch.device | str,
    ) -> OspreyStepBatch:
        """Draw one global update's microbatches with paired work/direct rows co-located."""
        global_seqs = micro_batch_size * grad_accum
        counts = _allocate_counts(mix_weights, global_seqs)
        tier = self.pools[seq_len]

        # When work & direct pools are lockstep paired (same n_rows), pull matched indices for the overlap
        # so paired reasoning & direct examples of the same worlds always land in the same update!
        n_work = counts.get("work", 0)
        n_direct = counts.get("direct", 0)
        n_replay = counts.get("replay", 0)
        work_pool, direct_pool, replay_pool = tier["work"], tier["direct"], tier["replay"]

        n_paired = min(n_work, n_direct) if work_pool.n_rows == direct_pool.n_rows else 0
        rows_data: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

        if n_paired > 0:
            paired_idx = work_pool.next_indices(n_paired)
            # Advance direct_pool cursor in lockstep for paired items.
            direct_pool.cursor = work_pool.cursor
            direct_pool.epoch = work_pool.epoch
            direct_pool._order = work_pool._order
            direct_pool.rows_drawn += n_paired
            w_arrs = work_pool.fetch_rows(paired_idx)
            d_arrs = direct_pool.fetch_rows(paired_idx)
            for i in range(n_paired):
                rows_data.append(("work", *(a[i] for a in w_arrs)))
                rows_data.append(("direct", *(a[i] for a in d_arrs)))

        rem_w = n_work - n_paired
        if rem_w > 0:
            idx_w = work_pool.next_indices(rem_w)
            w_arrs = work_pool.fetch_rows(idx_w)
            for i in range(rem_w):
                rows_data.append(("work", *(a[i] for a in w_arrs)))

        rem_d = n_direct - n_paired
        if rem_d > 0:
            idx_d = direct_pool.next_indices(rem_d)
            d_arrs = direct_pool.fetch_rows(idx_d)
            for i in range(rem_d):
                rows_data.append(("direct", *(a[i] for a in d_arrs)))

        if n_replay > 0:
            idx_r = replay_pool.next_indices(n_replay)
            r_arrs = replay_pool.fetch_rows(idx_r)
            for i in range(n_replay):
                rows_data.append(("replay", *(a[i] for a in r_arrs)))

        assert len(rows_data) == global_seqs

        dev = torch.device(device)
        mbs: list[OspreyMicrobatch] = []
        global_weight_sum = 0.0
        useful_total = 0
        sup_total = 0
        work_tok_total = 0
        ans_tok_total = 0
        replay_tok_total = 0

        for m in range(grad_accum):
            chunk = rows_data[m * micro_batch_size : (m + 1) * micro_batch_size]
            sources = [r[0] for r in chunk]
            inp = torch.from_numpy(np.stack([r[1] for r in chunk], axis=0)).to(dev, dtype=torch.long)
            tgt = torch.from_numpy(np.stack([r[2] for r in chunk], axis=0)).to(dev, dtype=torch.long)
            tw = torch.from_numpy(np.stack([r[3] for r in chunk], axis=0)).to(dev, dtype=torch.float32)
            seg = torch.from_numpy(np.stack([r[4] for r in chunk], axis=0)).to(dev, dtype=torch.uint8)
            doc = torch.from_numpy(np.stack([r[5] for r in chunk], axis=0)).to(dev, dtype=torch.long)
            valid = tw > 0.0

            global_weight_sum += float(tw.sum().item())
            useful_total += int((inp != PAD_ID).sum().item())
            sup_total += int(valid.sum().item())
            work_tok_total += int((seg == SEG_WORK).sum().item())
            ans_tok_total += int((seg == SEG_ANSWER).sum().item())
            replay_tok_total += int((seg == SEG_REPLAY).sum().item())
            mbs.append(
                OspreyMicrobatch(
                    input_ids=inp,
                    targets=tgt,
                    token_weights=tw,
                    valid_mask=valid,
                    segments=seg,
                    doc_ids=doc,
                    sources=sources,
                )
            )

        return OspreyStepBatch(
            microbatches=mbs,
            seq_len=seq_len,
            global_weight_sum=global_weight_sum,
            scheduled_positions=global_seqs * seq_len,
            useful_input_tokens=useful_total,
            supervised_tokens=sup_total,
            work_tokens=work_tok_total,
            answer_tokens=ans_tok_total,
            replay_tokens=replay_tok_total,
        )

    def validation_batches(
        self,
        *,
        seq_len: int,
        max_rows_per_pool: int = 8,
        device: torch.device | str = "cpu",
    ) -> dict[str, list[OspreyMicrobatch]]:
        """Load fixed held-out validation microbatches (batch size 1) for a length tier."""
        dev = torch.device(device)
        out: dict[str, list[OspreyMicrobatch]] = {}
        tier = self.pools[seq_len]
        for pool_name in ("work", "direct", "replay"):
            reader = tier[pool_name]
            n = min(max_rows_per_pool, reader.n_rows)
            idx = np.arange(n, dtype=np.int64)
            arrs = reader.fetch_rows(idx)
            mbs: list[OspreyMicrobatch] = []
            for i in range(n):
                inp = torch.from_numpy(arrs[0][i : i + 1]).to(dev, dtype=torch.long)
                tgt = torch.from_numpy(arrs[1][i : i + 1]).to(dev, dtype=torch.long)
                tw = torch.from_numpy(arrs[2][i : i + 1]).to(dev, dtype=torch.float32)
                seg = torch.from_numpy(arrs[3][i : i + 1]).to(dev, dtype=torch.uint8)
                doc = torch.from_numpy(arrs[4][i : i + 1]).to(dev, dtype=torch.long)
                mbs.append(
                    OspreyMicrobatch(
                        input_ids=inp,
                        targets=tgt,
                        token_weights=tw,
                        valid_mask=(tw > 0.0),
                        segments=seg,
                        doc_ids=doc,
                        sources=[pool_name],
                    )
                )
            out[pool_name] = mbs
        return out

    def state_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "split": self.split,
            "pools": {
                str(length): {name: r.state_dict() for name, r in pool_map.items()}
                for length, pool_map in self.pools.items()
            },
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for length_s, pool_map in state["pools"].items():
            length = int(length_s)
            if length not in self.pools:
                continue
            for name, pstate in pool_map.items():
                self.pools[length][name].load_state_dict(pstate)
