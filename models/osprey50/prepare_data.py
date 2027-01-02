"""Build and audit versioned multi-length Osprey-50M training & evaluation datasets (`osprey_packed_v1`).

Usage:
  python -m models.osprey50.prepare_data --profile pilot_8k --out-dir data/osprey50_pilot_8k
  python -m models.osprey50.prepare_data --profile scratch_32k --out-dir ~/Projects/hula_shards/osprey50_32k \
      --replay-shards-dir ~/Projects/hula_shards/shards_8k_nextgen_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from models.osprey50.config import CONTROL_TOKEN_IDS
from models.osprey50.data import (
    DATA_SCHEMA_VERSION,
    DEFAULT_TOKENIZER_PATH,
    EncodedExample,
    build_replay_rows_from_stream,
    encode_world_example,
    load_osprey_tokenizer,
    pack_examples_into_rows,
    write_packed_pool,
)
from models.osprey50.dataset import (
    FAMILIES,
    PLACEMENTS,
    OspreyWorldExample,
    generate_world_triple,
)

# Profile specs: (seq_len, train_rows_per_pool, val_rows_per_pool, work_cap, answer_cap, eval_dev_worlds_per_family)
PROFILES: dict[str, dict[str, Any]] = {
    "smoke": {
        "tiers": [
            (2048, 24, 4, 256, 64),
            (4096, 16, 4, 512, 128),
            (8192, 16, 4, 512, 128),
        ],
        "eval_dev_worlds_per_family": 8,
        "eval_test_worlds_per_family": 8,
    },
    "pilot_8k": {
        # Covers the 1,526-update (100M-pos) Raptor-adapted 8K pilot with headroom:
        # 2K: 382*32=12,224 rows (60% work=7,334; 20% direct=2,445; 20% replay=2,445)
        # 4K: 381*16=6,096 rows  (60% work=3,658; 20% direct=1,219; 20% replay=1,219)
        # 8K: 763*8 =6,104 rows  (60% work=3,662; 20% direct=1,221; 20% replay=1,221)
        "tiers": [
            (2048, 8_000, 32, 256, 64),
            (4096, 4_200, 24, 512, 128),
            (8192, 4_200, 24, 512, 128),
        ],
        "eval_dev_worlds_per_family": 200,
        "eval_test_worlds_per_family": 250,
    },
    "scratch_32k": {
        # Covers the full 15,259-update (1,000,013,824-pos) 2K->8K->16K->32K curriculum:
        # 2K:  10,681*32 = 341,792 rows (80% replay=273,434; 15% work=51,269; 5% direct=17,090)
        # 8K:   1,526*8  =  12,208 rows (60/20/20)
        # 16K:  1,526*4  =   6,104 rows (60/20/20)
        # 32K:  1,526*2  =   3,052 rows (60/20/20)
        "tiers": [
            (2048, 56_000, 48, 256, 64),
            (8192, 8_000, 32, 512, 128),
            (16384, 4_200, 24, 2048, 256),
            (32768, 2_200, 16, 4096, 512),
        ],
        "replay_rows_override": {2048: 280_000, 8192: 3_000, 16384: 1_600, 32768: 900},
        "eval_dev_worlds_per_family": 200,
        "eval_test_worlds_per_family": 250,
    },
}


def _load_replay_stream(
    replay_shards_dir: Path | None,
    *,
    split: str,
    needed_tokens: int,
    tokenizer: Any,
    seed: int,
) -> np.ndarray:
    """Gather flat `uint16` replay tokens from existing Hula shard pools (or synthetic fallback)."""
    if replay_shards_dir is not None and replay_shards_dir.is_dir():
        # Prefer standard prose/code/math/lua stream pools with per-tier shard ordering & overflow pass.
        rng = np.random.default_rng(seed)
        candidate_domains = ("prose_dclm", "prose", "finemath", "code", "science", "lua_oss", "lua_starcoder_clean")
        chunks: list[np.ndarray] = []
        collected = 0
        per_dom = max(1, math.ceil(needed_tokens / len(candidate_domains)))
        leftovers: list[tuple[Path, int]] = []
        for dom in candidate_domains:
            dom_dir = replay_shards_dir / dom / split
            if not dom_dir.is_dir():
                continue
            bins = sorted(b for b in dom_dir.glob("*.bin") if not b.name.endswith(".role.bin"))
            if len(bins) > 1:
                bins = [bins[int(i)] for i in rng.permutation(len(bins))]
            dom_taken = 0
            for bpath in bins:
                arr = np.memmap(bpath, dtype=np.uint16, mode="r")
                take = min(len(arr), per_dom - dom_taken)
                if take > 0:
                    chunks.append(np.array(arr[:take], dtype=np.uint16))
                    dom_taken += take
                    collected += take
                if take < len(arr):
                    leftovers.append((bpath, take))
                if dom_taken >= per_dom:
                    break
        if collected < needed_tokens and leftovers:
            for bpath, offset in leftovers:
                if collected >= needed_tokens:
                    break
                arr = np.memmap(bpath, dtype=np.uint16, mode="r")
                take = min(len(arr) - offset, needed_tokens - collected)
                if take > 0:
                    chunks.append(np.array(arr[offset : offset + take], dtype=np.uint16))
                    collected += take
        if chunks and collected >= needed_tokens:
            return np.concatenate(chunks, axis=0)[:needed_tokens]
        if chunks:
            # Tile deterministically if the shard split (e.g., val) is smaller than requested.
            cat = np.concatenate(chunks, axis=0)
            reps = math.ceil(needed_tokens / len(cat))
            return np.tile(cat, reps)[:needed_tokens]

    # Self-contained offline fallback (for smoke tests and CI without external shard volumes).
    rng = np.random.default_rng(seed + (0 if split == "train" else 999_991))
    samples = [
        "local function sum_range(n)\n  local total = 0\n  for i = 1, n do total = total + i end\n  return total\nend\n",
        "The ledger reconciliation checks each opening balance against confirmed credits, debits, and amendments.\n",
        "A bounded sliding window keeps local attention linear in sequence length while global keys remain invariant.\n",
        "function clamp(x, lo, hi) if x < lo then return lo elseif x > hi then return hi else return x end end\n",
    ]
    encoded_docs = [tokenizer.encode(s, add_special_tokens=False).ids + [1] for s in samples]
    buf: list[int] = []
    while len(buf) < needed_tokens:
        doc = encoded_docs[int(rng.integers(0, len(encoded_docs)))]
        buf.extend(doc)
    return np.asarray(buf[:needed_tokens], dtype=np.uint16)


def _target_prompt_budget(seq_len: int, work_cap: int, answer_cap: int, idx: int) -> tuple[int, str, int]:
    """Vary evidence distance and chain depth independently, including short-trace/long-prompt & vice versa."""
    max_prompt = seq_len - work_cap - answer_cap - 4
    placement = PLACEMENTS[idx % len(PLACEMENTS)]
    # Mix full-length prompts (~60-85% of max_prompt) with shorter deep-chain prompts (~15-35%).
    bucket = idx % 5
    if placement == "near" or bucket == 0:
        # Short prompt with deeper reasoning chain!
        target_p = max(160, min(max_prompt - 64, int(max_prompt * 0.20)))
        depth = 4 + (idx % 3)
    elif placement == "long_prompt_short_trace" or bucket == 1:
        # Long prompt with short trace!
        target_p = max(256, int(max_prompt * 0.82))
        depth = 2
    else:
        frac = (0.45, 0.65, 0.80)[(bucket - 2) % 3]
        target_p = max(200, int(max_prompt * frac))
        depth = 2 + (idx % 4)
    return min(target_p, max_prompt - 32), placement, depth


def _generate_encoded_pair_stream(
    *,
    split: str,
    seq_len: int,
    target_rows: int,
    work_cap: int,
    answer_cap: int,
    tokenizer: Any,
    seed: int,
    world_offset: int,
) -> tuple[list[EncodedExample], list[EncodedExample], int]:
    """Generate paired `(work_examples, direct_examples)` aligned 1-to-1 by `(world_id, variant)`."""
    work_exs: list[EncodedExample] = []
    direct_exs: list[EncodedExample] = []
    max_prompt = seq_len - work_cap - answer_cap - 4
    w_idx = world_offset

    # Generate complete base/edit/control triples; pack 1-to-1 so work & direct stay lockstep paired.
    while len(work_exs) < target_rows:
        family = FAMILIES[w_idx % len(FAMILIES)]
        target_p, placement, depth = _target_prompt_budget(seq_len, work_cap, answer_cap, w_idx)
        # Back off prompt budget or chain depth smoothly if exact tokenization exceeds caps.
        cur_target_p = target_p
        cur_depth = depth
        for _attempt in range(6):
            triple = generate_world_triple(
                split=split,
                family=family,
                world_index=w_idx,
                seed=seed,
                target_prompt_tokens=cur_target_p,
                placement=placement,
                chain_depth=cur_depth,
            )
            try:
                w_batch = [
                    encode_world_example(
                        triple[v], tokenizer, mode="work", max_seq_len=seq_len, work_cap=work_cap, answer_cap=answer_cap
                    )
                    for v in ("base", "edit", "control")
                ]
                d_batch = [
                    encode_world_example(
                        triple[v], tokenizer, mode="direct", max_seq_len=seq_len, work_cap=work_cap, answer_cap=answer_cap
                    )
                    for v in ("base", "edit", "control")
                ]
                break
            except ValueError as exc:
                if "Work (" in str(exc) and cur_depth > 2:
                    cur_depth -= 1
                else:
                    cur_target_p = max(64, int(cur_target_p * 0.75))
        else:
            raise RuntimeError(f"Failed to fit example into seq_len={seq_len} (max_prompt={max_prompt})")

        for we, de in zip(w_batch, d_batch, strict=True):
            work_exs.append(we)
            direct_exs.append(de)
            if len(work_exs) >= target_rows:
                break
        w_idx += 1

    return work_exs, direct_exs, w_idx


def _write_eval_jsonl(
    path: Path,
    *,
    split: str,
    seq_len: int,
    work_cap: int,
    answer_cap: int,
    worlds_per_family: int,
    tokenizer: Any,
    seed: int,
    world_offset: int,
) -> dict[str, Any]:
    """Emit held-out counterfactual evaluation triples (base, edit, control) + oracle/no-evidence flags."""
    path.parent.mkdir(parents=True, exist_ok=True)
    world_ids: set[str] = set()
    rows_written = 0
    w_idx = world_offset
    with path.open("w", encoding="utf-8") as f:
        for fam in FAMILIES:
            for k in range(worlds_per_family):
                # Sweep placements evenly across early / middle / late / spread.
                placement = ("early", "middle", "late", "spread")[k % 4]
                depth = 2 + (k % 3)
                max_prompt = seq_len - work_cap - answer_cap - 4
                target_p = int(max_prompt * 0.75)
                cur_p = target_p
                cur_d = depth
                for _ in range(6):
                    triple = generate_world_triple(
                        split=split,
                        family=fam,
                        world_index=w_idx,
                        seed=seed,
                        target_prompt_tokens=cur_p,
                        placement=placement,
                        chain_depth=cur_d,
                    )
                    # Verify base fits comfortably within seq_len.
                    try:
                        encode_world_example(
                            triple["base"],
                            tokenizer,
                            mode="work",
                            max_seq_len=seq_len,
                            work_cap=work_cap,
                            answer_cap=answer_cap,
                        )
                        break
                    except ValueError as exc:
                        if "Work (" in str(exc) and cur_d > 2:
                            cur_d -= 1
                        else:
                            cur_p = max(64, int(cur_p * 0.75))
                oracle = generate_world_triple(
                    split=split,
                    family=fam,
                    world_index=w_idx,
                    seed=seed,
                    target_prompt_tokens=cur_p,
                    placement=placement,
                    chain_depth=cur_d,
                    oracle_only=True,
                )
                no_ev = generate_world_triple(
                    split=split,
                    family=fam,
                    world_index=w_idx,
                    seed=seed,
                    target_prompt_tokens=cur_p,
                    placement=placement,
                    chain_depth=cur_d,
                    remove_evidence=True,
                )
                record = {
                    "world_id": triple["base"].world_id,
                    "split": split,
                    "family": fam,
                    "seq_len": seq_len,
                    "work_cap": work_cap,
                    "answer_cap": answer_cap,
                    "placement": placement,
                    "chain_depth": depth,
                    "base": triple["base"].to_dict(),
                    "edit": triple["edit"].to_dict(),
                    "control": triple["control"].to_dict(),
                    "oracle_base": oracle["base"].to_dict(),
                    "evidence_removed_base": no_ev["base"].to_dict(),
                }
                f.write(json.dumps(record) + "\n")
                world_ids.add(triple["base"].world_id)
                rows_written += 1
                w_idx += 1

    return {
        "path": str(path),
        "worlds": rows_written,
        "episodes": rows_written * 3,
        "worlds_sha256": hashlib.sha256("\n".join(sorted(world_ids)).encode("utf-8")).hexdigest(),
    }


def build_osprey_dataset(
    *,
    profile: str,
    out_dir: Path,
    tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
    replay_shards_dir: Path | None = None,
    seed: int = 1729,
) -> dict[str, Any]:
    """Build all length tiers, replay pools, and disjoint dev/test eval files, writing `manifest.json`."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile {profile!r}; expected one of {sorted(PROFILES)}")
    spec = PROFILES[profile]
    tok, tok_sha = load_osprey_tokenizer(tokenizer_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    replay_override: dict[int, int] = spec.get("replay_rows_override", {})
    tiers_manifest: dict[str, Any] = {}
    eval_manifest: dict[str, Any] = {}

    train_world_cursor = 0
    val_world_cursor = 0
    dev_world_cursor = 0
    test_world_cursor = 0

    train_worlds_all: set[str] = set()
    val_worlds_all: set[str] = set()

    for seq_len, train_rows, val_rows, work_cap, answer_cap in spec["tiers"]:
        tier_meta: dict[str, Any] = {
            "seq_len": seq_len,
            "work_cap": work_cap,
            "answer_cap": answer_cap,
            "max_reasoning_prompt": seq_len - work_cap - answer_cap - 4,
            "splits": {},
        }
        for split, n_rows in (("train", train_rows), ("val", val_rows)):
            cursor = train_world_cursor if split == "train" else val_world_cursor
            w_exs, d_exs, next_cursor = _generate_encoded_pair_stream(
                split="train" if split == "train" else "dev",
                seq_len=seq_len,
                target_rows=n_rows,
                work_cap=work_cap,
                answer_cap=answer_cap,
                tokenizer=tok,
                seed=seed + seq_len,
                world_offset=cursor,
            )
            if split == "train":
                train_world_cursor = next_cursor
            else:
                val_world_cursor = next_cursor

            # Keep pack_multiple=False so work and direct stay 1-to-1 lockstep aligned per row!
            w_packed = pack_examples_into_rows(w_exs, seq_len=seq_len, pack_multiple=False)
            d_packed = pack_examples_into_rows(d_exs, seq_len=seq_len, pack_multiple=False)

            w_world_set = {w for row in w_packed[5] for w in row}
            if split == "train":
                train_worlds_all.update(w_world_set)
            else:
                val_worlds_all.update(w_world_set)

            n_replay = replay_override.get(seq_len, n_rows) if split == "train" else val_rows
            replay_stream = _load_replay_stream(
                replay_shards_dir,
                split=split,
                needed_tokens=n_replay * (seq_len + 1),
                tokenizer=tok,
                seed=seed + seq_len * 17,
            )
            r_packed = build_replay_rows_from_stream(
                replay_stream,
                seq_len=seq_len,
                max_rows=n_replay,
            )

            split_dir = out_dir / f"len_{seq_len}" / split
            tier_meta["splits"][split] = {
                "work": write_packed_pool(split_dir / "work", *w_packed),
                "direct": write_packed_pool(split_dir / "direct", *d_packed),
                "replay": write_packed_pool(split_dir / "replay", *r_packed),
            }
            del w_exs, d_exs, w_packed, d_packed, replay_stream, r_packed

        tiers_manifest[str(seq_len)] = tier_meta

        # Build held-out dev and test counterfactual eval files for each length tier.
        eval_dir = out_dir / "eval"
        dev_info = _write_eval_jsonl(
            eval_dir / f"dev_{seq_len}.jsonl",
            split="dev",
            seq_len=seq_len,
            work_cap=work_cap,
            answer_cap=answer_cap,
            worlds_per_family=int(spec["eval_dev_worlds_per_family"]),
            tokenizer=tok,
            seed=seed + 50_000 + seq_len,
            world_offset=dev_world_cursor + 100_000,
        )
        dev_world_cursor += int(spec["eval_dev_worlds_per_family"]) * len(FAMILIES)

        test_info = _write_eval_jsonl(
            eval_dir / f"test_{seq_len}.jsonl",
            split="test",
            seq_len=seq_len,
            work_cap=work_cap,
            answer_cap=answer_cap,
            worlds_per_family=int(spec["eval_test_worlds_per_family"]),
            tokenizer=tok,
            seed=seed + 90_000 + seq_len,
            world_offset=test_world_cursor,
        )
        test_world_cursor += int(spec["eval_test_worlds_per_family"]) * len(FAMILIES)
        eval_manifest[str(seq_len)] = {"dev": dev_info, "test": test_info}

    # Strict cross-split world decontamination assertion.
    overlap = train_worlds_all & val_worlds_all
    if overlap:
        raise RuntimeError(f"Cross-split world leakage detected: {len(overlap)} shared worlds")

    manifest = {
        "schema": DATA_SCHEMA_VERSION,
        "profile": profile,
        "seed": seed,
        "tokenizer_path": str(tokenizer_path),
        "tokenizer_sha256": tok_sha,
        "control_tokens": CONTROL_TOKEN_IDS,
        "families": list(FAMILIES),
        "replay_shards_dir": str(replay_shards_dir) if replay_shards_dir else None,
        "tiers": tiers_manifest,
        "eval": eval_manifest,
        "cross_split_world_overlap": 0,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=sorted(PROFILES), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER_PATH)
    parser.add_argument("--replay-shards-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args(argv)

    manifest = build_osprey_dataset(
        profile=args.profile,
        out_dir=args.out_dir,
        tokenizer_path=args.tokenizer,
        replay_shards_dir=args.replay_shards_dir,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "schema": manifest["schema"],
                "profile": manifest["profile"],
                "out_dir": str(args.out_dir),
                "tokenizer_sha256": manifest["tokenizer_sha256"],
                "tiers": {
                    k: {
                        s: {p: m["rows"] for p, m in sp.items()}
                        for s, sp in v["splits"].items()
                    }
                    for k, v in manifest["tiers"].items()
                },
                "cross_split_world_overlap": manifest["cross_split_world_overlap"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
