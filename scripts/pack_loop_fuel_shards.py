#!/usr/bin/env python3
"""Pack audited `data/loop_fuel/release_v1` into 2048-token binpack shards with 4-role sidecars.

Matches `DomainShardStream` (`uint16 .bin` + `uint8 .role.bin` + `manifest.json`, stride `2049`,
`ROLE_PAD=0`, `ROLE_PROMPT=1`, `ROLE_ANSWER=2`, `ROLE_EOS=3`).
Path A rendering: `word_math_steps` is packed in compact-trace mode (`d=0`); all 9 other families
are packed in direct zero-CoT mode (`d=L`) for Stage 1.5 WSD cooldown.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.loop_fuel.schema import MATH, ROOT, TOKENIZER, sides
from scripts.prepare_icot_data import render_icot_target
from shared.data import ROLE_ANSWER, ROLE_EOS, ROLE_PAD, ROLE_PROMPT

BLOCK_SIZE = 2048
STRIDE = BLOCK_SIZE + 1


def pack_split(
    jsonl_path: Path,
    out_dir: Path,
    domain_name: str,
    tok: Tokenizer,
    *,
    seed: int = 20261226,
) -> dict:
    eos_id = tok.token_to_id("<|eos|>")
    pad_id = tok.token_to_id("<|pad|>")
    assert eos_id is not None and pad_id is not None

    docs: list[tuple[list[int], list[int]]] = []
    dropped = 0
    with jsonl_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            item = json.loads(line)
            fam = item["family"]
            for row in sides(item):
                p_ids = tok.encode(row["prompt"], add_special_tokens=False).ids
                if fam == MATH:
                    tr_part, ans_part = render_icot_target(row["trace"], row["answer"], 0)
                    a_ids = tok.encode(tr_part + ans_part, add_special_tokens=False).ids
                else:
                    a_ids = tok.encode(row["answer"], add_special_tokens=False).ids
                seq = p_ids + a_ids + [eos_id]
                if len(seq) > STRIDE or not p_ids or not a_ids:
                    dropped += 1
                    continue
                roles = [ROLE_PROMPT] * len(p_ids) + [ROLE_ANSWER] * len(a_ids) + [ROLE_EOS]
                docs.append((seq, roles))

    rng = random.Random(seed)
    rng.shuffle(docs)

    blocks_tok: list[np.ndarray] = []
    blocks_role: list[np.ndarray] = []
    cur_t: list[int] = []
    cur_r: list[int] = []

    def flush_block() -> None:
        nonlocal cur_t, cur_r
        if not cur_t:
            return
        rem = STRIDE - len(cur_t)
        if rem > 0:
            cur_t.extend([pad_id] * rem)
            cur_r.extend([ROLE_PAD] * rem)
        blocks_tok.append(np.asarray(cur_t, dtype=np.uint16))
        blocks_role.append(np.asarray(cur_r, dtype=np.uint8))
        cur_t, cur_r = [], []

    for seq, roles in docs:
        if len(cur_t) + len(seq) > STRIDE:
            flush_block()
        cur_t.extend(seq)
        cur_r.extend(roles)
    flush_block()

    out_dir.mkdir(parents=True, exist_ok=True)
    tok_arr = np.concatenate(blocks_tok)
    role_arr = np.concatenate(blocks_role)
    bin_name = f"{domain_name}_0000.bin"
    role_name = f"{domain_name}_0000.role.bin"
    tok_arr.tofile(out_dir / bin_name)
    role_arr.tofile(out_dir / role_name)

    manifest = {
        "domain": domain_name,
        "dtype": "uint16",
        "vocab_size": tok.get_vocab_size(),
        "eos_id": eos_id,
        "total_tokens": int(tok_arr.size),
        "total_docs": len(docs),
        "shards": [{"file": bin_name, "tokens": int(tok_arr.size), "role_file": role_name}],
        "pack_mode": "binpack",
        "block_size": BLOCK_SIZE,
        "block_stride": STRIDE,
        "pad_id": pad_id,
        "has_roles": True,
        "total_blocks": len(blocks_tok),
        "dropped_too_long": dropped,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", type=Path, default=ROOT / "data/loop_fuel/release_v1")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path.home() / "Projects/hula_shards/shards_8k/loop_fuel_2048",
    )
    ap.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(args.tokenizer))
    train_m = pack_split(args.corpus / "train.jsonl", args.out / "train", "loop_fuel_train", tok, seed=args.seed)
    val_m = pack_split(args.corpus / "val.jsonl", args.out / "val", "loop_fuel_val", tok, seed=args.seed + 1)
    print(json.dumps({"train": train_m, "val": val_m}, indent=2))


if __name__ == "__main__":
    main()
