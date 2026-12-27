"""Build the isolated Kestrel v3 training pools. Never mutate the v2 shards."""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from scripts.generate_prontoqa_pretrain import (
    DEFAULT_SEALED_DIR,
    generate_pretrain_prontoqa,
)
from scripts.prepare_mantis_1b_data import _bucket, _format_openfrontier_row
from scripts.prepare_trapdoor_data import _iter_jsonl, _sha256

BASE = Path.home() / "Projects/hula_shards"
TOKENIZER = Path("data/lua_sft/tokenizer.json")
TOKENIZER_SHA = "de37056106f0516cc6233a49e0c1029c9f17b55be51486ea8f914774f9d2a16d"
T = 2048
REUSED = (
    "prose_dclm",
    "prose",
    "finemath",
    "science",
    "code",
    "lua_starcoder",
    "lua_oss",
    "synth_2048",
    "loop_fuel_2048",
)


def pack(src, dest, paired):
    subprocess.run(
        [
            "target/release/hula-pack",
            "--tokenizer",
            TOKENIZER,
            "--inputs",
            src,
            "--out-dir",
            dest,
            "--domain",
            dest.parent.name + "_" + dest.name,
            "--pack-mode",
            "binpack",
            "--block-size",
            str(T),
            "--emit-roles",
            *(["--paired-mode"] if paired else []),
        ],
        check=True,
    )


def lua_code(prompt):
    for head, tail in (
        ("-- Predict Lua 5.4 return value\n", "\n-- Output:"),
        ("Lua:\n", "\nResult:"),
        ("", "\nOutput:"),
    ):
        if prompt.startswith(head) and prompt.endswith(tail):
            return prompt[len(head) : -len(tail)]
    raise ValueError("Unknown Lua prompt frame")


def build_lua(stage, out):
    raw = stage / "lua"
    subprocess.run(
        [
            "target/release/hula-synth",
            "--mode",
            "lua-exec",
            "--out-dir",
            raw,
            "--train-bytes",
            "480000000",
            "--eval-per-task",
            "1000",
        ],
        check=True,
    )
    # Pin the existing evaluation bank even if the installed generator changed.
    seen = set()
    for filename in ("val_id.jsonl", "test_ood.jsonl"):
        for row in _iter_jsonl(Path("data/loop_fuel/lua_eval_v1/eval") / filename):
            seen.add(hashlib.sha256(row["code"].encode()).digest())
    report = {}
    with (stage / "verify.jsonl").open("w") as verify:
        for split, source in (("train_easy", "train_easy"), ("train", "train_full")):
            for paired in (True, False):
                domain = "lua_exec_pairs_2048" if paired else "lua_exec_2048"
                dest = out / domain / split
                clean = stage / (domain + "_" + split + ".jsonl")
                files = sorted(
                    (raw / source).glob(
                        "pairs.jsonl.zst" if paired else "single_*.jsonl.zst"
                    )
                )
                kept = skipped = 0
                with clean.open("w") as fh:
                    for path in files:
                        for row in _iter_jsonl(path):
                            parts = [row["a"], row["b"]] if paired else [row]
                            codes = [lua_code(part["prompt"]) for part in parts]
                            keys = {hashlib.sha256(c.encode()).digest() for c in codes}
                            if len(keys) != len(parts) or not keys.isdisjoint(seen):
                                skipped += 1
                                continue
                            seen.update(keys)
                            if kept < 1500:
                                for code, part in zip(codes, parts, strict=True):
                                    print(
                                        json.dumps(
                                            {"code": code, "answer": part["answer"]}
                                        ),
                                        file=verify,
                                    )
                            print(json.dumps(row), file=fh)
                            kept += 1
                report[f"{domain}/{split}"] = {"kept": kept, "skipped": skipped}
                pack(clean, dest, paired)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.verify_lua_exec_wasm",
            "--jsonl",
            stage / "verify.jsonl",
        ],
        check=True,
    )
    return report


def trace_windows(ids, roles, width=T):
    """Adjacent windows share only the last lookahead token. Never add a false EOS."""
    for start in range(0, len(ids) - 1, width):
        tokens = ids[start : start + width + 1]
        labels = roles[start : start + width + 1]
        pad = width + 1 - len(tokens)
        yield tokens + [2] * pad, labels + [0] * pad


def build_traces(dest):
    path = (
        Path.home()
        / "Projects/trainingdata/OpenFrontier-10K/data/default/train-00000-of-00001.parquet"
    )
    table = pq.read_table(
        path, columns=["id", "prompt", "reasoning", "solution", "verified"]
    )
    rows = table.to_pylist()
    # Use the v2 split assignment and also exclude duplicate held-out prompts.
    held = {
        r["prompt"].strip()
        for r in rows
        if r["prompt"] and _bucket(str(r["id"]), 20) == 0
    }
    random.Random(1729).shuffle(rows)
    tok = Tokenizer.from_file(str(TOKENIZER))
    dest.mkdir(parents=True)
    n_docs = blocks = long_docs = valid = 0
    pending, labels = [], []
    with (dest / "tokens.bin").open("wb") as tf, (dest / "roles.bin").open("wb") as rf:
        for row in rows:
            example = _format_openfrontier_row(row)
            if not example or row["prompt"].strip() in held:
                continue
            held.add(row["prompt"].strip())
            prompt = example["prompt"]
            enc = tok.encode(prompt + example["answer"], add_special_tokens=False)
            ids = enc.ids + [1]
            if 1 in ids[:-1] or 2 in ids:
                raise ValueError("Unexpected special token inside OpenFrontier trace")
            roles = [1 if end <= len(prompt) else 2 for _, end in enc.offsets] + [3]
            # Keep independent short examples together. Long traces get continuation
            # windows and only the final window carries an EOS target.
            if pending and len(pending) + len(ids) > T + 1:
                for x, r in trace_windows(pending, labels):
                    np.asarray(x, dtype=np.uint16).tofile(tf)
                    np.asarray(r, dtype=np.uint8).tofile(rf)
                    blocks += 1
                pending = []
                labels = []
            pending.extend(ids)
            labels.extend(roles)
            n_docs += 1
            long_docs += int(len(ids) > T + 1)
            valid += len(ids) - 1
        if not n_docs:
            raise ValueError("No OpenFrontier documents")
        for x, r in trace_windows(pending, labels):
            np.asarray(x, dtype=np.uint16).tofile(tf)
            np.asarray(r, dtype=np.uint8).tofile(rf)
            blocks += 1
    m = {
        "domain": "openfrontier_train",
        "pack_mode": "binpack",
        "has_roles": True,
        "block_stride": T + 1,
        "block_size": T,
        "total_blocks": blocks,
        "continuations": True,
        "total_docs": n_docs,
        "long_docs": long_docs,
        "valid_targets": valid,
        "total_tokens": blocks * (T + 1),
        "dtype": "uint16",
        "eos_id": 1,
        "pad_id": 2,
        "vocab_size": 8192,
        "shards": [
            {"file": "tokens.bin", "role_file": "roles.bin", "tokens": blocks * (T + 1)}
        ],
    }
    (dest / "manifest.json").write_text(json.dumps(m, indent=2))
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=BASE / "shards_8k")
    parser.add_argument("--output", type=Path, default=BASE / "kestrel_v3_train")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if _sha256(TOKENIZER) != TOKENIZER_SHA:
        raise ValueError("Wrong tokenizer")
    for split in ("dev", "test_depth", "test_in_range"):
        for name in ("prompts.jsonl", "keys.jsonl"):
            if not (DEFAULT_SEALED_DIR / split / name).is_file():
                raise FileNotFoundError(f"Missing ProntoQA exclusions for {split}")
    os.nice(12)
    os.environ["RAYON_NUM_THREADS"] = "4"
    with tempfile.TemporaryDirectory(dir=args.output.parent) as work:
        stage = Path(work)
        out = stage / "expanded"
        for domain in REUSED:
            (out / domain).mkdir(parents=True)
            (out / domain / "train").symlink_to(
                (args.source / domain / "train").resolve(strict=True),
                target_is_directory=True,
            )
        summary = {"tokenizer_sha256": TOKENIZER_SHA}
        summary["lua"] = build_lua(stage, out)
        summary["openfrontier"] = build_traces(out / "openfrontier_2048/train")
        print("Generating disjoint ProntoQA splits", flush=True)
        summary["prontoqa"] = generate_pretrain_prontoqa(
            stage / "pq",
            {1: 18000, 2: 260000, 3: 310000},
            reserve_easy={1: 16000, 2: 90000, 3: 24000},
        )
        for split, source in (("train_easy", "easy"), ("train", "full")):
            pack(
                stage / "pq" / f"train_{source}_pairs.jsonl.zst",
                out / "prontoqa_2048" / split,
                True,
            )
        (out / "BUILD.json").write_text(json.dumps(summary, indent=2))
        out.rename(args.output)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
