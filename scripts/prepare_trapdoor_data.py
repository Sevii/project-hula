#!/usr/bin/env python3
"""Prepare Trapdoor Spider's 6-domain bin-packed, role-masked, twin-paired training shards.

Domains produced under `--out-shards` (default ~/Projects/trainingdata/trapdoor24_shards):
  1. prose       : Symlinked from shared_shards_v2/prose (stream mode, unweighted)
  2. code        : Symlinked from shared_shards_v2/code (stream mode, unweighted; Track A excluded)
  3. science     : Symlinked from shared_shards_v2/science (stream mode, unweighted)
  4. lua         : 95/5 whole-doc OSS lua_corpus (stream) + binpack/role-masked procedural `lua_exec`
                   (separate `lua_oss` and `lua_exec` sub-domains for clean ratio & role-weight control)
  5. prontoqa    : 400k disjoint direct-only counterfactual pairs (lockstep paired binpack + 4-role sidecars,
                   train_easy + train + sealed dev val)
  6. synth       : Structured hula-synth v2 (binpack + 4-role sidecars)

Usage (on popos):
  uv run python scripts/prepare_trapdoor_data.py \
    --shared-v2 ~/Projects/trainingdata/shared_shards_v2 \
    --lua-corpus ~/Projects/trainingdata/lua_corpus \
    --tokenizer ~/Projects/trainingdata/loop30_tokenizer/tokenizer.json \
    --out-shards ~/Projects/trainingdata/trapdoor24_shards
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import zstandard as zstd

ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd: list[str]) -> None:
    print(f"[prepare_trapdoor] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def _iter_jsonl(path: Path):
    if path.name.endswith(".zst"):
        with path.open("rb") as fh:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(fh) as reader:
                for line in io.TextIOWrapper(reader, encoding="utf-8", errors="ignore"):
                    if line.strip():
                        yield json.loads(line)
    else:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def prepare_lua_oss_splits(lua_corpus_dir: Path, staging_dir: Path, luatos_max_bytes: int = 2_000_000) -> tuple[Path, Path]:
    """Deterministic 95/5 whole-document split of permissive lua_corpus (zero train/val overlap)."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    tr_p = staging_dir / "lua_oss_train.jsonl"
    va_p = staging_dir / "lua_oss_val.jsonl"
    sources = [
        (lua_corpus_dir / "code_corpus/lua_oss_000.jsonl.zst", None),
        (lua_corpus_dir / "docs_corpus/lua_docs_000.jsonl.zst", None),
        (lua_corpus_dir / "code_corpus/luatos_iot_000.jsonl.zst", luatos_max_bytes),
    ]
    n_tr = n_va = 0
    with tr_p.open("w", encoding="utf-8") as f_tr, va_p.open("w", encoding="utf-8") as f_va:
        for src_p, byte_cap in sources:
            if not src_p.exists():
                continue
            used = 0
            for row in _iter_jsonl(src_p):
                txt = row.get("text", "")
                if not txt:
                    continue
                if byte_cap is not None and used >= byte_cap:
                    break
                meta = row.get("meta", {})
                doc_key = f"{meta.get('repo', '')}|{(meta.get('files') or [''])[0]}|{len(txt)}"
                bucket = int(hashlib.sha256(doc_key.encode()).hexdigest()[:8], 16) % 20
                out_line = json.dumps({"text": txt}, ensure_ascii=False) + "\n"
                if bucket == 0:
                    f_va.write(out_line)
                    n_va += 1
                else:
                    f_tr.write(out_line)
                    n_tr += 1
                used += len(txt)
    print(f"[prepare_trapdoor] lua_oss split: train={n_tr:,} docs, val={n_va:,} docs", flush=True)
    return tr_p, va_p


def _symlink_dir(src: Path, dst: Path) -> None:
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink():
            dst.unlink()
        else:
            return
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(src.resolve(), dst)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-v2", type=Path, required=True)
    parser.add_argument("--lua-corpus", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out-shards", type=Path, required=True)
    parser.add_argument("--staging-dir", type=Path, default=None)
    parser.add_argument("--block-size", type=int, default=2048)
    parser.add_argument("--hula-pack-bin", type=Path, default=ROOT / "target/release/hula-pack")
    parser.add_argument("--hula-synth-bin", type=Path, default=ROOT / "target/release/hula-synth")
    parser.add_argument("--smoke", action="store_true", help="Build a tiny smoke dataset for end-to-end verification")
    args = parser.parse_args()

    out = args.out_shards.resolve()
    staging = (args.staging_dir or out.parent / f"{out.name}_staging").resolve()
    out.mkdir(parents=True, exist_ok=True)
    staging.mkdir(parents=True, exist_ok=True)

    # 1. Symlink unchanged general domains from shared_shards_v2
    for dom in ("prose", "code", "science"):
        src = args.shared_v2 / dom
        if src.exists():
            _symlink_dir(src, out / dom)

    # 2. Pack 95/5 whole-doc lua_oss (stream mode)
    lua_tr, lua_va = prepare_lua_oss_splits(args.lua_corpus, staging / "lua_oss")
    for split, inp in (("train", lua_tr), ("val", lua_va)):
        _run([
            str(args.hula_pack_bin),
            "--tokenizer", str(args.tokenizer),
            "--inputs", str(inp),
            "--out-dir", str(out / "lua_oss" / split),
            "--domain", f"lua_oss_{split}",
            "--pack-mode", "stream",
        ])

    # 3. Generate & WASM-verify procedural lua_exec, then binpack + roles
    lua_exec_raw = staging / "lua_exec_raw"
    _run([
        str(args.hula_synth_bin),
        "--mode", "lua-exec",
        "--out-dir", str(lua_exec_raw),
        "--train-bytes", str(2_000_000 if args.smoke else 240_000_000),
        "--shard-bytes", str(1_000_000 if args.smoke else 60_000_000),
        "--eval-per-task", str(50 if args.smoke else 1000),
    ])
    _run([
        sys.executable,
        str(ROOT / "scripts/verify_lua_exec_wasm.py"),
        "--jsonl", str(lua_exec_raw / "eval/val_id.jsonl"), str(lua_exec_raw / "eval/test_ood.jsonl"),
        "--limit", str(600 if args.smoke else 10_000),
    ])
    for split, src_dir in (("train_easy", lua_exec_raw / "train_easy"), ("train", lua_exec_raw / "train_full")):
        # Pack counterfactual lua_exec pairs in lockstep paired mode (and single docs in lua_exec_single)
        _run([
            str(args.hula_pack_bin),
            "--tokenizer", str(args.tokenizer),
            "--inputs", str(src_dir / "pairs.jsonl.zst"),
            "--out-dir", str(out / "lua_exec_pairs" / split),
            "--domain", f"lua_exec_pairs_{split}",
            "--pack-mode", "binpack",
            "--block-size", str(args.block_size),
            "--emit-roles",
            "--paired-mode",
        ])
        single_files = sorted(src_dir.glob("single_*.jsonl.zst"))
        input_flags = [arg for p in single_files for arg in ("--inputs", str(p))]
        _run([
            str(args.hula_pack_bin),
            "--tokenizer", str(args.tokenizer),
            *input_flags,
            "--out-dir", str(out / "lua_exec" / split),
            "--domain", f"lua_exec_{split}",
            "--pack-mode", "binpack",
            "--block-size", str(args.block_size),
            "--emit-roles",
        ])
    _run([
        str(args.hula_pack_bin),
        "--tokenizer", str(args.tokenizer),
        "--inputs", str(lua_exec_raw / "eval/val_id.jsonl"),
        "--out-dir", str(out / "lua_exec/val"),
        "--domain", "lua_exec_val",
        "--pack-mode", "binpack",
        "--block-size", str(args.block_size),
        "--emit-roles",
    ])

    # 4. Generate 400k disjoint direct PrOntoQA pairs & pack lockstep twin-paired binpack + roles
    pq_raw = staging / "prontoqa_raw"
    _run([
        sys.executable,
        str(ROOT / "scripts/generate_prontoqa_pretrain.py"),
        "--out-dir", str(pq_raw),
        "--stage", "smoke" if args.smoke else "pretrain_large",
    ])
    for split, fname in (
        ("train_easy", "train_easy_pairs.jsonl.zst"),
        ("train", "train_full_pairs.jsonl.zst"),
        ("val", "val_pairs.jsonl"),
    ):
        inp = pq_raw / fname
        if inp.exists():
            _run([
                str(args.hula_pack_bin),
                "--tokenizer", str(args.tokenizer),
                "--inputs", str(inp),
                "--out-dir", str(out / "prontoqa" / split),
                "--domain", f"prontoqa_{split}",
                "--pack-mode", "binpack",
                "--block-size", str(args.block_size),
                "--emit-roles",
                "--paired-mode",
            ])

    # 5. Generate structured hula-synth v2 & pack binpack + roles
    synth_raw = staging / "synth_structured_raw"
    _run([
        str(args.hula_synth_bin),
        "--mode", "synth",
        "--structured",
        "--out-dir", str(synth_raw),
        "--train-bytes", str(2_000_000 if args.smoke else 700_000_000),
    ])
    _run([
        str(args.hula_pack_bin),
        "--tokenizer", str(args.tokenizer),
        "--inputs", str(synth_raw / "train"),
        "--out-dir", str(out / "synth/train"),
        "--domain", "synth_train",
        "--pack-mode", "binpack",
        "--block-size", str(args.block_size),
        "--emit-roles",
    ])
    _run([
        str(args.hula_pack_bin),
        "--tokenizer", str(args.tokenizer),
        "--inputs", str(synth_raw / "eval/val_id.jsonl"),
        "--out-dir", str(out / "synth/val"),
        "--domain", "synth_val",
        "--pack-mode", "binpack",
        "--block-size", str(args.block_size),
        "--emit-roles",
    ])

    # 6. Write unified MANIFEST.json with tokenizer hash & shard digests
    manifest = {
        "tokenizer": str(args.tokenizer),
        "tokenizer_sha256": _sha256(args.tokenizer),
        "block_size": args.block_size,
        "smoke": args.smoke,
        "domains": sorted(p.name for p in out.iterdir() if p.is_dir() or p.is_symlink()),
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    print(f"[prepare_trapdoor] Complete! Manifest written to {out / 'MANIFEST.json'}", flush=True)


if __name__ == "__main__":
    main()
