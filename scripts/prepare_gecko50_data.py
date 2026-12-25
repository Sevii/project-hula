#!/usr/bin/env python3
"""Prepare Gecko-50M's 16,384-vocab tokenizer and 5-domain uint16 pretraining shards on popos.

Domains produced under `--out-shards` (default ~/Projects/hula_shards/shards_16k):
  1. prose       : FineWeb-Edu (train + val)
  2. code        : Proof-Pile-2 algebraic-stack + hula_custom Track B (Track A strictly excluded!)
  3. lua         : lua_corpus (lua_oss + lua_docs + capped luatos_iot), deterministic 95/5 whole-doc split
  4. math_synth  : Proof-Pile-2 open-web-math + hula-synth (arithmetic, pointers, state tracking)
  5. prontoqa    : PrOntoQA 100K train split ONLY (75% <|reason|> + 25% <|direct|>); dev/test stay sealed!

Usage (on popos):
  uv run python scripts/prepare_gecko50_data.py --prontoqa-dir ~/Projects/trainingdata/prontoqa_100k_v1
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import subprocess
from pathlib import Path

import zstandard as zstd
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

from models.gecko50.config import GECKO50_SPECIAL_TOKENS
from shared.posttrain.prontoqa_io import held_out


def iter_jsonl_rows(path: Path):
    if path.name.endswith(".zst"):
        with path.open("rb") as fh:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(fh) as reader:
                for line in io.TextIOWrapper(reader, encoding="utf-8", errors="ignore"):
                    if line.strip():
                        yield json.loads(line)
    else:
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def prepare_lua_splits(lua_corpus_dir: Path, staging_dir: Path, luatos_max_bytes: int = 2_000_000) -> tuple[Path, Path]:
    """Deterministic 95/5 whole-document split of lua_corpus so Lua val has zero train overlap."""
    train_p = staging_dir / "lua_train.jsonl"
    val_p = staging_dir / "lua_val.jsonl"
    staging_dir.mkdir(parents=True, exist_ok=True)

    sources = [
        (lua_corpus_dir / "code_corpus" / "lua_oss_000.jsonl.zst", None),
        (lua_corpus_dir / "docs_corpus" / "lua_docs_000.jsonl.zst", None),
        (lua_corpus_dir / "code_corpus" / "luatos_iot_000.jsonl.zst", luatos_max_bytes),
    ]
    n_tr = n_va = 0
    with train_p.open("w", encoding="utf-8") as f_tr, val_p.open("w", encoding="utf-8") as f_va:
        for src_p, byte_cap in sources:
            if not src_p.exists():
                continue
            used = 0
            for row in iter_jsonl_rows(src_p):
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

    print(f"[Lua split] train={n_tr:,} docs, val={n_va:,} docs -> {staging_dir}")
    return train_p, val_p


def _render_prontoqa_key_doc(key: dict, mode: str) -> str:
    """Render a PrOntoQA dev key into exact prefix+target (without trailing <|eos|>, which hula-pack appends)."""
    prefix = f"<|bos|><|user|>{key['question']}\n<|assistant|><|{mode}|>"
    proof = ""
    if mode == "reason":
        lines = [key["initial_fact"]]
        for step in key["steps"]:
            lines += [step["rule"], step["derived_fact"]]
        proof = "<think>" + "\n".join(lines) + "</think>"
    return prefix + proof + f"<answer>{key['answer']}</answer>"


def prepare_prontoqa_splits(prontoqa_dir: Path, staging_dir: Path, reason_ratio: float = 0.75, seed: int = 1337) -> tuple[Path, Path]:
    """Build PrOntoQA pretraining text JSONL from train split ONLY (75% <|reason|> + 25% <|direct|>).

    Never touches test_in_range or test_depth. Joins dev prompts and keys by problem ID for validation,
    else carves a deterministic 5% held-out family slice from train (for expansion-only testing).
    """
    staging_dir.mkdir(parents=True, exist_ok=True)
    train_p = staging_dir / "prontoqa_train.jsonl"
    val_p = staging_dir / "prontoqa_val.jsonl"

    reason_in = prontoqa_dir / "reason.jsonl"
    direct_in = prontoqa_dir / "direct.jsonl"
    canon_in = prontoqa_dir / "train.jsonl"
    assert reason_in.exists() and direct_in.exists(), f"Missing reason.jsonl/direct.jsonl in {prontoqa_dir}"

    reason_rows = {r["problem_id"]: r for r in iter_jsonl_rows(reason_in)}
    direct_rows = {r["problem_id"]: r for r in iter_jsonl_rows(direct_in)}
    canon_rows = list(iter_jsonl_rows(canon_in)) if canon_in.exists() else []
    fam_by_pid = {r["problem_id"]: r.get("family_id", r["problem_id"]) for r in canon_rows}

    dev_dir = prontoqa_dir / "dev"
    has_dev_split = dev_dir.is_dir()

    rng = random.Random(seed)
    pids = list(reason_rows.keys())
    rng.shuffle(pids)

    n_tr = n_va = 0
    with train_p.open("w", encoding="utf-8") as f_tr, val_p.open("w", encoding="utf-8") as f_va:
        for pid in pids:
            use_reason = rng.random() < reason_ratio
            view = reason_rows[pid] if use_reason else direct_rows[pid]
            text = view["prefix"] + view["target"]
            if text.endswith("<|eos|>"):
                text = text[: -len("<|eos|>")]
            line = json.dumps({"text": text}, ensure_ascii=False) + "\n"

            if not has_dev_split:
                fam = fam_by_pid.get(pid, pid)
                if int(hashlib.sha256(fam.encode()).hexdigest()[:8], 16) % 20 == 0:
                    f_va.write(line)
                    n_va += 1
                    continue
            f_tr.write(line)
            n_tr += 1

        if has_dev_split:
            for idx, key in enumerate(held_out(dev_dir)):
                mode = "reason" if (idx % 4 != 0) else "direct"
                text = _render_prontoqa_key_doc(key, mode)
                f_va.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                n_va += 1

    print(
        f"[PrOntoQA split] train={n_tr:,} docs ({int(reason_ratio*100)}% reason / {int((1-reason_ratio)*100)}% direct), "
        f"val={n_va:,} docs (from {'dev' if has_dev_split else '5% family slice'})"
    )
    return train_p, val_p


def iter_sample_texts(paths: list[Path], max_bytes: int):
    if not paths or max_bytes <= 0:
        return
    per_file = max(1, max_bytes // len(paths))
    for p in paths:
        seen = 0
        for row in iter_jsonl_rows(p):
            txt = row.get("text", "")
            if not txt:
                continue
            yield txt
            seen += len(txt)
            if seen >= per_file:
                break


def train_gecko50_tokenizer(
    out_dir: Path,
    prose_files: list[Path],
    code_files: list[Path],
    lua_train: Path,
    math_files: list[Path],
    prontoqa_train: Path,
    vocab_size: int = 16_384,
    sample_mb: float = 200.0,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "tokenizer.json"

    def corpus_iter():
        yield from iter_sample_texts(prose_files, int(sample_mb * 1e6 * 0.55))
        yield from iter_sample_texts(code_files, int(sample_mb * 1e6 * 0.20))
        yield from iter_sample_texts([lua_train], int(sample_mb * 1e6 * 0.05))
        yield from iter_sample_texts(math_files, int(sample_mb * 1e6 * 0.14))
        yield from iter_sample_texts([prontoqa_train], int(sample_mb * 1e6 * 0.06))

    tokenizer = Tokenizer(models.BPE(byte_fallback=True))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Digits(individual_digits=True),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=list(GECKO50_SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    print(f"[Tokenizer] Training {vocab_size}-vocab byte-fallback BPE (~{sample_mb:.0f} MB across 5 domains)...")
    tokenizer.train_from_iterator(corpus_iter(), trainer=trainer)

    actual_vocab = tokenizer.get_vocab_size(with_added_tokens=True)
    assert actual_vocab == vocab_size, f"Expected vocab {vocab_size}, got {actual_vocab}"
    for idx, tok in enumerate(GECKO50_SPECIAL_TOKENS):
        assert tokenizer.token_to_id(tok) == idx, f"Special token {tok} ID mismatch: {tokenizer.token_to_id(tok)} != {idx}"

    tokenizer.save(str(out_path))

    # Verify lossless round-trip + single-digit splitting + single-ID PrOntoQA markers
    checks = [
        "The quick brown fox jumps over 1234567890 lazy dogs.\n",
        "local function fib(n)\n  if n < 2 then return n end\n  return fib(n - 1) + fib(n - 2)\nend\n",
        "<|bos|><|user|>Every wumpus is luminous. Max is a wumpus.\nTrue or false: Max is luminous.\n<|assistant|><|reason|><think>Max is a wumpus.\nEvery wumpus is luminous.\nMax is luminous.</think><answer>True</answer><|eos|>",
    ]
    for s in checks:
        enc = tokenizer.encode(s)
        dec = tokenizer.decode(enc.ids, skip_special_tokens=False)
        assert dec == s, f"Round-trip mismatch:\n  in : {s!r}\n  out: {dec!r}"
        print(f"  [OK {len(s)}B -> {len(enc.ids)} tok ({len(s)/len(enc.ids):.2f} B/tok)] {s[:52]!r}")
    assert len(tokenizer.encode("1234567890").ids) == 10, "Digits must split individually!"
    print(f"[Tokenizer] Saved verified {actual_vocab}-vocab tokenizer -> {out_path}")
    return out_path


def run_pack(
    hula_pack_bin: Path,
    tokenizer_path: Path,
    inputs: list[Path],
    out_dir: Path,
    domain: str,
    max_tokens: int = 0,
    max_tokens_per_file: int = 0,
    shard_tokens: int = 100_000_000,
) -> None:
    cmd = [
        str(hula_pack_bin),
        "--tokenizer",
        str(tokenizer_path),
        "--out-dir",
        str(out_dir),
        "--domain",
        domain,
        "--shard-tokens",
        str(shard_tokens),
        "--max-tokens",
        str(max_tokens),
        "--max-tokens-per-file",
        str(max_tokens_per_file),
        "--eos-token",
        "<|eos|>",
        *[arg for p in inputs for arg in ("--inputs", str(p))],
    ]
    print(f"[hula-pack] {domain} -> {out_dir} (max_tokens={max_tokens or 'all'})")
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Gecko-50M 16K tokenizer and 5-domain uint16 shards")
    td = Path.home() / "Projects" / "trainingdata"
    hs = Path.home() / "Projects" / "hula_shards"
    parser.add_argument("--trainingdata-dir", type=Path, default=td)
    parser.add_argument("--prontoqa-dir", type=Path, required=True, help="Path to prontoqa_100k_v1/full (or expansion)")
    parser.add_argument("--out-tokenizer", type=Path, default=td / "gecko50_tokenizer")
    parser.add_argument("--out-shards", type=Path, default=hs / "shards_16k")
    parser.add_argument("--staging-dir", type=Path, default=Path("/tmp/gecko50_staging"))
    parser.add_argument("--hula-pack", type=Path, default=Path("target/release/hula-pack"))
    parser.add_argument("--skip-tokenizer", action="store_true")
    parser.add_argument("--skip-pack", action="store_true")
    parser.add_argument("--sample-mb", type=float, default=200.0)
    args = parser.parse_args()

    td = args.trainingdata_dir
    prose_train = sorted((td / "english_prose" / "train").glob("*.jsonl.zst"))
    prose_val = sorted((td / "english_prose" / "val").glob("*.jsonl.zst"))

    alg_train = sorted((td / "proof-pile-2" / "algebraic-stack" / "train").glob("*.jsonl.zst"))
    alg_val = sorted((td / "proof-pile-2" / "algebraic-stack" / "validation").glob("*.jsonl.zst"))
    custom_code = sorted((td / "hula_custom" / "code_corpus").glob("*.jsonl.zst"))

    owm_train = sorted((td / "proof-pile-2" / "open-web-math" / "train").glob("*.jsonl.zst"))
    owm_val = sorted((td / "proof-pile-2" / "open-web-math" / "validation").glob("*.jsonl.zst"))
    synth_train = sorted((td / "loop30_synth" / "train").glob("*.jsonl.zst"))

    lua_train, lua_val = prepare_lua_splits(td / "lua_corpus", args.staging_dir)
    pq_train, pq_val = prepare_prontoqa_splits(args.prontoqa_dir, args.staging_dir)

    tok_path = args.out_tokenizer / "tokenizer.json"
    if not args.skip_tokenizer:
        tok_path = train_gecko50_tokenizer(
            args.out_tokenizer,
            prose_files=prose_train[:2],
            code_files=(alg_train[:10] + custom_code[:4]),
            lua_train=lua_train,
            math_files=(owm_train[:6] + synth_train[:2]),
            prontoqa_train=pq_train,
            vocab_size=16_384,
            sample_mb=args.sample_mb,
        )

    if args.skip_pack:
        return

    if not args.hula_pack.exists():
        print("[Cargo] Building release hula-pack...")
        subprocess.run(["cargo", "build", "--release", "-p", "hula-pack"], check=True)

    s = args.out_shards
    # Budgets comfortably exceed 1.303B FLOP-matched control tokens per domain
    # 1. Prose (~715M needed for 1.3B ctrl -> pack 800M train + 5M val)
    run_pack(args.hula_pack, tok_path, prose_train, s / "prose" / "train", "prose", max_tokens=800_000_000)
    run_pack(args.hula_pack, tok_path, prose_val, s / "prose" / "val", "prose", max_tokens=5_000_000)

    # 2. General Code (~265M needed -> pack 320M train balanced across algebraic-stack + hula_custom Track B + 5M val)
    code_inputs = custom_code + alg_train
    run_pack(args.hula_pack, tok_path, code_inputs, s / "code" / "train", "code", max_tokens=320_000_000, max_tokens_per_file=15_000_000)
    run_pack(args.hula_pack, tok_path, alg_val, s / "code" / "val", "code", max_tokens=5_000_000)

    # 3. Lua (pack 100% of 95/5 split -> ~10-11M unique train tokens + ~0.5M val tokens)
    run_pack(args.hula_pack, tok_path, [lua_train], s / "lua" / "train", "lua", max_tokens=0)
    run_pack(args.hula_pack, tok_path, [lua_val], s / "lua" / "val", "lua", max_tokens=0)

    # 4. Math + Algorithmic Synth (~185M needed -> pack 240M train: ~160M open-web-math + ~80M hula-synth + 5M val)
    run_pack(args.hula_pack, tok_path, synth_train + owm_train, s / "math_synth" / "train", "math_synth", max_tokens=240_000_000, max_tokens_per_file=12_000_000)
    run_pack(args.hula_pack, tok_path, owm_val, s / "math_synth" / "val", "math_synth", max_tokens=5_000_000)

    # 5. PrOntoQA (pack 100% of train split -> ~15M unique train tokens for full 100K, plus sealed dev val)
    run_pack(args.hula_pack, tok_path, [pq_train], s / "prontoqa" / "train", "prontoqa", max_tokens=0)
    run_pack(args.hula_pack, tok_path, [pq_val], s / "prontoqa" / "val", "prontoqa", max_tokens=0)

    print(f"\n[DONE] Gecko-50M 16K tokenizer + 5-domain uint16 shards ready under {s}")


if __name__ == "__main__":
    main()
