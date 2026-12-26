#!/usr/bin/env python3
"""Pack the 4 new Mantis-Turbo 1B pretraining domains into `~/Projects/hula_shards/shards_8k/`.

Leaves all existing `shards_8k/` domains (`prose`, `code`, `science`, `lua_oss`, `synth_2048`,
`prontoqa_2048`, `lua_exec_2048`, `lua_exec_pairs_2048`, `loop_fuel_2048`) untouched!

New additive domains produced under `--out-shards`:
  1. `prose_dclm`        : Filtered DCLM-Edu (`edu_int_score 4-5`) stream shards (600M train / 5M val)
  2. `finemath`          : FineMath-4+ worked math explanations stream shards (500M train / 5M val;
                           last parquet shard reserved strictly for val -> zero overlap)
  3. `lua_starcoder`     : Quality-filtered StarCoderData Lua stream shards (250M train / 5M val;
                           98/2 deterministic repo-level split -> zero repo leakage)
  4. `openfrontier_2048` : Verified OpenFrontier-10K reasoning traces (binpack 2048 + 4-role sidecars,
                           95/5 split, cooldown-only fuel)

Usage (on popos):
  # Smoke test (~10s, tiny caps into /tmp/test_shards_8k)
  uv run python scripts/prepare_mantis_1b_data.py --smoke --out-shards /tmp/test_shards_8k

  # Full production 1B pack into ~/Projects/hula_shards/shards_8k (~5-10 min with Rust hula-pack)
  uv run python scripts/prepare_mantis_1b_data.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import zstandard as zstd

ROOT = Path(__file__).resolve().parents[1]
ALL_DOMAINS = ("prose_dclm", "finemath", "lua_starcoder", "openfrontier")


def _run(cmd: list[str]) -> None:
    print(f"[prepare_mantis_1b] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def _is_packed(domain_dir: Path) -> bool:
    return (domain_dir / "train" / "manifest.json").exists() and (domain_dir / "val" / "manifest.json").exists()


def _bucket(key: str, mod: int) -> int:
    return int(hashlib.sha256(key.encode("utf-8", errors="ignore")).hexdigest()[:8], 16) % mod


def _lua_passes_quality(content: str) -> str | None:
    """Return None if Lua source passes quality filters, else rejection reason."""
    n = len(content)
    if n < 200:
        return "too_short"
    if n > 32_768:
        return "too_long"
    if "\x00" in content:
        return "null_bytes"
    lines = content.splitlines()
    if not lines:
        return "empty"
    max_line = max(len(line) for line in lines)
    if max_line > 200:
        return "long_line"
    avg_line = n / len(lines)
    if avg_line > 100.0:
        return "high_avg_line"
    alnum = sum(1 for ch in content if ch.isalnum())
    if (alnum / n) < 0.35:
        return "low_alnum"
    return None


def _format_openfrontier_row(row: dict[str, Any]) -> dict[str, str] | None:
    """Format a verified OpenFrontier-10K row into Hula's structured `{prompt, answer}` schema."""
    if row.get("verified") is False:
        return None
    prompt_raw = (row.get("prompt") or "").strip()
    solution = (row.get("solution") or "").strip()
    reasoning = (row.get("reasoning") or "").strip()
    if not prompt_raw or not solution:
        return None
    prompt = f"User\n{prompt_raw}\nAssistant\n"
    answer = f"{reasoning}\n\n{solution}" if reasoning else solution
    return {"prompt": prompt, "answer": answer}


def _pack_prose_dclm(
    trainingdata_dir: Path,
    out_shards: Path,
    tokenizer: Path,
    hula_pack_bin: Path,
    *,
    train_tokens: int,
    val_tokens: int,
    force: bool,
) -> dict[str, Any]:
    dom_dir = out_shards / "prose_dclm"
    if _is_packed(dom_dir) and not force:
        print(f"[skip] Already packed: {dom_dir}")
        return _read_summary(dom_dir)

    src_root = trainingdata_dir / "dclm_edu"
    tr_dir = src_root / "train"
    va_dir = src_root / "val"
    if not tr_dir.exists() or not va_dir.exists():
        raise FileNotFoundError(f"Expected dclm_edu train/ and val/ under {src_root}")

    for split, inp_dir, cap in (("train", tr_dir, train_tokens), ("val", va_dir, val_tokens)):
        _run([
            str(hula_pack_bin),
            "--tokenizer", str(tokenizer),
            "--inputs", str(inp_dir),
            "--out-dir", str(dom_dir / split),
            "--domain", f"prose_dclm_{split}",
            "--pack-mode", "stream",
            "--max-tokens", str(cap),
        ])
    return _read_summary(dom_dir)


def _pack_finemath(
    trainingdata_dir: Path,
    out_shards: Path,
    staging_dir: Path,
    tokenizer: Path,
    hula_pack_bin: Path,
    *,
    train_tokens: int,
    val_tokens: int,
    force: bool,
    keep_staging: bool,
) -> dict[str, Any]:
    dom_dir = out_shards / "finemath"
    if _is_packed(dom_dir) and not force:
        print(f"[skip] Already packed: {dom_dir}")
        return _read_summary(dom_dir)

    pq_dir = trainingdata_dir / "finemath" / "finemath-4plus"
    shards = sorted(pq_dir.glob("*.parquet"))
    if len(shards) < 2:
        raise FileNotFoundError(f"Expected >= 2 parquet shards under {pq_dir}, found {len(shards)}")

    # Reserve last shard strictly for val; draw train from earlier shards
    val_shards = [shards[-1]]
    train_shards = shards[:-1]

    stage = staging_dir / "finemath"
    stage.mkdir(parents=True, exist_ok=True)
    tr_zst = stage / "finemath_train.jsonl.zst"
    va_zst = stage / "finemath_val.jsonl.zst"

    def _export_parquets(pq_list: list[Path], out_path: Path, target_tokens: int) -> tuple[int, int]:
        # 8k BPE averages ~3.1-3.6 chars/token on math text; export ~4.5 chars/token buffer
        char_budget = int(target_tokens * 4.5)
        cctx = zstd.ZstdCompressor(level=3)
        docs = 0
        chars = 0
        with out_path.open("wb") as raw_fh, cctx.stream_writer(raw_fh) as zw:
            for pq_path in pq_list:
                pf = pq.ParquetFile(pq_path)
                for batch in pf.iter_batches(batch_size=4096, columns=["text"]):
                    for txt in batch.column("text").to_pylist():
                        if not txt:
                            continue
                        s = txt.strip()
                        if len(s) < 50:
                            continue
                        zw.write((json.dumps({"text": s}, ensure_ascii=False) + "\n").encode("utf-8"))
                        docs += 1
                        chars += len(s)
                        if chars >= char_budget:
                            return docs, chars
        return docs, chars

    tr_docs, tr_chars = _export_parquets(train_shards, tr_zst, train_tokens)
    va_docs, va_chars = _export_parquets(val_shards, va_zst, val_tokens)
    print(
        f"[prepare_mantis_1b] finemath staged: train={tr_docs:,} docs ({tr_chars/1e6:.1f}M chars), "
        f"val={va_docs:,} docs ({va_chars/1e6:.1f}M chars)",
        flush=True,
    )

    for split, inp_path, cap in (("train", tr_zst, train_tokens), ("val", va_zst, val_tokens)):
        _run([
            str(hula_pack_bin),
            "--tokenizer", str(tokenizer),
            "--inputs", str(inp_path),
            "--out-dir", str(dom_dir / split),
            "--domain", f"finemath_{split}",
            "--pack-mode", "stream",
            "--max-tokens", str(cap),
        ])

    if not keep_staging:
        shutil.rmtree(stage, ignore_errors=True)
    return _read_summary(dom_dir)


def _pack_lua_starcoder(
    trainingdata_dir: Path,
    out_shards: Path,
    staging_dir: Path,
    tokenizer: Path,
    hula_pack_bin: Path,
    *,
    train_tokens: int,
    val_tokens: int,
    force: bool,
    keep_staging: bool,
) -> dict[str, Any]:
    dom_dir = out_shards / "lua_starcoder"
    if _is_packed(dom_dir) and not force:
        print(f"[skip] Already packed: {dom_dir}")
        return _read_summary(dom_dir)

    pq_dir = trainingdata_dir / "starcoderdata" / "lua"
    shards = sorted(pq_dir.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No parquet shards found under {pq_dir}")

    stage = staging_dir / "lua_starcoder"
    stage.mkdir(parents=True, exist_ok=True)
    tr_zst = stage / "lua_starcoder_train.jsonl.zst"
    va_zst = stage / "lua_starcoder_val.jsonl.zst"

    # 8k BPE averages ~2.8-3.3 chars/token on Lua code; stage ~4.5 chars/token buffer
    tr_char_budget = int(train_tokens * 4.5)
    va_char_budget = int(val_tokens * 4.5)
    cctx_tr = zstd.ZstdCompressor(level=3)
    cctx_va = zstd.ZstdCompressor(level=3)

    stats: dict[str, int] = {"total": 0, "kept_train": 0, "kept_val": 0}
    tr_chars = 0
    va_chars = 0

    with tr_zst.open("wb") as f_tr, va_zst.open("wb") as f_va:
        with cctx_tr.stream_writer(f_tr) as zw_tr, cctx_va.stream_writer(f_va) as zw_va:
            done = False
            for pq_path in shards:
                if done:
                    break
                pf = pq.ParquetFile(pq_path)
                for batch in pf.iter_batches(batch_size=4096, columns=["content", "max_stars_repo_name", "id"]):
                    contents = batch.column("content").to_pylist()
                    repos = batch.column("max_stars_repo_name").to_pylist()
                    ids = batch.column("id").to_pylist()
                    for content, repo, doc_id in zip(contents, repos, ids, strict=True):
                        stats["total"] += 1
                        if not content:
                            stats["empty"] = stats.get("empty", 0) + 1
                            continue
                        reason = _lua_passes_quality(content)
                        if reason is not None:
                            stats[reason] = stats.get(reason, 0) + 1
                            continue
                        # Deterministic 98/2 repo-level split (zero repo leakage across train/val)
                        split_key = str(repo or doc_id or stats["total"])
                        is_val = _bucket(split_key, 50) == 0
                        line = (json.dumps({"text": content}, ensure_ascii=False) + "\n").encode("utf-8")
                        if is_val:
                            if va_chars < va_char_budget:
                                zw_va.write(line)
                                stats["kept_val"] += 1
                                va_chars += len(content)
                        else:
                            if tr_chars < tr_char_budget:
                                zw_tr.write(line)
                                stats["kept_train"] += 1
                                tr_chars += len(content)
                        if tr_chars >= tr_char_budget and va_chars >= va_char_budget:
                            done = True
                            break

    print(
        f"[prepare_mantis_1b] lua_starcoder filtered: {json.dumps(stats)} "
        f"(train={tr_chars/1e6:.1f}M chars, val={va_chars/1e6:.1f}M chars)",
        flush=True,
    )

    for split, inp_path, cap in (("train", tr_zst, train_tokens), ("val", va_zst, val_tokens)):
        _run([
            str(hula_pack_bin),
            "--tokenizer", str(tokenizer),
            "--inputs", str(inp_path),
            "--out-dir", str(dom_dir / split),
            "--domain", f"lua_starcoder_{split}",
            "--pack-mode", "stream",
            "--max-tokens", str(cap),
        ])

    if not keep_staging:
        shutil.rmtree(stage, ignore_errors=True)
    return _read_summary(dom_dir)


def _pack_openfrontier(
    trainingdata_dir: Path,
    out_shards: Path,
    staging_dir: Path,
    tokenizer: Path,
    hula_pack_bin: Path,
    *,
    block_size: int,
    seed: int,
    smoke: bool,
    force: bool,
    keep_staging: bool,
) -> dict[str, Any]:
    dom_dir = out_shards / f"openfrontier_{block_size}"
    if _is_packed(dom_dir) and not force:
        print(f"[skip] Already packed: {dom_dir}")
        return _read_summary(dom_dir)

    pq_path = trainingdata_dir / "OpenFrontier-10K" / "data" / "default" / "train-00000-of-00001.parquet"
    if not pq_path.exists():
        raise FileNotFoundError(f"Missing OpenFrontier-10K default parquet at {pq_path}")

    stage = staging_dir / "openfrontier"
    stage.mkdir(parents=True, exist_ok=True)
    tr_jsonl = stage / "openfrontier_train.jsonl"
    va_jsonl = stage / "openfrontier_val.jsonl"

    pf = pq.ParquetFile(pq_path)
    cols = [c for c in ("id", "prompt", "reasoning", "solution", "verified") if c in pf.schema_arrow.names]
    tr_rows: list[dict[str, str]] = []
    va_rows: list[dict[str, str]] = []
    skipped = 0

    for batch in pf.iter_batches(batch_size=1024, columns=cols):
        for idx, row in enumerate(batch.to_pylist()):
            formatted = _format_openfrontier_row(row)
            if formatted is None:
                skipped += 1
                continue
            key = str(row.get("id") or f"row_{len(tr_rows) + len(va_rows) + idx}")
            if _bucket(key, 20) == 0:
                va_rows.append(formatted)
            else:
                tr_rows.append(formatted)
            if smoke and len(tr_rows) >= 200 and len(va_rows) >= 20:
                break
        if smoke and len(tr_rows) >= 200 and len(va_rows) >= 20:
            break

    rng = random.Random(seed)
    rng.shuffle(tr_rows)

    with tr_jsonl.open("w", encoding="utf-8") as fh:
        for r in tr_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with va_jsonl.open("w", encoding="utf-8") as fh:
        for r in va_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"[prepare_mantis_1b] openfrontier staged: train={len(tr_rows):,} rows, "
        f"val={len(va_rows):,} rows, skipped={skipped:,}",
        flush=True,
    )

    for split, inp_path in (("train", tr_jsonl), ("val", va_jsonl)):
        _run([
            str(hula_pack_bin),
            "--tokenizer", str(tokenizer),
            "--inputs", str(inp_path),
            "--out-dir", str(dom_dir / split),
            "--domain", f"openfrontier_{split}",
            "--pack-mode", "binpack",
            "--block-size", str(block_size),
            "--emit-roles",
        ])

    if not keep_staging:
        shutil.rmtree(stage, ignore_errors=True)
    return _read_summary(dom_dir)


def _read_summary(dom_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"dir": str(dom_dir)}
    for split in ("train", "val"):
        mp = dom_dir / split / "manifest.json"
        if mp.exists():
            m = json.loads(mp.read_text(encoding="utf-8"))
            out[split] = {
                "total_tokens": m.get("total_tokens", 0),
                "total_docs": m.get("total_docs", 0),
                "pack_mode": m.get("pack_mode", "stream"),
                "has_roles": m.get("has_roles", False),
                "dropped_too_long": m.get("dropped_too_long", 0),
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trainingdata-dir",
        type=Path,
        default=Path.home() / "Projects" / "trainingdata",
        help="Root of raw datasets on popos",
    )
    parser.add_argument(
        "--out-shards",
        type=Path,
        default=Path.home() / "Projects" / "hula_shards" / "shards_8k",
        help="Unified 8k shard pool destination",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path.home() / "Projects" / "trainingdata" / "loop30_tokenizer" / "tokenizer.json",
    )
    parser.add_argument("--hula-pack-bin", type=Path, default=ROOT / "target/release/hula-pack")
    parser.add_argument("--staging-dir", type=Path, default=None)
    parser.add_argument("--block-size", type=int, default=2048)
    parser.add_argument("--dclm-train-tokens", type=int, default=600_000_000)
    parser.add_argument("--finemath-train-tokens", type=int, default=500_000_000)
    parser.add_argument("--lua-train-tokens", type=int, default=250_000_000)
    parser.add_argument("--val-tokens", type=int, default=5_000_000)
    parser.add_argument(
        "--only",
        type=str,
        default=",".join(ALL_DOMAINS),
        help=f"Comma-separated subset of {list(ALL_DOMAINS)}",
    )
    parser.add_argument("--smoke", action="store_true", help="Pack tiny smoke shards for fast verification")
    parser.add_argument("--force", action="store_true", help="Re-pack domains even if manifest.json exists")
    parser.add_argument("--keep-staging", action="store_true", help="Keep temporary staged .jsonl/.jsonl.zst files")
    parser.add_argument("--seed", type=int, default=20261226)
    args = parser.parse_args()

    selected = [d.strip() for d in args.only.split(",") if d.strip()]
    unknown = set(selected) - set(ALL_DOMAINS)
    if unknown:
        raise ValueError(f"Unknown domains in --only: {sorted(unknown)}; expected subset of {ALL_DOMAINS}")

    if not args.hula_pack_bin.exists():
        raise FileNotFoundError(
            f"Missing {args.hula_pack_bin}. Build it first with: cargo build --release -p hula-pack"
        )
    if not args.tokenizer.exists():
        raise FileNotFoundError(f"Missing tokenizer at {args.tokenizer}")

    out_shards = args.out_shards.resolve()
    out_shards.mkdir(parents=True, exist_ok=True)
    staging = (args.staging_dir or Path("/tmp") / f"{out_shards.name}_mantis1b_staging").resolve()
    staging.mkdir(parents=True, exist_ok=True)

    dclm_cap = 500_000 if args.smoke else args.dclm_train_tokens
    fm_cap = 500_000 if args.smoke else args.finemath_train_tokens
    lua_cap = 500_000 if args.smoke else args.lua_train_tokens
    val_cap = 100_000 if args.smoke else args.val_tokens

    summaries: dict[str, Any] = {}
    if "prose_dclm" in selected:
        summaries["prose_dclm"] = _pack_prose_dclm(
            args.trainingdata_dir, out_shards, args.tokenizer, args.hula_pack_bin,
            train_tokens=dclm_cap, val_tokens=val_cap, force=args.force,
        )
    if "finemath" in selected:
        summaries["finemath"] = _pack_finemath(
            args.trainingdata_dir, out_shards, staging, args.tokenizer, args.hula_pack_bin,
            train_tokens=fm_cap, val_tokens=val_cap, force=args.force, keep_staging=args.keep_staging,
        )
    if "lua_starcoder" in selected:
        summaries["lua_starcoder"] = _pack_lua_starcoder(
            args.trainingdata_dir, out_shards, staging, args.tokenizer, args.hula_pack_bin,
            train_tokens=lua_cap, val_tokens=val_cap, force=args.force, keep_staging=args.keep_staging,
        )
    if "openfrontier" in selected:
        summaries[f"openfrontier_{args.block_size}"] = _pack_openfrontier(
            args.trainingdata_dir, out_shards, staging, args.tokenizer, args.hula_pack_bin,
            block_size=args.block_size, seed=args.seed, smoke=args.smoke,
            force=args.force, keep_staging=args.keep_staging,
        )

    if not args.keep_staging:
        shutil.rmtree(staging, ignore_errors=True)

    print("\n=== PACKED SHARDS SUMMARY ===")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
