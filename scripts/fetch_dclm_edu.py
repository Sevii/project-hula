"""Resumable, disk-safe fetcher for filtered `HuggingFaceTB/dclm-edu` shards -> `.jsonl.zst`.

Downloads parquet shards one at a time (pipelined 1-ahead in a background thread),
filters rows using Arrow vectorized predicates (default: `edu_score > 3.0`, English),
streams directly to zstd-compressed JSONL (`{"text": ..., "meta": {...}}`), atomically
commits each output shard, and immediately deletes the temporary raw `.parquet` file
so peak scratch disk stays under ~6 GB even for 10B-30B token fetches.

Example (on popos):
    uv run python scripts/fetch_dclm_edu.py \
        --out-dir ~/Projects/trainingdata/dclm_edu \
        --target-tokens 10000000000 \
        --score-col edu_score --min-score 3.0 --strict
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import signal
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import zstandard as zstd
from huggingface_hub import HfApi, hf_hub_download

_STOP_REQUESTED = False


def _handle_signal(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"\n[signal] Received signal {signum}; will stop cleanly after current shard.", flush=True)


def check_free_disk_gb(path: Path) -> float:
    """Return available disk space in GiB on the filesystem containing `path`."""
    probe = path if path.exists() else path.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return usage.free / (1024**3)


def filter_arrow_batch(
    batch: pa.RecordBatch,
    *,
    score_col: str,
    min_score: float,
    strict: bool,
    language: str | None = "en",
    min_chars: int = 0,
) -> pa.Table:
    """Filter a single Arrow RecordBatch by score, optional language, and min text length."""
    tbl = pa.Table.from_batches([batch])
    score_arr = tbl[score_col]
    mask = pc.greater(score_arr, min_score) if strict else pc.greater_equal(score_arr, min_score)
    mask = pc.and_(pc.is_valid(score_arr), mask)

    text_arr = tbl["text"]
    mask = pc.and_(mask, pc.is_valid(text_arr))
    if min_chars > 0:
        mask = pc.and_(mask, pc.greater_equal(pc.utf8_length(text_arr), min_chars))
    else:
        mask = pc.and_(mask, pc.greater(pc.utf8_length(text_arr), 0))

    if language and "language" in tbl.column_names:
        lang_arr = tbl["language"]
        mask = pc.and_(mask, pc.and_(pc.is_valid(lang_arr), pc.equal(lang_arr, language)))

    return tbl.filter(mask)


def convert_parquet_to_jsonl_zst(
    parquet_path: Path,
    out_zst: Path,
    *,
    score_col: str = "edu_score",
    min_score: float = 3.0,
    strict: bool = True,
    language: str | None = "en",
    min_chars: int = 0,
    keep_meta: bool = True,
    max_docs: int = 0,
    zstd_level: int = 3,
    zstd_threads: int = 2,
    batch_size: int = 8192,
) -> dict[str, Any]:
    """Filter `parquet_path` and atomically write `.jsonl.zst` to `out_zst`."""
    pf = pq.ParquetFile(parquet_path)
    avail_cols = set(pf.schema_arrow.names)
    if "text" not in avail_cols:
        raise ValueError(f"Parquet file {parquet_path} missing required 'text' column")
    if score_col not in avail_cols:
        raise ValueError(f"Parquet file {parquet_path} missing score column '{score_col}' (available: {sorted(avail_cols)})")

    read_cols = ["text", score_col]
    for opt in ("edu_score", "edu_int_score", "language"):
        if opt in avail_cols and opt not in read_cols:
            read_cols.append(opt)

    out_zst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_zst.with_suffix(out_zst.suffix + ".tmp")

    rows_scanned = 0
    rows_kept = 0
    chars_kept = 0
    t0 = time.perf_counter()

    cctx = zstd.ZstdCompressor(level=zstd_level, threads=max(0, zstd_threads))
    try:
        with tmp_path.open("wb") as raw_fh, cctx.stream_writer(raw_fh) as zw:
            for batch in pf.iter_batches(batch_size=batch_size, columns=read_cols):
                rows_scanned += batch.num_rows
                filtered = filter_arrow_batch(
                    batch,
                    score_col=score_col,
                    min_score=min_score,
                    strict=strict,
                    language=language,
                    min_chars=min_chars,
                )
                if filtered.num_rows == 0:
                    continue

                texts = filtered["text"].to_pylist()
                edu_scores = filtered["edu_score"].to_pylist() if "edu_score" in filtered.column_names else None
                edu_ints = filtered["edu_int_score"].to_pylist() if "edu_int_score" in filtered.column_names else None

                lines: list[str] = []
                for idx, txt in enumerate(texts):
                    if keep_meta:
                        meta: dict[str, Any] = {}
                        if edu_scores is not None:
                            meta["edu_score"] = edu_scores[idx]
                        if edu_ints is not None:
                            meta["edu_int_score"] = edu_ints[idx]
                        rec = {"text": txt, "meta": meta}
                    else:
                        rec = {"text": txt}
                    lines.append(json.dumps(rec, ensure_ascii=False))
                    chars_kept += len(txt)
                    rows_kept += 1
                    if max_docs > 0 and rows_kept >= max_docs:
                        break

                if lines:
                    zw.write(("\n".join(lines) + "\n").encode("utf-8"))
                if max_docs > 0 and rows_kept >= max_docs:
                    break

        tmp_path.replace(out_zst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    elapsed = time.perf_counter() - t0
    out_bytes = out_zst.stat().st_size
    return {
        "file": out_zst.name,
        "rows_scanned": rows_scanned,
        "rows_kept": rows_kept,
        "retention_pct": round(100.0 * rows_kept / max(1, rows_scanned), 2),
        "chars_kept": chars_kept,
        "est_tokens": chars_kept // 4,
        "compressed_bytes": out_bytes,
        "elapsed_sec": round(elapsed, 2),
    }


def _load_manifest(manifest_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        data.setdefault("train_shards", {})
        data.setdefault("val_shards", {})
        return data
    return {
        "dataset": config["repo_id"],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "filter": config,
        "train_shards": {},
        "val_shards": {},
        "totals": {},
    }


def _save_manifest(manifest_path: Path, manifest: dict[str, Any]) -> None:
    def _agg(d: dict[str, dict[str, Any]]) -> dict[str, Any]:
        return {
            "num_shards": len(d),
            "rows_scanned": sum(v["rows_scanned"] for v in d.values()),
            "rows_kept": sum(v["rows_kept"] for v in d.values()),
            "chars_kept": sum(v["chars_kept"] for v in d.values()),
            "est_tokens": sum(v["est_tokens"] for v in d.values()),
            "compressed_bytes": sum(v["compressed_bytes"] for v in d.values()),
        }

    manifest["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    manifest["totals"] = {
        "train": _agg(manifest["train_shards"]),
        "val": _agg(manifest["val_shards"]),
    }
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.replace(manifest_path)


def _download_shard(
    repo_id: str,
    repo_file: str,
    tmp_dir: Path,
    seed_dir: Path | None,
    max_retries: int = 3,
) -> tuple[Path, Path | None]:
    """Download `repo_file` into an isolated per-shard scratch dir (or reuse from `seed_dir`).

    Returns `(local_path, scratch_dir_to_delete_or_none)`. Isolating each shard in its own
    subdirectory guarantees 1-ahead prefetch never collides with cleanup of the prior shard.
    """
    if seed_dir is not None:
        seeded = seed_dir / repo_file
        if seeded.exists():
            return seeded, None

    slot_dir = tmp_dir / Path(repo_file).stem
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            slot_dir.mkdir(parents=True, exist_ok=True)
            local = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=repo_file,
                    repo_type="dataset",
                    local_dir=str(slot_dir),
                )
            )
            return local, slot_dir
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            shutil.rmtree(slot_dir, ignore_errors=True)
            if attempt < max_retries:
                wait = 5 * attempt
                print(f"[retry] {repo_file} attempt {attempt}/{max_retries} failed ({exc}); retrying in {wait}s...", flush=True)
                time.sleep(wait)
    assert last_exc is not None
    raise last_exc


def _cleanup_download(slot_dir: Path | None) -> None:
    if slot_dir is not None:
        shutil.rmtree(slot_dir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch filtered HuggingFaceTB/dclm-edu shards to .jsonl.zst")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path.home() / "Projects" / "trainingdata" / "dclm_edu",
        help="Destination directory (creates train/, val/, MANIFEST.json)",
    )
    parser.add_argument("--repo-id", default="HuggingFaceTB/dclm-edu")
    parser.add_argument("--prefix", default="data/")
    parser.add_argument(
        "--score-col",
        default="edu_score",
        choices=["edu_score", "edu_int_score"],
        help="Score column to filter on (default: edu_score continuous float)",
    )
    parser.add_argument("--min-score", type=float, default=3.0, help="Score threshold (default: 3.0)")
    parser.add_argument(
        "--strict",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use strict '>' (default: True -> edu_score > 3.0); pass --no-strict for '>='",
    )
    parser.add_argument("--language", default="en", help="Language filter (empty string disables)")
    parser.add_argument("--min-chars", type=int, default=0, help="Optional minimum character count per document")
    parser.add_argument(
        "--keep-meta",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include edu_score & edu_int_score in JSON 'meta' for future sub-filtering (default: True)",
    )
    parser.add_argument(
        "--target-tokens",
        type=int,
        default=10_000_000_000,
        help="Stop once train est_tokens (~chars/4) reaches this target (0 = no token cap; default: 10B)",
    )
    parser.add_argument("--max-shards", type=int, default=0, help="Max train shards to convert (0 = unlimited)")
    parser.add_argument("--start-shard", type=int, default=0, help="0-based index into sorted parquet list")
    parser.add_argument("--val-shards", type=int, default=1, help="Number of tail shards reserved for val/ (default: 1)")
    parser.add_argument("--max-val-docs", type=int, default=20_000, help="Cap validation docs per val shard (default: 20,000)")
    parser.add_argument("--min-free-gb", type=float, default=50.0, help="Stop safely if free disk drops below this GiB")
    parser.add_argument("--zstd-level", type=int, default=3)
    parser.add_argument("--zstd-threads", type=int, default=2, help="zstd worker threads (keep low to avoid competing with GPU jobs)")
    parser.add_argument("--seed-dir", type=Path, default=None, help="Optional local dir with pre-downloaded parquet files")
    parser.add_argument("--dry-run", action="store_true", help="List planned shards and exit without downloading")
    args = parser.parse_args(argv)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    # Enable Rust hf_transfer automatically only when installed in the active environment
    if importlib.util.find_spec("hf_transfer") is not None:
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

    out_dir = args.out_dir.expanduser().resolve()
    train_dir = out_dir / "train"
    val_dir = out_dir / "val"
    tmp_dir = out_dir / "_tmp_parquet"
    manifest_path = out_dir / "MANIFEST.json"

    api = HfApi()
    all_files = sorted(
        f for f in api.list_repo_files(args.repo_id, repo_type="dataset")
        if f.startswith(args.prefix) and f.endswith(".parquet")
    )
    if not all_files:
        raise RuntimeError(f"No parquet files found in {args.repo_id} under '{args.prefix}'")

    n_val = max(0, min(args.val_shards, len(all_files) - 1))
    val_files = all_files[len(all_files) - n_val :] if n_val > 0 else []
    train_pool = all_files[: len(all_files) - n_val]
    train_files = train_pool[args.start_shard :]
    if args.max_shards > 0:
        train_files = train_files[: args.max_shards]

    op_str = ">" if args.strict else ">="
    lang_filter = args.language if args.language else None
    filter_cfg = {
        "repo_id": args.repo_id,
        "score_col": args.score_col,
        "op": op_str,
        "min_score": args.min_score,
        "language": lang_filter,
        "min_chars": args.min_chars,
        "keep_meta": args.keep_meta,
    }

    print(
        f"[plan] {args.repo_id} | filter: {args.score_col} {op_str} {args.min_score} "
        f"(lang={lang_filter or 'any'}) | pool={len(all_files)} shards | "
        f"train_candidates={len(train_files)} | val={len(val_files)} | "
        f"target_tokens={args.target_tokens/1e9:.2f}B | out={out_dir}",
        flush=True,
    )
    if args.dry_run:
        print("  First 5 train shards:", train_files[:5])
        print("  Val shards:", val_files)
        return 0

    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest(manifest_path, filter_cfg)

    def _run_split(
        split_name: str,
        repo_files: list[str],
        dest_dir: Path,
        manifest_bucket: dict[str, dict[str, Any]],
        *,
        target_tokens: int,
        max_docs: int,
    ) -> None:
        pending: list[tuple[str, Path]] = []
        for rf in repo_files:
            stem = Path(rf).stem
            out_zst = dest_dir / f"dclm_edu_{stem}.jsonl.zst"
            if out_zst.exists() and rf in manifest_bucket:
                continue
            pending.append((rf, out_zst))

        cur_tokens = sum(v["est_tokens"] for v in manifest_bucket.values())
        if target_tokens > 0 and cur_tokens >= target_tokens:
            print(f"[{split_name}] Target already satisfied ({cur_tokens/1e9:.3f}B >= {target_tokens/1e9:.3f}B tok).", flush=True)
            return
        if not pending:
            print(f"[{split_name}] All requested shards already converted.", flush=True)
            return

        # Pipeline 1-ahead download while CPU filters & zstd-compresses the current shard
        with ThreadPoolExecutor(max_workers=1) as dl_pool:
            next_fut: Future[tuple[Path, Path | None]] | None = None

            for i, (rf, out_zst) in enumerate(pending):
                if _STOP_REQUESTED:
                    print(f"[{split_name}] Clean stop requested before {rf}.", flush=True)
                    break
                if target_tokens > 0 and cur_tokens >= target_tokens:
                    print(f"[{split_name}] Reached target tokens ({cur_tokens/1e9:.3f}B >= {target_tokens/1e9:.3f}B).", flush=True)
                    break

                free_gb = check_free_disk_gb(out_dir)
                if free_gb < args.min_free_gb:
                    print(
                        f"[{split_name}] Free disk {free_gb:.1f} GiB < floor {args.min_free_gb:.1f} GiB; stopping safely.",
                        flush=True,
                    )
                    break

                if next_fut is None:
                    print(f"[{split_name}] downloading {rf} ({i + 1}/{len(pending)})...", flush=True)
                    local_pq, slot_dir = _download_shard(args.repo_id, rf, tmp_dir, args.seed_dir)
                else:
                    local_pq, slot_dir = next_fut.result()
                    next_fut = None

                # Kick off prefetch for the next shard into its own isolated scratch directory
                will_need_more = (
                    (i + 1 < len(pending))
                    and not _STOP_REQUESTED
                    and (target_tokens == 0 or cur_tokens + 40_000_000 < target_tokens)
                    and (check_free_disk_gb(out_dir) >= args.min_free_gb + 4.0)
                )
                if will_need_more:
                    nxt_rf = pending[i + 1][0]
                    next_fut = dl_pool.submit(_download_shard, args.repo_id, nxt_rf, tmp_dir, args.seed_dir)

                try:
                    stats = convert_parquet_to_jsonl_zst(
                        local_pq,
                        out_zst,
                        score_col=args.score_col,
                        min_score=args.min_score,
                        strict=args.strict,
                        language=lang_filter,
                        min_chars=args.min_chars,
                        keep_meta=args.keep_meta,
                        max_docs=max_docs,
                        zstd_level=args.zstd_level,
                        zstd_threads=args.zstd_threads,
                    )
                finally:
                    _cleanup_download(slot_dir)

                manifest_bucket[rf] = stats
                _save_manifest(manifest_path, manifest)
                cur_tokens += stats["est_tokens"]
                print(
                    f"[{split_name}] {out_zst.name}: kept {stats['rows_kept']:,}/{stats['rows_scanned']:,} "
                    f"({stats['retention_pct']:.1f}%) | ~{stats['est_tokens']/1e6:.1f}M tok | "
                    f"{stats['compressed_bytes']/1e6:.1f} MB | {stats['elapsed_sec']:.1f}s | "
                    f"cum={cur_tokens/1e9:.3f}B tok | free={check_free_disk_gb(out_dir):.1f} GiB",
                    flush=True,
                )

            # Clean up any prefetched shard left over if we stopped early
            if next_fut is not None:
                try:
                    _, leftover_slot = next_fut.result()
                    _cleanup_download(leftover_slot)
                except OSError as exc:
                    print(f"[{split_name}] Cleanup warning on prefetched shard: {exc}", flush=True)

    # Convert val first (1 shard, fast) so validation split exists immediately
    if val_files:
        _run_split("val", val_files, val_dir, manifest["val_shards"], target_tokens=0, max_docs=args.max_val_docs)
    _run_split("train", train_files, train_dir, manifest["train_shards"], target_tokens=args.target_tokens, max_docs=0)

    # Remove empty _tmp_parquet directory when clean
    try:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    except OSError:
        pass

    tot = manifest.get("totals", {})
    tr = tot.get("train", {})
    va = tot.get("val", {})
    print(
        f"\n[done] train: {tr.get('num_shards', 0)} shards, {tr.get('rows_kept', 0):,} docs, "
        f"~{tr.get('est_tokens', 0)/1e9:.3f}B tok ({tr.get('compressed_bytes', 0)/1e9:.2f} GB) | "
        f"val: {va.get('num_shards', 0)} shards, {va.get('rows_kept', 0):,} docs",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
