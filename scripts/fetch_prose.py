"""Download a clean slice of FineWeb-Edu (sample-10BT) parquet shards and export to .jsonl.zst."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
import zstandard as zstd
from huggingface_hub import HfApi, hf_hub_download


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch FineWeb-Edu slice to .jsonl.zst")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--repo-id", default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--prefix", default="sample/10BT/")
    parser.add_argument("--num-train-files", type=int, default=2, help="~1.5-2.0B tokens across 2-3 shards")
    parser.add_argument("--num-val-files", type=int, default=1)
    parser.add_argument("--max-val-docs", type=int, default=5000)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    train_dir = out_dir / "train"
    val_dir = out_dir / "val"
    cache_dir = out_dir / "_parquet_cache"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    all_files = sorted(
        f for f in api.list_repo_files(args.repo_id, repo_type="dataset")
        if f.startswith(args.prefix) and f.endswith(".parquet")
    )
    need = args.num_train_files + args.num_val_files
    assert len(all_files) >= need, f"Found only {len(all_files)} parquet files under {args.prefix}"

    train_parquets = all_files[: args.num_train_files]
    val_parquets = all_files[args.num_train_files : need]

    def convert_parquet(repo_file: str, out_zst: Path, max_docs: int = 0) -> int:
        if out_zst.exists():
            print(f"[skip] Already exists: {out_zst}")
            return 0
        print(f"[download] {repo_file}")
        local_pq = hf_hub_download(
            repo_id=args.repo_id,
            filename=repo_file,
            repo_type="dataset",
            local_dir=str(cache_dir),
        )
        pf = pq.ParquetFile(local_pq)
        cctx = zstd.ZstdCompressor(level=3)
        docs = 0
        with out_zst.open("wb") as raw_fh, cctx.stream_writer(raw_fh) as zw:
            for batch in pf.iter_batches(batch_size=4096, columns=["text"]):
                texts = batch.column("text").to_pylist()
                for t in texts:
                    if not t:
                        continue
                    zw.write((json.dumps({"text": t}) + "\n").encode("utf-8"))
                    docs += 1
                    if max_docs > 0 and docs >= max_docs:
                        print(f"[wrote] {out_zst.name}: {docs:,} docs (capped)")
                        Path(local_pq).unlink(missing_ok=True)
                        return docs
        Path(local_pq).unlink(missing_ok=True)
        print(f"[wrote] {out_zst.name}: {docs:,} docs")
        return docs

    for i, rf in enumerate(train_parquets):
        convert_parquet(rf, train_dir / f"fineweb_edu_{i:03d}.jsonl.zst")
    for i, rf in enumerate(val_parquets):
        convert_parquet(rf, val_dir / f"fineweb_edu_val_{i:03d}.jsonl.zst", max_docs=args.max_val_docs)
    print("Done fetching English prose slice!")


if __name__ == "__main__":
    main()
