"""Unit tests for scripts/fetch_dclm_edu.py filtering, zstd output, and manifest helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import zstandard as zstd

from scripts.fetch_dclm_edu import (
    _load_manifest,
    _save_manifest,
    convert_parquet_to_jsonl_zst,
)


def _write_synthetic_parquet(path: Path) -> None:
    tbl = pa.table(
        {
            "text": [
                "low score doc",
                "exact boundary three point zero",
                "good english edu doc above three",
                "high score french doc",
                "top tier english textbook explanation",
                "",
                None,
            ],
            "edu_score": [2.4, 3.0, 3.25, 4.1, 4.6, 4.8, 4.9],
            "edu_int_score": [2, 3, 3, 4, 5, 5, 5],
            "language": ["en", "en", "en", "fr", "en", "en", "en"],
        }
    )
    pq.write_table(tbl, path)


def _read_jsonl_zst(path: Path) -> list[dict]:
    dctx = zstd.ZstdDecompressor()
    with path.open("rb") as fh, dctx.stream_reader(fh) as reader:
        raw = reader.read().decode("utf-8")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def test_strict_edu_score_gt_3_and_language_filter(tmp_path: Path):
    pq_path = tmp_path / "sample.parquet"
    out_zst = tmp_path / "out.jsonl.zst"
    _write_synthetic_parquet(pq_path)

    stats = convert_parquet_to_jsonl_zst(
        pq_path,
        out_zst,
        score_col="edu_score",
        min_score=3.0,
        strict=True,
        language="en",
        keep_meta=True,
    )
    rows = _read_jsonl_zst(out_zst)
    assert [r["text"] for r in rows] == [
        "good english edu doc above three",
        "top tier english textbook explanation",
    ]
    assert rows[0]["meta"] == {"edu_score": 3.25, "edu_int_score": 3}
    assert stats["rows_scanned"] == 7
    assert stats["rows_kept"] == 2
    assert not out_zst.with_suffix(out_zst.suffix + ".tmp").exists()


def test_non_strict_and_int_score_and_max_docs(tmp_path: Path):
    pq_path = tmp_path / "sample.parquet"
    out_ge = tmp_path / "ge.jsonl.zst"
    out_int = tmp_path / "int_gt3.jsonl.zst"
    _write_synthetic_parquet(pq_path)

    # edu_score >= 3.0 includes exact 3.0 boundary
    convert_parquet_to_jsonl_zst(
        pq_path, out_ge, score_col="edu_score", min_score=3.0, strict=False, language="en", keep_meta=False
    )
    rows_ge = _read_jsonl_zst(out_ge)
    assert len(rows_ge) == 3
    assert "meta" not in rows_ge[0]

    # edu_int_score > 3 (>= 4) with language disabled keeps French + English
    convert_parquet_to_jsonl_zst(
        pq_path, out_int, score_col="edu_int_score", min_score=3.0, strict=True, language=None, max_docs=1
    )
    rows_int = _read_jsonl_zst(out_int)
    assert len(rows_int) == 1
    assert rows_int[0]["meta"]["edu_int_score"] >= 4


def test_manifest_roundtrip_totals(tmp_path: Path):
    mp = tmp_path / "MANIFEST.json"
    m = _load_manifest(mp, {"repo_id": "HuggingFaceTB/dclm-edu", "min_score": 3.0})
    m["train_shards"]["data/000_00000.parquet"] = {
        "file": "dclm_edu_000_00000.jsonl.zst",
        "rows_scanned": 100,
        "rows_kept": 15,
        "retention_pct": 15.0,
        "chars_kept": 4000,
        "est_tokens": 1000,
        "compressed_bytes": 500,
        "elapsed_sec": 0.1,
    }
    _save_manifest(mp, m)
    reloaded = _load_manifest(mp, {"repo_id": "HuggingFaceTB/dclm-edu", "min_score": 3.0})
    assert reloaded["totals"]["train"]["num_shards"] == 1
    assert reloaded["totals"]["train"]["est_tokens"] == 1000
