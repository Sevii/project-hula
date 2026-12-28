"""Bundle verification and contract checks for reviewed SFT training data."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ConversationRecord:
    """Verified training conversation paired with offline audit metadata."""

    id: str
    dataset: str
    primary_intent: str
    family_id: str
    messages: list[dict[str, str]]
    expected_tokens: dict[str, int] | None = None
    output_format: str | None = None


@dataclass(frozen=True)
class LoadedSFTBundles:
    """Verified SFT bundle rows and provenance hashes."""

    rows: list[ConversationRecord]
    bundle_hashes: dict[str, dict[str, str]]
    manifest_hashes: dict[str, str]
    tokenizer_sha256: str | None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _unique_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("Duplicate JSON key in SFT bundle")
    return out


def _read_jsonl_verified(path: Path, expected_sha256: str | None) -> tuple[list[dict[str, Any]], str]:
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(f"Checksum mismatch for {path}: expected {expected_sha256}, got {actual}")
    rows = [json.loads(line, object_pairs_hook=_unique_json_pairs) for line in raw.splitlines() if line.strip()]
    return rows, actual


def discover_v9_bundles(data_root: Path) -> list[tuple[str, Path]]:
    """Locate the standard lua and assistant candidates_1000 bundles under data_root."""
    bundles = [
        ("lua", data_root / "lua_sft" / "candidates_1000"),
        ("assistant", data_root / "assistant_sft" / "candidates_1000"),
    ]
    for name, folder in bundles:
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing {name} SFT bundle directory: {folder}")
    return bundles


def load_sft_bundles(
    bundles: list[tuple[str, Path]],
    *,
    tokenizer_path: Path | None = None,
    excluded_families: set[tuple[str, str]] | set[str] | None = None,
    require_split: str = "train",
) -> LoadedSFTBundles:
    """Verify manifest hashes, unique IDs, split membership, alignment, and family exclusions."""
    tok_sha = sha256_file(tokenizer_path) if tokenizer_path is not None else None
    seen_ids: set[str] = set()
    all_rows: list[ConversationRecord] = []
    bundle_hashes: dict[str, dict[str, str]] = {}
    manifest_hashes: dict[str, str] = {}

    excluded_pairs: set[tuple[str, str]] = set()
    excluded_names: set[str] = set()
    if excluded_families:
        for item in excluded_families:
            if isinstance(item, tuple):
                excluded_pairs.add((str(item[0]), str(item[1])))
            else:
                excluded_names.add(str(item))

    for dataset, folder in bundles:
        if dataset in manifest_hashes:
            raise ValueError(f"Duplicate SFT dataset name: {dataset!r}")
        manifest_path = folder / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing manifest.json in {folder}")
        manifest_bytes = manifest_path.read_bytes()
        manifest_hashes[dataset] = hashlib.sha256(manifest_bytes).hexdigest()
        meta = json.loads(manifest_bytes.decode("utf-8"), object_pairs_hook=_unique_json_pairs)

        if meta.get("dataset") != dataset:
            raise ValueError(f"Bundle {folder} manifest dataset {meta.get('dataset')!r} != {dataset!r}")
        if tok_sha is not None and meta.get("tokenizer_sha256") != tok_sha:
            raise ValueError(
                f"Bundle {folder} tokenizer_sha256 {meta.get('tokenizer_sha256')} != {tok_sha}"
            )

        sha_map = meta.get("sha256", {})
        if not isinstance(sha_map, dict) or "candidates.jsonl" not in sha_map or "records.jsonl" not in sha_map:
            raise ValueError(f"Bundle {folder} manifest missing required sha256 entries")

        if not all(isinstance(sha_map[k], str) and sha_map[k] for k in ("records.jsonl", "candidates.jsonl")):
            raise ValueError(f"Bundle {folder} missing required sha256 entries")
        file_hashes: dict[str, str] = {}
        candidates, file_hashes["candidates.jsonl"] = _read_jsonl_verified(
            folder / "candidates.jsonl", sha_map["candidates.jsonl"]
        )
        records, file_hashes["records.jsonl"] = _read_jsonl_verified(
            folder / "records.jsonl", sha_map["records.jsonl"]
        )
        if "checks.jsonl" in sha_map:
            checks_sha = sha256_file(folder / "checks.jsonl")
            if checks_sha != sha_map["checks.jsonl"]:
                raise ValueError(
                    f"Checksum mismatch for {folder / 'checks.jsonl'}: expected {sha_map['checks.jsonl']}, got {checks_sha}"
                )
            file_hashes["checks.jsonl"] = checks_sha
        bundle_hashes[dataset] = file_hashes

        expected_count = meta.get("count")
        if len(candidates) != len(records) or len(candidates) == 0 or (
            expected_count is not None and len(candidates) != expected_count
        ):
            raise ValueError(
                f"Bundle {folder} row count mismatch: candidates={len(candidates)}, records={len(records)}, manifest={expected_count}"
            )

        if "counts" in meta:
            actual_intents = Counter(r.get("primary_intent") for r in records)
            if dict(actual_intents) != dict(meta["counts"]):
                raise ValueError(f"Bundle {folder} intent counts differ from manifest")

        for line_no, (cand, rec) in enumerate(zip(candidates, records, strict=True), 1):
            if set(cand.keys()) != {"id", "messages"}:
                raise ValueError(
                    f"Bundle {folder} candidates.jsonl line {line_no} contains unexpected keys: {sorted(cand.keys())}"
                )
            rec_id = cand["id"]
            if not isinstance(rec_id, str) or not rec_id:
                raise ValueError(f"Bundle {folder} line {line_no} has invalid id")
            if rec.get("id") != rec_id:
                raise ValueError(f"Bundle {folder} line {line_no} ID mismatch: {rec_id!r} != {rec.get('id')!r}")
            if cand["messages"] != rec.get("messages"):
                raise ValueError(f"Bundle {folder} line {line_no} messages mismatch for {rec_id!r}")
            if rec_id in seen_ids:
                raise ValueError(f"Duplicate conversation ID across SFT bundles: {rec_id!r}")
            seen_ids.add(rec_id)

            split = rec.get("split")
            if require_split and split != require_split:
                raise ValueError(f"Record {rec_id!r} has split {split!r}, expected {require_split!r}")

            family_id = str(rec.get("family_id", ""))
            if not family_id:
                raise ValueError(f"Record {rec_id!r} is missing family_id")
            if family_id in excluded_names or (dataset, family_id) in excluded_pairs:
                raise ValueError(f"Record {rec_id!r} belongs to excluded family ({dataset}, {family_id})")

            intent = str(rec.get("primary_intent", ""))
            if not intent:
                raise ValueError(f"Record {rec_id!r} is missing primary_intent")

            expected_tokens = rec.get("tokens")
            if expected_tokens is not None and not isinstance(expected_tokens, dict):
                raise ValueError(f"Record {rec_id!r} has malformed tokens metadata")

            all_rows.append(
                ConversationRecord(
                    id=rec_id,
                    dataset=dataset,
                    primary_intent=intent,
                    family_id=family_id,
                    messages=cand["messages"],
                    expected_tokens=expected_tokens,
                    output_format=rec.get("output_format"),
                )
            )

    return LoadedSFTBundles(
        rows=all_rows,
        bundle_hashes=bundle_hashes,
        manifest_hashes=manifest_hashes,
        tokenizer_sha256=tok_sha,
    )


def load_v9_bundles(
    data_root: Path,
    *,
    tokenizer_path: Path | None = None,
    excluded_families: set[tuple[str, str]] | set[str] | None = None,
) -> LoadedSFTBundles:
    """Verify and load both reviewed v9 SFT bundles under data_root."""
    return load_sft_bundles(
        discover_v9_bundles(data_root),
        tokenizer_path=tokenizer_path,
        excluded_families=excluded_families,
    )


def prepare_run_dir(path: Path, *, resume: dict[str, Any] | None = None) -> str:
    """Reserve a fresh destination, or verify the exact checkpoint boundary in place."""
    path.mkdir(parents=True, exist_ok=True)
    marker = path / ".posttrain-run"
    if not any(path.iterdir()):
        run_id = uuid.uuid4().hex
        with marker.open("x", encoding="utf-8") as fh:
            fh.write(run_id)
        return run_id
    if resume is None or not marker.is_file():
        raise ValueError(f"Run directory must be empty for a new job: {path}")
    run_id = marker.read_text(encoding="utf-8")
    if run_id != resume.get("run_id") or (path / "run_summary.json").exists():
        raise ValueError("Resume directory belongs to another run or is already complete")
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if config.get("run_id") != run_id:
        raise ValueError("Resume configuration does not match the run ID")
    metrics = (path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    last = json.loads(metrics[-1]) if metrics else {}
    if last.get("step") != resume["stage_step"] or last.get("stage_examples_seen") != resume["cursor"]:
        raise ValueError("Resume checkpoint and log cursor differ. Choose a fresh run directory.")
    return run_id
