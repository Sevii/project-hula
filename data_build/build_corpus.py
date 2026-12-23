#!/usr/bin/env python3
"""Build Project Hula's custom training and holdout datasets in Proof-Pile-2 .jsonl.zst format.

Zero external Python dependencies — streams JSONL directly into system `zstd`.

Tracks produced under output_dir:
  - holdout_native/ : Track A (pre-2025 native Sledge code, eval only)
  - code_corpus/    : Track B (2025+ Sledge source code + verified permissive OSS code)
  - docs_corpus/    : Track C (separate Markdown/reST/design docs from Track B sources)

Usage:
  python3 build_corpus.py --manifest manifest.json
  python3 build_corpus.py --manifest manifest.json --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

# Secret filename indicators (always skipped)
SECRET_FILENAME_PATTERNS = [
    re.compile(r"(^|/)\.env(\.|$)", re.IGNORECASE),
    re.compile(r"secret", re.IGNORECASE),
    re.compile(r"credential", re.IGNORECASE),
    re.compile(r"api[_-]?key", re.IGNORECASE),
    re.compile(r"\.(pem|key|p12|pfx|jks|keystore|sqlite3?|db)$", re.IGNORECASE),
    re.compile(r"id_(rsa|ed25519|ecdsa)(\.pub)?$", re.IGNORECASE),
]

# Secret content patterns (file dropped if matched; NEVER log matched secret text!)
SECRET_CONTENT_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----")),
    ("openai_or_openrouter_key", re.compile(r"\bsk-(?:or-v1-|proj-|live-|ant-)?[A-Za-z0-9_-]{20,}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b|\bgithub_pat_[A-Za-z0-9_]{30,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{15,}\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{25,}\b")),
    ("stripe_live_key", re.compile(r"\b[sr]k_live_[0-9A-Za-z]{20,}\b")),
    (
        "hardcoded_secret_assignment",
        re.compile(
            r"""(?i)\b(?:OPENCODE_API_KEY|OPENROUTER_API_KEY|GEMINI_API_KEY|ANTHROPIC_API_KEY|OPENAI_API_KEY|AWS_SECRET_ACCESS_KEY)\s*[:=]\s*['"]?[A-Za-z0-9_\-/.]{16,}['"]?"""
        ),
    ),
]

# Files to skip by suffix
SKIP_SUFFIXES = (
    ".min.js",
    ".min.css",
    ".bundle.js",
    ".bundle.css",
    ".map",
    ".lock",
    ".pb.go",
    ".pb.cc",
    ".pb.h",
    ".generated.ts",
    ".d.ts",
)

HASHED_ASSET_RE = re.compile(r"-[0-9a-f]{12,}\.(js|css)$", re.IGNORECASE)
WORD_RE = re.compile(r"[A-Za-z0-9_]+")


@dataclass
class FileRecord:
    repo: str
    rel_path: str
    source_group: str
    license: str
    lang: str
    text: str
    num_bytes: int
    sha256: str


@dataclass
class BuildStats:
    files_kept: int = 0
    bytes_kept: int = 0
    docs_written: int = 0
    dropped_reasons: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    secret_drops: List[Tuple[str, str]] = field(default_factory=list)
    by_lang_bytes: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    by_repo: Dict[str, Dict[str, int]] = field(default_factory=lambda: defaultdict(lambda: {"files": 0, "bytes": 0}))
    shards: List[Dict[str, object]] = field(default_factory=list)


def compute_shingles(text: str, k: int = 13) -> Set[int]:
    """Compute hashed k-word shingles for cross-split near-duplicate decontamination."""
    words = WORD_RE.findall(text.lower())
    if len(words) < k:
        return set()
    shingles: Set[int] = set()
    # Sample every 4th shingle for speed while retaining strong overlap sensitivity
    step = 4 if len(words) > 200 else 1
    for i in range(0, len(words) - k + 1, step):
        gram = " ".join(words[i : i + k]).encode("utf-8")
        shingles.add(hash(gram))
    return shingles


def check_secret_filename(rel_path: str) -> Optional[str]:
    norm = rel_path.replace("\\", "/")
    for pat in SECRET_FILENAME_PATTERNS:
        if pat.search(norm):
            return f"secret_filename:{pat.pattern}"
    return None


def check_secret_content(text: str) -> Optional[str]:
    for rule_name, pat in SECRET_CONTENT_PATTERNS:
        if pat.search(text):
            return rule_name
    return None


def is_excluded_subpath(rel_to_repo: str, exclude_subdirs: List[str]) -> bool:
    norm = rel_to_repo.replace("\\", "/").lstrip("./")
    for ex in exclude_subdirs:
        ex_norm = ex.replace("\\", "/").strip("/")
        if norm == ex_norm or norm.startswith(ex_norm + "/"):
            return True
    return False


def quality_check(raw: bytes, limits: Dict[str, float]) -> Tuple[Optional[str], Optional[str]]:
    """Return (decoded_text, drop_reason). If drop_reason is not None, drop the file."""
    size = len(raw)
    if size < limits["min_bytes"]:
        return None, "too_small"
    if size > limits["max_bytes"]:
        return None, "too_large"
    if b"\x00" in raw[:4096]:
        return None, "binary_null_byte"
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None, "non_utf8"

    lines = text.splitlines()
    if not lines:
        return None, "empty"
    max_len = max(len(line) for line in lines)
    if max_len > limits["max_line_length"]:
        return None, "line_too_long"

    alpha_count = sum(1 for c in text if c.isalpha())
    if len(text) > 0 and (alpha_count / len(text)) < limits["min_alpha_ratio"]:
        return None, "low_alpha_ratio"

    return text, None


def iter_source_files(
    projects_root: Path,
    source_cfg: Dict,
    ext_map: Dict[str, str],
    global_exclude_dirs: Set[str],
    global_exclude_filenames: Set[str],
    extra_exclude_subdirs: List[str],
    limits: Dict[str, float],
    source_group: str,
    stats: BuildStats,
) -> Iterable[FileRecord]:
    src_path = projects_root / source_cfg["path"]
    repo_name = source_cfg["name"]
    license_str = source_cfg.get("license", "Unknown")
    exclude_subdirs = list(source_cfg.get("exclude_subdirs", [])) + list(extra_exclude_subdirs)
    max_bytes_cap: Optional[int] = source_cfg.get("max_bytes")

    if not src_path.exists():
        stats.dropped_reasons[f"missing_source:{repo_name}"] += 1
        return

    # Single-file source support
    if src_path.is_file():
        ext = os.path.splitext(src_path.name.lower())[1]
        candidates = [(src_path, src_path.name)] if ext in ext_map else []
    else:
        candidates = []
        for dirpath, dirnames, filenames in os.walk(src_path):
            rel_dir = os.path.relpath(dirpath, src_path)
            # Prune excluded directories
            kept_dirs = []
            for d in sorted(dirnames):
                if d in global_exclude_dirs or d.startswith(".") or "venv" in d.lower() or d.endswith(".egg-info"):
                    continue
                sub_rel = d if rel_dir == "." else f"{rel_dir}/{d}"
                if is_excluded_subpath(sub_rel, exclude_subdirs):
                    continue
                kept_dirs.append(d)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                if fname in global_exclude_filenames:
                    stats.dropped_reasons["excluded_filename"] += 1
                    continue
                fl = fname.lower()
                if any(fl.endswith(suf) for suf in SKIP_SUFFIXES) or HASHED_ASSET_RE.search(fl):
                    stats.dropped_reasons["excluded_suffix"] += 1
                    continue
                ext = os.path.splitext(fl)[1]
                if ext not in ext_map:
                    continue
                rel_file = fname if rel_dir == "." else f"{rel_dir}/{fname}"
                if is_excluded_subpath(rel_file, exclude_subdirs):
                    continue
                candidates.append((Path(dirpath) / fname, rel_file))

    collected_bytes = 0
    for fpath, rel_file in candidates:
        if max_bytes_cap is not None and collected_bytes >= max_bytes_cap:
            stats.dropped_reasons[f"capped:{repo_name}"] += 1
            continue

        if fpath.is_symlink():
            stats.dropped_reasons["symlink"] += 1
            continue

        sec_fname = check_secret_filename(rel_file)
        if sec_fname:
            stats.dropped_reasons["secret_filename"] += 1
            stats.secret_drops.append((f"{repo_name}/{rel_file}", sec_fname))
            continue

        try:
            sz = fpath.stat().st_size
            if sz < limits["min_bytes"]:
                stats.dropped_reasons["too_small"] += 1
                continue
            if sz > limits["max_bytes"]:
                stats.dropped_reasons["too_large"] += 1
                continue
            raw = fpath.read_bytes()
        except OSError:
            stats.dropped_reasons["read_error"] += 1
            continue

        text, drop_reason = quality_check(raw, limits)
        if drop_reason is not None or text is None:
            stats.dropped_reasons[drop_reason or "quality_fail"] += 1
            continue

        sec_rule = check_secret_content(text)
        if sec_rule:
            stats.dropped_reasons["secret_content"] += 1
            stats.secret_drops.append((f"{repo_name}/{rel_file}", f"secret_content:{sec_rule}"))
            continue

        ext = os.path.splitext(fpath.name.lower())[1]
        lang = ext_map[ext]
        sha = hashlib.sha256(raw).hexdigest()
        collected_bytes += len(raw)

        yield FileRecord(
            repo=repo_name,
            rel_path=rel_file.replace("\\", "/"),
            source_group=source_group,
            license=license_str,
            lang=lang,
            text=text,
            num_bytes=len(raw),
            sha256=sha,
        )


def pack_records(records: List[FileRecord], track_name: str, pack_by_repo: bool, pack_max_chars: int) -> Iterable[Dict]:
    """Convert FileRecords into Proof-Pile-2 style JSONL rows, optionally packing files within a repo."""
    if not pack_by_repo:
        for r in records:
            header = f"# repo: {r.repo}\n# file: {r.rel_path}\n# lang: {r.lang}\n\n"
            yield {
                "text": header + r.text,
                "meta": {
                    "track": track_name,
                    "source": r.source_group,
                    "repo": r.repo,
                    "license": r.license,
                    "lang": r.lang,
                    "files": [r.rel_path],
                    "bytes": r.num_bytes,
                    "sha256": r.sha256,
                },
            }
        return

    # Group by (repo, source_group) preserving sorted path order
    grouped: Dict[Tuple[str, str], List[FileRecord]] = defaultdict(list)
    for r in records:
        grouped[(r.repo, r.source_group)].append(r)

    for (repo, src_group), repo_recs in sorted(grouped.items()):
        repo_recs.sort(key=lambda x: x.rel_path)
        buf_parts: List[str] = []
        buf_files: List[str] = []
        buf_langs: Set[str] = set()
        buf_bytes = 0
        buf_chars = 0
        lic = repo_recs[0].license

        def flush():
            if not buf_parts:
                return None
            full_text = "\n\n".join(buf_parts)
            return {
                "text": full_text,
                "meta": {
                    "track": track_name,
                    "source": src_group,
                    "repo": repo,
                    "license": lic,
                    "langs": sorted(buf_langs),
                    "files": list(buf_files),
                    "file_count": len(buf_files),
                    "bytes": buf_bytes,
                },
            }

        for r in repo_recs:
            chunk = f"# repo: {r.repo}\n# file: {r.rel_path}\n# lang: {r.lang}\n\n{r.text}"
            if buf_parts and (buf_chars + len(chunk) + 2) > pack_max_chars:
                doc = flush()
                if doc:
                    yield doc
                buf_parts, buf_files, buf_langs, buf_bytes, buf_chars = [], [], set(), 0, 0
            buf_parts.append(chunk)
            buf_files.append(r.rel_path)
            buf_langs.add(r.lang)
            buf_bytes += r.num_bytes
            buf_chars += len(chunk) + 2

        doc = flush()
        if doc:
            yield doc


class ZstdShardWriter:
    """Streams JSONL rows into Zstandard-compressed shards of ~shard_uncompressed_bytes."""

    def __init__(self, out_dir: Path, prefix: str, shard_bytes: int, dry_run: bool = False):
        self.out_dir = out_dir
        self.prefix = prefix
        self.shard_bytes = shard_bytes
        self.dry_run = dry_run
        self.shard_idx = 0
        self.cur_bytes = 0
        self.cur_docs = 0
        self.proc: Optional[subprocess.Popen] = None
        self.cur_path: Optional[Path] = None
        self.shards: List[Dict[str, object]] = []
        if not dry_run:
            out_dir.mkdir(parents=True, exist_ok=True)

    def _open_next(self):
        self.cur_path = self.out_dir / f"{self.prefix}_{self.shard_idx:03d}.jsonl.zst"
        self.shard_idx += 1
        self.cur_bytes = 0
        self.cur_docs = 0
        if not self.dry_run:
            self.proc = subprocess.Popen(
                ["zstd", "-q", "-3", "-f", "-o", str(self.cur_path)],
                stdin=subprocess.PIPE,
            )

    def _close_current(self):
        if self.cur_path is None:
            return
        if not self.dry_run and self.proc is not None:
            assert self.proc.stdin is not None
            self.proc.stdin.close()
            rc = self.proc.wait()
            if rc != 0:
                raise RuntimeError(f"zstd exited with {rc} for {self.cur_path}")
            # Verify archive integrity
            vrc = subprocess.run(["zstd", "-q", "-t", str(self.cur_path)]).returncode
            if vrc != 0:
                raise RuntimeError(f"zstd integrity test failed for {self.cur_path}")
            comp_size = self.cur_path.stat().st_size
            sha = hashlib.sha256(self.cur_path.read_bytes()).hexdigest()
        else:
            comp_size = 0
            sha = "dry-run"

        self.shards.append(
            {
                "file": self.cur_path.name,
                "docs": self.cur_docs,
                "uncompressed_bytes": self.cur_bytes,
                "compressed_bytes": comp_size,
                "est_tokens": int(self.cur_bytes / 4),
                "sha256": sha,
            }
        )
        self.proc = None
        self.cur_path = None

    def write(self, obj: Dict):
        line = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
        if self.cur_path is None or (self.cur_bytes > 0 and self.cur_bytes + len(line) > self.shard_bytes):
            self._close_current()
            self._open_next()
        if not self.dry_run and self.proc is not None:
            assert self.proc.stdin is not None
            self.proc.stdin.write(line)
        self.cur_bytes += len(line)
        self.cur_docs += 1

    def close(self):
        self._close_current()


def main():
    parser = argparse.ArgumentParser(description="Build Project Hula custom training & holdout datasets")
    parser.add_argument("--manifest", type=Path, default=Path(__file__).parent / "manifest.json")
    parser.add_argument("--dry-run", action="store_true", help="Scan and report without writing shards")
    args = parser.parse_args()

    t0 = time.time()
    cfg = json.loads(args.manifest.read_text())
    projects_root = Path(cfg["projects_root"])
    out_root = Path(cfg["output_dir"])
    shard_bytes = int(cfg["shard_uncompressed_bytes"])
    pack_max_chars = int(cfg["pack_max_chars"])
    limits = cfg["file_limits"]
    global_excl_dirs = set(cfg["global_exclude_dirs"])
    global_excl_files = set(cfg["global_exclude_filenames"])
    code_exts = cfg["code_extensions"]
    doc_exts = cfg["doc_extensions"]

    if not args.dry_run:
        if out_root.exists():
            shutil.rmtree(out_root)
        out_root.mkdir(parents=True, exist_ok=True)

    all_stats: Dict[str, BuildStats] = {}
    holdout_shas: Set[str] = set()
    holdout_shingles_by_file: List[Tuple[str, Set[int]]] = []
    holdout_shingle_union: Set[int] = set()

    # -------------------------------------------------------------------------
    # TRACK A: Pre-2025 Native Sledge Holdout
    # -------------------------------------------------------------------------
    print("[Track A] Scanning holdout_native...")
    ta_cfg = cfg["tracks"]["holdout_native"]
    ta_stats = BuildStats()
    ta_records: List[FileRecord] = []
    seen_ta: Set[str] = set()

    for src in ta_cfg["sources"]:
        for rec in iter_source_files(
            projects_root, src, code_exts, global_excl_dirs, global_excl_files, [], limits, "sledge_pre2025", ta_stats
        ):
            if rec.sha256 in seen_ta:
                ta_stats.dropped_reasons["duplicate_within_track"] += 1
                continue
            seen_ta.add(rec.sha256)
            holdout_shas.add(rec.sha256)
            sh = compute_shingles(rec.text)
            if sh:
                holdout_shingles_by_file.append((f"{rec.repo}/{rec.rel_path}", sh))
                holdout_shingle_union.update(sh)
            ta_records.append(rec)
            ta_stats.files_kept += 1
            ta_stats.bytes_kept += rec.num_bytes
            ta_stats.by_lang_bytes[rec.lang] += rec.num_bytes
            ta_stats.by_repo[rec.repo]["files"] += 1
            ta_stats.by_repo[rec.repo]["bytes"] += rec.num_bytes

    writer_a = ZstdShardWriter(out_root / "holdout_native", "holdout", shard_bytes, dry_run=args.dry_run)
    for doc in pack_records(ta_records, "holdout_native", ta_cfg["pack_by_repo"], pack_max_chars):
        writer_a.write(doc)
        ta_stats.docs_written += 1
    writer_a.close()
    ta_stats.shards = writer_a.shards
    all_stats["holdout_native"] = ta_stats
    print(
        f"  -> kept {ta_stats.files_kept} files, {ta_stats.bytes_kept/1024/1024:.2f} MB (~{ta_stats.bytes_kept/4/1e6:.2f}M tok), {ta_stats.docs_written} packed docs"
    )

    def overlaps_holdout(rec: FileRecord) -> bool:
        if rec.sha256 in holdout_shas:
            return True
        sh = compute_shingles(rec.text)
        if len(sh) < 10:
            return False
        # Fast pre-filter against union of all holdout shingles
        common = sh & holdout_shingle_union
        if len(common) < 10 or (len(common) / len(sh)) < 0.4:
            return False
        # Exact file-level Jaccard similarity check (prevents boilerplate license headers from false positives)
        for _, h_sh in holdout_shingles_by_file:
            inter = len(sh & h_sh)
            if inter >= 10:
                union = len(sh | h_sh)
                if union > 0 and (inter / union) >= 0.5:
                    return True
        return False

    # -------------------------------------------------------------------------
    # TRACK B: Code-Heavy Pretraining Corpus (sledge_2025plus + oss_permissive)
    # -------------------------------------------------------------------------
    print("[Track B] Scanning code_corpus...")
    tb_cfg = cfg["tracks"]["code_corpus"]
    tb_stats = BuildStats()
    seen_tb: Set[str] = set()
    tb_shards: List[Dict[str, object]] = []

    for group_name, sources in tb_cfg["groups"].items():
        group_recs: List[FileRecord] = []
        for src in sources:
            for rec in iter_source_files(
                projects_root, src, code_exts, global_excl_dirs, global_excl_files, [], limits, group_name, tb_stats
            ):
                if overlaps_holdout(rec):
                    tb_stats.dropped_reasons["decontaminated_against_holdout"] += 1
                    continue
                if rec.sha256 in seen_tb:
                    tb_stats.dropped_reasons["duplicate_within_track"] += 1
                    continue
                seen_tb.add(rec.sha256)
                group_recs.append(rec)
                tb_stats.files_kept += 1
                tb_stats.bytes_kept += rec.num_bytes
                tb_stats.by_lang_bytes[rec.lang] += rec.num_bytes
                tb_stats.by_repo[rec.repo]["files"] += 1
                tb_stats.by_repo[rec.repo]["bytes"] += rec.num_bytes

        writer_b = ZstdShardWriter(out_root / "code_corpus", group_name, shard_bytes, dry_run=args.dry_run)
        for doc in pack_records(group_recs, "code_corpus", tb_cfg["pack_by_repo"], pack_max_chars):
            writer_b.write(doc)
            tb_stats.docs_written += 1
        writer_b.close()
        tb_shards.extend(writer_b.shards)
        print(
            f"  [{group_name}] kept {len(group_recs)} files, {sum(r.num_bytes for r in group_recs)/1024/1024:.2f} MB (~{sum(r.num_bytes for r in group_recs)/4/1e6:.2f}M tok)"
        )

    tb_stats.shards = tb_shards
    all_stats["code_corpus"] = tb_stats

    # -------------------------------------------------------------------------
    # TRACK C: Separate Docs & Design Notes Corpus
    # -------------------------------------------------------------------------
    print("[Track C] Scanning docs_corpus...")
    tc_cfg = cfg["tracks"]["docs_corpus"]
    tc_stats = BuildStats()
    seen_tc: Set[str] = set()
    tc_shards: List[Dict[str, object]] = []
    extra_doc_excl = tc_cfg.get("extra_exclude_subdirs", {})

    for group_name, sources in tb_cfg["groups"].items():
        doc_group_name = "sledge_docs" if group_name == "sledge_2025plus" else "oss_docs"
        group_recs: List[FileRecord] = []
        for src in sources:
            ex_extra = extra_doc_excl.get(src["name"], [])
            for rec in iter_source_files(
                projects_root, src, doc_exts, global_excl_dirs, global_excl_files, ex_extra, limits, doc_group_name, tc_stats
            ):
                if rec.sha256 in holdout_shas:
                    tc_stats.dropped_reasons["decontaminated_against_holdout"] += 1
                    continue
                if rec.sha256 in seen_tc:
                    tc_stats.dropped_reasons["duplicate_within_track"] += 1
                    continue
                seen_tc.add(rec.sha256)
                group_recs.append(rec)
                tc_stats.files_kept += 1
                tc_stats.bytes_kept += rec.num_bytes
                tc_stats.by_lang_bytes[rec.lang] += rec.num_bytes
                tc_stats.by_repo[rec.repo]["files"] += 1
                tc_stats.by_repo[rec.repo]["bytes"] += rec.num_bytes

        writer_c = ZstdShardWriter(out_root / "docs_corpus", doc_group_name, shard_bytes, dry_run=args.dry_run)
        for doc in pack_records(group_recs, "docs_corpus", tc_cfg["pack_by_repo"], pack_max_chars):
            writer_c.write(doc)
            tc_stats.docs_written += 1
        writer_c.close()
        tc_shards.extend(writer_c.shards)
        print(
            f"  [{doc_group_name}] kept {len(group_recs)} files, {sum(r.num_bytes for r in group_recs)/1024/1024:.2f} MB (~{sum(r.num_bytes for r in group_recs)/4/1e6:.2f}M tok)"
        )

    tc_stats.shards = tc_shards
    all_stats["docs_corpus"] = tc_stats

    elapsed = time.time() - t0
    manifest_out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed, 2),
        "tracks": {},
    }
    for tname, st in all_stats.items():
        manifest_out["tracks"][tname] = {
            "files_kept": st.files_kept,
            "bytes_kept": st.bytes_kept,
            "est_tokens": int(st.bytes_kept / 4),
            "docs_written": st.docs_written,
            "by_lang_bytes": dict(sorted(st.by_lang_bytes.items(), key=lambda x: x[1], reverse=True)),
            "by_repo": dict(sorted(st.by_repo.items(), key=lambda x: x[1]["bytes"], reverse=True)),
            "dropped_reasons": dict(sorted(st.dropped_reasons.items())),
            "secret_drops_count": len(st.secret_drops),
            "shards": st.shards,
        }

    # Generate audit_report.md
    md_lines = [
        "# Project Hula — Dataset Build Audit Report",
        "",
        f"- **Generated:** `{manifest_out['generated_at']}`",
        f"- **Build time:** `{elapsed:.1f}s`",
        "",
        "## Summary by Track",
        "",
        "| Track | Files Kept | Packed Docs | Uncompressed (MB) | Compressed (MB) | Est. Tokens | Secret Drops | Holdout Decontam Drops |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tname, st in all_stats.items():
        comp_mb = sum(s["compressed_bytes"] for s in st.shards) / 1024 / 1024
        decontam = st.dropped_reasons.get("decontaminated_against_holdout", 0)
        md_lines.append(
            f"| `{tname}` | {st.files_kept:,} | {st.docs_written:,} | {st.bytes_kept/1024/1024:.2f} | {comp_mb:.2f} | ~{st.bytes_kept/4/1e6:.2f}M | {len(st.secret_drops)} | {decontam} |"
        )

    for tname, st in all_stats.items():
        md_lines += [
            "",
            f"## Track: `{tname}`",
            "",
            "### Languages",
            "",
            "| Language | Size (MB) | Est. Tokens |",
            "|---|---:|---:|",
        ]
        for lang, b in sorted(st.by_lang_bytes.items(), key=lambda x: x[1], reverse=True):
            md_lines.append(f"| {lang} | {b/1024/1024:.2f} | ~{b/4/1e6:.2f}M |")

        md_lines += [
            "",
            "### Top Repositories",
            "",
            "| Repository | Files | Size (KB) | Est. Tokens |",
            "|---|---:|---:|---:|",
        ]
        for repo, info in sorted(st.by_repo.items(), key=lambda x: x[1]["bytes"], reverse=True)[:25]:
            md_lines.append(f"| `{repo}` | {info['files']:,} | {info['bytes']/1024:.1f} | ~{info['bytes']/4/1e3:.1f}K |")

        md_lines += [
            "",
            "### Dropped Files Breakdown",
            "",
        ]
        for reason, cnt in sorted(st.dropped_reasons.items(), key=lambda x: x[1], reverse=True):
            md_lines.append(f"- `{reason}`: {cnt:,}")

        if st.secret_drops:
            md_lines += [
                "",
                f"### Files Dropped by Secret Scanner ({len(st.secret_drops)})",
                "",
            ]
            for fpath, rule in st.secret_drops[:50]:
                md_lines.append(f"- `{fpath}` (`{rule}`)")
            if len(st.secret_drops) > 50:
                md_lines.append(f"- *... and {len(st.secret_drops) - 50} more*")

    if not args.dry_run:
        (out_root / "MANIFEST.json").write_text(json.dumps(manifest_out, indent=2) + "\n")
        (out_root / "audit_report.md").write_text("\n".join(md_lines) + "\n")
        print(f"\nDone in {elapsed:.1f}s! Output written to: {out_root}")
    else:
        print("\n[DRY RUN] Completed without writing output files.")


if __name__ == "__main__":
    main()
