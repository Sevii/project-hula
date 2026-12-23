#!/usr/bin/env python3
"""Build Project Hula's permissively licensed Lua dataset in Proof-Pile-2 .jsonl.zst format.

Reuses the exact secret-scanning, quality-filtering, SHA-256 deduplication, holdout
decontamination, and zstd integrity verification helpers from `build_corpus.py`.

Output layout under `output_dir` (synced to `popos:~/Projects/trainingdata/lua_corpus/`):
  - code_corpus/
      lua_oss_000.jsonl.zst     : 27 curated MIT / Apache-2.0 Lua repositories
      luatos_iot_000.jsonl.zst  : Deduplicated & capped LuatOS embedded IoT Lua (separate shard)
  - docs_corpus/
      lua_docs_000.jsonl.zst    : English Markdown/reST docs from the 27 core Lua repos
  - MANIFEST.json               : Full repo/license/file/byte/token counts + shard SHA-256s
  - audit_report.md             : Human-readable build & secret/decontamination audit

Usage:
  python3 data_build/build_lua_corpus.py
  python3 data_build/build_lua_corpus.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_corpus import (  # noqa: E402
    BuildStats,
    FileRecord,
    ZstdShardWriter,
    compute_shingles,
    iter_source_files,
    pack_records,
)


def load_holdout_index(holdout_manifest_path: Path) -> Tuple[Set[str], List[Tuple[str, Set[int]]], Set[int]]:
    """Scan Track A (`holdout_native`) from the main manifest so Lua corpus is decontaminated against it."""
    holdout_shas: Set[str] = set()
    holdout_shingles_by_file: List[Tuple[str, Set[int]]] = []
    holdout_shingle_union: Set[int] = set()

    if not holdout_manifest_path.exists():
        return holdout_shas, holdout_shingles_by_file, holdout_shingle_union

    main_cfg = json.loads(holdout_manifest_path.read_text())
    projects_root = Path(main_cfg["projects_root"])
    ta_cfg = main_cfg["tracks"]["holdout_native"]
    tmp_stats = BuildStats()

    for src in ta_cfg["sources"]:
        for rec in iter_source_files(
            projects_root,
            src,
            main_cfg["code_extensions"],
            set(main_cfg["global_exclude_dirs"]),
            set(main_cfg["global_exclude_filenames"]),
            [],
            main_cfg["file_limits"],
            "sledge_pre2025",
            tmp_stats,
        ):
            if rec.sha256 in holdout_shas:
                continue
            holdout_shas.add(rec.sha256)
            sh = compute_shingles(rec.text)
            if sh:
                holdout_shingles_by_file.append((f"{rec.repo}/{rec.rel_path}", sh))
                holdout_shingle_union.update(sh)

    return holdout_shas, holdout_shingles_by_file, holdout_shingle_union


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Project Hula permissive Lua corpus (.jsonl.zst)")
    parser.add_argument("--manifest", type=Path, default=Path(__file__).parent / "lua_manifest.json")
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

    print("[Decontam] Indexing Track A (holdout_native)...")
    holdout_shas, holdout_shingles_by_file, holdout_shingle_union = load_holdout_index(
        Path(cfg.get("holdout_manifest", ""))
    )
    print(f"  -> indexed {len(holdout_shas)} holdout files")

    def overlaps_holdout(rec: FileRecord) -> bool:
        if rec.sha256 in holdout_shas:
            return True
        sh = compute_shingles(rec.text)
        if len(sh) < 10:
            return False
        common = sh & holdout_shingle_union
        if len(common) < 10 or (len(common) / len(sh)) < 0.4:
            return False
        for _, h_sh in holdout_shingles_by_file:
            inter = len(sh & h_sh)
            if inter >= 10:
                union = len(sh | h_sh)
                if union > 0 and (inter / union) >= 0.5:
                    return True
        return False

    all_stats: Dict[str, BuildStats] = {}
    group_summaries: Dict[str, Dict[str, object]] = {}
    repo_licenses: Dict[str, str] = {}

    # -------------------------------------------------------------------------
    # TRACK 1: Lua Source Code (`code_corpus/`: lua_oss + luatos_iot)
    # -------------------------------------------------------------------------
    print("[Code] Scanning Lua code repositories...")
    code_cfg = cfg["tracks"]["code_corpus"]
    code_stats = BuildStats()
    seen_code: Set[str] = set()
    code_shards: List[Dict[str, object]] = []

    for group_name, sources in code_cfg["groups"].items():
        group_recs: List[FileRecord] = []
        for src in sources:
            repo_licenses[src["name"]] = src.get("license", "Unknown")
            for rec in iter_source_files(
                projects_root, src, code_exts, global_excl_dirs, global_excl_files, [], limits, group_name, code_stats
            ):
                if overlaps_holdout(rec):
                    code_stats.dropped_reasons["decontaminated_against_holdout"] += 1
                    continue
                if rec.sha256 in seen_code:
                    code_stats.dropped_reasons["duplicate_within_track"] += 1
                    continue
                seen_code.add(rec.sha256)
                group_recs.append(rec)
                code_stats.files_kept += 1
                code_stats.bytes_kept += rec.num_bytes
                code_stats.by_lang_bytes[rec.lang] += rec.num_bytes
                code_stats.by_repo[rec.repo]["files"] += 1
                code_stats.by_repo[rec.repo]["bytes"] += rec.num_bytes

        writer = ZstdShardWriter(out_root / "code_corpus", group_name, shard_bytes, dry_run=args.dry_run)
        docs_in_group = 0
        for doc in pack_records(group_recs, "lua_code_corpus", code_cfg["pack_by_repo"], pack_max_chars):
            writer.write(doc)
            code_stats.docs_written += 1
            docs_in_group += 1
        writer.close()
        code_shards.extend(writer.shards)
        g_bytes = sum(r.num_bytes for r in group_recs)
        g_comp = sum(int(s["compressed_bytes"]) for s in writer.shards)
        group_summaries[group_name] = {
            "repos": len(sources),
            "files": len(group_recs),
            "docs": docs_in_group,
            "uncompressed_bytes": g_bytes,
            "compressed_bytes": g_comp,
            "est_tokens": int(g_bytes / 4),
            "shards": [s["file"] for s in writer.shards],
        }
        print(
            f"  [{group_name}] kept {len(group_recs):,} files, {g_bytes/1024/1024:.2f} MB (~{g_bytes/4/1e6:.2f}M tok), "
            f"{docs_in_group:,} packed docs -> {len(writer.shards)} shard(s)"
        )

    code_stats.shards = code_shards
    all_stats["code_corpus"] = code_stats

    # -------------------------------------------------------------------------
    # TRACK 2: English Lua Documentation (`docs_corpus/`: lua_docs)
    # -------------------------------------------------------------------------
    print("[Docs] Scanning English Lua documentation...")
    docs_cfg = cfg["tracks"]["docs_corpus"]
    docs_stats = BuildStats()
    seen_docs: Set[str] = set()
    docs_recs: List[FileRecord] = []
    extra_doc_excl = docs_cfg.get("extra_exclude_subdirs", {})

    for group_name in docs_cfg["source_groups"]:
        for src in code_cfg["groups"][group_name]:
            ex_extra = extra_doc_excl.get(src["name"], [])
            for rec in iter_source_files(
                projects_root, src, doc_exts, global_excl_dirs, global_excl_files, ex_extra, limits, "lua_docs", docs_stats
            ):
                if rec.sha256 in holdout_shas:
                    docs_stats.dropped_reasons["decontaminated_against_holdout"] += 1
                    continue
                if rec.sha256 in seen_docs:
                    docs_stats.dropped_reasons["duplicate_within_track"] += 1
                    continue
                seen_docs.add(rec.sha256)
                docs_recs.append(rec)
                docs_stats.files_kept += 1
                docs_stats.bytes_kept += rec.num_bytes
                docs_stats.by_lang_bytes[rec.lang] += rec.num_bytes
                docs_stats.by_repo[rec.repo]["files"] += 1
                docs_stats.by_repo[rec.repo]["bytes"] += rec.num_bytes

    writer_docs = ZstdShardWriter(out_root / "docs_corpus", "lua_docs", shard_bytes, dry_run=args.dry_run)
    for doc in pack_records(docs_recs, "lua_docs_corpus", docs_cfg["pack_by_repo"], pack_max_chars):
        writer_docs.write(doc)
        docs_stats.docs_written += 1
    writer_docs.close()
    docs_stats.shards = writer_docs.shards
    all_stats["docs_corpus"] = docs_stats
    print(
        f"  [lua_docs] kept {len(docs_recs):,} files, {docs_stats.bytes_kept/1024/1024:.2f} MB (~{docs_stats.bytes_kept/4/1e6:.2f}M tok)"
    )

    elapsed = time.time() - t0
    manifest_out = {
        "dataset": cfg["dataset_name"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed, 2),
        "code_groups": group_summaries,
        "repo_licenses": dict(sorted(repo_licenses.items())),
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

    # Build human-readable audit_report.md
    md_lines = [
        "# Project Hula — Permissive Lua Corpus Audit Report",
        "",
        f"- **Generated:** `{manifest_out['generated_at']}`",
        f"- **Build time:** `{elapsed:.1f}s`",
        f"- **Source root:** `/Users/nicholassledgianowski/Projects/Reference_Repositories/lua` (28 MIT / Apache-2.0 repos)",
        "",
        "## Summary by Track",
        "",
        "| Track | Files Kept | Packed Docs | Uncompressed (MB) | Compressed (MB) | Est. Tokens | Secret Drops | Holdout Decontam Drops |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tname, st in all_stats.items():
        comp_mb = sum(int(s["compressed_bytes"]) for s in st.shards) / 1024 / 1024
        decontam = st.dropped_reasons.get("decontaminated_against_holdout", 0)
        md_lines.append(
            f"| `{tname}` | {st.files_kept:,} | {st.docs_written:,} | {st.bytes_kept/1024/1024:.2f} | {comp_mb:.2f} | ~{st.bytes_kept/4/1e6:.2f}M | {len(st.secret_drops)} | {decontam} |"
        )

    md_lines += [
        "",
        "## Code Shard Groups",
        "",
        "| Group | Repos | Files | Packed Docs | Uncompressed (MB) | Compressed (MB) | Est. Tokens | Shards |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for gname, ginfo in group_summaries.items():
        md_lines.append(
            f"| `{gname}` | {ginfo['repos']} | {ginfo['files']:,} | {ginfo['docs']:,} | "
            f"{ginfo['uncompressed_bytes']/1024/1024:.2f} | {ginfo['compressed_bytes']/1024/1024:.2f} | "
            f"~{ginfo['est_tokens']/1e6:.2f}M | `{', '.join(ginfo['shards'])}` |"
        )

    for tname, st in all_stats.items():
        md_lines += [
            "",
            f"## Track: `{tname}`",
            "",
            "| Repository | License | Files | Size (KB) | Est. Tokens |",
            "|---|---|---:|---:|---:|",
        ]
        for repo, info in sorted(st.by_repo.items(), key=lambda x: x[1]["bytes"], reverse=True):
            lic = repo_licenses.get(repo, "Unknown")
            md_lines.append(
                f"| `{repo.removeprefix('Reference_Repositories/lua/')}` | {lic} | {info['files']:,} | {info['bytes']/1024:.1f} | ~{info['bytes']/4/1e3:.1f}K |"
            )

        md_lines += ["", "### Dropped Files Breakdown", ""]
        for reason, cnt in sorted(st.dropped_reasons.items(), key=lambda x: x[1], reverse=True):
            md_lines.append(f"- `{reason}`: {cnt:,}")

        if st.secret_drops:
            md_lines += ["", f"### Files Dropped by Secret Scanner ({len(st.secret_drops)})", ""]
            for fpath, rule in st.secret_drops[:50]:
                md_lines.append(f"- `{fpath}` (`{rule}`)")

    if not args.dry_run:
        (out_root / "MANIFEST.json").write_text(json.dumps(manifest_out, indent=2) + "\n")
        (out_root / "audit_report.md").write_text("\n".join(md_lines) + "\n")
        print(f"\nDone in {elapsed:.1f}s! Output written to: {out_root}")
    else:
        print("\n[DRY RUN] Completed without writing output files.")


if __name__ == "__main__":
    main()
