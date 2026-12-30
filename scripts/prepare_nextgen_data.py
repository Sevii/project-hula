#!/usr/bin/env python3
"""Build the pinned 17-domain `shards_8k_nextgen_v1/` dataset pool for `nextgen_1b_v1`.

Implements Section 5 of `plans/nextgen_1b_pretrain_plan.md`:
  1. Generates and decontaminates the 4 new verified procedural pools:
       - `reading_twins_2048` (`train_easy`, `train`, `val`, paired `twin_a`/`twin_b`)
       - `schema_tables_logs_2048` (`train`, `val`)
       - `state_transitions_2048` (`train`, `val`)
       - `lua_func_tests_2048` (`train`, `val`, batch-verified against pinned `lua.wasm`)
  2. Filters/upgrades `lua_starcoder_clean`, `lua_oss`, and Stage-2-disjoint `loop_fuel_pretrain_2048`.
  3. Links or repacks the 10 existing v3 pools (`prose_dclm`, `prose`, `finemath`, `science`, `code`,
     `synth_2048`, `prontoqa_2048`, `lua_exec_2048`, `lua_exec_pairs_2048`, `openfrontier_2048`).
  4. Emits an immutable SHA-256 `MANIFEST.json` with `recipe="nextgen_1b_v1"` and `48`-row validation
     block indices for all 16 validation domains.

Supports `--smoke` for fast CPU end-to-end verification in unit tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

from scripts.nextgen_data import (
    generate_lua_func_tests,
    generate_reading_twins,
    generate_schema_tables_logs,
    generate_state_transitions,
)
from scripts.prepare_mantis_1b_data import _bucket, _lua_passes_quality
from scripts.prepare_pretrain_v2_data import (
    audit_lua_54_jsonl,
    classify_lua_source,
    verify_loop_fuel_disjointness,
)
from shared.data import ROLE_ANSWER, ROLE_EOS, ROLE_PAD, ROLE_PROMPT, compute_pair_prompt_edits

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_V3 = Path.home() / "Projects/hula_shards/shards_8k_kestrel_v3"
DEFAULT_OUTPUT = Path.home() / "Projects/hula_shards/shards_8k_nextgen_v1"
DEFAULT_TOKENIZER = ROOT / "data/lua_sft/tokenizer.json"
DEFAULT_HULA_PACK = ROOT / "target/release/hula-pack"

REUSED_V3_POOLS = (
    "prose_dclm",
    "prose",
    "finemath",
    "science",
    "code",
    "synth_2048",
    "prontoqa_2048",
    "lua_exec_2048",
    "lua_exec_pairs_2048",
    "openfrontier_2048",
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def pack_binpack_python(
    jsonl_path: Path,
    out_dir: Path,
    domain_name: str,
    tok: Tokenizer,
    *,
    block_size: int = 2048,
    paired: bool = False,
    seed: int = 1729,
) -> dict[str, Any]:
    """Pure-Python exact equivalent of `hula-pack --pack-mode binpack --emit-roles [--paired-mode]`."""
    stride = block_size + 1
    eos_id = tok.token_to_id("<|eos|>")
    pad_id = tok.token_to_id("<|pad|>")
    assert eos_id is not None and pad_id is not None

    def encode_doc(row: dict[str, Any]) -> tuple[list[int], list[int]] | None:
        if "prompt" in row and "answer" in row:
            p_ids = tok.encode(str(row["prompt"]), add_special_tokens=False).ids
            a_ids = tok.encode(str(row["answer"]), add_special_tokens=False).ids
            seq = p_ids + a_ids + [eos_id]
            if not p_ids or not a_ids or len(seq) > stride:
                return None
            roles = [ROLE_PROMPT] * len(p_ids) + [ROLE_ANSWER] * len(a_ids) + [ROLE_EOS]
            return seq, roles
        text = str(row.get("text", ""))
        ids = tok.encode(text, add_special_tokens=False).ids + [eos_id]
        if len(ids) <= 1 or len(ids) > stride:
            return None
        return ids, [ROLE_PROMPT] * (len(ids) - 1) + [ROLE_EOS]

    def write_stream(docs: list[tuple[list[int], list[int]]], dest: Path, name: str) -> dict[str, Any]:
        blocks_t: list[np.ndarray] = []
        blocks_r: list[np.ndarray] = []
        cur_t: list[int] = []
        cur_r: list[int] = []

        def flush() -> None:
            nonlocal cur_t, cur_r
            if not cur_t:
                return
            rem = stride - len(cur_t)
            if rem > 0:
                cur_t.extend([pad_id] * rem)
                cur_r.extend([ROLE_PAD] * rem)
            blocks_t.append(np.asarray(cur_t, dtype=np.uint16))
            blocks_r.append(np.asarray(cur_r, dtype=np.uint8))
            cur_t, cur_r = [], []

        for seq, roles in docs:
            if cur_t and len(cur_t) + len(seq) > stride:
                flush()
            cur_t.extend(seq)
            cur_r.extend(roles)
        flush()
        if not blocks_t:
            raise ValueError(f"No valid documents packed for {name}")

        dest.mkdir(parents=True, exist_ok=True)
        tok_arr = np.concatenate(blocks_t)
        role_arr = np.concatenate(blocks_r)
        bin_name = f"{name}_0000.bin"
        role_name = f"{name}_0000.role.bin"
        tok_arr.tofile(dest / bin_name)
        role_arr.tofile(dest / role_name)
        manifest = {
            "domain": name,
            "dtype": "uint16",
            "vocab_size": tok.get_vocab_size(),
            "eos_id": eos_id,
            "total_tokens": int(tok_arr.size),
            "total_docs": len(docs),
            "shards": [{"file": bin_name, "tokens": int(tok_arr.size), "role_file": role_name}],
            "pack_mode": "binpack",
            "block_size": block_size,
            "block_stride": stride,
            "pad_id": pad_id,
            "has_roles": True,
            "total_blocks": len(blocks_t),
        }
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest

    if not paired:
        docs: list[tuple[list[int], list[int]]] = []
        with jsonl_path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                enc = encode_doc(json.loads(line))
                if enc is not None:
                    docs.append(enc)
        random.Random(seed).shuffle(docs)
        return write_stream(docs, out_dir, domain_name)

    # Paired lockstep binpacking: Twin A and Twin B advance block-for-block identically
    pairs: list[tuple[tuple[list[int], list[int]], tuple[list[int], list[int]]]] = []
    with jsonl_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            item = json.loads(line)
            ea = encode_doc(item["a"])
            eb = encode_doc(item["b"])
            if ea is not None and eb is not None:
                pairs.append((ea, eb))
    random.Random(seed).shuffle(pairs)

    blocks_ta, blocks_ra, blocks_ea, blocks_tb, blocks_rb, blocks_eb = [], [], [], [], [], []
    cta, cra, cea, ctb, crb, ceb = [], [], [], [], [], []

    def flush_pair() -> None:
        nonlocal cta, cra, cea, ctb, crb, ceb
        if not cta:
            return
        for arr_t, arr_r, arr_e, dst_t, dst_r, dst_e in (
            (cta, cra, cea, blocks_ta, blocks_ra, blocks_ea),
            (ctb, crb, ceb, blocks_tb, blocks_rb, blocks_eb),
        ):
            rem = stride - len(arr_t)
            if rem > 0:
                arr_t.extend([pad_id] * rem)
                arr_r.extend([ROLE_PAD] * rem)
                arr_e.extend([0] * rem)
            dst_t.append(np.asarray(arr_t, dtype=np.uint16))
            dst_r.append(np.asarray(arr_r, dtype=np.uint8))
            dst_e.append(np.asarray(arr_e, dtype=np.uint8))
        cta, cra, cea, ctb, crb, ceb = [], [], [], [], [], []

    for (sa, ra), (sb, rb) in pairs:
        if cta and (len(cta) + len(sa) > stride or len(ctb) + len(sb) > stride):
            flush_pair()
        ed_a, ed_b = compute_pair_prompt_edits(sa, ra, sb, rb)
        cta.extend(sa)
        cra.extend(ra)
        cea.extend(ed_a.tolist())
        ctb.extend(sb)
        crb.extend(rb)
        ceb.extend(ed_b.tolist())
    flush_pair()
    if not blocks_ta:
        raise ValueError(f"No valid pairs packed for {domain_name}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for side_name, bt, br, be in (
        ("twin_a", blocks_ta, blocks_ra, blocks_ea),
        ("twin_b", blocks_tb, blocks_rb, blocks_eb),
    ):
        sdir = out_dir / side_name
        sdir.mkdir(parents=True, exist_ok=True)
        ta = np.concatenate(bt)
        ra = np.concatenate(br)
        ea = np.concatenate(be)
        bn = f"{domain_name}_{side_name}_0000.bin"
        rn = f"{domain_name}_{side_name}_0000.role.bin"
        en = f"{domain_name}_{side_name}_0000.edit.bin"
        ta.tofile(sdir / bn)
        ra.tofile(sdir / rn)
        ea.tofile(sdir / en)
        m = {
            "domain": f"{domain_name}_{side_name}",
            "dtype": "uint16",
            "vocab_size": tok.get_vocab_size(),
            "eos_id": eos_id,
            "total_tokens": int(ta.size),
            "total_docs": len(pairs),
            "shards": [{"file": bn, "tokens": int(ta.size), "role_file": rn, "edit_file": en}],
            "pack_mode": "binpack",
            "block_size": block_size,
            "block_stride": stride,
            "pad_id": pad_id,
            "has_roles": True,
            "has_edits": True,
            "total_blocks": len(bt),
        }
        (sdir / "manifest.json").write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")

    paired_manifest = {
        "domain": domain_name,
        "pack_mode": "binpack",
        "block_size": block_size,
        "block_stride": stride,
        "eos_id": eos_id,
        "pad_id": pad_id,
        "has_roles": True,
        "has_edits": True,
        "total_blocks": len(blocks_ta),
        "twin_a": "twin_a",
        "twin_b": "twin_b",
    }
    (out_dir / "paired_manifest.json").write_text(json.dumps(paired_manifest, indent=2) + "\n", encoding="utf-8")
    return paired_manifest


def pack_jsonl(
    jsonl_path: Path,
    out_dir: Path,
    domain_name: str,
    tokenizer_path: Path,
    *,
    block_size: int = 2048,
    paired: bool = False,
    use_python_packer: bool = False,
) -> dict[str, Any]:
    if not use_python_packer and DEFAULT_HULA_PACK.is_file():
        cmd = [
            str(DEFAULT_HULA_PACK),
            "--tokenizer",
            str(tokenizer_path),
            "--inputs",
            str(jsonl_path),
            "--out-dir",
            str(out_dir),
            "--domain",
            domain_name,
            "--pack-mode",
            "binpack",
            "--block-size",
            str(block_size),
            "--emit-roles",
        ]
        if paired:
            cmd.append("--paired-mode")
        subprocess.run(cmd, check=True)
        mpath = out_dir / ("paired_manifest.json" if paired else "manifest.json")
        return json.loads(mpath.read_text())
    tok = Tokenizer.from_file(str(tokenizer_path))
    return pack_binpack_python(jsonl_path, out_dir, domain_name, tok, block_size=block_size, paired=paired)


def write_pinned_manifest(
    root: Path,
    tokenizer_path: Path,
    *,
    recipe: str = "nextgen_1b_v1",
    val_rows_per_domain: int = 48,
    seed: int = 1729,
) -> dict[str, Any]:
    """Compute SHA-256 digests and deterministic immutable validation_blocks for every domain in `root`."""
    sha_map: dict[str, str] = {}
    val_blocks: dict[str, list[int]] = {}
    rng = random.Random(seed)

    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        val_dir = folder / "val"
        if val_dir.is_dir():
            paired_m = val_dir / "paired_manifest.json"
            single_m = val_dir / "manifest.json"
            if paired_m.is_file():
                meta = json.loads(paired_m.read_text())
                total = int(meta["total_blocks"])
                need = min(total, max(1, val_rows_per_domain // 2))
            elif single_m.is_file():
                meta = json.loads(single_m.read_text())
                total = int(meta["total_blocks"]) if meta.get("pack_mode") == "binpack" else (
                    int(meta["total_tokens"]) // (int(meta.get("block_size", 2048)) + 1)
                )
                need = min(total, val_rows_per_domain)
            else:
                continue
            ids = list(range(total))
            rng.shuffle(ids)
            val_blocks[folder.name] = sorted(ids[:need])

        for file in sorted(folder.rglob("*")):
            if file.is_file():
                rel = file.relative_to(root).as_posix()
                sha_map[rel] = sha256_file(file)

    manifest = {
        "recipe": recipe,
        "tokenizer_path": str(tokenizer_path),
        "tokenizer_sha256": sha256_file(tokenizer_path),
        "validation_blocks": val_blocks,
        "sha256": sha_map,
    }
    (root / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def _hardlink_or_copy_tree(src_dir: Path, dst_dir: Path, *, copy: bool = False) -> None:
    """Replicate `src_dir` to `dst_dir` using regular file hardlinks (0 extra bytes, 0 symlinks)."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src_path in sorted(src_dir.rglob("*")):
        rel = src_path.relative_to(src_dir)
        dst_path = dst_dir / rel
        if src_path.is_dir():
            dst_path.mkdir(parents=True, exist_ok=True)
        elif src_path.is_file():
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            if copy:
                shutil.copy2(src_path, dst_path)
            else:
                try:
                    os.link(src_path, dst_path)
                except OSError:
                    shutil.copy2(src_path, dst_path)


def _copy_or_link_pool(src_dir: Path, dst_dir: Path, *, copy: bool = False) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("train", "train_easy", "val"):
        s = src_dir / sub
        if s.is_dir():
            _hardlink_or_copy_tree(s, dst_dir / sub, copy=copy)


def _pack_stream_hula(
    inputs: list[Path],
    out_dir: Path,
    domain_name: str,
    tokenizer_path: Path,
    *,
    max_tokens: int,
) -> dict[str, Any]:
    if not DEFAULT_HULA_PACK.is_file():
        raise FileNotFoundError(f"Expected Rust hula-pack binary at {DEFAULT_HULA_PACK}")
    cmd = [
        str(DEFAULT_HULA_PACK),
        "--tokenizer",
        str(tokenizer_path),
        "--out-dir",
        str(out_dir),
        "--domain",
        domain_name,
        "--pack-mode",
        "stream",
        "--max-tokens",
        str(max_tokens),
    ]
    for inp in inputs:
        cmd.extend(["--inputs", str(inp)])
    subprocess.run(cmd, check=True)
    return json.loads((out_dir / "manifest.json").read_text())


def _pack_clean_lua_from_parquets(
    starcoder_lua_dir: Path,
    lua_corpus_dir: Path | None,
    source_v3_dir: Path | None,
    out_root: Path,
    stage: Path,
    tokenizer_path: Path,
    *,
    lua_oss_train_tokens: int = 60_000_000,
    lua_sc_train_tokens: int = 160_000_000,
    lua_sc_val_tokens: int = 5_000_000,
    oss_min_stars: int = 50,
) -> dict[str, Any]:
    """Filter raw StarCoder Lua parquets into dialect-clean, repo-disjoint `lua_oss` & `lua_starcoder_clean`."""
    import pyarrow.parquet as pq
    import zstandard as zstd

    shards = sorted(starcoder_lua_dir.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No StarCoder Lua parquet shards in {starcoder_lua_dir}")

    # Collect SHA-256 of existing curated lua_corpus docs so StarCoder expansion never duplicates them
    seen_sha: set[bytes] = set()
    oss_stage = stage / "lua_oss_clean_train.jsonl"
    oss_val_stage = stage / "lua_oss_clean_val.jsonl"
    sc_tr_stage = stage / "lua_sc_clean_train.jsonl"
    sc_va_stage = stage / "lua_sc_clean_val.jsonl"

    oss_chars = sc_tr_chars = sc_va_chars = 0
    oss_budget = int(lua_oss_train_tokens * 4.2)
    sc_tr_budget = int(lua_sc_train_tokens * 4.2)
    sc_va_budget = int(lua_sc_val_tokens * 4.5)

    stats: dict[str, int] = {
        "lua_corpus_train_docs": 0,
        "lua_corpus_val_docs": 0,
        "starcoder_total": 0,
        "rejected_quality": 0,
        "rejected_dialect": 0,
        "dedup_skipped": 0,
        "oss_expansion_docs": 0,
        "sc_clean_train_docs": 0,
        "sc_clean_val_docs": 0,
    }
    dialect_counts: dict[str, int] = {}

    with (
        oss_stage.open("w", encoding="utf-8") as zw_oss,
        oss_val_stage.open("w", encoding="utf-8") as zw_oss_va,
        sc_tr_stage.open("w", encoding="utf-8") as zw_str,
        sc_va_stage.open("w", encoding="utf-8") as zw_sva,
    ):
        # 1. Seed lua_oss train & val from curated permissive lua_corpus with strict 95/5 doc-hash split
        if lua_corpus_dir is not None and lua_corpus_dir.is_dir():
            dctx = zstd.ZstdDecompressor()
            for zpath in sorted(lua_corpus_dir.rglob("*.jsonl.zst")):
                with zpath.open("rb") as raw, dctx.stream_reader(raw) as reader:
                    buf = b""
                    while True:
                        chunk = reader.read(1 << 20)
                        if not chunk:
                            break
                        buf += chunk
                        lines = buf.split(b"\n")
                        buf = lines.pop()
                        for raw_ln in lines:
                            if not raw_ln.strip():
                                continue
                            rec = json.loads(raw_ln)
                            txt = str(rec.get("text", ""))
                            if not txt:
                                continue
                            h = hashlib.sha256(txt.encode("utf-8")).digest()
                            if h in seen_sha:
                                continue
                            seen_sha.add(h)
                            out_line = json.dumps({"text": txt}, ensure_ascii=False) + "\n"
                            if _bucket(h.hex(), 20) == 0:
                                zw_oss_va.write(out_line)
                                stats["lua_corpus_val_docs"] += 1
                            else:
                                zw_oss.write(out_line)
                                oss_chars += len(txt)
                                stats["lua_corpus_train_docs"] += 1

        # 2. Stream StarCoder Lua parquets into strictly repo-disjoint lua_oss (>=50★) vs lua_starcoder_clean (<50★)
        done = False
        for pq_path in shards:
            if done:
                break
            pf = pq.ParquetFile(pq_path)
            for batch in pf.iter_batches(
                batch_size=4096, columns=["content", "max_stars_repo_name", "max_stars_count", "id"]
            ):
                contents = batch.column("content").to_pylist()
                repos = batch.column("max_stars_repo_name").to_pylist()
                stars_list = batch.column("max_stars_count").to_pylist()
                ids = batch.column("id").to_pylist()
                for content, repo, stars, doc_id in zip(contents, repos, stars_list, ids, strict=True):
                    stats["starcoder_total"] += 1
                    if not content:
                        stats["rejected_quality"] += 1
                        continue
                    if _lua_passes_quality(content) is not None:
                        stats["rejected_quality"] += 1
                        continue
                    info = classify_lua_source(content)
                    if not info["clean_lua54"]:
                        stats["rejected_dialect"] += 1
                        for flag in info["dialects"]:
                            dialect_counts[flag] = dialect_counts.get(flag, 0) + 1
                        continue
                    h = hashlib.sha256(content.encode("utf-8")).digest()
                    if h in seen_sha:
                        stats["dedup_skipped"] += 1
                        continue
                    seen_sha.add(h)

                    star_cnt = int(stars or 0)
                    split_key = str(repo or doc_id or stats["starcoder_total"])
                    line = json.dumps({"text": content}, ensure_ascii=False) + "\n"

                    if star_cnt >= oss_min_stars and info["has_function"]:
                        # High-star clean Lua 5.4 library repos -> lua_oss expansion (zero overlap with starcoder_clean!)
                        if _bucket(split_key, 50) == 0:
                            zw_oss_va.write(line)
                        elif oss_chars < oss_budget:
                            zw_oss.write(line)
                            oss_chars += len(content)
                            stats["oss_expansion_docs"] += 1
                    else:
                        # Remaining clean Lua 5.4 repos -> lua_starcoder_clean with 98/2 repo-level train/val split
                        if _bucket(split_key, 50) == 0:
                            if sc_va_chars < sc_va_budget:
                                zw_sva.write(line)
                                sc_va_chars += len(content)
                                stats["sc_clean_val_docs"] += 1
                        else:
                            if sc_tr_chars < sc_tr_budget:
                                zw_str.write(line)
                                sc_tr_chars += len(content)
                                stats["sc_clean_train_docs"] += 1

                    if oss_chars >= oss_budget and sc_tr_chars >= sc_tr_budget and sc_va_chars >= sc_va_budget:
                        done = True
                        break

    # Pack lua_oss train & val freshly from the disjoint 95/5 split (0 train/val overlap guaranteed!)
    oss_tr_m = _pack_stream_hula(
        [oss_stage], out_root / "lua_oss" / "train", "lua_oss_train", tokenizer_path, max_tokens=lua_oss_train_tokens
    )
    oss_va_m = _pack_stream_hula(
        [oss_val_stage] if stats["lua_corpus_val_docs"] > 0 else [sc_va_stage],
        out_root / "lua_oss" / "val",
        "lua_oss_val",
        tokenizer_path,
        max_tokens=2_000_000,
    )

    # Pack lua_starcoder_clean train & val (stream)
    sc_tr_m = _pack_stream_hula(
        [sc_tr_stage],
        out_root / "lua_starcoder_clean" / "train",
        "lua_starcoder_clean_train",
        tokenizer_path,
        max_tokens=lua_sc_train_tokens,
    )
    sc_va_m = _pack_stream_hula(
        [sc_va_stage],
        out_root / "lua_starcoder_clean" / "val",
        "lua_starcoder_clean_val",
        tokenizer_path,
        max_tokens=lua_sc_val_tokens,
    )
    return {
        "stats": stats,
        "dialect_rejections": dialect_counts,
        "lua_oss_train_tokens": oss_tr_m["total_tokens"],
        "lua_oss_val_tokens": oss_va_m["total_tokens"],
        "lua_starcoder_clean_train_tokens": sc_tr_m["total_tokens"],
        "lua_starcoder_clean_val_tokens": sc_va_m["total_tokens"],
    }


def _pack_disjoint_loop_fuel_dirs(
    loop_fuel_dirs: list[Path],
    stage2_dir: Path | None,
    out_dir: Path,
    tokenizer_path: Path,
    stage: Path,
    *,
    seed: int = 20270501,
) -> dict[str, Any]:
    """Verify zero prompt overlap against Stage-2 Path A `release_v1`, merge, and binpack `loop_fuel_pretrain_2048`."""
    from scripts.pack_loop_fuel_shards import pack_split

    merged_train = stage / "loop_fuel_pretrain_merged_train.jsonl"
    merged_val = stage / "loop_fuel_pretrain_merged_val.jsonl"

    stage2_prompts: set[bytes] = set()
    if stage2_dir is not None and stage2_dir.is_dir():
        for sp in ("train.jsonl", "val.jsonl"):
            p = stage2_dir / sp
            if p.is_file():
                with p.open(encoding="utf-8") as fh:
                    for line in fh:
                        if not line.strip():
                            continue
                        obj = json.loads(line)
                        sides_list = (obj["a"], obj["b"]) if "a" in obj else (obj,)
                        for s in sides_list:
                            stage2_prompts.add(hashlib.sha256(str(s["prompt"]).encode("utf-8")).digest())

    tr_kept = tr_overlap = va_kept = va_overlap = 0
    seen_tr: set[bytes] = set()
    seen_va: set[bytes] = set()

    # Pass 1: write merged_val first so every val prompt is strictly excluded from merged_train across seeds
    with merged_val.open("w", encoding="utf-8") as out_va:
        for d in loop_fuel_dirs:
            p = d / "val.jsonl"
            if not p.is_file():
                continue
            with p.open(encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    sides_list = (obj["a"], obj["b"]) if "a" in obj else (obj,)
                    hashes = [hashlib.sha256(str(s["prompt"]).encode("utf-8")).digest() for s in sides_list]
                    if any(h in stage2_prompts for h in hashes):
                        va_overlap += 1
                        continue
                    if any(h in seen_va for h in hashes):
                        continue
                    for h in hashes:
                        seen_va.add(h)
                    out_va.write(line)
                    va_kept += 1

    # Pass 2: write merged_train excluding both Stage-2 release_v1 AND all merged_val prompts
    with merged_train.open("w", encoding="utf-8") as out_tr:
        for d in loop_fuel_dirs:
            p = d / "train.jsonl"
            if not p.is_file():
                continue
            with p.open(encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    sides_list = (obj["a"], obj["b"]) if "a" in obj else (obj,)
                    hashes = [hashlib.sha256(str(s["prompt"]).encode("utf-8")).digest() for s in sides_list]
                    if any(h in stage2_prompts or h in seen_va for h in hashes):
                        tr_overlap += 1
                        continue
                    if any(h in seen_tr for h in hashes):
                        continue
                    for h in hashes:
                        seen_tr.add(h)
                    out_tr.write(line)
                    tr_kept += 1

    tok = Tokenizer.from_file(str(tokenizer_path))
    tr_m = pack_split(merged_train, out_dir / "train", "loop_fuel_pretrain_train", tok, seed=seed)
    va_m = pack_split(merged_val, out_dir / "val", "loop_fuel_pretrain_val", tok, seed=seed + 1)
    return {
        "train_items_kept": tr_kept,
        "train_overlap_filtered": tr_overlap,
        "val_items_kept": va_kept,
        "val_overlap_filtered": va_overlap,
        "stage2_prompts_indexed": len(stage2_prompts),
        "train_tokens": tr_m["total_tokens"],
        "val_tokens": va_m["total_tokens"],
    }


def build_nextgen_dataset(
    *,
    output_dir: Path,
    source_v3_dir: Path | None,
    tokenizer_path: Path = DEFAULT_TOKENIZER,
    block_size: int = 2048,
    smoke: bool = False,
    verify_wasm: bool = True,
    use_python_packer: bool = False,
    lua_starcoder_raw_jsonl: Path | None = None,
    lua_oss_expanded_jsonl: Path | None = None,
    starcoder_lua_dir: Path | None = None,
    lua_corpus_dir: Path | None = None,
    loop_fuel_pretrain_jsonl: Path | None = None,
    loop_fuel_pretrain_dirs: list[Path] | None = None,
    stage2_loop_fuel_jsonl: Path | None = None,
    stage2_loop_fuel_dir: Path | None = None,
    seed: int = 20261229,
) -> dict[str, Any]:
    """End-to-end builder for `shards_8k_nextgen_v1/`."""
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    # Load evaluation decontamination index when running full builds (optional in fast smoke tests)
    exclusions = None
    if not smoke:
        try:
            from scripts.loop_fuel.overlap import QUICK, Exclusions

            exclusions = Exclusions().load(Tokenizer.from_file(str(tokenizer_path)), QUICK, allow_missing_quick=True)
        except Exception:
            exclusions = None

    counts = (
        {
            "rt_easy": 32,
            "rt_train": 64,
            "rt_val": 16,
            "schema_train": 64,
            "schema_val": 16,
            "state_train": 64,
            "state_val": 16,
            "lua_func_train": 48,
            "lua_func_val": 16,
        }
        if smoke
        else {
            # Sized from measured 8K BPE lengths for 2B single-pass headroom (`<92%` utilization at 2B)
            # and guaranteed >=48 distinct 2048-token validation blocks (>=24 paired blocks) per domain:
            # rt_easy ~365 tok/pair -> 22k = ~8.0M tok; rt_train ~685 tok/pair -> 60k = ~41.1M tok;
            # schema ~258 tok/doc -> 145k = ~37.5M tok; state ~114 tok/doc -> 320k = ~36.4M tok;
            # lua_func ~226 tok/doc -> 120k = ~27.1M tok.
            "rt_easy": 22_000,
            "rt_train": 60_000,
            "rt_val": 1_200,
            "schema_train": 145_000,
            "schema_val": 2_000,
            "state_train": 320_000,
            "state_val": 2_000,
            "lua_func_train": 120_000,
            "lua_func_val": 2_400,
        }
    )

    summary: dict[str, Any] = {"recipe": "nextgen_1b_v1", "smoke": smoke, "block_size": block_size}
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as work:
        stage = Path(work)
        out = stage / "shards_8k_nextgen_v1"
        out.mkdir()

        # 1. Generate and pack the 4 new verified procedural domains
        rt_easy_j = stage / "reading_twins_easy.jsonl"
        rt_train_j = stage / "reading_twins_train.jsonl"
        rt_val_j = stage / "reading_twins_val.jsonl"
        summary["reading_twins_easy"] = generate_reading_twins(
            rt_easy_j, num_pairs=counts["rt_easy"], split="train", easy=True, seed=seed + 1, exclusions=exclusions
        )
        summary["reading_twins_train"] = generate_reading_twins(
            rt_train_j, num_pairs=counts["rt_train"], split="train", easy=False, seed=seed + 2, exclusions=exclusions
        )
        summary["reading_twins_val"] = generate_reading_twins(
            rt_val_j, num_pairs=counts["rt_val"], split="val", easy=False, seed=seed + 3, exclusions=exclusions
        )
        for split, jpath in (("train_easy", rt_easy_j), ("train", rt_train_j), ("val", rt_val_j)):
            pack_jsonl(
                jpath,
                out / f"reading_twins_{block_size}" / split,
                f"reading_twins_{split}",
                tokenizer_path,
                block_size=block_size,
                paired=True,
                use_python_packer=use_python_packer or smoke,
            )

        for name, gen_fn, tr_n, va_n, s_off in (
            ("schema_tables_logs", generate_schema_tables_logs, counts["schema_train"], counts["schema_val"], 10),
            ("state_transitions", generate_state_transitions, counts["state_train"], counts["state_val"], 20),
        ):
            tr_j, va_j = stage / f"{name}_train.jsonl", stage / f"{name}_val.jsonl"
            summary[f"{name}_train"] = gen_fn(
                tr_j, num_examples=tr_n, split="train", seed=seed + s_off, exclusions=exclusions
            )
            summary[f"{name}_val"] = gen_fn(
                va_j, num_examples=va_n, split="val", seed=seed + s_off + 1, exclusions=exclusions
            )
            for split, jpath in (("train", tr_j), ("val", va_j)):
                pack_jsonl(
                    jpath,
                    out / f"{name}_{block_size}" / split,
                    f"{name}_{split}",
                    tokenizer_path,
                    block_size=block_size,
                    paired=False,
                    use_python_packer=use_python_packer or smoke,
                )

        lf_tr_j, lf_va_j = stage / "lua_func_tests_train.jsonl", stage / "lua_func_tests_val.jsonl"
        summary["lua_func_tests_train"] = generate_lua_func_tests(
            lf_tr_j,
            num_examples=counts["lua_func_train"],
            split="train",
            seed=seed + 30,
            verify_wasm=verify_wasm,
            exclusions=exclusions,
        )
        summary["lua_func_tests_val"] = generate_lua_func_tests(
            lf_va_j,
            num_examples=counts["lua_func_val"],
            split="val",
            seed=seed + 31,
            verify_wasm=verify_wasm,
            exclusions=exclusions,
        )
        for split, jpath in (("train", lf_tr_j), ("val", lf_va_j)):
            pack_jsonl(
                jpath,
                out / f"lua_func_tests_{block_size}" / split,
                f"lua_func_tests_{split}",
                tokenizer_path,
                block_size=block_size,
                paired=False,
                use_python_packer=use_python_packer or smoke,
            )

        # 2. Upgraded Lua & Loop Fuel pools (when full sources are provided, else reuse from source_v3)
        if starcoder_lua_dir is not None and not smoke:
            summary["lua_clean_build"] = _pack_clean_lua_from_parquets(
                starcoder_lua_dir=starcoder_lua_dir,
                lua_corpus_dir=lua_corpus_dir,
                source_v3_dir=source_v3_dir,
                out_root=out,
                stage=stage,
                tokenizer_path=tokenizer_path,
            )
        else:
            if lua_starcoder_raw_jsonl is not None:
                clean_sc = stage / "lua_starcoder_clean.jsonl"
                summary["lua_starcoder_audit"] = audit_lua_54_jsonl(lua_starcoder_raw_jsonl, clean_out_jsonl=clean_sc)
                pack_jsonl(
                    clean_sc,
                    out / f"lua_starcoder_clean_{block_size}" / "train",
                    "lua_starcoder_clean_train",
                    tokenizer_path,
                    block_size=block_size,
                    use_python_packer=use_python_packer or smoke,
                )
                if source_v3_dir is not None and (source_v3_dir / "lua_starcoder" / "val").is_dir():
                    _hardlink_or_copy_tree(
                        source_v3_dir / "lua_starcoder" / "val",
                        out / f"lua_starcoder_clean_{block_size}" / "val",
                    )
            elif source_v3_dir is not None and (source_v3_dir / "lua_starcoder").is_dir():
                _copy_or_link_pool(source_v3_dir / "lua_starcoder", out / "lua_starcoder_clean")

            if lua_oss_expanded_jsonl is not None:
                pack_jsonl(
                    lua_oss_expanded_jsonl,
                    out / f"lua_oss_{block_size}" / "train",
                    "lua_oss_train",
                    tokenizer_path,
                    block_size=block_size,
                    use_python_packer=use_python_packer or smoke,
                )
                if source_v3_dir is not None and (source_v3_dir / "lua_oss" / "val").is_dir():
                    _hardlink_or_copy_tree(
                        source_v3_dir / "lua_oss" / "val",
                        out / f"lua_oss_{block_size}" / "val",
                    )
            elif source_v3_dir is not None and (source_v3_dir / "lua_oss").is_dir():
                _copy_or_link_pool(source_v3_dir / "lua_oss", out / "lua_oss")

        if loop_fuel_pretrain_dirs and not smoke:
            summary["loop_fuel_pretrain"] = _pack_disjoint_loop_fuel_dirs(
                loop_fuel_pretrain_dirs,
                stage2_loop_fuel_dir,
                out / f"loop_fuel_pretrain_{block_size}",
                tokenizer_path,
                stage,
                seed=seed + 50,
            )
        elif loop_fuel_pretrain_jsonl is not None:
            if stage2_loop_fuel_jsonl is not None:
                disjoint_report = verify_loop_fuel_disjointness(loop_fuel_pretrain_jsonl, stage2_loop_fuel_jsonl)
                summary["loop_fuel_disjointness"] = disjoint_report
                if not disjoint_report["disjoint"]:
                    raise ValueError(f"Loop Fuel pretrain overlaps Stage-2 Path A: {disjoint_report}")
            pack_jsonl(
                loop_fuel_pretrain_jsonl,
                out / f"loop_fuel_pretrain_{block_size}" / "train",
                "loop_fuel_pretrain_train",
                tokenizer_path,
                block_size=block_size,
                use_python_packer=use_python_packer or smoke,
            )
            if source_v3_dir is not None and (source_v3_dir / "loop_fuel_2048" / "val").is_dir():
                _hardlink_or_copy_tree(
                    source_v3_dir / "loop_fuel_2048" / "val",
                    out / f"loop_fuel_pretrain_{block_size}" / "val",
                )
        elif source_v3_dir is not None and (source_v3_dir / "loop_fuel_2048").is_dir():
            _copy_or_link_pool(source_v3_dir / "loop_fuel_2048", out / "loop_fuel_pretrain_2048")

        # 3. Link existing v3 core pools (or synthesize minimal placeholders in --smoke mode)
        if source_v3_dir is not None and not smoke:
            for pool_name in REUSED_V3_POOLS:
                src_pool = source_v3_dir / pool_name
                if not src_pool.is_dir():
                    raise FileNotFoundError(f"Missing v3 pool {src_pool}")
                _copy_or_link_pool(src_pool, out / pool_name)
        elif smoke:
            # In smoke mode, create lightweight valid pools for all remaining domains so full 17-domain loader runs!
            tok = Tokenizer.from_file(str(tokenizer_path))
            for plain_dom in (
                "prose_dclm",
                "prose",
                "finemath",
                "science",
                "code",
                "lua_starcoder_clean",
                "lua_oss",
                "synth",
                "lua_exec",
                "loop_fuel_pretrain",
                "openfrontier",
            ):
                src_j = lf_tr_j if "lua" in plain_dom else (stage / "schema_tables_logs_train.jsonl")
                splits = ("train_easy", "train", "val") if plain_dom == "lua_exec" else ("train", "val")
                for sp in splits:
                    pack_binpack_python(
                        src_j, out / f"{plain_dom}_{block_size}" / sp, f"{plain_dom}_{sp}", tok, block_size=block_size
                    )
            for paired_dom in ("prontoqa", "lua_exec_pairs"):
                splits = ("train_easy", "train", "val") if paired_dom == "prontoqa" else ("train_easy", "train")
                for sp in splits:
                    pack_binpack_python(
                        rt_train_j,
                        out / f"{paired_dom}_{block_size}" / sp,
                        f"{paired_dom}_{sp}",
                        tok,
                        block_size=block_size,
                        paired=True,
                    )

        manifest = write_pinned_manifest(
            out,
            tokenizer_path,
            recipe="nextgen_1b_v1",
            val_rows_per_domain=4 if smoke else 48,
        )
        summary["manifest_sha256"] = sha256_file(out / "MANIFEST.json")
        summary["manifest_files"] = len(manifest["sha256"])
        (out / "BUILD.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        out.rename(output_dir)

    return summary


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-v3", type=Path, default=DEFAULT_SOURCE_V3)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    p.add_argument("--block-size", type=int, default=2048)
    p.add_argument("--lua-starcoder-raw", type=Path, default=None)
    p.add_argument("--lua-oss-expanded", type=Path, default=None)
    p.add_argument("--starcoder-lua-dir", type=Path, default=None)
    p.add_argument("--lua-corpus-dir", type=Path, default=None)
    p.add_argument("--loop-fuel-pretrain", type=Path, default=None)
    p.add_argument("--loop-fuel-pretrain-dirs", type=Path, nargs="+", default=None)
    p.add_argument("--stage2-loop-fuel", type=Path, default=None)
    p.add_argument("--stage2-loop-fuel-dir", type=Path, default=None)
    p.add_argument("--use-python-packer", action="store_true")
    p.add_argument("--no-wasm", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int, default=20261229)
    args = p.parse_args(argv)

    def _exp(p: Path | None) -> Path | None:
        return p.expanduser() if p is not None else None

    result = build_nextgen_dataset(
        output_dir=args.output.expanduser(),
        source_v3_dir=None if args.smoke else _exp(args.source_v3),
        tokenizer_path=args.tokenizer.expanduser(),
        block_size=args.block_size,
        smoke=args.smoke,
        verify_wasm=not args.no_wasm,
        use_python_packer=args.use_python_packer,
        lua_starcoder_raw_jsonl=_exp(args.lua_starcoder_raw),
        lua_oss_expanded_jsonl=_exp(args.lua_oss_expanded),
        starcoder_lua_dir=_exp(args.starcoder_lua_dir),
        lua_corpus_dir=_exp(args.lua_corpus_dir),
        loop_fuel_pretrain_jsonl=_exp(args.loop_fuel_pretrain),
        loop_fuel_pretrain_dirs=[p.expanduser() for p in args.loop_fuel_pretrain_dirs]
        if args.loop_fuel_pretrain_dirs
        else None,
        stage2_loop_fuel_jsonl=_exp(args.stage2_loop_fuel),
        stage2_loop_fuel_dir=_exp(args.stage2_loop_fuel_dir),
        seed=args.seed,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
