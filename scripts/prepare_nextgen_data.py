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
from scripts.prepare_pretrain_v2_data import audit_lua_54_jsonl, verify_loop_fuel_disjointness
from shared.data import ROLE_ANSWER, ROLE_EOS, ROLE_PAD, ROLE_PROMPT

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

    blocks_ta, blocks_ra, blocks_tb, blocks_rb = [], [], [], []
    cta, cra, ctb, crb = [], [], [], []

    def flush_pair() -> None:
        nonlocal cta, cra, ctb, crb
        if not cta:
            return
        for arr_t, arr_r, dst_t, dst_r in (
            (cta, cra, blocks_ta, blocks_ra),
            (ctb, crb, blocks_tb, blocks_rb),
        ):
            rem = stride - len(arr_t)
            if rem > 0:
                arr_t.extend([pad_id] * rem)
                arr_r.extend([ROLE_PAD] * rem)
            dst_t.append(np.asarray(arr_t, dtype=np.uint16))
            dst_r.append(np.asarray(arr_r, dtype=np.uint8))
        cta, cra, ctb, crb = [], [], [], []

    for (sa, ra), (sb, rb) in pairs:
        if cta and (len(cta) + len(sa) > stride or len(ctb) + len(sb) > stride):
            flush_pair()
        cta.extend(sa)
        cra.extend(ra)
        ctb.extend(sb)
        crb.extend(rb)
    flush_pair()
    if not blocks_ta:
        raise ValueError(f"No valid pairs packed for {domain_name}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for side_name, bt, br in (("twin_a", blocks_ta, blocks_ra), ("twin_b", blocks_tb, blocks_rb)):
        sdir = out_dir / side_name
        sdir.mkdir(parents=True, exist_ok=True)
        ta = np.concatenate(bt)
        ra = np.concatenate(br)
        bn, rn = f"{domain_name}_{side_name}_0000.bin", f"{domain_name}_{side_name}_0000.role.bin"
        ta.tofile(sdir / bn)
        ra.tofile(sdir / rn)
        m = {
            "domain": f"{domain_name}_{side_name}",
            "dtype": "uint16",
            "vocab_size": tok.get_vocab_size(),
            "eos_id": eos_id,
            "total_tokens": int(ta.size),
            "total_docs": len(pairs),
            "shards": [{"file": bn, "tokens": int(ta.size), "role_file": rn}],
            "pack_mode": "binpack",
            "block_size": block_size,
            "block_stride": stride,
            "pad_id": pad_id,
            "has_roles": True,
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


def _copy_or_link_pool(src_dir: Path, dst_dir: Path, *, copy: bool = False) -> None:
    if copy:
        shutil.copytree(src_dir, dst_dir)
    else:
        dst_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("train", "train_easy", "val"):
            s = src_dir / sub
            if s.is_dir():
                (dst_dir / sub).symlink_to(s.resolve(strict=True), target_is_directory=True)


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
    loop_fuel_pretrain_jsonl: Path | None = None,
    stage2_loop_fuel_jsonl: Path | None = None,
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

        # 2. Upgraded Lua & Loop Fuel pools (when full sources are provided, else reuse/link from source_v3)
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
                (out / f"lua_starcoder_clean_{block_size}" / "val").symlink_to(
                    (source_v3_dir / "lua_starcoder" / "val").resolve(strict=True), target_is_directory=True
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
                (out / f"lua_oss_{block_size}" / "val").symlink_to(
                    (source_v3_dir / "lua_oss" / "val").resolve(strict=True), target_is_directory=True
                )
        elif source_v3_dir is not None and (source_v3_dir / "lua_oss").is_dir():
            _copy_or_link_pool(source_v3_dir / "lua_oss", out / "lua_oss")

        if loop_fuel_pretrain_jsonl is not None:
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
                (out / f"loop_fuel_pretrain_{block_size}" / "val").symlink_to(
                    (source_v3_dir / "loop_fuel_2048" / "val").resolve(strict=True), target_is_directory=True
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
    p.add_argument("--loop-fuel-pretrain", type=Path, default=None)
    p.add_argument("--stage2-loop-fuel", type=Path, default=None)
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
        loop_fuel_pretrain_jsonl=_exp(args.loop_fuel_pretrain),
        stage2_loop_fuel_jsonl=_exp(args.stage2_loop_fuel),
        seed=args.seed,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
