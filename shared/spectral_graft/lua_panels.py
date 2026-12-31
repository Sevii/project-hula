"""Disjoint 1,200-pair Lua confirmation panel, identical-first-lookup pointer stress test,
Lua 5.4 WASM verification, and v3 training-shard decontamination audit.
"""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from scripts.audit_loop30_transfer import PANEL_SHA, confirmation_ids, first_lookup
from scripts.loop_fuel.lua import FRAMES, unwrap
from scripts.loop_fuel.structure import lua_key
from scripts.stage_kestrel_bc import lua_inputs
from scripts.verify_lua_exec_wasm import BATCH_NODE_SCRIPT, WASM_PATH
from shared.data import DomainShardStream, resolve_domain_dir
from shared.evaluation.manifest import fingerprint

ROOT = Path(__file__).resolve().parents[2]
LUA_EVAL_DIR = ROOT / "data/loop_fuel/lua_eval_v1/eval"
BRIDGE_DIR = ROOT / "data/loop_fuel/bridge_220k"

LUA_VARS: tuple[str, ...] = (
    "a", "b", "c", "x", "y", "z", "n", "k", "p", "q", "v", "s", "acc", "res", "cur", "idx", "val",
)

POINTER_SIZE_BUCKETS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("4-5", (4, 5)),
    ("6-8", (6, 7, 8)),
)
POINTER_HOPS: tuple[int, ...] = (2, 4, 8)
POINTER_RETURN_TYPES: tuple[str, ...] = ("last_pointer", "sum")


def lua_key_sha(code: str) -> str:
    return hashlib.sha256(repr(lua_key(code)).encode("utf-8")).hexdigest()


def code_sha(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def verify_programs_wasm(items: Sequence[dict[str, str]]) -> dict[str, Any]:
    """Verify Lua 5.4 return values against the pinned wasmoon 1.16.0 Lua 5.4 WASM binary."""
    if not WASM_PATH.is_file():
        raise FileNotFoundError(f"Missing pinned Lua 5.4 WASM binary: {WASM_PATH}")
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", BATCH_NODE_SCRIPT, "--", str(WASM_PATH)],
        input=json.dumps(list(items)),
        text=True,
        capture_output=True,
        check=False,
        timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Lua WASM verifier failed ({proc.returncode}): {proc.stderr}")
    report = json.loads(proc.stdout)
    if report["failed"] != 0 or report["passed"] != len(items):
        raise ValueError(
            f"Lua 5.4 WASM verification failed: {report['passed']}/{len(items)} passed; "
            f"sample failures={report.get('failures', [])[:3]}"
        )
    return report


def _collect_forbidden_lua_keys(*, include_bridge: bool = True) -> set[tuple[Any, ...]]:
    """Collect canonical `lua_key` signatures across sealed eval banks and optional bridge SFT."""
    keys: set[tuple[Any, ...]] = set()
    for fname in ("val_id.jsonl", "test_ood.jsonl"):
        p = LUA_EVAL_DIR / fname
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                keys.add(lua_key(row["code"]))
    vp = LUA_EVAL_DIR / "val_pairs.jsonl"
    if vp.is_file():
        for line in vp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for s in ("a", "b"):
                keys.add(lua_key(unwrap(row[s]["prompt"])[1]))
    if include_bridge and BRIDGE_DIR.is_dir():
        for fname in ("train.jsonl", "val.jsonl", "reserve.jsonl"):
            p = BRIDGE_DIR / fname
            if not p.is_file():
                continue
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("family") != "lua_exec_trace":
                    continue
                sides = (row["a"], row["b"]) if "a" in row else (row,)
                for side in sides:
                    keys.add(lua_key(unwrap(side["prompt"])[1]))
    return keys


def build_lua_1200_confirmation_panel(
    tok,
    *,
    verify_wasm: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build the exact 1,200-pair disjoint Lua confirmation panel matching `audit_loop30_transfer.py`."""
    historical_ids = [p["pair_id"] for p in lua_inputs()]
    bank_path = LUA_EVAL_DIR / "val_pairs.jsonl"
    bank = {r["pair_id"]: r for r in map(json.loads, bank_path.read_text(encoding="utf-8").splitlines())}
    selected = confirmation_ids(bank, historical_ids)
    if len(selected) != 1200 or fingerprint(selected) != PANEL_SHA:
        raise ValueError("Confirmation panel fingerprint mismatch")

    tok.no_truncation()
    tok.no_padding()

    pairs: list[dict[str, Any]] = []
    wasm_jobs: list[dict[str, str]] = []
    slice_counts: Counter[str] = Counter()
    family_counts: Counter[str] = Counter()

    for pid in selected:
        row = bank[pid]
        fam = row["family"]
        family_counts[fam] += 1
        is_substring = fam == "lua_builtins" and ("string.sub(" in row["a"]["prompt"])
        is_one_lookup = False
        table_size = None
        if fam == "table_pointer":
            fa = first_lookup(row["a"])
            fb = first_lookup(row["b"])
            table_size = fa[1]
            is_one_lookup = bool(fa[0] and fb[0])
        if is_substring:
            slice_tag = "substring"
        elif is_one_lookup:
            slice_tag = "one_lookup_suffices"
        else:
            slice_tag = "primary_outside_two"
        slice_counts[slice_tag] += 1

        codes = {}
        side_data = {}
        for s in ("a", "b"):
            _, code = unwrap(row[s]["prompt"])
            codes[s] = code
            ids = tok.encode(row[s]["prompt"], add_special_tokens=False).ids
            ans = row[s]["answer"]
            side_data[s] = [ids, ans]
            wasm_jobs.append({"code": code, "expected": ans.strip(), "family": fam})

        pairs.append(
            {
                "pair_id": pid,
                "hops": fam,
                "family": fam,
                "slice": slice_tag,
                "table_size": table_size,
                "a": side_data["a"],
                "b": side_data["b"],
                "code_a_sha": code_sha(codes["a"]),
                "code_b_sha": code_sha(codes["b"]),
                "key_a_sha": lua_key_sha(codes["a"]),
                "key_b_sha": lua_key_sha(codes["b"]),
            }
        )

    wasm_report = verify_programs_wasm(wasm_jobs) if verify_wasm else {"skipped": True}
    meta = {
        "panel_name": "lua_1200_confirmation",
        "pair_count": len(pairs),
        "ordered_id_sha256": PANEL_SHA,
        "family_counts": dict(sorted(family_counts.items())),
        "slice_counts": dict(sorted(slice_counts.items())),
        "wasm_verified": verify_wasm,
        "wasm_passed": wasm_report.get("passed") if verify_wasm else None,
        "panel_sha256": fingerprint(
            [(p["pair_id"], p["key_a_sha"], p["key_b_sha"], p["a"][1], p["b"][1]) for p in pairs]
        ),
    }
    return pairs, meta


def _eval_pointer_program(
    nxt: Sequence[int], start_p: int, n_hops: int, return_type: str
) -> tuple[int, int, set[int]]:
    """Trace pointer chasing and return `(answer, first_lookup_val, late_visited_indices_0based)`."""
    p = start_p
    first_val = nxt[p - 1]
    total = 0
    late_visited_0based: set[int] = set()
    for step in range(n_hops):
        if step >= 1:
            late_visited_0based.add(p - 1)
        p = nxt[p - 1]
        total += p
    ans = total if return_type == "sum" else p
    return ans, first_val, late_visited_0based


def _format_pointer_code(
    vt: str, vp: str, vk: str, nxt: Sequence[int], start_p: int, n_hops: int, return_type: str
) -> str:
    items = ", ".join(str(x) for x in nxt)
    if return_type == "sum":
        return (
            f"local {vt} = {{{items}}}\n"
            f"local {vp} = {start_p}\n"
            f"local total = 0\n"
            f"for {vk} = 1, {n_hops} do\n"
            f"  {vp} = {vt}[{vp}]\n"
            f"  total = total + {vp}\n"
            f"end\n"
            f"return total"
        )
    return (
        f"local {vt} = {{{items}}}\n"
        f"local {vp} = {start_p}\n"
        f"for {vk} = 1, {n_hops} do\n"
        f"  {vp} = {vt}[{vp}]\n"
        f"end\n"
        f"return {vp}"
    )


def build_pointer_stress_panel(
    tok,
    *,
    pairs_per_cell: int = 100,
    seed: int = 20261231,
    verify_wasm: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build a 12-cell matched identical-first-lookup pointer chasing panel (1,200 pairs).

    Within every pair (a, b):
      - Identical prompt wrapper, variable names, table length, start pointer, hop count, return type.
      - Identical first lookup `nxt_a[start_p - 1] == nxt_b[start_p - 1]`.
      - Only two later table entries (excluding `start_p - 1`, with at least one visited at hop >= 2)
        are swapped, guaranteeing `ans_a != ans_b`.
      - Any first-lookup-only strategy therefore achieves strictly 0% pair accuracy.
    """
    rng = random.Random(seed)
    forbidden = _collect_forbidden_lua_keys(include_bridge=True)
    tok.no_truncation()
    tok.no_padding()

    pairs: list[dict[str, Any]] = []
    wasm_jobs: list[dict[str, str]] = []
    cell_stats: dict[str, dict[str, Any]] = {}

    for size_label, sizes in POINTER_SIZE_BUCKETS:
        for n_hops in POINTER_HOPS:
            for return_type in POINTER_RETURN_TYPES:
                cell_id = f"sz_{size_label}_h{n_hops}_{return_type}"
                # Balanced table sizes (respecting n=4's 4!*4=96 combinatorial universe) and prompt frames.
                if size_label == "4-5":
                    size_schedule = [4] * min(10, pairs_per_cell // 5) + [5] * (
                        pairs_per_cell - min(10, pairs_per_cell // 5)
                    )
                else:
                    size_schedule = [sizes[i % len(sizes)] for i in range(pairs_per_cell)]
                frame_schedule = [i % len(FRAMES) for i in range(pairs_per_cell)]
                order_schedule = [i % 2 == 0 for i in range(pairs_per_cell)]  # True => want ans_a < ans_b
                rng.shuffle(size_schedule)
                rng.shuffle(frame_schedule)
                rng.shuffle(order_schedule)

                # Track per-(n_len) output counts to keep `last_pointer` target histograms balanced.
                val_hist: dict[int, Counter[int]] = {sz: Counter() for sz in sizes}
                size_counts: Counter[int] = Counter()
                ans_dir_counts = Counter()
                first_equals_either = 0
                cell_pairs = 0

                for idx in range(pairs_per_cell):
                    n_len_pref = size_schedule[idx]
                    frame_idx = frame_schedule[idx]
                    want_a_lt_b = order_schedule[idx]
                    hdr, ftr = FRAMES[frame_idx]

                    best_cand = None
                    # If n=4's tiny 96-program universe is exhausted, fall back cleanly to n=5 within the 4-5 bucket.
                    candidate_sizes = [n_len_pref] + [s for s in sizes if s != n_len_pref]
                    for n_len in candidate_sizes:
                        best_score = float("inf")
                        max_attempts = 600 if n_len == 4 else 2000
                        valid_needed = 8 if return_type == "last_pointer" else 4
                        valid_found = 0

                        for _ in range(max_attempts):
                            vt, vp, vk = rng.sample(LUA_VARS, 3)
                            nxt_a = list(range(1, n_len + 1))
                            rng.shuffle(nxt_a)
                            start_p = rng.randint(1, n_len)
                            ans_a, first_a, late_vis = _eval_pointer_program(nxt_a, start_p, n_hops, return_type)

                            # Eligible swap indices exclude `start_p - 1` so first lookup stays identical!
                            non_start = [i for i in range(n_len) if i != (start_p - 1)]
                            late_non_start = [i for i in late_vis if i != (start_p - 1)]
                            if not late_non_start or len(non_start) < 2:
                                continue
                            i1 = rng.choice(late_non_start)
                            other_choices = [i for i in non_start if i != i1]
                            if not other_choices:
                                continue
                            i2 = rng.choice(other_choices)
                            nxt_b = list(nxt_a)
                            nxt_b[i1], nxt_b[i2] = nxt_b[i2], nxt_b[i1]
                            assert nxt_a[start_p - 1] == nxt_b[start_p - 1]

                            ans_b, first_b, _ = _eval_pointer_program(nxt_b, start_p, n_hops, return_type)
                            assert first_a == first_b
                            if ans_a == ans_b:
                                continue

                            # Enforce balanced ans_a < ans_b vs ans_a > ans_b orientation.
                            if (ans_a < ans_b) != want_a_lt_b:
                                nxt_a, nxt_b = nxt_b, nxt_a
                                ans_a, ans_b = ans_b, ans_a

                            code_a = _format_pointer_code(vt, vp, vk, nxt_a, start_p, n_hops, return_type)
                            code_b = _format_pointer_code(vt, vp, vk, nxt_b, start_p, n_hops, return_type)
                            ka = lua_key(code_a)
                            kb = lua_key(code_b)
                            if ka == kb or ka in forbidden or kb in forbidden:
                                continue

                            valid_found += 1
                            if return_type == "last_pointer":
                                # Minimize imbalance across values 1..n_len (and mildly discourage ans == first_a).
                                bal = val_hist[n_len][ans_a] + val_hist[n_len][ans_b]
                                first_pen = 0.25 * (int(ans_a == first_a) + int(ans_b == first_a))
                                sc = bal + first_pen
                            else:
                                sc = abs(ans_a - ans_b) * 0.01  # mild preference for tight minimal-change deltas
                            if sc < best_score:
                                best_score = sc
                                best_cand = (
                                    code_a,
                                    code_b,
                                    ka,
                                    kb,
                                    ans_a,
                                    ans_b,
                                    first_a,
                                    n_len,
                                    frame_idx,
                                )
                            if valid_found >= valid_needed:
                                break
                        if best_cand is not None:
                            break

                    if best_cand is None:
                        raise RuntimeError(f"Could not synthesize pair {idx} in cell {cell_id}")

                    code_a, code_b, ka, kb, ans_a, ans_b, first_val, n_len, frame_idx = best_cand
                    forbidden.add(ka)
                    forbidden.add(kb)
                    size_counts[n_len] += 1
                    if return_type == "last_pointer":
                        val_hist[n_len][ans_a] += 1
                        val_hist[n_len][ans_b] += 1
                    ans_dir_counts["a_lt_b" if ans_a < ans_b else "a_gt_b"] += 1
                    if first_val in (ans_a, ans_b):
                        first_equals_either += 1

                    prompt_a = f"{hdr}{code_a}{ftr}"
                    prompt_b = f"{hdr}{code_b}{ftr}"
                    str_a = f" {ans_a}"
                    str_b = f" {ans_b}"
                    ids_a = tok.encode(prompt_a, add_special_tokens=False).ids
                    ids_b = tok.encode(prompt_b, add_special_tokens=False).ids

                    wasm_jobs.append({"code": code_a, "expected": str(ans_a), "family": cell_id})
                    wasm_jobs.append({"code": code_b, "expected": str(ans_b), "family": cell_id})

                    pairs.append(
                        {
                            "pair_id": f"ptrstress_{cell_id}_{idx:03d}",
                            "hops": cell_id,  # Used as stratification key by bootstrap CI!
                            "cell": cell_id,
                            "size_bucket": size_label,
                            "table_size": n_len,
                            "n_hops": n_hops,
                            "return_type": return_type,
                            "frame_idx": frame_idx,
                            "first_lookup": first_val,
                            "a": [ids_a, str_a],
                            "b": [ids_b, str_b],
                            "code_a_sha": code_sha(code_a),
                            "code_b_sha": code_sha(code_b),
                            "key_a_sha": lua_key_sha(code_a),
                            "key_b_sha": lua_key_sha(code_b),
                        }
                    )
                    cell_pairs += 1

                cell_stats[cell_id] = {
                    "pairs": cell_pairs,
                    "size_bucket": size_label,
                    "size_counts": {str(sz): c for sz, c in sorted(size_counts.items())},
                    "n_hops": n_hops,
                    "return_type": return_type,
                    "ans_dir_counts": dict(ans_dir_counts),
                    "first_equals_one_side": first_equals_either,
                    "value_histograms": {str(sz): dict(sorted(h.items())) for sz, h in val_hist.items()}
                    if return_type == "last_pointer"
                    else None,
                }

    wasm_report = verify_programs_wasm(wasm_jobs) if verify_wasm else {"skipped": True}
    meta = {
        "panel_name": "pointer_stress_identical_first_lookup",
        "seed": seed,
        "pairs_per_cell": pairs_per_cell,
        "pair_count": len(pairs),
        "cells": cell_stats,
        "wasm_verified": verify_wasm,
        "wasm_passed": wasm_report.get("passed") if verify_wasm else None,
        "panel_sha256": fingerprint(
            [(p["pair_id"], p["key_a_sha"], p["key_b_sha"], p["a"][1], p["b"][1]) for p in pairs]
        ),
    }
    return pairs, meta


def audit_panels_against_v3_shards(
    data_dir: Path,
    tok,
    panels: dict[str, Sequence[dict[str, Any]]],
    *,
    seq_len: int = 2048,
) -> dict[str, Any]:
    """Scan actual `v3` Lua training shards (`train_easy` and `train`) for exact or renamed overlaps.

    Decodes every EOS-delimited Lua document from `lua_exec_2048` and `lua_exec_pairs_2048`
    training pools and compares both exact code SHA-256 and `lua_key` SHA-256 against both
    sides (A and B) of every panel.
    """
    target_code_shas: set[str] = set()
    target_key_shas: set[str] = set()
    for rows in panels.values():
        for r in rows:
            target_code_shas.add(r["code_a_sha"])
            target_code_shas.add(r["code_b_sha"])
            target_key_shas.add(r["key_a_sha"])
            target_key_shas.add(r["key_b_sha"])

    matched_code_shas: dict[str, set[str]] = defaultdict(set)
    matched_key_shas: dict[str, set[str]] = defaultdict(set)
    pool_stats: dict[str, dict[str, int]] = {}

    def scan_bin(label: str, folder: Path) -> None:
        stream = DomainShardStream(folder, seq_len)
        docs_scanned = 0
        parsed_lua = 0
        exact_hits = 0
        key_hits = 0
        pending_seqs: list[list[int]] = []

        def flush_batch() -> None:
            nonlocal parsed_lua, exact_hits, key_hits
            if not pending_seqs:
                return
            decoded = tok.decode_batch(pending_seqs, skip_special_tokens=False)
            pending_seqs.clear()
            for txt in decoded:
                for hdr, ftr in FRAMES:
                    pos_ftr = txt.rfind(ftr)
                    if pos_ftr != -1 and txt.startswith(hdr):
                        code = txt[len(hdr) : pos_ftr]
                        if code:
                            parsed_lua += 1
                            cs = code_sha(code)
                            if cs in target_code_shas:
                                matched_code_shas[cs].add(label)
                                exact_hits += 1
                            try:
                                ks = lua_key_sha(code)
                                if ks in target_key_shas:
                                    matched_key_shas[ks].add(label)
                                    key_hits += 1
                            except ValueError:
                                pass
                        break

        for block_idx in range(stream.num_blocks):
            seq, _, _ = stream._read_block_raw(block_idx)
            eos_pos = np.flatnonzero(seq == stream.eos_id).tolist()
            start = 0
            for end in eos_pos:
                if end - start >= 8:
                    docs_scanned += 1
                    pending_seqs.append(seq[start:end].tolist())
                    if len(pending_seqs) >= 4096:
                        flush_batch()
                start = end + 1
        flush_batch()
        pool_stats[label] = {
            "blocks": int(stream.num_blocks),
            "docs_scanned": docs_scanned,
            "parsed_lua": parsed_lua,
            "exact_hits": exact_hits,
            "key_hits": key_hits,
        }

    for domain in ("lua_exec", "lua_exec_pairs"):
        base = resolve_domain_dir(data_dir, domain, seq_len, prefer_binpack=True)
        for split in ("train_easy", "train"):
            sp_dir = base / split
            if not sp_dir.is_dir():
                continue
            if (sp_dir / "paired_manifest.json").is_file():
                pm = json.loads((sp_dir / "paired_manifest.json").read_text(encoding="utf-8"))
                for side_key in ("twin_a", "twin_b"):
                    sub = sp_dir / pm.get(side_key, side_key)
                    if sub.is_dir() and (sub / "manifest.json").is_file():
                        scan_bin(f"{base.name}/{split}/{sub.name}", sub)
            elif (sp_dir / "manifest.json").is_file():
                scan_bin(f"{base.name}/{split}", sp_dir)

    panel_reports: dict[str, Any] = {}
    for pname, rows in panels.items():
        exact_a = [r["pair_id"] for r in rows if r["code_a_sha"] in matched_code_shas]
        exact_b = [r["pair_id"] for r in rows if r["code_b_sha"] in matched_code_shas]
        key_a = [r["pair_id"] for r in rows if r["key_a_sha"] in matched_key_shas]
        key_b = [r["pair_id"] for r in rows if r["key_b_sha"] in matched_key_shas]
        any_exact = sorted(set(exact_a) | set(exact_b))
        any_key = sorted(set(key_a) | set(key_b))
        panel_reports[pname] = {
            "total_pairs": len(rows),
            "exact_side_a_hits": len(exact_a),
            "exact_side_b_hits": len(exact_b),
            "exact_any_side_pairs": len(any_exact),
            "lua_key_side_a_hits": len(key_a),
            "lua_key_side_b_hits": len(key_b),
            "lua_key_any_side_pairs": len(any_key),
            "contaminated_pair_ids_exact": any_exact,
            "contaminated_pair_ids_key": any_key,
        }

    return {
        "pools_scanned": pool_stats,
        "panels": panel_reports,
    }


def paired_slice_bootstrap(
    trial_rows: Sequence[dict[str, Any]],
    ref_rows: Sequence[dict[str, Any]],
    *,
    strata_key: str = "hops",
    seed: int = 1729,
    draws: int = 10_000,
) -> dict[str, Any]:
    """Stratified paired bootstrap CI for exact-match pair accuracy delta (in pp) + gained/lost."""
    if len(trial_rows) != len(ref_rows):
        raise ValueError("Mismatched panel lengths")
    n = len(trial_rows)
    if n == 0:
        return {
            "pairs": 0,
            "trial_correct": 0,
            "ref_correct": 0,
            "delta_pp": 0.0,
            "ci95_pp": [0.0, 0.0],
            "gained": 0,
            "lost": 0,
        }
    strata: dict[str, list[int]] = defaultdict(list)
    deltas = np.empty(n, dtype=np.int8)
    t_ok = 0
    r_ok = 0
    gained = 0
    lost = 0
    for i, (tr, rf) in enumerate(zip(trial_rows, ref_rows, strict=True)):
        if tr["pair_id"] != rf["pair_id"]:
            raise ValueError(f"Pair ID mismatch at {i}: {tr['pair_id']} != {rf['pair_id']}")
        tb = int(bool(tr["both"]))
        rb = int(bool(rf["both"]))
        t_ok += tb
        r_ok += rb
        if tb and not rb:
            gained += 1
        elif rb and not tb:
            lost += 1
        deltas[i] = tb - rb
        strata[str(tr.get(strata_key, "all"))].append(i)

    rng = np.random.default_rng(seed)
    boot = np.zeros(draws, dtype=np.float64)
    for idxs in strata.values():
        arr = deltas[np.array(idxs, dtype=np.int64)]
        m = len(arr)
        for st in range(0, draws, 500):
            bs = min(500, draws - st)
            pick = rng.integers(m, size=(bs, m))
            boot[st : st + bs] += arr[pick].sum(axis=1)
    boot_pp = 100.0 * boot / float(n)
    lo, hi = np.percentile(boot_pp, [2.5, 97.5])
    return {
        "pairs": n,
        "trial_correct": t_ok,
        "ref_correct": r_ok,
        "trial_pct": round(100.0 * t_ok / n, 3),
        "ref_pct": round(100.0 * r_ok / n, 3),
        "delta_pp": round(100.0 * (t_ok - r_ok) / n, 3),
        "ci95_pp": [round(float(lo), 3), round(float(hi), 3)],
        "gained": gained,
        "lost": lost,
    }


def summarize_scored_panel(
    scored_by_arm: dict[str, Sequence[dict[str, Any]]],
    panel_meta_rows: Sequence[dict[str, Any]],
    *,
    contrasts: Sequence[tuple[str, str]],
    group_keys: Sequence[str],
    seed: int = 1729,
) -> dict[str, Any]:
    """Summarize pair accuracy, side accuracy, optional first-lookup trap rate, and paired CIs."""
    by_pid = {r["pair_id"]: r for r in panel_meta_rows}
    slices_map: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(panel_meta_rows):
        slices_map["all"].append(i)
        for gk in group_keys:
            val = r.get(gk)
            if val is not None:
                slices_map[f"{gk}:{val}"].append(i)

    arm_summary: dict[str, Any] = {}
    for arm, rows in scored_by_arm.items():
        per_slice: dict[str, Any] = {}
        for sname, idxs in slices_map.items():
            sub = [rows[i] for i in idxs]
            n = len(sub)
            both = sum(int(bool(r["both"])) for r in sub)
            sides = sum(int(bool(r["a"])) + int(bool(r["b"])) for r in sub)
            entry: dict[str, Any] = {
                "pairs": n,
                "both": both,
                "pair_pct": round(100.0 * both / max(1, n), 3),
                "sides": sides,
                "side_pct": round(100.0 * sides / max(1, 2 * n), 3),
            }
            if "pred_a" in sub[0] and "first_lookup" in by_pid[sub[0]["pair_id"]]:
                fl_hits = 0
                fl_wrong_hits = 0
                wrong_sides = 0
                for r in sub:
                    fl_s = str(by_pid[r["pair_id"]]["first_lookup"])
                    for side_k, pred_k in (("a", "pred_a"), ("b", "pred_b")):
                        pred_txt = str(r.get(pred_k, "")).strip()
                        is_fl = pred_txt == fl_s
                        fl_hits += int(is_fl)
                        if not r[side_k]:
                            wrong_sides += 1
                            fl_wrong_hits += int(is_fl)
                entry["first_lookup_pred_rate_pct"] = round(100.0 * fl_hits / max(1, 2 * n), 3)
                entry["wrong_side_first_lookup_pct"] = round(
                    100.0 * fl_wrong_hits / max(1, wrong_sides), 3
                )
            per_slice[sname] = entry
        arm_summary[arm] = per_slice

    contrast_summary: dict[str, Any] = {}
    for trial, ref in contrasts:
        if trial not in scored_by_arm or ref not in scored_by_arm:
            continue
        per_slice_c: dict[str, Any] = {}
        for sname, idxs in slices_map.items():
            sub_t = [scored_by_arm[trial][i] for i in idxs]
            sub_r = [scored_by_arm[ref][i] for i in idxs]
            per_slice_c[sname] = paired_slice_bootstrap(sub_t, sub_r, strata_key="hops", seed=seed)
        contrast_summary[f"{trial}_vs_{ref}"] = per_slice_c

    return {"arms": arm_summary, "contrasts": contrast_summary}
