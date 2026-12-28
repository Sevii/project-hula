#!/usr/bin/env python3
"""Replay a five- or ten-family Loop-Fuel corpus from disk. Missing inputs fail by default."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.loop_fuel import code_plan, lua
from scripts.loop_fuel.overlap import QUICK, Exclusions, tokenizer
from scripts.loop_fuel.pilot import V1_FILES, Screening, allocation, cell, solve_group
from scripts.loop_fuel.schema import (
    BRIDGE,
    CODE_PLAN,
    CODE_TRACE,
    LOGIC,
    LUA,
    PILOT,
    PILOT_PROFILE,
    PRONTO,
    RELEASE,
    RELEASE_SMOKE,
    TOKENIZER_SHA,
    check,
    digest,
    sides,
    with_split,
)

# Fixed lengths proposed for pilot/bridge (<=512) and release (<=1024 for long pointer).
BUCKETS = (64, 96, 128, 160, 192, 288, 480, 512, 1024)

EXPECTED_ROWS = {
    PILOT_PROFILE: 10_000,
    BRIDGE: 220_000,
    RELEASE_SMOKE: 20_000,
    RELEASE: 1_200_000,
}


def replay(root, tok, exclusions, *, profile=PILOT_PROFILE):
    has_val = profile in (BRIDGE, RELEASE, RELEASE_SMOKE)
    screening = Screening(tok, exclusions, profile)
    stats = defaultdict(Counter)
    depths = defaultdict(Counter)
    buckets = {"full": Counter(), "direct": Counter()}
    proof_templates = Counter()
    boolean_work = Counter()
    files = {}
    validation = defaultdict(Counter)
    for split in (("train", "val", "reserve") if has_val else ("train", "reserve")):
        # Legacy pilot spares have always been tagged as training candidates.
        label = split if has_val else "train"
        target = allocation(profile, split)
        path = root / f"{split}.jsonl"
        counts = Counter()
        lua_groups = []
        lua_plan_rows = []
        lua_expr_jobs = []
        with path.open() as stream:
            for number, line in enumerate(stream, 1):
                try:
                    item = json.loads(line)
                    family = item["family"]
                    rows = sides(item)
                    if family == LUA:
                        lua_groups.append(item)
                    elif family == CODE_PLAN:
                        lua_plan_rows.append(item)
                    else:
                        solved = solve_group(
                            family,
                            [r["prompt"] for r in rows],
                            boolean_work=boolean_work if split == "train" else None,
                            profile=profile,
                        )
                        if label != "train":
                            solved = with_split(solved, label)
                        check(solved == item, "record differs from replay")
                        if family == CODE_TRACE and rows[0]["template_id"] == "lua_expr":
                            code_str = rows[0]["prompt"].removeprefix("Lua: ").removesuffix("\nOutput:")
                            lua_expr_jobs.append(
                                {"code": code_str, "expected": rows[0]["answer"].strip()}
                            )
                    sizes = screening.accept(item, split=label)
                    counts[cell(item)] += 1
                    if split == "reserve":
                        continue
                    if split == "val":
                        info = validation[family]
                        info["groups"] += 1
                        info["pairs"] += len(rows) == 2
                        info["rows"] += len(rows)
                        info["max_target_with_eos"] = max(
                            info["max_target_with_eos"],
                            *(full - p for p, _, full in sizes),
                        )
                        continue
                    if family == LOGIC:
                        proof_templates[rows[0]["template_id"]] += 1
                    data = stats[family]
                    data["rows"] += len(rows)
                    data["pairs"] += len(rows) == 2
                    depths[family][item["depth"]] += len(rows)
                    for mode, index in (("direct", 1), ("full", 2)):
                        longest = max(s[index] for s in sizes)
                        bucket = next(b for b in BUCKETS if b >= longest)
                        buckets[mode][bucket] += len(rows)
                    for row, (prompt, direct, full) in zip(rows, sizes, strict=True):
                        data["drop_positions_checked"] += len(row["trace"]) + 1
                        data["max_target_with_eos"] = max(
                            data["max_target_with_eos"], full - prompt
                        )
                        data["max_answer_with_eos"] = max(
                            data["max_answer_with_eos"], direct - prompt
                        )
                        data["full_tokens"] += full
                        data["direct_tokens"] += direct
                        data["max_tokens"] = max(data["max_tokens"], full)
                except (ValueError, KeyError, IndexError, TypeError) as error:
                    raise ValueError(f"{path.name} line {number}: {error}") from error
        check(
            counts == target,
            f"{split} quotas differ: {counts - Counter(target)}, {Counter(target) - counts}",
        )
        with ThreadPoolExecutor(max_workers=8) as ex:
            verified = sum(
                ex.map(
                    lambda b: lua.verify_lua(b, split=label),
                    batched(lua_groups, 2048),
                )
            )
            plan_verified = sum(
                ex.map(
                    code_plan.verify_lua_plan_records,
                    batched(lua_plan_rows, 2048),
                )
            )
            if lua_expr_jobs:
                list(ex.map(lua.run_batch, batched(lua_expr_jobs, 2048)))
        file_entry = {
            "sha256": digest(path),
            "groups": sum(counts.values()),
            "rows": sum(n * (1 + paired) for (_, _, paired), n in counts.items()),
            "lua_verified": verified,
        }
        if plan_verified or lua_expr_jobs:
            file_entry["lua_plan_verified"] = plan_verified
            file_entry["lua_expr_verified"] = len(lua_expr_jobs)
        files[path.name] = file_entry
    expected_rows = EXPECTED_ROWS[profile]
    check(files["train.jsonl"]["rows"] == expected_rows, "incomplete training split")
    totals = {
        mode: sum(family[mode + "_tokens"] for family in stats.values())
        for mode in buckets
    }
    if has_val:
        for data in stats.values():
            data["row_share"] = data["rows"] / expected_rows
            for mode, total in totals.items():
                data[mode + "_token_share"] = data[mode + "_tokens"] / total
    return {
        "scope": profile,
        **({"validation": validation} if has_val else {}),
        "training_cleared": exclusions.complete,
        "structural_index": {
            "bbh_boolean_trees": len(exclusions.boolean_trees),
            "lua_programs": len(exclusions.lua_programs),
            "reference_bodies_558": exclusions.body_count,
        },
        "boolean_work": boolean_work,
        "missing": exclusions.missing,
        "sources": exclusions.sources,
        "tokenizer_sha256": TOKENIZER_SHA,
        "files": files,
        "families": stats,
        "depth_rows": depths,
        "proof_templates": proof_templates,
        "capacity_cells": len(allocation(profile)),
        "tokens": totals,
        "bucket_rows": buckets,
        "estimated_density": {
            mode: totals[mode] / sum(b * n for b, n in counts.items())
            for mode, counts in buckets.items()
        },
        "overlaps": 0,
    }


def audit(root, quick=QUICK, allow_missing_quick=False):
    manifest = json.loads((root / "manifest.json").read_text())
    if "parent_sha256" in manifest:
        check(manifest["parent_sha256"] == V1_FILES, "unexpected parent")
        check(
            digest(root / "changes.jsonl") == manifest["changes_sha256"],
            "change ledger altered",
        )
    tok = tokenizer()
    exclusions = Exclusions().load(tok, quick, allow_missing_quick)
    profile = manifest.get("profile", PILOT_PROFILE)
    if profile in (BRIDGE, RELEASE, RELEASE_SMOKE):
        check(
            manifest["source_train_sha256"] == digest(PRONTO / "train.jsonl"),
            "PrOntoQA source changed",
        )
    result = replay(root, tok, exclusions, profile=profile)
    check(result["files"] == manifest["files"], "corpus contents changed")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PILOT)
    parser.add_argument("--quick", type=Path, default=QUICK)
    parser.add_argument(
        "--allow-missing-quick",
        action="store_true",
        help="Development only. No training clearance.",
    )
    args = parser.parse_args()
    try:
        result = audit(args.root, args.quick, args.allow_missing_quick)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Loop-Fuel audit failed: {error}\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
