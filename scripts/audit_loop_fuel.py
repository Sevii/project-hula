#!/usr/bin/env python3
"""Replay the five-family Loop-Fuel pilot from disk. Missing inputs fail by default."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.loop_fuel import lua
from scripts.loop_fuel.overlap import QUICK, Exclusions, tokenizer
from scripts.loop_fuel.pilot import V1_FILES, Screening, allocation, cell, solve_group
from scripts.loop_fuel.schema import (
    LOGIC,
    LUA,
    PILOT,
    TOKENIZER_SHA,
    check,
    digest,
    sides,
)

# Fixed lengths proposed for the pilot. Measure the two curriculum endpoints
# independently, keeping both twins together even across a bucket boundary.
BUCKETS = (64, 96, 128, 160, 192, 288, 480, 512)


def replay(root, tok, exclusions):
    screening = Screening(tok, exclusions)
    stats = defaultdict(Counter)
    depths = defaultdict(Counter)
    buckets = {"full": Counter(), "direct": Counter()}
    proof_templates = Counter()
    boolean_work = Counter()
    files = {}
    for split in ("train", "reserve"):
        path = root / f"{split}.jsonl"
        counts = Counter()
        lua_groups = []
        with path.open() as stream:
            for number, line in enumerate(stream, 1):
                try:
                    item = json.loads(line)
                    family = item["family"]
                    rows = sides(item)
                    if family == LUA:
                        lua_groups.append(item)
                    else:
                        solved = solve_group(
                            family,
                            [r["prompt"] for r in rows],
                            boolean_work=boolean_work if split == "train" else None,
                        )
                        check(solved == item, "record differs from replay")
                    sizes = screening.accept(item)
                    counts[cell(item)] += 1
                    if split == "reserve":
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
        target = allocation()
        if split == "reserve":
            target = {key: 1 for key in target}
        check(
            counts == target,
            f"{split} quotas differ: {counts - Counter(target)}, {Counter(target) - counts}",
        )
        verified = lua.verify_lua(lua_groups)
        files[path.name] = {
            "sha256": digest(path),
            "groups": sum(counts.values()),
            "rows": sum(n * (1 + paired) for (_, _, paired), n in counts.items()),
            "lua_verified": verified,
        }
    check(files["train.jsonl"]["rows"] == 10000, "incomplete pilot")
    totals = {
        mode: sum(family[mode + "_tokens"] for family in stats.values())
        for mode in buckets
    }
    return {
        "scope": "pilot_10k",
        "training_cleared": exclusions.complete,
        "structural_index": {
            "bbh_boolean_trees": len(exclusions.boolean_trees),
            "lua_programs": len(exclusions.lua_programs),
        },
        "boolean_work": boolean_work,
        "missing": exclusions.missing,
        "sources": exclusions.sources,
        "tokenizer_sha256": TOKENIZER_SHA,
        "files": files,
        "families": stats,
        "depth_rows": depths,
        "proof_templates": proof_templates,
        "capacity_cells": len(allocation()),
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
    result = replay(root, tok, exclusions)
    check(result["files"] == manifest["files"], "pilot contents changed")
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
