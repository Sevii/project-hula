"""Report the reviewed subset of an existing math_lua_v1 pilot without changing any grades."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.evaluation.manifest import digest
from shared.evaluation.math_lua import report, runner, suite

MANIFEST = "28ae86529cf083c994c089541713d6b72c1c7d8527665e64d5570825366847f8"

# Pilot only. IDs, reasons and review criteria are independent of checkpoint outputs.
# Keep answer keys and worked solutions out of the repository.
MATH_HOLDS = {
    "deb7c4010383": "Relative change versus percentage points",
    "699de56ad0ea": "Two readings of the fraction divided between sales periods",
    "ff998bb1e3fe": "Reference arithmetic contradicts a stated daily quantity",
    "f23967bf69df": "Package allowances by category versus total item count",
    "f16f3c13c4f7": "Calendar year and endpoint convention unspecified",
    "c4eea198d70b": "Ambiguous multiplier and inconsistent participant spelling",
    "10b257176364": "Unclear which activities a percentage covers",
}
LUA_HOLDS = {
    83: "Character encoding and modulo mapping",
    290: "Return shape differs from the requested object",
    295: "Divisor convention contradicts the wording",
    430: "Parabola equation and directrix convention",
    442: "Rounding precision unspecified",
    461: "Uppercase counts contradict the input",
    468: "A valid increasing subsequence exceeds the expected maximum",
    574: "Unstated approximation to pi",
    581: "Vertical versus slant height",
    607: "String offsets and interval endpoints",
    611: "Column index origin",
    612: "Test input violates the stated sublist length",
    630: "Definition and ordering of adjacent points",
    733: "Index origin and unsorted test input",
    776: "Which characters qualify as neighbors of vowels",
    128: "String input despite a collection in the description",
    130: "No tie-breaking rule for the mode",
    252: "Tests cover positive real inputs only",
    306: "Prefix and element index origin",
    390: "Format placeholders from a different language",
    595: "Unspecified failure sentinel",
    599: "Multiple returns versus a single table",
    626: "Negative input behavior unspecified",
    640: "Collection input despite a string in the description",
    747: "Length versus the actual subsequence",
}


def holds(prompts):
    excluded = {}
    for p in prompts:
        if p["task"] == "gsm8k":
            reason = MATH_HOLDS.get(p["id"].removeprefix("gsm8k-")[:12])
        elif p["task"] == "mbpp-lua":
            reason = LUA_HOLDS.get(int(p["id"].split("_")[1]))
        else:
            continue
        if reason:
            excluded[p["id"]] = reason
    if sorted(excluded.values()) != sorted([*MATH_HOLDS.values(), *LUA_HOLDS.values()]):
        raise ValueError("Pilot review IDs missing or ambiguous")
    return excluded


def review(run, bundle):
    info, rows, _ = report.load_result(run)
    if (
        info["split"] != "pilot"
        or info["manifest_hash"] != MANIFEST
        or digest(bundle / "manifest.json") != MANIFEST
    ):
        raise ValueError("This review is specific to the frozen math_lua_v1 pilot")
    _, prompts = suite.load_prompts(bundle, "pilot")
    if any(info[k] != v for k, v in runner.describe(prompts).items()):
        raise ValueError("Pilot prompts changed")
    excluded = holds(prompts)
    kept = []
    for p, r in zip(prompts, rows, strict=True):
        if any(p[k] != r[k] for k in ("id", "group", "task")):
            raise ValueError("Pilot records do not match the frozen bundle")
        if r["task"] in suite.CORE and r["id"] not in excluded:
            kept.append(r)
    summary = report.summarize(kept)
    return {
        "view": "math_lua_v1_pilot_review_1",
        "source_run": str(run),
        "checkpoint_hash": info["checkpoint_hash"],
        "chat": info["chat"],
        "manifest_hash": MANIFEST,
        "items_hash": info["items_hash"],
        "n_core": summary["n_core"],
        "domains": summary["domains"],
        "tasks": {
            name: {key: t.get(key) for key in ("n", "hits", "score", "valid", "status")}
            for name, t in summary["tasks"].items()
        },
        "held_out": excluded,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Existing pilot run directory")
    parser.add_argument("--bundle", type=Path, default=ROOT / suite.DEFAULT)
    args = parser.parse_args()
    print(json.dumps(review(args.run, args.bundle), indent=2, allow_nan=False))
