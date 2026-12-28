"""Compare saved maze or choice dev decisions in matched, intact families."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from random import Random

from scripts.loop_fuel.schema import check, digest, fingerprint

SEED = 1729
RESAMPLES = 2000


def paired(before, after):
    """Percentage point change, resampling the same families on both sides."""
    check(before and before.keys() == after.keys(), "unmatched families")
    diff = [int(after[k]) - int(before[k]) for k in sorted(before)]
    n = len(diff)
    rng = Random(SEED)
    samples = sorted(100 * sum(rng.choices(diff, k=n)) / n for _ in range(RESAMPLES))
    return {
        "families": n,
        "before": sum(before.values()),
        "after": sum(after.values()),
        "wins": diff.count(1),
        "losses": diff.count(-1),
        "delta_pp": 100 * sum(diff) / n,
        "ci95_pp": [samples[49], samples[-51]],
    }


def dev_rows(suite, sha):
    folder = Path("data/loop_fuel") / suite
    manifest = folder / "manifest.json"
    check(digest(manifest) == sha, "wrong release")
    path = folder / "dev.jsonl"
    check(
        digest(path) == json.loads(manifest.read_text())["files"][path.name],
        "changed development roster",
    )
    return [json.loads(line) for line in path.read_text().splitlines()]


def maze_rows(result, groups):
    from maze_loop_fuel.recovery import first_open

    by_id = {r["family"]: r for r in result["outcomes"]}
    check(len(by_id) == len(groups) == len(result["outcomes"]), "wrong family count")
    scores = defaultdict(dict)
    for group in groups:
        key = fingerprint(group["layouts"])
        record = by_id[key]
        kind = group["kind"]
        check(
            (record["kind"], record["delay"]) == (kind, group["delay"]),
            "changed family",
        )
        hits = []
        for row, action in zip(group["rows"], record["actions"], strict=True):
            first = first_open(row["prompt"])
            check(
                (action["target"], action["first_open"]) == (row["answer"], first),
                "changed target or first open direction",
            )
            hits.append(action["action"] == row["answer"])
            if kind == "visible" and first != row["answer"]:
                scores["visible_conflict"][key] = hits[-1]
        scores[kind + "_both"][key] = all(hits)
    return scores


def choice_rows(path, report, groups):
    from scripts.score_choice_curriculum import views

    decisions = path.parent / "decisions.jsonl"
    check(digest(decisions) == report["decisions"], "changed decisions")
    scores = defaultdict(dict)
    with decisions.open() as f:
        for family in groups:
            by_test = defaultdict(list)
            for view in views(family):
                r = json.loads(next(f))
                check(
                    all(
                        r[k] == view[k]
                        for k in (
                            "family",
                            "task",
                            "interface",
                            "variant",
                            "order",
                            "target",
                        )
                    ),
                    "unexpected or out-of-order decision",
                )
                hit = r["prediction"] == view["target"]
                check(hit == r["correct"], "wrong decision score")
                part = "irrelevant" if r["variant"] == "irrelevant" else "decisive"
                if r["interface"] == "options_only":
                    part = "base"
                by_test[f"{r['task']}/{r['interface']}/{part}"].append(hit)
            for name, hits in by_test.items():
                scores[name][family["family"]] = all(hits)
        check(not f.read(), "unexpected extra decisions")
    return scores


def collect(path, index):
    data = json.loads(path.read_text())
    if "results" in data:
        check(data["split"] == "dev" and data["cycles"] == 9, "expected nine-cycle dev")
        release = data["manifest_sha256"]
        result = data["results"][index]
        scores = maze_rows(result, dev_rows("maze_recovery_v1", release))
    else:
        check(index == 0 and data["inference"]["cycles"] == 9, "invalid choice run")
        release, result = data["release"], data
        scores = choice_rows(path, data, dev_rows("choices_v1", release))
    return release, result["sha256"], scores


def compare(before, after, before_index=0, after_index=0):
    release, parent, a = collect(before, before_index)
    other, child, b = collect(after, after_index)
    check(release == other and a.keys() == b.keys(), "incompatible reports")
    return {
        "release": release,
        "before": parent,
        "after": child,
        "seed": SEED,
        "family_resamples": RESAMPLES,
        "metrics": {k: paired(a[k], b[k]) for k in sorted(a)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--before-index", type=int, default=0)
    parser.add_argument("--after-index", type=int, default=0)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
