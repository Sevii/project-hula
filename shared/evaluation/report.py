"""Suite summary and matched-checkpoint comparisons."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from .manifest import MIX, context_length, digest, records

METRICS = (
    "accuracy",
    "loss",
    "parse",
    "test_fraction",
    "pass_at_1",
    "acc_norm",
    "blind_accuracy",
    "story_gain",
    "both",
    "all_three",
    "flip",
    "always_one",
    "context_gain",
    "repetition",
    "early_stop",
)
RATIOS = ("answer_loss", "word_nll", "bits_per_byte")


def groups(rows):
    pools = defaultdict(list)
    for r in rows:
        name = r["group"]
        pools[name].append(r)
        kind, *parts = name.split("/")
        if parts:
            pools[kind].append(r)
        if kind == "synth":
            pools["synth/" + parts[0]].append(r)
        if kind == "grid":
            hops = int(parts[1])
            if hops != 6:
                pools["deep" if hops >= 8 else "shallow"].append(r)
        if kind in ("expression", "body"):
            pools["python"].append(r)
    return pools


def stats(rows):
    out = {"n": len(rows), "seconds": sum(r["elapsed_s"] for r in rows)}
    for metric in METRICS:
        values = [r[metric] for r in rows if metric in r]
        if len(values) == len(rows):
            out[metric] = mean(values)
            if metric in ("accuracy", "pass_at_1", "parse"):
                out[metric + "_hits"] = sum(values)
    if "loss" in out:
        out["ppl"] = math.exp(out["loss"])
    if all("target_nll" in r for r in rows):
        total = sum(r["target_nll"] for r in rows)
        out["answer_loss"] = total / sum(r["target_tokens"] for r in rows)
        if rows[0]["group"] == "lambada":
            out["word_nll"] = total / len(rows)
        if rows[0]["group"].startswith("code/"):
            out["bits_per_byte"] = total / sum(r["target_bytes"] for r in rows) / math.log(2)
    if "length" in rows[0]:
        lengths = [r["length"] for r in rows]
        out["prompt_tokens"] = [min(lengths), mean(lengths), max(lengths)]
    if "stop" in rows[0]:
        out["truncated"] = sum(r["stop"] == "limit" for r in rows)
        generations = [
            r for item in rows for r in (item, item.get("blind"), item.get("other"), item.get("control")) if r
        ]
        out["generated_tokens"] = sum(r["new_tokens"] for r in generations)
        for key in ("prefill_s", "decode_s"):
            out[key] = sum(r[key] for r in generations)
    gains = [r["context_gain"] for r in rows if "context_gain" in r]
    if gains:
        out.update(context_gain=mean(gains), context_n=len(gains))
    return out


def summarize(rows):
    conditions = defaultdict(list)
    for r in rows:
        conditions[r["condition"]].append(r)
    normal = conditions["normal_learned"]
    metrics = {k: stats(v) for k, v in groups(normal).items()}
    val = {"val_loss_" + d: metrics["loss/" + d]["loss"] for d in MIX}
    val["val_loss"] = sum(val["val_loss_" + d] * w for d, w in MIX.items())
    grid = defaultdict(dict)
    for key, record in metrics.items():
        if key.startswith("grid/"):
            _, length, depth = key.split("/")
            grid[length][depth] = record["accuracy"]
    result = {"val": val, "metrics": metrics, "pointer_grid": grid}
    for split in ("id", "ood"):
        m = metrics["synth/" + split]
        result["em_" + split] = {
            "n_examples": m["n"],
            "overall_em": m["accuracy"],
            "by_task": {
                k.split("/")[-1]: v["accuracy"] for k, v in metrics.items() if k.startswith(f"synth/{split}/")
            },
        }
    if len(conditions) > 1:
        result["gate_ablation"] = {name: stats(groups(group)["grid"]) for name, group in conditions.items()}
    return result


def load(path):
    summary = json.loads((path / "summary.json").read_text())
    if digest(path / "items.jsonl") != summary["items_hash"]:
        raise ValueError("Item results changed")
    data = [x for x in records(path / "items.jsonl") if x["condition"] == "normal_learned"]
    if len({x["id"] for x in data}) != summary["n_items"] or len(data) != summary["n_items"]:
        raise ValueError("Result coverage mismatch")
    return summary, sorted(data, key=lambda r: r["id"])


def interval(left, right, metric, rng):
    # One row per graph/story/file/block. Resample paired differences within strata.
    strata = defaultdict(list)
    for a, b in zip(left, right, strict=True):
        key = "target_nll" if metric in RATIOS else metric
        if key in a and key in b:
            weight = 1
            if metric == "answer_loss":
                weight = a["target_tokens"]
            if metric == "bits_per_byte":
                weight = a["target_bytes"] * math.log(2)
            strata[a["group"], a["stratum"]].append((a[key] - b[key], weight))
    estimates = np.zeros(2000)
    size = np.zeros(2000)
    for values in strata.values():
        draws = rng.integers(len(values), size=(2000, len(values)))
        deltas, weights = np.asarray(values).T
        estimates += deltas[draws].sum(axis=1)
        size += weights[draws].sum(axis=1)
    return np.quantile(estimates / size, [0.025, 0.975]).tolist()


def _repeat_equal(a, b):
    """Compare generated answers, nested variants and scores, ignoring wall-clock noise."""
    if isinstance(a, dict) and isinstance(b, dict):
        timing = {"elapsed_s", "prefill_s", "decode_s", "diagnostic_s"}
        keys = a.keys() - timing
        return keys == b.keys() - timing and all(_repeat_equal(a[k], b[k]) for k in keys)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_repeat_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
    return a == b


def compare(primary, baseline, *, verify_repeat=False):
    a, left = load(primary)
    b, right = load(baseline)
    for field in ("version", "suite", "manifest_hash", "tokenizer"):
        if a[field] != b[field]:
            raise ValueError(f"Incompatible {field}")
    if context_length(a) != context_length(b):
        raise ValueError("Incompatible context length")
    if a.get("inference", {}) != b.get("inference", {}):
        raise ValueError("Incompatible inference settings")
    if [r["id"] for r in left] != [r["id"] for r in right]:
        raise ValueError("Mismatched item IDs")
    if verify_repeat:
        if Path(primary).resolve() == Path(baseline).resolve():
            raise ValueError("Repeat verification requires two separate runs")
        if a["checkpoint_hash"] != b["checkpoint_hash"]:
            raise ValueError("Repeat verification requires the same checkpoint")
        for x, y in zip(left, right, strict=True):
            if not _repeat_equal(x, y):
                raise ValueError(f"Repeat mismatch for {x['group']} item {x['id']}")
    rng = np.random.default_rng(1729)
    output = {"context_length": context_length(a), "inference": a.get("inference", {})}
    if verify_repeat:
        output["repeat_verified"] = len(left)
    controls = groups(right)
    for group, items in groups(left).items():
        pair = {}
        m = a["metrics"][group]
        n = b["metrics"][group]
        for key in METRICS + RATIOS:
            if key in m and key in n:
                pair[key] = {
                    "primary": m[key],
                    "baseline": n[key],
                    "delta": m[key] - n[key],
                    "ci95": interval(items, controls[group], key, rng),
                }
        output[group] = pair
    output["checkpoints"] = [
        {key: r[key] for key in ("ckpt", "tokens_seen", "cumulative_flops", "val", "profile", "execution")}
        for r in (a, b)
    ]
    output["depth_interaction_pp"] = 100 * (
        output["deep"]["accuracy"]["delta"] - output["shallow"]["accuracy"]["delta"]
    )
    output["gate_ablation"] = [r.get("gate_ablation") for r in (a, b)]
    output["prose_samples"] = []
    order = [0, 1]
    rng.shuffle(order)
    for x, y in zip(groups(left)["prose"], controls["prose"], strict=True):
        output["prose_samples"].append(
            {"prompt": x["prefix_text"], "samples": [(x, y)[i]["raw"] for i in order]}
        )
    output["sample_key"] = [("primary", "baseline")[i] for i in order]
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("primary", type=Path)
    p.add_argument("baseline", type=Path)
    p.add_argument("--verify-repeat", action="store_true", help="Require matching checkpoint and per-item results")
    args = p.parse_args()
    report = compare(args.primary, args.baseline, verify_repeat=args.verify_repeat)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
