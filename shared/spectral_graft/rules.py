"""Paired rule rosters and evaluation for the Raptor compression experiment."""

import json
import re
import time
from collections import defaultdict
from statistics import median

import numpy as np
import torch

from shared.evaluation.manifest import fingerprint
from shared.posttrain.verifiers.prontoqa import normalized_prompt, partition


def roster(path, split, size, seed):
    """Sample by family on calibration splits. Keep the audited order for test."""
    groups = defaultdict(list)
    selected = []
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if partition(row["family_id"], row["hops"]) != split:
                raise ValueError(f"Unexpected family in {split}")
            if split.startswith("test_"):
                selected.append(row)
                if len(selected) == size:
                    break
            else:
                groups[row["hops"]].append(row)
    if groups:
        for hop in (1, 2, 3):
            rows = sorted(groups[hop], key=lambda r: fingerprint([seed, r["pair_id"]]))
            selected.extend(rows[: size // 3 + int(hop <= size % 3)])
    if len(selected) != size:
        raise ValueError(f"Insufficient {split} pairs")
    return selected


def check_disjoint(splits):
    families, pairs, prompts = set(), set(), set()
    for split, rows in splits.items():
        for row in rows:
            if row["pair_id"] in pairs or row["family_id"] in families:
                raise ValueError(f"Duplicate pair or family in {split}")
            pairs.add(row["pair_id"])
            families.add(row["family_id"])
            for side in ("a", "b"):
                key = normalized_prompt(row[side]["prompt"])
                if key in prompts:
                    raise ValueError(f"Repeated question in {split}")
                prompts.add(key)


def renamed(prompt):
    # The two facts introduce the two entity names. Rename every mention consistently.
    names = list(dict.fromkeys(re.findall(r"\b([A-Z][a-z]+) is an? ", prompt)))
    if len(names) != 2:
        raise ValueError("Expected two named facts")
    mapping = dict(zip(names, ("Zemira", "Orvind"), strict=True))
    return re.sub(r"\b[A-Z][a-z]+\b", lambda m: mapping.get(m[0], m[0]), prompt)


def examples(rows, tokenizer, *, rename=False):
    result = []
    for row in rows:
        for side in ("a", "b"):
            value = row[side]
            prompt = renamed(value["prompt"]) if rename else value["prompt"]
            ids = tokenizer.encode(prompt, add_special_tokens=False).ids
            ans = tokenizer.encode(value["answer"], add_special_tokens=False).ids
            if len(ans) != 2 or not ids:
                raise ValueError("Unexpected answer tokenization")
            result.append((ids, ans, row["hops"]))
    return result


def batches(items, batch_size):
    groups = defaultdict(list)
    for i, (ids, _, _) in enumerate(items):
        groups[len(ids)].append(i)
    for n in sorted(groups):
        ids = groups[n]
        for start in range(0, len(ids), batch_size):
            yield ids[start : start + batch_size]


def summarize(records):
    result = {"pairs": len(records), "both": sum(r["both"] for r in records)}
    result["by_hop"] = {}
    for hop in sorted({r["hops"] for r in records}):
        rows = [r for r in records if r["hops"] == hop]
        result["by_hop"][str(hop)] = {
            "pairs": len(rows),
            "both": sum(r["both"] for r in rows),
        }
    return result


@torch.inference_mode()
def evaluate(model, tokenizer, rows, items, cycles, *, batch_size=1):
    """Use batch one for the frozen suites and equal-length batches for development."""
    device = model.tok_emb.weight.device
    eos = model.cfg.eos_id
    answers = [None] * len(items)
    timings = []
    for idx in batches(items, batch_size):
        prompt = torch.tensor([items[i][0] for i in idx], device=device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        output = model.generate_asymmetric(
            prompt, max_new_tokens=6, cycles_answer=cycles, eos_id=eos
        )
        generated = output.tolist()
        timings.append(1000 * (time.perf_counter() - start) / len(idx))
        for i, tokens in zip(idx, generated, strict=True):
            ended = eos in tokens
            if ended:
                tokens = tokens[: tokens.index(eos)]
            words = tokenizer.decode(tokens, skip_special_tokens=True).strip().split()
            pred = words[0] if words else ""
            expected = rows[i // 2]["ab"[i % 2]]["answer"].strip()
            answers[i] = {"prediction": pred, "eos": ended, "ok": pred == expected}
    records = []
    for i, row in enumerate(rows):
        a, b = answers[2 * i : 2 * i + 2]
        records.append(
            {
                "pair_id": row["pair_id"],
                "hops": row["hops"],
                "a": a,
                "b": b,
                "both": a["ok"] and b["ok"],
            }
        )
    summary = summarize(records)
    if batch_size == 1:
        summary["median_answer_ms"] = median(timings)
    return summary, records


def paired_effect(records, baseline, seed, samples=10_000):
    """Stratified bootstrap of complete-pair accuracy differences, in percentage points."""
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for a, b in zip(records, baseline, strict=True):
        if (a["pair_id"], a["hops"]) != (b["pair_id"], b["hops"]):
            raise ValueError("Pair roster mismatch")
        groups[a["hops"]].append(int(a["both"]) - int(b["both"]))
    values = np.zeros(samples)
    for group in groups.values():
        values += rng.choice(group, size=(samples, len(group))).sum(1)
    diff = [d for group in groups.values() for d in group]
    return {
        "gained": diff.count(1),
        "lost": diff.count(-1),
        "delta_pp": 100 * sum(diff) / len(diff),
        "ci95_pp": np.percentile(values * (100 / len(diff)), [2.5, 97.5])
        .round(3)
        .tolist(),
    }
