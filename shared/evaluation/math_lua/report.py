"""Task and domain scores, paired checkpoint intervals and deterministic replay checks."""

import json
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from ..manifest import digest, fingerprint, records
from .suite import BBH, CHOICE_LABELS, CORE, DIAG, LUA, ORDERS, SIZES, VERSION


def by_task(rows):
    tasks = defaultdict(list)
    for row in rows:
        tasks[row["task"]].append(row)
    return tasks


def domains(values):
    result = {}
    for domain, tasks in (("math", ["gsm8k"]), ("logic", BBH), ("lua", ["mbpp-lua"])):
        if all(task in values for task in tasks):
            result[domain] = sum(values[t] for t in tasks) / len(tasks)
    if len(result) == 3:
        result["overall"] = sum(result.values()) / 3
    return result


def choice_summary(rows):
    """Count repeated presentations separately from underlying pilot questions."""
    questions = defaultdict(list)
    for row in rows:
        questions[row["source_id"]].append(row)
    result = {
        "n_questions": len(questions),
        "n_prompts": len(rows),
        "valid": sum(r["valid"] for r in rows),
        "hits": sum(r["correct"] for r in rows),
        "rank_hits": sum(r["rank_hit"] for r in rows),
        "constant_b_hits": sum(r["constant"] for r in rows),
        "predictions": dict(Counter(r["prediction"] or "invalid" for r in rows)),
        "ranked_predictions": dict(Counter(r["ranked"] for r in rows)),
    }
    if len(rows) == len(questions):
        return result
    for group in questions.values():
        if sorted(r["option_order"] for r in group) != list(ORDERS):
            raise ValueError("Incomplete choice permutations")
    for field, hit, prefix in (("prediction", "correct", ""), ("ranked", "rank_hit", "ranked_")):
        correct = same_letter = same_option = 0
        for group in questions.values():
            if not all(r[field] for r in group):
                continue
            correct += all(r[hit] for r in group)
            same_letter += len({r[field] for r in group}) == 1
            original = {r["option_order"][CHOICE_LABELS.index(r[field])] for r in group}
            same_option += len(original) == 1
        result[prefix + "correct_all"] = correct
        result[prefix + "same_letter_all"] = same_letter
        result[prefix + "same_option_all"] = same_option
    return result


def summarize(rows):
    stats = {}
    for task, group in by_task(rows).items():
        n = len(group)
        counts = Counter(r["status"] for r in group)
        part = {
            "n": n,
            "status": dict(counts),
            "eos_rate": mean(r["stop"] == "eos" for r in group),
            "cap_rate": mean(r["stop"] == "limit" for r in group),
            "tokens": sum(r["new_tokens"] for r in group),
            "failure_sample": [r["id"] for r in group if r["correct"] == 0][:5],
        }
        for field in ("prefill_s", "decode_s", "diagnostic_s", "grade_s"):
            part[field] = sum(r[field] for r in group)
        if task in CORE and n == 100:
            part["projected_full_work_s"] = (
                SIZES[task]
                / n
                * sum(part[field] for field in ("prefill_s", "decode_s", "diagnostic_s", "grade_s"))
            )
        for field in ("valid", "constant", "last_number_hit", "rank_hit", "maj_at_4", "maj_at_8", "pass_at_4", "pass_at_8"):
            if all(r.get(field) is not None for r in group):
                part[field] = mean(r[field] for r in group)
        if "target_tokens" in group[0]:
            part["answer_nll"] = sum(r["target_nll"] for r in group) / sum(
                r["target_tokens"] for r in group
            )
        if task in BBH:
            part["predictions"] = dict(Counter(r["prediction"] or "invalid" for r in group))
        if not counts["unavailable"]:
            hits = sum(r["correct"] for r in group)
            part.update(hits=hits, score=hits / n)
            if task in LUA:
                part["pass_at_1"] = hits / n
            if hits == 0 and len({r["group"] for r in group}) == n:
                part["upper_95_if_independent"] = 1 - 0.05 ** (1 / n)
        stats[task] = part
    result = {
        "tasks": stats,
        "domains": domains({t: s["score"] for t, s in stats.items() if "score" in s}),
        "n_core": sum(s["n"] for t, s in stats.items() if t in CORE),
        "n_diagnostics": sum(s["n"] for t, s in stats.items() if t in DIAG),
    }
    if all(t in stats for t in BBH):
        result["constant_logic"] = mean(stats[t]["constant"] for t in BBH)
    if rows and "option_order" in rows[0]:
        result["choices"] = choice_summary(rows)
    if "swap1" in stats:
        pairs = defaultdict(list)
        for r in rows:
            if r["task"] in ("swap1", "swap3"):
                pairs[r["group"]].append(r["correct"])
        if any(len(pair) != 2 for pair in pairs.values()):
            raise ValueError("Incomplete swap pair")
        result["swap_both"] = mean(all(pair) for pair in pairs.values())
    return result


def load_result(folder):
    summary = json.loads((folder / "summary.json").read_text())
    if summary["version"] != VERSION:
        raise ValueError("Wrong suite version")
    for name, field in (
        ("items.jsonl", "items_hash"),
        ("generations.jsonl", "generations_hash"),
        ("run.json", "run_hash"),
    ):
        if digest(folder / name) != summary[field]:
            raise ValueError(f"Changed {name}")
    rows = list(records(folder / "items.jsonl"))
    gens = list(records(folder / "generations.jsonl"))
    ids = [r["id"] for r in rows]
    if (
        len(set(ids)) != len(rows)
        or len(rows) != summary["n_items"]
        or fingerprint(ids) != summary["ids_hash"]
        or ids != [g["id"] for g in gens]
    ):
        raise ValueError("Result coverage mismatch")
    return summary, rows, gens


def paired(left, right):
    """Bootstrap whole groups within each task, recomputing macro means on each draw."""
    rng = np.random.default_rng(1729)
    tasks, draws, estimates = {}, {}, {}
    for task in sorted(left):
        pairs = list(zip(left[task], right[task], strict=True))
        if any(a["correct"] is None or b["correct"] is None for a, b in pairs):
            tasks[task] = {"unavailable": True}
            continue
        grouped = defaultdict(list)
        diffs = []
        for a, b in pairs:
            delta = a["correct"] - b["correct"]
            diffs.append(delta)
            grouped[a["group"]].append(delta)
        totals, sizes = np.asarray([(sum(v), len(v)) for v in grouped.values()]).T
        samples = rng.integers(len(sizes), size=(2000, len(sizes)))
        draws[task] = totals[samples].sum(1) / sizes[samples].sum(1)
        estimates[task] = mean(diffs)
        tasks[task] = {"wins": diffs.count(1), "losses": diffs.count(-1), "ties": diffs.count(0)}
        if not any(diffs):
            tasks[task]["no_discordant_pairs"] = True
    macro = domains(estimates)
    intervals = {}
    for name, values in (draws | domains(draws)).items():
        delta = (estimates | macro)[name]
        intervals[name] = {
            "delta_pp": 100 * delta,
            "ci95_pp": np.quantile(100 * values, [0.025, 0.975]).tolist(),
        }
    for name in estimates:
        tasks[name].update(intervals[name])
    return {"tasks": tasks, "domains": {k: intervals[k] for k in macro}}


def compatible(a, b, mode):
    fields = ["version", "code_hash", "grading_hash", "manifest_hash", "environment", "chat"]
    if mode != "merge":
        fields += ["split", "ids_hash", "prompt_hash", "graders"]
    elif a["graders"]["public"] != b["graders"]["public"]:
        raise ValueError("Incompatible public Lua graders")
    if mode != "architecture":
        fields += ["arch", "model_mode", "tokenizer", "context_length"]
    if mode not in ("architecture", "depth"):
        fields.append("inference")
    if mode in ("repeat", "depth", "merge"):
        fields.append("checkpoint_hash")
    for name in fields:
        if a[name] != b[name]:
            raise ValueError(f"Incompatible {name}")
    if mode == "depth" and a["inference"] == b["inference"]:
        raise ValueError("Depth comparison needs different inference settings")


def compare(primary, baseline, mode):
    a, left, ga = load_result(primary)
    b, right, gb = load_result(baseline)
    compatible(a, b, mode)
    if [(r["id"], r["task"], r["group"]) for r in left] != [
        (r["id"], r["task"], r["group"]) for r in right
    ]:
        raise ValueError("Unpaired items")
    if mode == "repeat":
        if a["generation_id"] == b["generation_id"]:
            raise ValueError("Repeat needs two independent runs")
        for x, y, g, h in zip(left, right, ga, gb, strict=True):
            if any(g[k] != h[k] for k in ("token_ids", "stop", "completion", "raw")):
                raise ValueError(f"Generation mismatch: {x['id']}")
            if {k: v for k, v in x.items() if not k.endswith("_s")} != {
                k: v for k, v in y.items() if not k.endswith("_s")
            }:
                raise ValueError(f"Grade mismatch: {x['id']}")
        return {"repeat_verified": len(left), "unavailable": sum(r["correct"] is None for r in left)}
    return dict(
        mode=mode,
        primary=str(primary),
        baseline=str(baseline),
        generation_seconds=[a["generation_s"], b["generation_s"]],
        **paired(by_task(left), by_task(right)),
    )
