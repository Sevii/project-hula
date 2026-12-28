"""Exact public-policy evaluation. One layout family is one statistical unit."""

from collections import Counter
from random import Random
from statistics import mean

from ..expedition import Expedition, action_values, world_count
from .compare import adjacent_return


def assess(entry, choose):
    """Enumerate worlds with a single deterministic decision per observation."""
    decisions = {}
    scores = []
    returned = 0
    counts = Counter()
    paths = []
    for world in range(world_count(entry.island)):
        game = Expedition(entry.island, world)
        while not game.state.done:
            s = game.state
            if s not in decisions:
                action = choose(s)
                values = action_values(s)
                decisions[s] = (action, values)
            action, values = decisions[s]
            if len(values) == 1:
                counts["forced"] += 1
            elif len(set(values.values())) == 1:
                counts["all_tied"] += 1
            else:
                loss = max(values.values()) - values[action]
                counts["decisions"] += 1
                counts["optimal"] += int(loss == 0)
                counts["loss"] += loss
            game.step(action)
        scores.append(game.state.score)
        returned += int(game.state.status == "home")
        paths.append(game.moves)
    opening, q = decisions[game.start]
    best = max(q.values())
    forecast_delta = q["F"] - max(v for a, v in q.items() if a != "F")
    direct = game.start.at(*game.start.target(adjacent_return(game.start)))
    result = {
        "family": entry.family,
        "worlds": len(scores),
        "scores": scores,
        "moves": paths,
        "mean_score": mean(scores),
        "mean_regret": best - mean(scores),
        "home_rate": returned / len(scores),
        "empty_rate": (returned - sum(s > 0 for s in scores)) / len(scores),
        "adjacent_score": int(direct) if direct.isdigit() else 0,
        "opening": opening,
        "opening_optimal": q[opening] == best,
        "forecast_delta": forecast_delta,
        "decisions": counts["decisions"] / len(scores),
        "forced": counts["forced"] / len(scores),
        "all_tied": counts["all_tied"] / len(scores),
        "optimal": counts["optimal"] / len(scores),
    }
    # The sum of expected decision regrets equals the initial value minus
    # the realized policy mean when all equally likely worlds are included.
    if counts["loss"] / len(scores) != result["mean_regret"]:
        raise ValueError("Decision and episode regret disagree")
    if entry.twin is not None:
        other = Expedition(entry.twin, 0).start
        q2 = action_values(other)
        other_opening = choose(other)
        if other_opening not in q2:
            raise ValueError("Invalid twin opening")
        result["pair"] = {
            "kind": "flip" if max(q, key=q.get) != max(q2, key=q2.get) else "control",
            "both_optimal": result["opening_optimal"]
            and q2[other_opening] == max(q2.values()),
            "same_action": opening == other_opening,
        }
    return result


def summarize(rows):
    if not rows:
        raise ValueError("Missing evaluation families")
    result = {
        k: mean(row[k] for row in rows)
        for k in (
            "mean_score",
            "mean_regret",
            "home_rate",
            "empty_rate",
            "adjacent_score",
            "opening_optimal",
            "decisions",
            "forced",
            "all_tied",
        )
    }
    decisions = result["decisions"]
    result.update(
        families=len(rows),
        worlds=sum(row["worlds"] for row in rows),
        optimal_action_rate=mean(row["optimal"] for row in rows) / decisions
        if decisions
        else None,
        decision_regret=result["mean_regret"] / decisions if decisions else None,
        late_rate=1 - result["home_rate"],
        above_adjacent=result["mean_score"] - result["adjacent_score"],
    )
    for key, sign in (("helps", 1), ("ties", 0), ("hurts", -1)):
        bucket = [
            row
            for row in rows
            if (row["forecast_delta"] > 0) - (row["forecast_delta"] < 0) == sign
        ]
        result["forecast_" + key] = {
            "count": len(bucket),
            "bought": sum(row["opening"] == "F" for row in bucket),
        }
    for kind in ("flip", "control"):
        pairs = [row["pair"] for row in rows if row.get("pair", {}).get("kind") == kind]
        result[kind] = {
            "pairs": len(pairs),
            "both_optimal": sum(p["both_optimal"] for p in pairs),
            "same_action": sum(p["same_action"] for p in pairs),
        }
    return result


def paired(before, after, *, seed=1729):
    """Paired percentile bootstrap over family means, independent of world count."""
    parent = {row["family"]: row for row in before}
    candidate = {row["family"]: row for row in after}
    if (
        not parent
        or len(before) != len(parent)
        or len(after) != len(candidate)
        or parent.keys() != candidate.keys()
    ):
        raise ValueError("Expected matched, unique evaluation families")
    keys = sorted(parent)
    if any(parent[k]["worlds"] != candidate[k]["worlds"] for k in keys):
        raise ValueError("World counts differ")
    changes = [candidate[k]["mean_score"] - parent[k]["mean_score"] for k in keys]
    interval = None
    if len(changes) > 1:
        rng = Random(seed)
        samples = sorted(
            sum(rng.choices(changes, k=len(changes))) / len(changes)
            for _ in range(5000)
        )
        interval = [samples[125], samples[-126]]
    return {
        "families": len(keys),
        "delta": mean(changes),
        "ci95": interval,
        "improved": sum(v > 0 for v in changes),
        "declined": sum(v < 0 for v in changes),
        "unchanged": changes.count(0),
    }


def evaluate_split(choose, entries, split, tiers=None, limit=None):
    """Average over worlds within each map, then weight families equally."""
    available = sorted({e.tier for e in entries if e.split == split})
    if not available or (tiers and not set(tiers).issubset(available)):
        raise ValueError(f"Available tiers for {split}: {available}")
    reports = {}
    for tier in tiers or available:
        chosen = [e for e in entries if e.split == split and e.tier == tier][:limit]
        scores = [assess(e, choose) for e in chosen]
        reports[tier] = {**summarize(scores), "rows": scores}
    return reports


def run(args):
    from ..expedition import optimal
    from .manifest import load

    sha, entries = load(args.manifest)
    result = {
        "manifest": sha,
        "split": args.split,
        "limit": args.limit,
        "brief": args.brief,
    }

    def evaluate(choose):
        return evaluate_split(choose, entries, args.split, args.tiers, args.limit)

    if args.baseline:
        result.update(
            policy=args.baseline,
            tiers=evaluate(
                {"solver": optimal, "adjacent": adjacent_return}[args.baseline]
            ),
        )
    else:
        import torch

        from maze_loop_fuel.rl.train import load as load_model
        from scripts.loop_fuel.schema import digest

        from .policy import DirectPolicy

        torch.set_num_threads(args.threads)

        def checkpoint(path):
            model, tok, state = load_model(path, "cpu", "torch")
            del state
            policy = DirectPolicy(model, tok, brief=args.brief)
            return evaluate(policy.greedy)

        result.update(policy=digest(args.ckpt), tiers=checkpoint(args.ckpt))
        if args.parent:
            parent = checkpoint(args.parent)
            result.update(parent=digest(args.parent), parent_tiers=parent)
            for t, report in result["tiers"].items():
                report["change_from_parent"] = paired(parent[t]["rows"], report["rows"])
    return result
