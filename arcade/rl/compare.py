"""Replay a frozen probe and measure baselines on exactly its training worlds."""

import json
from collections import Counter, defaultdict
from functools import cache, lru_cache
from statistics import mean

from ..expedition import Expedition, action_values, lua_policy, optimal
from . import manifest, replay


def adjacent_return(state):
    """Take the best visible cache next to camp and return immediately."""
    if (state.x, state.y) != state.home:
        return next(a for a in state.actions if state.target(a) == state.home)
    choices = {a: state.at(*state.target(a)) for a in state.actions if a != "F"}
    return max(choices, key=lambda a: int(choices[a]) if choices[a].isdigit() else 0)


def diagnose(states):
    """Classify zero returns using only information at the first pickup."""
    final = states[-1]
    if final.status == "home":
        return "banked" if final.score else "home_zero"
    if not final.loot:
        return "late_no_pickup"
    first = next(s for s in states if s.loot)
    # Values are nonnegative. Zero means *every* continuation from this
    # public state has zero payoff, even if future chance events go well.
    if first.done or max(action_values(first).values()) == 0:
        return "late_already_lost_at_pickup"
    return "late_still_possible_at_pickup"


def uniform(game, samples):
    """Exact uniform-action score distribution conditional on one fixed world."""

    @cache
    def distribution(s):
        if s.done:
            return {s.score: 1.0}
        scores = Counter()
        for a in s.actions:
            for score, p in distribution(game.transition(s, a)).items():
                scores[score] += p / len(s.actions)
        return scores

    scores = distribution(game.start)
    distribution.cache_clear()
    return {
        "uniform": sum(k * p for k, p in scores.items()),
        "uniform_variation_rate": 1 - sum(p**samples for p in scores.values()),
    }


def compare(path, run, *, lua=None, ckpt=None):
    checksum, entries = manifest.load(path)
    train = {e.family: e for e in entries if e.split == "train"}
    config = json.loads((run / "config.json").read_text())
    if config["manifest"] != checksum or "groups" not in config:
        raise ValueError("Expected a frozen probe for this manifest")
    policies = {
        "first": lambda s: s.actions[0],
        "adjacent": adjacent_return,
        "solver": optimal,
    }
    if lua:
        policies["lua"] = lua_policy(lua.read_text())
    if ckpt:
        import torch

        from maze_loop_fuel.rl.train import load
        from scripts.loop_fuel.schema import digest

        from .policy import DirectPolicy

        if digest(ckpt) != config["parent"]:
            raise ValueError("Use the frozen parent for the greedy comparison")
        torch.set_num_threads(config["threads"])
        model, tok, state = load(ckpt, "cpu", "torch")
        del state
        policies["greedy"] = lru_cache(4096)(
            DirectPolicy(model, tok, brief=config["brief"]).greedy
        )
    results = defaultdict(list)
    outcomes = defaultdict(Counter)
    for line in (run / "rollouts.jsonl").read_text().splitlines():
        group = json.loads(line)
        entry = train[group["family"]]
        eps = group["episodes"]
        if len(eps) != config["samples"] or group["tier"] != entry.tier:
            raise ValueError("Unexpected group size or tier")
        world = eps[0]["seed"]
        game = Expedition(entry.island, world)
        for record in eps:
            states = replay(record)
            if (
                states[0] != game.start
                or record["seed"] != world
                or not states[-1].done
            ):
                raise ValueError("Expected matched complete trips")
            outcomes[entry.tier][diagnose(states)] += 1
        report = uniform(game, len(eps))
        report["sampled"] = mean(r["score"] for r in eps)
        for name, policy in policies.items():
            game = Expedition(entry.island, world)
            while not game.state.done:
                game.step(policy(game.state))
            report[name] = game.state.score
        results[entry.tier].append(report)
    if set(results) != set(config["tiers"]) or any(
        len(rows) != config["groups"] for rows in results.values()
    ):
        raise ValueError("Incomplete probe")
    return {
        tier: {
            **{key: mean(row[key] for row in rows) for key in rows[0]},
            "sampled_outcomes": dict(outcomes[tier]),
        }
        for tier, rows in results.items()
    }
