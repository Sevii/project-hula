"""Evaluate deterministic public-text policies and weight complete cases equally per tier."""

from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from hashlib import sha256
from statistics import mean

from .. import GAMES, chance, expedition
from ..games import puzzle_state
from ..rl import ArcadeEnv
from .puzzles import secrets
from .suite import CHECKSUM, VERSION, cases


def _puzzle(game, level, choose):
    # Secrets are equally likely conditional on the public clues. Forcing the
    # same reply to the same prompt prevents a guess from learning the case order.
    possible = secrets(level) if game == "code" else (None,)
    wins = steps = 0
    for secret in possible:
        config = level if secret is None else level | {"secret": secret}
        moves = ""
        obs = puzzle_state(game, config)
        while not obs.result:
            moves += choose(obs.prompt, obs.choices)
            obs = puzzle_state(game, config, moves)
        wins += int(obs.result == "won")
        steps += len(moves)
    return {
        "score": 100 * wins / len(possible),
        "win_rate": wins / len(possible),
        "steps": steps / len(possible),
        "possibilities": len(possible),
    }


def _maze(tier, params, choose):
    env = ArcadeEnv("maze", difficulty=tier + 1)
    obs, _ = env.reset(**params)
    while True:
        obs, reward, done, cutoff, info = env.step(choose(obs.text, obs.actions))
        if done or cutoff:
            return {
                "score": 100 * reward,
                "win_rate": float(info["stop"] == "goal"),
                "steps": info["steps"],
                "stop": info["stop"],
            }


def _start(game, tier, params):
    if game == "expedition":
        island = expedition.Scenario(tuple(params["rows"]), params["ticks"])
        return expedition.Expedition(island, 0).start
    return chance.scenario(game, tier, params["seed"])


def _branches(state, action):
    if isinstance(state, expedition.State):
        children = expedition.outcomes(state, action)
        return tuple((Q(1, len(children)), child) for child in children)
    return tuple((p, child) for p, child in chance.outcomes(state, action) if p)


def expected(start, choose):
    """Integrate all policy branches exactly. Never optimize with access to a world."""
    values = (
        expedition.action_values
        if isinstance(start, expedition.State)
        else chance.action_values
    )

    @cache
    def worst(s):
        if s.done:
            return Q(s.score)
        return min(
            sum(p * worst(child) for p, child in _branches(s, a)) for a in s.actions
        )

    @cache
    def follow(s):
        if s.done:
            return Q(s.score), Q(0), Q(0), Q(0), Q(0)
        action = choose(s.prompt(), s.actions)
        q = values(s)
        loss = Q(max(q.values())) - Q(q[action])
        informative = len(set(q.values())) > 1
        total = [Q(0), Q(1), Q(informative), Q(informative and loss == 0), loss]
        for p, child in _branches(s, action):
            for i, metric in enumerate(follow(child)):
                total[i] += p * metric
        return tuple(total)

    try:
        low, high = worst(start), Q(max(values(start).values()))
        if low >= high:
            raise ValueError("No room for a policy to affect the result")
        points, steps, decisions, correct, loss = follow(start)
        if not low <= points <= high or high - points != loss:
            raise ValueError("Regret and expected return disagree")
        return {
            "score": float(100 * (points - low) / (high - low)),
            "points": float(points),
            "floor": float(low),
            "ceiling": float(high),
            "regret": float(loss),
            "steps": float(steps),
            "decisions": float(decisions),
            "optimal_rate": float(correct / decisions) if decisions else None,
        }
    finally:
        worst.cache_clear()
        follow.cache_clear()


def run_case(row, choose):
    game, tier, params = row["game"], row["tier"], row["params"]
    if game in GAMES:
        metrics = _puzzle(game, params, choose)
    elif game == "maze":
        metrics = _maze(tier, params, choose)
    else:
        metrics = expected(_start(game, tier, params), choose)
    return {"id": row["id"], "game": game, "tier": tier, **metrics}


def summarize(rows):
    """Macro-average within tiers, then within games, then across games."""
    by_game = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_game[r["game"]][r["tier"]].append(r)
    games = {}
    for game, tiers in by_game.items():
        summary = {}
        for tier, group in tiers.items():
            metrics = {"cases": len(group)}
            for name in (
                "score",
                "steps",
                "win_rate",
                "points",
                "regret",
                "optimal_rate",
            ):
                numbers = [r[name] for r in group if r.get(name) is not None]
                if numbers:
                    metrics[name] = mean(numbers)
            summary[str(tier)] = metrics
        games[game] = {
            "cases": sum(x["cases"] for x in summary.values()),
            "score": mean(x["score"] for x in summary.values()),
            "tiers": summary,
        }
    return {
        "score": mean(x["score"] for x in games.values()),
        "cases": len(rows),
        "games": games,
    }


def prompt_id(text, actions):
    return sha256((text + "\0" + actions).encode()).hexdigest()


def evaluate(choose, *, split="dev", game=None, policy=None, progress=None):
    """One action per distinct public input, even across cases and hidden outcomes."""
    decisions = {}

    def ask(text, actions):
        key = prompt_id(text, actions)
        if key not in decisions:
            action = choose(text, actions)
            if not isinstance(action, str) or len(action) != 1 or action not in actions:
                raise ValueError(f"Expected one of {actions}, received {action!r}")
            decisions[key] = action
        return decisions[key]

    rows = []
    for case in cases(split, game):
        rows.append(run_case(case, ask))
        if progress:
            progress(case["id"], len(decisions))
    return {
        "version": VERSION,
        "suite": CHECKSUM,
        "split": split,
        "game": game,
        "policy": policy or {"type": "callback"},
        "summary": summarize(rows),
        "results": rows,
        "decisions": decisions,
    }


def verify(report):
    """Rerun the complete roster from saved public-action hashes, without a model."""
    if report.get("version") != VERSION or report.get("suite") != CHECKSUM:
        raise ValueError("Mismatched benchmark version or roster")

    def replay(text, actions):
        return report["decisions"].get(prompt_id(text, actions))

    rebuilt = evaluate(
        replay, split=report["split"], game=report["game"], policy=report["policy"]
    )
    if rebuilt != report:
        raise ValueError("Report or action trace mismatch")
    return rebuilt
