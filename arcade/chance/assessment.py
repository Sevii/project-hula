"""Keep realized points separate from regret on public decisions."""

from fractions import Fraction

from . import Chance, action_values


def grade(record):
    """Grade a replay or prefix using only the pre-action observation at each step."""
    from ..rl import replay

    if record.get("version") != "arcade-chance-v1":
        raise ValueError("Expected a chance replay")
    states = replay(record)
    decisions = []
    for s, action in zip(states[:-1], record["moves"], strict=True):
        scores = action_values(s)
        decisions.append(
            {
                "action": action,
                "values": scores,
                "regret": max(scores.values()) - scores[action],
                "forced": len(scores) == 1,
            }
        )
    return {
        "score": states[-1].score if states[-1].done else None,
        "decisions": decisions,
    }


def evaluate_twins(policy, game, difficulty=1, worlds=range(8)):
    """Evaluate a public-state policy on both demos with matching outcome seeds."""
    worlds = tuple(worlds)
    if not worlds:
        raise ValueError("Expected at least one world")
    outcomes = []
    regrets = []
    both = 0
    for world in worlds:
        correct = True
        for seed in (0, 1):
            episode = Chance(game, difficulty, seed, world)
            while not episode.state.done:
                episode.step(policy(episode.state))
            result = grade(episode.replay())
            outcomes.append(result["score"])
            rows = result["decisions"]
            correct &= rows[0]["regret"] == 0
            regrets.extend(row["regret"] for row in rows if not row["forced"])
        both += correct
    return {
        "episodes": len(outcomes),
        "mean_score": Fraction(sum(outcomes), len(outcomes)),
        "both_openings_optimal": Fraction(both, len(worlds)),
        "optimal_action_rate": Fraction(regrets.count(0), len(regrets)),
        "mean_decision_regret": sum(regrets) / len(regrets),
    }
