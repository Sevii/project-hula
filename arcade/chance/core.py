"""Chance games use public branches for planning and a private world for play."""

from dataclasses import asdict, dataclass
from fractions import Fraction as Q
from functools import lru_cache
from random import Random


def posterior(prior, hits, misses, accuracy):
    """Update a binary prior given independent, symmetrically noisy reports."""
    good = prior * accuracy**hits * (1 - accuracy) ** misses
    bad = (1 - prior) * (1 - accuracy) ** hits * accuracy**misses
    return good / (good + bad)


def binary(p, yes, no):
    return ((p, yes), (1 - p, no))


def certain(state):
    return ((Q(1), state),)


def _plain(obj):
    if isinstance(obj, Q):
        return str(obj)
    if isinstance(obj, (tuple, list)):
        return [_plain(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    return obj


class State:
    """Immutable state subclasses contain only facts available to the agent."""

    done = False
    score = 0

    @property
    def actions(self):
        return "".join(self.options())

    def prompt(self):
        if self.done:
            return self.summary()
        choices = "  ".join(f"{key} {label}" for key, label in self.options().items())
        return f"{self.rules()}\n{self.summary()}\nPick {choices}"

    def view(self):
        return dict(
            _plain(asdict(self)),
            actions=self.actions,
            text=self.prompt(),
            done=self.done,
            score=self.score,
        )

    def resolve(self, action, world, branches):
        if len(branches) == 1:
            return 0
        return int(not world.hit(branches[0][0], action))


@dataclass(frozen=True)
class End(State):
    score: int = 0
    result: str = ""
    done = True

    def options(self):
        return {}

    def summary(self):
        return f"{self.result}  Score {self.score}"


class World:
    """Draw by source and event index. Skipping an event never shifts later draws."""

    def __init__(self, seed):
        self.seed = seed

    def rng(self, *event):
        return Random(f"chance-v1:{self.seed}:{event}")

    def hit(self, p, *event):
        return self.rng(*event).randrange(p.denominator) < p.numerator


def outcomes(s, action):
    if s.done:
        raise RuntimeError("Episode is over")
    if not isinstance(action, str) or len(action) != 1 or action not in s.actions:
        raise ValueError(f"Choose one of {s.actions}")
    return s.branches(action)


@lru_cache(maxsize=65536)
def value(state):
    if state.done:
        return Q(state.score)
    return max(action_values(state).values())


def action_values(state):
    """Exact expectations, optimizing separately after each public observation."""
    return {
        a: sum(p * value(next_state) for p, next_state in outcomes(state, a) if p)
        for a in state.actions
    }


def optimal(state):
    q = action_values(state)
    return max(q, key=q.get)
