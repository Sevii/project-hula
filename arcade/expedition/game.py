"""Expedition. Only observable state crosses the policy boundary."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from random import Random, randrange

_source = Path(__file__).with_name("islands.js").read_text()
ISLANDS = json.loads(_source.split("const islands = ", 1)[1].strip().removesuffix(";"))
DIRECTIONS = {"N": (0, -1), "E": (1, 0), "S": (0, 1), "W": (-1, 0)}
RULES = (
    "Return H by t=0. Max loot minus fee. Late=0.\n"
    "NESW up right down left. Step 1. # wall . path. Digits give loot once.\n"
    "? half 8 loot, half wall (stay). ~ costs 1 sun or 3 storm.\n"
    "Sky fixed 50/50. F reveals sky now. Fee 1 on return."
)


def layout(level: str, variant: int = 0) -> tuple[int, tuple[str, ...]]:
    """Change orientation and values independently of weather and exploration."""
    budget, rows = ISLANDS[level]
    if variant:
        rng = Random(variant)
        rows = [
            "".join(str(rng.randint(1, 9)) if c.isdigit() else c for c in row)
            for row in rows
        ]
        if rng.randrange(2):
            rows = [row[::-1] for row in rows]
        for _ in range(rng.randrange(4)):
            rows = ["".join(col) for col in zip(*rows[::-1], strict=True)]
    return budget, tuple(rows)


@dataclass(frozen=True, slots=True)
class Scenario:
    """A public island and deadline, independent of the private chance draw."""

    rows: tuple[str, ...]
    ticks: int

    def __post_init__(self):
        n = len(self.rows)
        if (
            not isinstance(self.rows, tuple)
            or not 3 <= n <= 7
            or any(
                not isinstance(row, str)
                or len(row) != n
                or set(row) - set(".H123456789~#?")
                for row in self.rows
            )
        ):
            raise ValueError("Expected a square island of size 3 to 7")
        if type(self.ticks) is not int or not 1 <= self.ticks <= 16:
            raise ValueError("Expected 1 to 16 ticks")
        tiles = "".join(self.rows)
        if tiles.count("H") != 1 or tiles.count("?") > 4:
            raise ValueError("Expected one camp and at most four unknown tiles")
        y, x = divmod(tiles.index("H"), n)
        if x not in (0, n - 1) or y not in (0, n - 1):
            raise ValueError("Camp must be in a corner")
        if self.rows[y][abs(x - 1)] in "#?" and self.rows[abs(y - 1)][x] in "#?":
            raise ValueError("Camp requires a guaranteed exit")

    @property
    def level(self):
        return tuple(ISLANDS)[len(self.rows) - 3]


@dataclass(frozen=True, slots=True)
class State:
    """Complete public information. Coordinates start at 1 in the upper left."""

    map: tuple[str, ...]
    x: int
    y: int
    t: int
    loot: int = 0
    fee: int = 0
    sky: str = "?"
    status: str = "playing"

    @property
    def done(self):
        return self.status != "playing"

    @property
    def score(self):
        return max(0, self.loot - self.fee) if self.status == "home" else 0

    def at(self, x, y):
        if 1 <= y <= len(self.map) and 1 <= x <= len(self.map[0]):
            return self.map[y - 1][x - 1]
        return "#"

    def target(self, action):
        dx, dy = DIRECTIONS[action]
        return self.x + dx, self.y + dy

    @property
    def actions(self):
        if self.done:
            return ""
        moves = "".join(d for d in DIRECTIONS if self.at(*self.target(d)) != "#")
        if self.sky == "?" and self.at(self.x, self.y) == "H":
            moves += "F"
        return moves

    @property
    def home(self):
        for y, row in enumerate(self.map, 1):
            if "H" in row:
                return row.index("H") + 1, y
        raise ValueError("Missing camp")

    def view(self):
        hx, hy = self.home
        return {
            "map": list(self.map),
            "x": self.x,
            "y": self.y,
            "hx": hx,
            "hy": hy,
            "t": self.t,
            "loot": self.loot,
            "fee": self.fee,
            "sky": self.sky,
            "actions": self.actions,
            "status": self.status,
            "score": self.score,
            **{d: self.at(*self.target(d)) for d in DIRECTIONS},
        }

    def brief(self):
        """State only, for controllers that already know the rules."""
        if self.done:
            return f"{self.status} loot={self.loot} fee={self.fee} score={self.score}"
        exits = " ".join(d + self.at(*self.target(d)) for d in self.actions if d != "F")
        return "\n".join(
            [
                *self.map,
                f"x={self.x} y={self.y} t={self.t} loot={self.loot} fee={self.fee} sky={self.sky}",
                exits,
                "Pick " + " ".join(self.actions),
            ]
        )

    def prompt(self):
        """Self-contained user message. No seed, hidden rolls or hints."""
        return (
            self.brief() if self.done else RULES + "\nTop left x=1 y=1\n" + self.brief()
        )


def _move(s, x, y, tile, sky, blocked=False):
    cost = 3 if tile == "~" and sky == "storm" else 1
    if cost > s.t:
        return replace(s, t=0, sky=sky, status="late")
    t = s.t - cost
    rows, loot = s.map, s.loot
    if tile.isdigit() or tile == "?":
        if not blocked:
            loot += 8 if tile == "?" else int(tile)
        row = rows[y - 1]
        row = row[: x - 1] + ("#" if blocked else ".") + row[x:]
        rows = rows[: y - 1] + (row,) + rows[y:]
    if blocked:
        x, y = s.x, s.y
    status = "home" if tile == "H" else "late" if t == 0 else "playing"
    return State(rows, x, y, t, loot, s.fee, sky, status)


def outcomes(s: State, action: str) -> tuple[State, ...]:
    """Possible next states, each equally likely given the player's observations."""
    if s.done:
        raise RuntimeError("Episode is over")
    if not isinstance(action, str) or len(action) != 1 or action not in s.actions:
        raise ValueError(f"Choose one of {s.actions}")
    if action == "F":
        return tuple(replace(s, sky=sky, fee=1) for sky in ("sun", "storm"))
    x, y = s.target(action)
    tile = s.at(x, y)
    if tile == "~" and s.sky == "?":
        return tuple(_move(s, x, y, tile, sky) for sky in ("sun", "storm"))
    if tile == "?":
        return (_move(s, x, y, tile, s.sky), _move(s, x, y, tile, s.sky, blocked=True))
    return (_move(s, x, y, tile, s.sky),)


def world_count(level):
    """One independent bit for weather and each unexplored tile."""
    rows = level.rows if isinstance(level, Scenario) else ISLANDS[level][1]
    return 1 << (1 + sum(row.count("?") for row in rows))


class Expedition:
    """One replayable island. Give policies state.view() or state.prompt() only."""

    def __init__(self, level="tiny", seed=None, variant=0):
        if isinstance(level, Scenario):
            if variant:
                raise ValueError("A scenario already specifies its exact layout")
            budget, rows = level.ticks, level.rows
        else:
            budget, rows = layout(level, variant)
        if seed is None:
            seed = randrange(world_count(level))
        self.level, self.seed, self.variant = level, seed, variant
        initial = State(rows, 1, 1, budget)
        x, y = initial.home
        self.start = self.state = replace(initial, x=x, y=y)
        self.moves = ""
        # Draw once per event, never once per policy action. Visiting another site
        # or paying for a forecast cannot change a previously assigned outcome.
        self._storm = seed & 1
        sites = (
            (x, y)
            for y, row in enumerate(rows, 1)
            for x, tile in enumerate(row, 1)
            if tile == "?"
        )
        self._rocks = {pos: (seed >> i) & 1 for i, pos in enumerate(sites, 1)}

    def transition(self, s: State, action: str) -> State:
        """Private fixed-world transition for rollout and exact baseline evaluation."""
        possible = outcomes(s, action)
        index = 0
        if len(possible) > 1:
            index = (
                self._storm
                if action == "F"
                else self._rocks.get(s.target(action), self._storm)
            )
        return possible[index]

    def step(self, action: str) -> State:
        self.state = self.transition(self.state, action)
        self.moves += action
        return self.state

    def replay(self):
        custom = isinstance(self.level, Scenario)
        return {
            "version": "expedition-v2" if custom else "expedition-v1",
            "level": self.level.level if custom else self.level,
            "seed": self.seed % world_count(self.level),
            "map": list(self.start.map),
            **({"ticks": self.start.t} if custom else {"variant": self.variant}),
            "moves": self.moves,
            "status": self.state.status,
            "score": self.state.score,
        }


def play(choose, *, level="tiny", seed=None, variant=0):
    """Existing arcade policy interface, choose(prompt, choices) -> one letter."""
    game = Expedition(level, seed, variant)
    while not game.state.done:
        s = game.state
        game.step(choose(s.prompt(), s.actions))
    return game.replay()


def _planner(limit=None):
    """Use a separate cache per generated board so work limits are reproducible."""

    @lru_cache(maxsize=65536)
    def value(s):
        if limit is not None and value.cache_info().misses > limit:
            raise OverflowError("Solver state budget exceeded")
        if s.done:
            return s.score
        hx, hy = s.home
        if abs(hx - s.x) + abs(hy - s.y) > s.t:
            return 0
        return max(_action_values(s, value).values())

    return value


_value = _planner()


def _action_values(s, value):
    result = {}
    for action in s.actions:
        possible = outcomes(s, action)
        result[action] = sum(map(value, possible)) / len(possible)
    return result


def opening_values(s: State, *, limit=20000):
    """Exact opening values and count of states evaluated, or OverflowError."""
    value = _planner(limit)
    try:
        return _action_values(s, value), value.cache_info().misses
    finally:
        value.cache_clear()


def action_values(s: State) -> dict[str, float]:
    """Expected terminal score under optimal continuation using public evidence only.

    Each random branch is a fair binary event. The small dyadic values are exactly
    representable as floats on these levels. Never choose with the hidden seed.
    """
    return _action_values(s, _value)


def optimal(s):
    values = action_values(s)
    return max(values, key=values.get)


def evaluate(choose, level="tiny", variant=0):
    """Exact expectation for a fixed deterministic State -> action policy."""
    scores = []
    returned = 0
    # Enforce one decision per public state, independent of the order in which
    # hidden worlds are evaluated. Shared prefixes need only one model pass.
    decisions = {}
    for seed in range(world_count(level)):
        game = Expedition(level, seed, variant)
        while not game.state.done:
            if game.state not in decisions:
                decisions[game.state] = choose(game.state)
            game.step(decisions[game.state])
        returned += game.state.status == "home"
        scores.append(game.state.score)
    best = max(action_values(game.start).values())
    mean = sum(scores) / len(scores)
    return {
        "worlds": len(scores),
        "returned": returned,
        "mean_score": mean,
        "optimal_mean": best,
        "regret": best - mean,
    }
