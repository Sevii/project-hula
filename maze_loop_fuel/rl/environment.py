"""A step API for MazeEval. Only observations cross the policy boundary."""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from statistics import mean

from shared.evaluation.maze import DIRECTIONS, VISIT_LIMIT, Maze, generate, move

from ..observations import infer, replay


@dataclass(frozen=True)
class Start:
    board: Maze
    prefix: str = ""
    paired: bool = False


class MazeEnv:
    """Reset a fixed start (including a replay prefix) or a seeded procedural game."""

    def __init__(self, start: Start | None = None, *, size=4):
        if not 2 <= size <= 9:
            raise ValueError("size must be 2..9")
        self.start = start
        self.size = size
        self.stop = "uninitialized"

    def reset(self, *, seed=0, rotation=0):
        if rotation not in range(4):
            raise ValueError("rotation must be 0..3")
        start = self.start or Start(generate(self.size, seed, rotation))
        self.board = start.board
        self.history = replay(self.board, start.prefix)
        self.offset = len(start.prefix)
        self.visits = Counter(t["position"] for t in self.history)
        self.distances = self.board.distances_to_goal()
        self.best = self.initial = self.distances[self.history[-1]["position"]]
        self.expected = (
            infer(self.board.goal, self.history)[1] if start.paired else None
        )
        self.stop = None
        self.walls = 0
        return self.observe(), {}

    def observe(self):
        # Old observations must stay unchanged as the rollout grows.
        return {"goal": self.board.goal, "history": deepcopy(self.history)}

    def step(self, action):
        if self.stop is not None:
            raise RuntimeError("Call reset before stepping a new episode")
        if action not in DIRECTIONS:
            raise ValueError("Expected N, E, S or W")
        turn = self.history[-1]
        turn["action"] = action
        pos = turn["position"]
        if turn["view"][action]:
            pos = move(pos, action)
        else:
            self.walls += 1
        self.visits[pos] += 1
        self.best = min(self.best, self.distances[pos])
        self.history.append({"position": pos, "view": self.board.view(pos)})
        if pos == self.board.goal:
            self.stop = "goal"
        elif self.visits[pos] >= VISIT_LIMIT:
            self.stop = "loop"
        elif len(self.history) - 1 >= 2 * self.board.size**2:
            self.stop = "budget"
        info = self.result() if self.stop else {}
        return (
            self.observe(),
            info.get("reward", 0.0),
            self.stop in ("goal", "loop"),
            self.stop == "budget",
            info,
        )

    def result(self, failure=None):
        if self.stop in (None, "uninitialized") and failure is None:
            raise RuntimeError("Episode has not ended")
        moves = "".join(t["action"] for t in self.history[self.offset : -1])
        solved = failure is None and self.stop == "goal"
        efficiency = self.initial / len(moves) if solved else 0.0
        progress = 1 - self.best / self.initial
        first = (
            None
            if self.expected is None
            else failure is None and moves[:1] == self.expected
        )
        if failure:
            reward = 0.0
        elif first is None:
            # Bound partial credit below every solve. No progress oracle during play.
            reward = 0.7 * solved + 0.2 * efficiency + 0.1 * progress
        else:
            # Maze Reuse v1's fourth term requires the other twin. See summarize().
            reward = (first + solved + efficiency) / 4
        return {
            "stop": failure or self.stop,
            "moves": moves,
            "steps": len(moves),
            "wall_hits": self.walls,
            "first_correct": first,
            "efficiency": efficiency,
            "progress": progress,
            "reward": reward,
        }


def summarize(outcomes):
    """Aggregate games or adjacent pairs. Never silently score half a pair."""
    if not outcomes:
        raise ValueError("Empty episode batch")
    paired = outcomes[0]["first_correct"] is not None
    if any((o["first_correct"] is not None) != paired for o in outcomes):
        raise ValueError("Score games and pairs separately")
    if paired and len(outcomes) % 2:
        raise ValueError("Incomplete pair")
    stops = Counter(o["stop"] for o in outcomes)
    steps = sum(o["steps"] for o in outcomes)
    result = {
        "episodes": len(outcomes),
        "stops": dict(stops),
        "solved": stops["goal"],
        "steps": steps,
        "wall_hits": sum(o["wall_hits"] for o in outcomes),
        "efficiency": mean(o["efficiency"] for o in outcomes),
        "reward": mean(o["reward"] for o in outcomes),
    }
    result["wall_rate"] = result["wall_hits"] / max(steps, 1)
    result["success"] = result["solved"] / len(outcomes)
    if paired:
        hits = [o["first_correct"] for o in outcomes]
        both = sum(a and b for a, b in zip(hits[::2], hits[1::2], strict=True))
        moves = [o["moves"][:1] for o in outcomes]
        stable = sum(
            bool(a) and a == b for a, b in zip(moves[::2], moves[1::2], strict=True)
        )
        result.update(
            first_correct=sum(hits), both=both, pairs=len(hits) // 2, same_first=stable
        )
        result["reward"] += 0.25 * both / result["pairs"]
    return result
