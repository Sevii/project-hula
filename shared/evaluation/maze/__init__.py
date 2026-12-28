"""Tiny, paired MazeEval episodes. Only the evaluator sees the maze graph."""

from collections import Counter, deque
from dataclasses import dataclass
from random import Random
from statistics import mean

VERSION = "maze_v1"
DIRECTIONS = {"N": (0, -1), "E": (1, 0), "S": (0, 1), "W": (-1, 0)}
# Each pair has the same view through the first fork. One route continues
# straight and the other turns.
SEEDS = {2: (2,), 3: (1, 54), 4: (28, 142)}
VISIT_LIMIT = 4
Cell = tuple[int, int]


def move(cell: Cell, direction: str) -> Cell:
    dx, dy = DIRECTIONS[direction]
    return cell[0] + dx, cell[1] + dy


@dataclass
class Maze:
    size: int
    seed: int
    rotation: int
    start: Cell
    goal: Cell
    edges: dict[Cell, set[Cell]]

    def view(self, cell: Cell) -> dict[str, int]:
        distances = {}
        for direction in DIRECTIONS:
            pos = cell
            distances[direction] = 0
            while (neighbor := move(pos, direction)) in self.edges[pos]:
                distances[direction] += 1
                pos = neighbor
        return distances

    def distances_to_goal(self) -> dict[Cell, int]:
        distances = {self.goal: 0}
        queue = deque([self.goal])
        while queue:
            pos = queue.popleft()
            for neighbor in self.edges[pos]:
                if neighbor not in distances:
                    distances[neighbor] = distances[pos] + 1
                    queue.append(neighbor)
        return distances


def generate(size: int, seed: int, rotation: int) -> Maze:
    """Carve a spanning tree by randomized DFS, then rotate the entire task."""
    rng = Random(seed)
    root = (rng.randrange(size), rng.randrange(size))
    edges = {root: set()}
    stack = [root]
    while stack:
        pos = stack[-1]
        options = [
            q
            for d in DIRECTIONS
            if (q := move(pos, d)) not in edges and 0 <= q[0] < size and 0 <= q[1] < size
        ]
        if options:
            q = rng.choice(options)
            edges[pos].add(q)
            edges[q] = {pos}
            stack.append(q)
        else:
            stack.pop()

    def rotate(cell):
        x, y = cell
        for _ in range(rotation):
            x, y = size - 1 - y, x
        return x, y

    board = {rotate(p): {rotate(q) for q in neighbors} for p, neighbors in edges.items()}
    return Maze(size, seed, rotation, rotate((0, 0)), rotate((size - 1, size - 1)), board)


def suite() -> list[Maze]:
    return [generate(n, seed, r) for n, seeds in SEEDS.items() for r in range(4) for seed in seeds]


def play(maze: Maze, policy, *, legal_only: bool = False) -> dict:
    """Ask for one action at a time. The last observation has no action yet."""
    distances = maze.distances_to_goal()
    pos = maze.start
    optimal = best = distances[pos]
    visits = Counter([pos])
    history = []
    hits = revisits = 0
    stop = "budget"
    for _ in range(2 * maze.size**2):
        view = maze.view(pos)
        history.append({"position": pos, "view": view})
        choices = [d for d in DIRECTIONS if not legal_only or view[d]]
        action = policy(maze.goal, history, choices)
        if action not in choices:
            raise ValueError(f"Invalid maze action {action!r}, expected one of {choices}")
        history[-1]["action"] = action
        if view[action]:
            pos = move(pos, action)
            revisits += int(pos in visits)
        else:
            hits += 1
        visits[pos] += 1
        best = min(best, distances[pos])
        if pos == maze.goal:
            stop = "goal"
            break
        if visits[pos] >= VISIT_LIMIT:
            stop = "loop"
            break

    return {
        "size": maze.size,
        "seed": maze.seed,
        "rotation": maze.rotation,
        "goal": maze.goal,
        "final": pos,
        "steps": len(history),
        "optimal": optimal,
        "stop": stop,
        "wall_hits": hits,
        "revisits": revisits,
        "best_progress": 1 - best / optimal,
        "efficiency": optimal / len(history) if stop == "goal" else None,
        "history": history,
    }


def explore(goal, history, choices):
    """Positive control using only observed passages and first-entry parents."""
    current = history[-1]
    pos = current["position"]
    path = [h["position"] for h in history]
    for direction, distance in current["view"].items():
        if distance and move(pos, direction) not in path:
            return direction
    parent = path[path.index(pos) - 1]
    return next(d for d in choices if move(pos, d) == parent)


def recovery(maze: Maze, policy) -> dict:
    """Separate two-choice probe after fully exploring the wrong branch."""
    (fork,) = maze.edges[maze.start]
    branches = [d for d in DIRECTIONS if move(fork, d) in maze.edges[fork] - {maze.start}]
    distance = maze.distances_to_goal()
    correct, wrong = sorted(branches, key=lambda d: distance[move(fork, d)])

    def wrong_first(goal, history, choices):
        return wrong if len(history) == 2 else explore(goal, history, choices)

    # Stop the scripted history on the first return, before the next action.
    trace = play(maze, wrong_first)["history"]
    end = next(i for i in range(2, len(trace)) if trace[i]["position"] == fork)
    history = trace[:end] + [{"position": fork, "view": maze.view(fork)}]
    answer = policy(maze.goal, history, branches)
    return {
        "size": maze.size,
        "seed": maze.seed,
        "rotation": maze.rotation,
        "goal": maze.goal,
        "history": history,
        "choices": branches,
        "target": correct,
        "answer": answer,
    }


def recovery_metrics(rows):
    wins = Counter((r["size"], r["rotation"]) for r in rows if r["answer"] == r["target"])
    return {
        "correct": sum(wins.values()),
        "questions": len(rows),
        "both_correct": sum(v == 2 for v in wins.values()),
        "pairs": len(rows) // 2,
    }


def metrics(rows):
    wins = [row for row in rows if row["stop"] == "goal"]
    steps = sum(row["steps"] for row in rows)
    pairs = Counter((row["size"], row["rotation"], row.get("trial", 0)) for row in wins if row["size"] > 2)
    return {
        "episodes": len(rows),
        "solved": len(wins),
        "success": len(wins) / len(rows),
        "pairs": sum(row["size"] > 2 for row in rows) // 2,
        "pairs_solved": sum(count == 2 for count in pairs.values()),
        "loops": sum(row["stop"] == "loop" for row in rows),
        "budget_stops": sum(row["stop"] == "budget" for row in rows),
        "wall_rate": sum(row["wall_hits"] for row in rows) / steps,
        "mean_revisits": mean(row["revisits"] for row in rows),
        "mean_best_progress": mean(row["best_progress"] for row in rows),
        "mean_efficiency": mean(row["efficiency"] for row in wins) if wins else None,
    }


def summarize(rows):
    return {
        "overall": metrics(rows),
        "by_size": {str(n): metrics([r for r in rows if r["size"] == n]) for n in SEEDS},
    }


def baselines(mazes):
    def random_walk(legal_only):
        rng = Random(1729)
        rows = []
        for trial in range(128):
            for maze in mazes:
                row = play(
                    maze,
                    lambda goal, history, choices: rng.choice(choices),
                    legal_only=legal_only,
                )
                del row["history"]
                rows.append(dict(row, trial=trial))
        return summarize(rows)

    return {
        "random_four": random_walk(False),
        "random_legal": random_walk(True),
        "dfs": summarize([play(maze, explore) for maze in mazes]),
    }
