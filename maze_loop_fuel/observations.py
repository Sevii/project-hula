"""Infer labels from text alone. The replay checker separately receives the hidden tree."""

import re
from collections import Counter, deque

from scripts.loop_fuel.schema import check
from shared.evaluation.maze import DIRECTIONS, VISIT_LIMIT, Maze, move

COMPASS = "".join(DIRECTIONS)


def direction(p, q):
    return next(d for d in DIRECTIONS if move(p, d) == q)


def replay(board: Maze, moves: str):
    pos = board.start
    visits = Counter([pos])
    history = []
    check(len(moves) < 2 * board.size**2, "spent budget")
    for action in moves:
        check(pos != board.goal, "passed goal")
        check(
            action in DIRECTIONS and move(pos, action) in board.edges[pos],
            "invalid replay move",
        )
        history.append({"position": pos, "view": board.view(pos), "action": action})
        pos = move(pos, action)
        visits[pos] += 1
        check(visits[pos] < VISIT_LIMIT, "loop in history")
    check(pos != board.goal, "already at goal")
    return history + [{"position": pos, "view": board.view(pos)}]


def parse(text):
    """Read the fixed MazeEval format, then reject any noncanonical rendering."""
    from shared.evaluation.maze.runner import prompt

    lines = text.splitlines()
    match = re.match(r"Reach \((\d+),(\d+)\)\.", lines[1])
    check(match, "missing goal")
    goal = tuple(map(int, match.groups()))
    history = []
    for line in lines[5:-1]:
        match = re.fullmatch(
            r"\((\d+),(\d+)\) (\d+) (\d+) (\d+) (\d+)(?: ([NESW]))?", line
        )
        check(match, "invalid observation")
        x, y, *view = map(int, match.groups()[:6])
        turn = {"position": (x, y), "view": dict(zip(DIRECTIONS, view, strict=True))}
        if match[7]:
            turn["action"] = match[7]
        history.append(turn)
    check(
        history and "action" not in history[-1] and prompt(goal, history) == text,
        "noncanonical prompt",
    )
    return goal, history


def infer(goal, history):
    """One move towards a visible goal or the nearest unvisited cell, excluding ties.

    Straight sight does not count as exploring a cell. Every occupied cell reveals
    its complete set of incident edges, even when the rest of a passage is hidden.
    """
    seen = {}
    visits = Counter()
    current = history[-1]["position"]
    visible = {}
    for i, turn in enumerate(history):
        p = turn["position"]
        check(p != goal, "already visited goal")
        visits[p] += 1
        check(visits[p] < VISIT_LIMIT, "invalid visit count")
        exits = {}
        for d, distance in turn["view"].items():
            if not distance:
                continue
            exits[d] = move(p, d)
            q = p
            for _ in range(distance):
                q = move(q, d)
                if q == goal:
                    visible[p] = d
        check(seen.setdefault(p, exits) == exits, "changed exits")
        if i + 1 < len(history):
            check(
                exits.get(turn.get("action")) == history[i + 1]["position"],
                "broken path",
            )

    x, y = current
    trace = [f"at({x},{y})"]
    if current in visible:
        return "visible", visible[current], trace + [f"goal={visible[current]}"], 1
    check(not visible, "goal previously in view")
    # The induced graph on visited cells is a tree. BFS stops at the closest
    # frontier. Keep *all* first directions at that distance before deciding.
    queue = deque([(current, [])])
    reached = {current}
    best = {}
    while queue:
        p, path = queue.popleft()
        if best and len(path) >= len(next(iter(best.values()))):
            break
        for d, q in seen[p].items():
            if q in reached:
                continue
            route = path + [d]
            if q not in seen:
                best[route[0]] = route
            else:
                reached.add(q)
                queue.append((q, route))
    check(len(best) == 1, "no unique next move")
    answer, route = next(iter(best.items()))
    if len(history) == 1:
        return "forced", answer, trace + [f"open={answer}"], 1
    if len(route) == 1:
        first = next(i for i, t in enumerate(history) if t["position"] == current)
        check(first > 0, "missing entrance")
        back = direction(current, history[first - 1]["position"])
        trace.append(f"back={back}")
        for t in history[first:-1]:
            if t["position"] == current:
                d = t["action"]
                # A returned branch may still contain unexplored exits.
                stack = [(seen[current][d], current)]
                while stack:
                    p, parent = stack.pop()
                    check(p in seen, "branch still unfinished")
                    stack.extend((q, p) for q in seen[p].values() if q != parent)
                trace.append(f"done={d}")
        return "memory", answer, trace, 1
    # Trace the evidence from the untried exit back to the current position.
    p = current
    route_cells = []
    for d in route[:-1]:
        p = move(p, d)
        check(visits[p] + 1 < VISIT_LIMIT, "route would cause loop")
        route_cells.append(p)
    trace += [f"new={route[-1]}"] + [f"({u},{v})" for u, v in reversed(route_cells)]
    return "chain", answer, trace, len(route_cells)
