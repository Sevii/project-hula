"""Generate new levels for the original games and verify public solutions."""

from collections import deque
from functools import cache
from itertools import permutations

from ..games import GAMES, feedback, puzzle_state
from ..rl.islands import symmetries

DIGITS = tuple("".join(p) for p in permutations("12345", 3))
SWAPS = ("AB", "AC", "AD", "BC", "BD", "CD")


def shortest(game, level):
    """Breadth-first search for a win. Codebreaker uses public clues instead."""
    if game == "code":
        raise ValueError("A secret cannot be used to plan guesses")
    queue = deque([""])
    seen = set()
    while queue:
        path = queue.popleft()
        obs = puzzle_state(game, level, path)
        if obs.result == "won":
            return path
        if obs.result or obs.prompt in seen:
            continue
        seen.add(obs.prompt)
        for action in obs.choices:
            queue.append(path + action)
    return None


@cache
def candidates(clues, answers):
    return tuple(
        s
        for s in DIGITS
        if all(feedback(c, s) == a for c, a in zip(clues, answers, strict=True))
    )


def secrets(level):
    return candidates(tuple(level["clues"]), tuple(map(tuple, level["answers"])))


def probe(possible):
    """One guess that distinguishes every remaining secret by its feedback."""
    return next(
        (g for g in DIGITS if len({feedback(g, s) for s in possible}) == len(possible)),
        None,
    )


def key(game, level):
    if game == "crate":
        return min(symmetries(tuple(level["board"])))
    if game == "rail":
        # Swapping both train names and the exit does not make a fresh problem.
        a, b = level["start"]
        return (a, b) if level["exit"] == "A" else (b, a)
    if game == "code":
        if "answers" not in level:
            level = level | {
                "answers": [feedback(g, level["secret"]) for g in level["clues"]]
            }
        return secrets(level)
    if game == "shell":
        # Canonicalize cup names, ignoring the order of each swap's endpoints.
        return min(
            (
                p["ABCD".index(level["start"])],
                tuple(
                    "".join(sorted(p["ABCD".index(x)] for x in swap))
                    for swap in level["swaps"]
                ),
            )
            for p in permutations("ABCD")
        )
    return level["start"], level["target"]


def _crate(rng, tier):
    width = 7
    cells = ["#"] * width**2
    inside = [y * width + x for x in range(1, 6) for y in range(1, 6)]
    for i in inside:
        cells[i] = "."
    for i, c in zip(rng.sample(inside, 3 + tier), "PCX" + "#" * tier, strict=True):
        cells[i] = c
    level = {
        "board": ["".join(cells[i : i + width]) for i in range(0, len(cells), width)],
        "limit": tier * 2,
    }
    return level


def _shell(rng, tier, i):
    swaps = []
    for _ in range((3, 6, 10, 16, 24)[tier - 1]):
        swaps.append(rng.choice([p for p in SWAPS if not swaps or p != swaps[-1]]))
    # Rotate which two labels reach development. Each test tier has two of each.
    ball = "ABCD"[(i + 2 * (tier - 1)) % 4]
    for x, y in reversed(swaps):
        if ball in (x, y):
            ball = y if ball == x else x
    return {"start": ball, "swaps": swaps}


def _rail(rng, tier, i):
    far = 2 * tier + rng.choice((1, 2))
    near = rng.randrange(1, far + 1)
    if i % 2:
        near, far = far, near
    exit_to = rng.choice("AB")
    distances = [near, far] if exit_to == "A" else [far, near]
    return {
        "start": [1 - d for d in distances],
        "exit": exit_to,
        "limit": max(distances) + 2,
    }


def _code(rng, tier):
    clues = rng.sample(DIGITS, 2)
    secret = rng.choice(DIGITS)
    if secret in clues:
        return None
    level = {
        "clues": clues,
        "answers": [list(feedback(g, secret)) for g in clues],
        "limit": 1 if tier == 1 else 2,
    }
    possible = secrets(level)
    if len(possible) == tier and probe(possible):
        return level
    return None


def levels(game, tier, rng, total, seen):
    """Yield distinct, solvable levels with a tight budget in sequential games."""
    for i in range(total):
        for _ in range(5000):
            if game == "shell":
                level = _shell(rng, tier, i)
            elif game == "code":
                level = _code(rng, tier)
            elif game == "rail":
                level = _rail(rng, tier, i)
            elif game == "crate":
                level = _crate(rng, tier)
            else:
                level = {
                    "start": rng.randint(1, 99),
                    "target": rng.randint(1, 99),
                    "limit": tier + 1,
                }
                if level["start"] == level["target"]:
                    continue
            if not level:
                continue
            identity = key(game, level)
            if identity in seen:
                continue
            if game not in ("code", "shell"):
                plan = shortest(game, level)
                if not plan or (game != "rail" and len(plan) != level["limit"]):
                    continue
                level["limit"] = len(plan)
            seen.add(identity)
            yield level
            break
        else:
            raise RuntimeError(f"Exhausted {game} tier {tier} after {i} levels")


def reserved(game):
    return {key(game, level) for level in GAMES[game]["rounds"]}
