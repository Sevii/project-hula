"""Scenario seeds 0 and 1 select the illustrated twins. Higher seeds generate practice."""

from random import Random

from .core import Q
from .harvest import Lantern, Orchard
from .information import Beacon, Scout
from .routes import Ferry, Towers

NAMES = {
    "orchard": "Two Orchards",
    "lantern": "Last Lantern",
    "ferry": "Storm Ferry",
    "beacon": "Beacon Bay",
    "scout": "Scout’s Fee",
    "towers": "Signal Towers",
}
SKILLS = {
    "orchard": "Exploration",
    "lantern": "Optimal stopping",
    "ferry": "Deadline planning",
    "beacon": "Updating beliefs",
    "scout": "Value of information",
    "towers": "Shared risk",
}


def _orchard(level, b, rng):
    days, safe, prize, rich = [
        (1 + b, 5, 9, Q(1)),
        (2 + b, 7, 12, Q(4, 5)),
        (3 + b, 7, 12, Q(3, 4)),
        (6 + b, 7, 12, Q(7, 10)),
        (12, 7, 12, Q(7 + b, 10)),
    ][level - 1]
    if rng:
        days = rng.choice(
            [(1,), (2, 3), (3, 4, 5), (6, 7, 8), (10, 12, 14, 16)][level - 1]
        )
        prize = rng.randint(5, 60)
        safe = rng.randint(max(1, prize * 4 // 10), prize * 8 // 10)
        rich = Q(1) if level == 1 else Q(rng.randint(60, 95), 100)
    return Orchard(days, safe, prize, rich, level == 5)


def _lantern(level, b, rng):
    if level == 1:
        s = Lantern(1, 6, ((3 - b, 1 + b, 0, 3),))
    elif level == 2:
        s = Lantern(1 + b, 6, ((2, 1, 1, 1),), 8)
    elif level == 3:
        s = Lantern(4, 9, ((4, 2, 1, 2),), 6 + 10 * b)
    elif level == 4:
        s = Lantern(6, 5, ((5, 1, 0, 2 + 2 * b), (2, 2, 1, 5)), 12)
    else:
        s = Lantern(9, 10, ((5, 2, 1, 3), (3, 3, 1, 8 + 4 * b)), 14, True)
    if not rng:
        return s
    turns = rng.randint(*[(1, 1), (2, 3), (3, 5), (5, 7), (8, 10)][level - 1])
    bags = tuple(
        (
            rng.randint(2, 7),
            rng.randint(1, 4),
            int(level > 1 and (i or level != 4)),
            rng.randint(1, 8),
        )
        for i in range(len(s.bags))
    )
    return Lantern(
        turns, rng.randint(2, 18), bags, rng.randint(5, 20) if s.vault else 0, s.shield
    )


def _ferry(level, b, rng):
    if level == 1 and not rng:
        return Ferry(2 + b, ((3, 2, 5, Q(3, 4)),))
    if level == 2 and not rng:
        return Ferry(5 + b, ((3, 1, 4, Q(1, 2)), (3, 1, 5, Q(3, 4))))
    n = [1, 2, 4, 6, 8][level - 1]
    weather = level >= 4
    fuel = int(level == 5)
    if rng:
        common = Q(rng.randint(60, 90), 100)
        legs = []
        for _ in range(n):
            duration = rng.randint(2, 6)
            fast = rng.randint(1, duration - 1)
            slow = duration + rng.randint(1, 5)
            p = common if weather else Q(rng.randint(35, 90), 100)
            legs.append((duration, fast, slow, p))
        safe = sum(row[0] for row in legs)
        least = sum(row[1] for row in legs)
        ticks = rng.randint(least, safe) if n > 1 else rng.choice([least, safe])
    else:
        legs = [(3 + (i % 2), 1 + (i % 2), 5 + (i % 3), Q(3, 4)) for i in range(n)]
        ticks = [0, 0, 11 + 3 * b, 19 + b, 23 + b][level - 1]
    return Ferry(ticks, tuple(legs), weather, fuel)


def _beacon(level, b, rng):
    prior = Q(1, 4)
    accuracy = Q(2, 3) if level != 1 or not b else Q(4, 5)
    reports = (("A", "E"),)
    if level == 4:
        reports = (("A" if not b else "B", "E"), ("A", "E"))
    listens = [0, 1, 3, 0, 7][level - 1]
    cost = [0, 4 + 12 * b, 2 + 8 * b, 0, 1 + 7 * b][level - 1]
    drift = Q(1, 10) if level == 5 else Q(0)
    if rng:
        prior = Q(rng.randint(15, 85), 100)
        accuracy = Q(rng.randint(55, 90), 100)
        reports = (("A", rng.choice("EW")),)
        if level >= 3:
            extra = []
            for i in range(rng.randint(1, 4)):
                extra.append(
                    rng.choice(reports + tuple(extra))
                    if rng.randrange(3) == 0
                    else ("BCDE"[i], rng.choice("EW"))
                )
            reports += tuple(extra)
        if cost:
            cost = rng.randint(1, 12)
        if drift:
            drift = Q(rng.randint(1, 15), 100)
    return Beacon(prior, accuracy, reports, listens, cost, drift)


def _scout(level, b, rng):
    if level == 1:
        s = Scout(Q(3, 5), 10, 3 + 2 * b, budget=5)
    elif level == 2:
        s = Scout(Q(3, 5), 10, 2, free="RB"[b], budget=2)
    elif level == 3:
        s = Scout(Q(3, 5), 20, 1 + 5 * b, Q(3, 4), inspect=3, budget=10)
    elif level == 4:
        s = Scout(Q(7, 10), 30, 1 + 3 * b, Q(3, 4), scans=5, budget=20)
    else:
        s = Scout(Q(3, 5), 20, 2 + 3 * b, Q(4, 5), scans=2, remaining=3, budget=6)
    if not rng:
        return s
    fee = rng.randint(1, 8)
    return Scout(
        Q(rng.randint(20, 80), 100),
        rng.randint(8, 35),
        fee,
        Q(1) if level < 3 else Q(rng.randint(60, 95), 100),
        s.scans,
        rng.choice("RB") if s.free else "",
        rng.randint(2, 6) if s.inspect else 0,
        s.remaining,
        fee * (rng.randint(1, 4) if level == 5 else s.scans) + 6 * int(level == 3),
    )


def _towers(level, b, rng):
    count = [1, 1, 4, 6, 9][level - 1]
    if level == 1:
        power, rating, n = (Q(4, 5), Q(1), 2) if b else (Q(1), Q(4, 5), 2)
    else:
        power, rating, n = Q(9, 10), Q(9, 10), 1
    remote = Q(9, 10) if level == 1 else Q(7, 10)
    neighbor = "success" if level == 2 and not b else "failure" if level == 2 else ""
    charges = max(1, count // 2)
    if level >= 3:
        remote = Q(3 + b * 6, 10)
    if rng:
        power = Q(rng.randint(50, 100), 100)
        rating = Q(rng.randint(55, 99), 100)
        n = rng.choice((1, 2, 3)) if level > 1 else 2
        remote = Q(rng.randint(50, 95), 100)
        if level == 2:
            neighbor = rng.choice(("success", "failure"))
        if level > 2:
            charges = rng.randint(1, count - 1)
    grids = (
        (power,) if level < 5 else (power, Q(rng.randint(40, 90) if rng else 60, 100))
    )
    links = tuple((i % len(grids), n, rating) for i in range(count))
    later = tuple(
        Q(rng.randint(50, 95), 100) if rng else Q(3, 5) for _ in range(count - 1)
    )
    return Towers(grids, links, (remote, *later), charges, neighbor)


_BUILDERS = {
    "orchard": _orchard,
    "lantern": _lantern,
    "ferry": _ferry,
    "beacon": _beacon,
    "scout": _scout,
    "towers": _towers,
}


def scenario(game, difficulty=1, seed=0):
    if (
        game not in NAMES
        or type(difficulty) is not int
        or difficulty not in range(1, 6)
    ):
        raise ValueError("Expected a chance game and difficulty 1 to 5")
    if type(seed) is not int or seed < 0:
        raise ValueError("Expected a nonnegative integer scenario seed")
    rng = Random(f"chance-v1:{game}:{difficulty}:{seed}") if seed > 1 else None
    return _BUILDERS[game](difficulty, int(seed == 1), rng)
