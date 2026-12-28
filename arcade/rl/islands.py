"""Generate connected public maps. Weather and unexplored contents are drawn later."""

from random import Random

from ..expedition import Scenario

# Minimum and maximum deadline, maximum hidden sites, visible caches, fords.
TIERS = {
    1: (4, 6, 1, 2, 1),
    2: (6, 8, 1, 3, 1),
    3: (8, 12, 2, 4, 2),
    4: (12, 16, 3, 5, 3),
    5: (16, 16, 4, 6, 4),
}


def symmetries(rows):
    for _ in range(4):
        yield rows
        yield tuple(row[::-1] for row in rows)
        rows = tuple("".join(col) for col in zip(*rows[::-1], strict=True))


def family(rows):
    """Canonical geometry, ignoring tile types, orientation, values and clocks."""
    shape = tuple("".join(c if c in "H#" else "." for c in row) for row in rows)
    return "/".join(min(symmetries(shape)))


def generate(difficulty: int, seed: int) -> Scenario:
    """A fresh procedural island. Training uses audited manifests instead of raw seeds."""
    if difficulty not in TIERS:
        raise ValueError("Invalid difficulty")
    rng = Random(f"island-v1:{difficulty}:{seed}")
    low, high, sites, supplies, fords = TIERS[difficulty]
    ticks = rng.randint(low, high)
    n = difficulty + 2
    # Grow a single connected land mass. Retain both exits and a two-step path.
    tiles = {0: "H", 1: ".", n: ".", 2: "."}
    target = rng.randint(max(5, n * n // 2), n * n - 1)
    frontier = set()

    def extend(i):
        y, x = divmod(i, n)
        for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            j = ny * n + nx
            if 0 <= nx < n and 0 <= ny < n and j not in tiles:
                frontier.add(j)

    for i in tiles:
        extend(i)
    while len(tiles) < target:
        i = rng.choice(sorted(frontier))
        frontier.remove(i)
        tiles[i] = "."
        extend(i)

    # Mix explicit weather tradeoffs with islands where fords can be bypassed.
    # At least one visible cache is reachable and bankable in every world.
    if rng.randrange(2):
        tiles[1], tiles[2], tiles[n] = (
            "~",
            str(rng.randint(6, 9)),
            str(rng.randint(1, 6)),
        )
        fords -= 1
        supplies -= 2
    else:
        tiles[rng.choice([1, n])] = str(rng.randint(1, 6))
        supplies -= 1
    empty = [i for i in tiles if tiles[i] == "."]
    rng.shuffle(empty)
    unknown = [i for i in empty if i not in (1, n)]
    for i in unknown[: rng.randint(1, sites)]:
        tiles[i] = "?"
        empty.remove(i)
    for _ in range(min(fords, len(empty))):
        tiles[empty.pop()] = "~"
    for _ in range(min(supplies, len(empty))):
        tiles[empty.pop()] = str(rng.randint(1, 9))

    rows = tuple("".join(tiles.get(y * n + x, "#") for x in range(n)) for y in range(n))
    return Scenario(rng.choice(list(symmetries(rows))), ticks)


def distances(rows):
    """Shortest travel in the optimistic world with sun and open unknown sites."""
    n = len(rows)
    start = "".join(rows).index("H")
    queue = [start]
    distance = {start: 0}
    for i in queue:
        y, x = divmod(i, n)
        for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            j = ny * n + nx
            if (
                0 <= nx < n
                and 0 <= ny < n
                and rows[ny][nx] != "#"
                and j not in distance
            ):
                distance[j] = distance[i] + 1
                queue.append(j)
    return distance


def route_island(base: Scenario, rng: Random):
    """Repopulate a topology so no points are possible before 2*tier moves."""
    n = len(base.rows)
    tier = n - 2
    dist = distances(base.rows)
    candidates = [i for i, d in dist.items() if tier <= d <= base.ticks // 2]
    nearest = [i for i in candidates if dist[i] == tier]
    if len(candidates) < 2 or not nearest:
        return None
    tiles = ["#" if c == "#" else "H" if c == "H" else "." for c in "".join(base.rows)]
    # Protect one shortest route from all hazards. All other sites are free
    # to use hidden contents, fords or longer routes with better rewards.
    goal = rng.choice(nearest)
    path = {goal}
    i = goal
    while dist[i]:
        i = rng.choice(
            [
                j
                for j in (i - 1, i + 1, i - n, i + n)
                if dist.get(j) == dist[i] - 1 and (j // n == i // n or j % n == i % n)
            ]
        )
        path.add(i)
    tiles[goal] = str(rng.randint(1, 6))
    candidates.remove(goal)
    rng.shuffle(candidates)
    _, _, sites, supplies, fords = TIERS[tier]
    for _ in range(min(rng.randint(1, sites), max(1, len(candidates) - 1))):
        tiles[candidates.pop()] = "?"
    for _ in range(min(supplies - 1, len(candidates))):
        tiles[candidates.pop()] = str(rng.randint(4, 9))
    # Vary whether the weather affects the first step or a later crossing.
    available = [
        i
        for i in dist
        if i not in path and tiles[i] == "." and dist[i] < base.ticks // 2
    ]
    rng.shuffle(available)
    if rng.randrange(2):
        available.sort(key=dist.get)
    for i in available[:fords]:
        tiles[i] = "~"
    rows = tuple("".join(tiles[j : j + n]) for j in range(0, n * n, n))
    return Scenario(rows, base.ticks)


def check_route(island):
    """Certify the lower bound on every world and a dry return in the worst one."""
    tier = len(island.rows) - 2
    tiles = "".join(island.rows)
    dist = distances(island.rows)
    sites = [i for i, c in enumerate(tiles) if c.isdigit() or c == "?"]
    if (
        tier < 2
        or "?" not in tiles
        or "~" not in tiles
        or len(sites) < 2
        or any(i not in dist or not tier <= dist[i] <= island.ticks // 2 for i in sites)
    ):
        raise ValueError("Invalid route length or missing hazards")
    dry = distances(
        tuple(row.replace("~", "#").replace("?", "#") for row in island.rows)
    )
    if not any(tiles[i].isdigit() and dry.get(i) == tier for i in sites):
        raise ValueError("No guaranteed dry route")


def generate_route(difficulty: int, seed: int) -> Scenario:
    """A standalone practice scenario using the same distance constraints."""
    if difficulty not in (2, 3, 4, 5):
        raise ValueError("Long routes require Easy, Medium, Hard or Expert")
    rng = Random(f"route-v1:{difficulty}:{seed}")
    for _ in range(100):
        candidate = route_island(generate(difficulty, rng.getrandbits(64)), rng)
        if candidate is not None:
            check_route(candidate)
            return candidate
    raise ValueError("Could not generate a route for this seed")
