"""Grow paired spanning trees around a shared history, before making any labels."""

import json
from functools import cache
from itertools import pairwise
from math import isqrt

from scripts.loop_fuel.schema import check, fingerprint
from shared.evaluation.maze import Maze, generate, move, suite

from . import ROOT
from .observations import COMPASS, direction


@cache
def cells(n):
    return tuple((x, y) for y in range(n) for x in range(n))


def pack(board, moves):
    n = board.size
    tiles = "".join(
        format(
            sum(1 << i for i, d in enumerate(COMPASS) if move(p, d) in board.edges[p]),
            "x",
        )
        for p in cells(n)
    )
    return [tiles, cells(n).index(board.start), cells(n).index(board.goal), moves]


def unpack(data):
    tiles, start, goal, moves = data
    n = isqrt(len(tiles))
    check(n * n == len(tiles) and 2 <= n <= 9, "invalid grid")
    check(0 <= start < n * n and 0 <= goal < n * n, "bad endpoints")
    edges = {
        p: {move(p, d) for i, d in enumerate(COMPASS) if int(t, 16) & (1 << i)}
        for p, t in zip(cells(n), tiles, strict=True)
    }
    board = Maze(n, 0, 0, cells(n)[start], cells(n)[goal], edges)
    check(
        all(p in edges.get(q, ()) for p in edges for q in edges[p]),
        "asymmetric passage",
    )
    check(sum(map(len, edges.values())) == 2 * (n * n - 1), "edge count")
    check(len(board.distances_to_goal()) == n * n, "disconnected")
    return board, moves


@cache
def transforms(n):
    # Transform both cell positions and direction bits under all D4 symmetries.
    maps = []
    for mirror in (False, True):
        for r in range(4):
            permutation = []
            for x, y in cells(n):
                if mirror:
                    x = n - 1 - x
                for _ in range(r):
                    x, y = n - 1 - y, x
                permutation.append(y * n + x)
            dirs = [(r + (-i if mirror else i)) % 4 for i in range(4)]
            table = [
                sum(1 << dirs[i] for i in range(4) if t & (1 << i)) for t in range(16)
            ]
            maps.append((permutation, table))
    return maps


def layout_id(tiles):
    """Ignore start, goal and orientation."""
    bits = [int(x, 16) for x in tiles]
    variants = []
    for perm, table in transforms(isqrt(len(bits))):
        out = bytearray(len(bits))
        for i, j in enumerate(perm):
            out[j] = table[bits[i]]
        variants.append(out.hex())
    return fingerprint(min(variants))


def reserved():
    # The simulator is checked in, unlike the original ignored demo JSONL.
    src = (ROOT / "docs/maze_simulator/boards.js").read_text()
    boards = json.loads(src.split("const boards = ")[1].strip().removesuffix(";"))
    check(
        len(boards) == 44 and boards[:20] == [pack(b, "") for b in suite()],
        "frozen boards changed",
    )
    return {layout_id(b[0]) for b in boards}, boards[20:]


class Retry(Exception):
    """A random scaffold could not be embedded without extra exits."""


def pick(rng, options):
    if not options:
        raise Retry
    return rng.choice(options)


def out_and_back(path):
    return path[1:] + path[-2::-1]


def actions(path):
    return "".join(direction(p, q) for p, q in pairwise(path))


def local(rng, kind):
    b = generate(rng.randint(5, 9), rng.getrandbits(48), 0)
    if kind == "visible":
        p = pick(rng, [p for p in b.edges if len(b.edges[p]) > 1])
        exits = rng.sample([d for d, k in b.view(p).items() if k], 2)
        goals = []
        for d in exits:
            q = p
            for _ in range(rng.randint(1, b.view(p)[d])):
                q = move(q, d)
            goals.append(q)
        return [pack(Maze(b.size, 0, 0, p, g, b.edges), "") for g in goals]
    leaves = [p for p in b.edges if len(b.edges[p]) == 1]
    p = pick(rng, leaves)
    q = pick(
        rng,
        [
            q
            for q in leaves
            if direction(q, next(iter(b.edges[q])))
            != direction(p, next(iter(b.edges[p])))
        ],
    )
    goal = pick(
        rng, [g for g in b.edges if all(g[0] != t[0] and g[1] != t[1] for t in (p, q))]
    )
    return [pack(Maze(b.size, 0, 0, t, goal, b.edges), "") for t in (p, q)]


class Scaffold:
    def __init__(self, rng):
        self.rng = rng
        self.n = n = rng.randint(6, 9)
        self.center = rng.randint(1, n - 2), rng.randint(1, n - 2)
        self.edges = {self.center: set()}

    def free(self, p):
        result = []
        for d in COMPASS:
            x, y = move(p, d)
            if 0 <= x < self.n and 0 <= y < self.n and (x, y) not in self.edges:
                result.append((x, y))
        return result

    def grow(self, p, length, first=None, axes=None):
        path = [p]
        for i in range(length):
            options = self.free(p)
            if not i and first:
                options = [q for q in options if q == move(p, first)]
            if axes:
                options = [q for q in options if int(q[0] != p[0]) == axes[i]]
            q = pick(self.rng, options)
            self.edges[p].add(q)
            self.edges[q] = {p}
            path.append(q)
            p = q
        return path

    def complete(self, ports, histories):
        # The unseen part is a single tree with just one connection to the
        # scaffold. Switch that connection between the twins.
        rest = [p for p in cells(self.n) if p not in self.edges]
        stack = [pick(self.rng, rest)]
        self.edges[stack[0]] = set()
        while stack:
            p = stack[-1]
            options = self.free(p)
            if options:
                stack.extend(self.grow(p, 1)[1:])
            else:
                stack.pop()
        if len(self.edges) < self.n**2:
            raise Retry
        result = []
        goal = self.rng.choice(rest)
        for (p, q), path in zip(ports, histories, strict=True):
            self.edges[p].add(q)
            self.edges[q].add(p)
            b = Maze(self.n, 0, 0, path[0], goal, self.edges)
            for pos in set(path):
                for d, dist in b.view(pos).items():
                    ray = pos
                    for _ in range(dist):
                        ray = move(ray, d)
                        if ray == goal:
                            raise Retry
            result.append(pack(b, actions(path)))
            self.edges[p].remove(q)
            self.edges[q].remove(p)
        return result

    def memory(self, delay, control=False):
        c, rng = self.center, self.rng
        a, b, entrance, common = rng.sample(COMPASS, 4)
        # Match direction counts, including when candidate arms are perpendicular.
        ax, bx = int(a in "EW"), int(b in "EW")
        first = self.grow(c, 2 if ax != bx else rng.randint(1, 2), a, [ax, 1 - ax])
        second = self.grow(c, len(first) - 1, b, [bx, 1 - bx])
        shared = out_and_back(self.grow(c, delay // 2, common))
        stem = self.grow(c, rng.randint(1, 4), entrance)[::-1]
        noise = []
        if control or rng.random() < 0.45:
            # Earlier excursions at a different junction are irrelevant.
            for _ in range(2 if control else 1):
                noise.append(out_and_back(self.grow(stem[0], 1)))
        ports, histories = [], []
        for i, (spent, fresh) in enumerate(((first, second), (second, first))):
            if control and i:
                ports.append(ports[0])
                spent = first
                noise.reverse()
            else:
                p = fresh[-1]
                # Do not reveal the connection by extending a ray from the center.
                q = pick(
                    rng,
                    [
                        q
                        for q in self.free(p)
                        if len(fresh) > 2 or direction(p, q) != direction(c, p)
                    ],
                )
                ports.append((p, q))
            histories.append(
                stem[:1]
                + [q for trip in noise for q in trip]
                + stem[1:]
                + out_and_back(spent)
                + shared
            )
        return self.complete(ports, histories)

    def chain(self, depth, nested):
        c, rng = self.center, self.rng
        # At a fixed path length, vary how many visited edges separate us
        # from the only frontier. Both adjacent cells have already been visited.
        arms = [self.grow(c, 5 if nested else 4) for _ in range(2)]
        path = [c]
        fork = rng.randrange(2)
        for i, arm in enumerate(arms):
            trip = out_and_back(arm)
            if nested and i == fork:
                trip[4:4] = out_and_back(self.grow(arm[4], 1))
            path.extend(trip)
        ports = []
        for arm in arms:
            p = arm[depth]
            incoming = direction(arm[depth - 1], p)
            ports.append(
                (p, pick(rng, [q for q in self.free(p) if direction(p, q) != incoming]))
            )
        return self.complete(ports, [path, path])


def candidate(rng, kind, depth):
    if kind in ("forced", "visible"):
        return local(rng, kind)
    scaffold = Scaffold(rng)
    if kind in ("memory", "control"):
        return scaffold.memory(depth, kind == "control")
    return scaffold.chain(depth, kind == "nested")
