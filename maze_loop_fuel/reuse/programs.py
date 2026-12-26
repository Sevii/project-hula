"""Short Lua helper tasks. Python defines the contract and pinned Lua runs the examples."""

from dataclasses import dataclass
from itertools import permutations
from random import Random

from scripts.loop_fuel.lua import run_batch
from scripts.loop_fuel.schema import check, fingerprint
from shared.evaluation.maze import DIRECTIONS

from ..observations import COMPASS
from . import SEED

HEADER = "local function scan(h)\n"
SCHEMA = (
    "-- h is the nonempty history, oldest first. Rows are {x-gx,y-gy,N,E,S,W}.\n"
    "-- N,E,S,W are open distances. N decreases y, E increases x. Last row is current.\n"
)
OPS = {
    "count": "Count rows",
    "first": "Return the first 1-based row index",
    "last": "Return the last 1-based row index",
}


def inputs(case):
    gx, gy = case.board.goal
    return [
        [t["position"][0] - gx, t["position"][1] - gy, *(t["view"][d] for d in COMPASS)]
        for t in case.history
    ]


def literal(h):
    return "{" + ",".join("{" + ",".join(map(str, row)) + "}" for row in h) + "}"


@dataclass(frozen=True)
class Helper:
    op: str
    family: str
    a: str
    b: str

    @property
    def name(self):
        return f"{self.op}_{self.family}_{self.a}{self.b}"

    def matches(self, row, now):
        if self.family == "neighbor":
            dx, dy = DIRECTIONS[self.a]
            return row[:2] == [now[0] + dx, now[1] + dy]
        n = row[2 + COMPASS.index(self.a)]
        if self.family == "clear":
            return n >= int(self.b)
        m = row[2 + COMPASS.index(self.b)]
        if self.family == "longer":
            return n > m
        if self.family == "turn":
            return n > 0 and m == 0
        raise ValueError(self.family)

    def expected(self, h):
        hits = [i for i, row in enumerate(h, 1) if self.matches(row, h[-1])]
        if not hits:
            return 0
        return {"count": len(hits), "first": hits[0], "last": hits[-1]}[self.op]

    def condition(self):
        x = "r[" + str(3 + COMPASS.index(self.a)) + "]"
        if self.family == "neighbor":
            dx, dy = DIRECTIONS[self.a]
            return (
                f"one cell {self.a} of the current cell",
                f"r[1] == h[#h][1] {dx:+d} and r[2] == h[#h][2] {dy:+d}",
            )
        if self.family == "clear":
            return f"{self.a} >= {self.b}", f"{x} >= {self.b}"
        y = "r[" + str(3 + COMPASS.index(self.b)) + "]"
        if self.family == "longer":
            return f"{self.a} > {self.b}", f"{x} > {y}"
        return f"{self.a} > 0 and {self.b} == 0", f"{x} > 0 and {y} == 0"

    def body(self, broken=False):
        _, test = self.condition()
        if broken:
            # Plausible executable errors. The test generator must find a witness.
            if self.family == "clear":
                # Off-by-one thresholds can exactly implement a held-out predicate.
                test = test.replace(">=", "<=")
            elif self.family == "longer":
                test = test.replace(" > ", " >= ")
            elif self.family == "turn":
                test = test.replace(" and ", " or ")
            else:
                # A sign flip could reveal the opposite direction's reference code.
                test = test.replace("+1", "+2").replace("-1", "-2")
        update = {"count": "n = n + 1", "last": "n = i", "first": "return i"}[self.op]
        return (
            "  local n = 0\n  for i, r in ipairs(h) do\n"
            f"    if {test} then {update} end\n  end\n  return n\nend"
        )

    def prompt(self, repair):
        condition, _ = self.condition()
        desc = f"-- {OPS[self.op]} where {condition}. Return 0 if none.\n"
        bug = (
            "-- Fix the faulty implementation below.\n"
            + HEADER
            + self.body(True)
            + "\n-- Corrected implementation\n"
            if repair
            else ""
        )
        return SCHEMA + desc + bug + HEADER

    def execution(self, h):
        code = HEADER + self.body() + "\nreturn scan(" + literal(h) + ")"
        return "-- Lua 5.4. Predict the returned integer.\n" + code + "\n-- Output:"


RULES = {
    "first": "Return the first open direction.",
    "longest": "Return the open direction with greatest distance. Break ties in order.",
    "fresh": "Prefer the first open direction to an unvisited neighbor. Otherwise take the first open direction.",
    "visible": "Go straight toward the goal if visible from here. Otherwise take the first open direction.",
}


@dataclass(frozen=True)
class Picker:
    mode: str
    order: str

    @property
    def name(self):
        return f"pick_{self.mode}_{self.order}"

    def expected(self, h):
        x, y, *dist = h[-1]
        view = dict(zip(COMPASS, dist, strict=True))
        choices = [d for d in self.order if view[d]]
        if self.mode == "longest":
            return max(choices, key=view.get)
        seen = {(r[0], r[1]) for r in h}
        for d in choices:
            dx, dy = DIRECTIONS[d]
            if self.mode == "fresh" and (x + dx, y + dy) not in seen:
                return d
            if self.mode == "visible" and any(
                (x + k * dx, y + k * dy) == (0, 0) for k in range(1, view[d] + 1)
            ):
                return d
        return choices[0]

    def body(self, broken=False):
        entries = []
        for d in self.order:
            dx, dy = DIRECTIONS[d]
            # Mutant looks up the opposite wall for each direction.
            index = 3 + (COMPASS.index(d) + (2 if broken else 0)) % 4
            entries.append(f'{{"{d}",{index},{dx},{dy}}}')
        logic = {
            "first": "      return v[1]",
            "longest": "      if n > best then pick, best = v[1], n end",
            "fresh": """      local seen = false
      for _, r in ipairs(h) do
        if r[1] == p[1]+v[3] and r[2] == p[2]+v[4] then seen = true end
      end
      if not seen then return v[1] end""",
            "visible": """      for k = 1, n do
        if p[1]+k*v[3] == 0 and p[2]+k*v[4] == 0 then return v[1] end
      end""",
        }
        return (
            "  local p, pick, best = h[#h], nil, 0\n  local dirs = {"
            + ",".join(entries)
            + "}\n"
            "  for _, v in ipairs(dirs) do\n    local n = p[v[2]]\n    if n > 0 then\n"
            "      pick = pick or v[1]\n"
            + logic[self.mode]
            + "\n    end\n  end\n  return pick\nend"
        )

    def prompt(self, repair):
        desc = f"-- {RULES[self.mode]} Order {self.order}. Return one letter.\n"
        bug = (
            "-- Fix the faulty implementation below.\n"
            + HEADER
            + self.body(True)
            + "\n-- Corrected implementation\n"
            if repair
            else ""
        )
        return SCHEMA + desc + bug + HEADER


def pickers(training):
    orders = list(permutations(COMPASS))
    Random(SEED).shuffle(orders)
    return [
        Picker(mode, "".join(o))
        for o in (orders[:18] if training else orders[18:])
        for mode in RULES
    ]


def bank(training):
    # Hold out predicates, including every reduction over the same predicate.
    families = {
        "neighbor": [(d, "") for d in COMPASS],
        "clear": [(d, str(k)) for d in COMPASS for k in (1, 2, 3)],
        "turn": list(permutations(COMPASS, 2)),
        "longer": list(permutations(COMPASS, 2)),
    }
    specs = []
    for name, values in families.items():
        Random(f"{SEED}-{name}").shuffle(values)
        for i, (a, b) in enumerate(values):
            if (i % 4 != 0) == training:
                specs.extend(Helper(op, name, a, b) for op in OPS)
    return specs


def verify_lua(jobs):
    """Batch ONLY deterministic generator programs. Never use this worker for submissions."""
    for i in range(0, len(jobs), 256):
        batch = jobs[i : i + 256]
        got = run_batch(
            [{"family": "maze", "code": code, "capture": True} for code, _ in batch]
        )
        for value, (_, expected) in zip(got, batch, strict=True):
            check(
                value == str(expected), f"Lua/Python disagreement {value} vs {expected}"
            )


def fixtures(specs, cases, assigned):
    """Attach actual maze histories. Require both matching and nonmatching cases."""
    suites = {}
    jobs = []
    for spec in specs:
        rng = Random(fingerprint([SEED, spec.name]))
        tests = set(assigned[spec.name])
        pool = list(cases)
        rng.shuffle(pool)
        # Add examples with different outputs, including rare positive predicates.
        pool.sort(key=lambda k: len(cases[k]))
        extra = {}
        for key in pool:
            n = spec.expected(cases[key])
            extra.setdefault(n, key)
            if len(extra) >= 6:
                break
        tests.update(extra.values())
        for key in pool:
            if len(tests) >= 20:
                break
            tests.add(key)
        fixtures = []
        for key in sorted(tests):
            h = cases[key]
            expected = spec.expected(h)
            args = literal(h)
            jobs.append(
                (HEADER + spec.body() + "\nreturn scan(" + args + ")", expected)
            )
            fixtures.append({"source": key, "h": h, "expected": expected})
        check(len({f["expected"] for f in fixtures}) >= 2, "constant helper suite")
        suites[spec.name] = fixtures
    verify_lua(jobs)
    return suites


def verify_bugs(specs, suites):
    bad = []
    for spec in specs:
        for f in suites[spec.name]:
            code = HEADER + spec.body(True) + "\nreturn scan(" + literal(f["h"]) + ")"
            bad.append((spec.name, code, f["expected"]))
    witnesses = {}
    for i in range(0, len(bad), 256):
        group = bad[i : i + 256]
        got = run_batch(
            [{"family": "maze", "code": code, "capture": True} for _, code, _ in group]
        )
        for (name, _, expected), actual in zip(group, got, strict=True):
            if actual != str(expected):
                witnesses[name] = witnesses.get(name, 0) + 1
    check(
        len(witnesses) == len(specs), f"undetected bugs: {set(suites) - set(witnesses)}"
    )
    return witnesses
