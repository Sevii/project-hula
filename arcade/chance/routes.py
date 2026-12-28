"""Deadline management and failures with a common cause."""

from dataclasses import dataclass, replace

from .core import End, Q, State, binary, certain, posterior


@dataclass(frozen=True)
class Ferry(State):
    ticks: int
    # Bridge time, fast ferry time, slow ferry time, fast probability in sun.
    legs: tuple
    weather: bool = False
    fuel: int = 0
    index: int = 0
    fast: int = 0
    slow: int = 0

    def options(self):
        return {"B": "Bridge", "F": "Ferry"} | ({"X": "Express"} if self.fuel else {})

    def rules(self):
        text = "Score 1 if all crossings finish by the deadline, else 0. Each row is bridge / fast or slow ferry / fast chance."
        if self.weather:
            text += " Fixed sky, half sun. Chance shown for sun, reversed in storm."
        if self.fuel:
            text += " X takes 1 tick and 1 fuel."
        return text

    def summary(self):
        lines = [f"Ticks {self.ticks}  Crossings {len(self.legs)}  Fuel {self.fuel}"]
        if self.weather:
            lines.append(f"Ferry history  {self.fast} fast, {self.slow} slow")
        lines.extend(
            f"{'Now' if i == 0 else '+' + str(i)}  {b} / {f} or {s} / {p}"
            for i, (b, f, s, p) in enumerate(self.legs)
        )
        return "\n".join(lines)

    def branches(self, a):
        b, f, s, p = self.legs[0]

        def cross(cost):
            ticks = self.ticks - cost
            if ticks < 0 or (ticks == 0 and len(self.legs) > 1):
                return End(0, f"Crossing took {cost}. Too late.")
            if len(self.legs) == 1:
                return End(1, f"Crossing took {cost}. Arrived on time.")
            return replace(
                self,
                ticks=ticks,
                legs=self.legs[1:],
                fuel=self.fuel - int(a == "X"),
                index=self.index + 1,
                fast=self.fast + int(self.weather and a == "F" and cost == f),
                slow=self.slow + int(self.weather and a == "F" and cost == s),
            )

        if a != "F":
            return certain(cross(b if a == "B" else 1))
        if self.weather:
            sun = posterior(Q(1, 2), self.fast, self.slow, p)
            p = sun * p + (1 - sun) * (1 - p)
        return binary(p, cross(f), cross(s))

    def resolve(self, a, world, branches):
        if a != "F":
            return 0
        p = self.legs[0][3]
        if self.weather and not world.hit(Q(1, 2), "weather"):
            p = 1 - p
        return int(not world.hit(p, "ferry", self.index))


@dataclass(frozen=True)
class Towers(State):
    # Local attempts on one grid share its power. Remote events are independent.
    grids: tuple
    links: tuple
    remote: tuple
    charges: int
    neighbor: str = ""
    index: int = 0
    sent: int = 0
    evidence: tuple = ("", "")

    def options(self):
        return ({"R": "Remote"} if self.charges else {}) | {"P": "Local"}

    def rules(self):
        text = (
            "Maximize signals. One choice per site. R is independent and costs 1 charge. "
            "P needs power and a working transmitter. Grids are independent with fixed power status. "
            "Transmitters independent given power. Rows show grid, local count x chance each, then R chance."
        )
        if self.neighbor:
            text += " Neighbor used one transmitter on grid A with the same rating."
        return text

    def summary(self):
        lines = [f"Sent {self.sent}  Charges {self.charges}  Sites {len(self.links)}"]
        for i, p in enumerate(self.grids):
            evidence = self.evidence[i]
            lines.append(
                f"Grid {'AB'[i]} power {p}  P sent {evidence.count('+')} lost {evidence.count('-')}"
            )
        if self.neighbor:
            lines.append("Neighbor " + self.neighbor)
        lines.extend(
            f"{'Now' if i == 0 else '+' + str(i)}  {'AB'[grid]}  {n} x {p}  R {self.remote[i]}"
            for i, (grid, n, p) in enumerate(self.links)
        )
        return "\n".join(lines)

    def initial_power(self, grid):
        p = self.grids[grid]
        if grid == 0 and self.neighbor:
            if self.neighbor == "success":
                return Q(1)
            rating = self.links[0][2]
            return p * (1 - rating) / (1 - p * rating)
        return p

    def power(self, grid):
        p = self.initial_power(grid)
        if "+" in self.evidence[grid]:
            return Q(1)
        # Each local transmitter has the same rating on every site in this grid.
        _, n, rating = self.links[0]
        likelihood = (1 - rating) ** (n * len(self.evidence[grid]))
        return p * likelihood / (1 - p + p * likelihood)

    def branches(self, a):
        grid, n, p = self.links[0]
        chance = self.remote[0] if a == "R" else self.power(grid) * (1 - (1 - p) ** n)

        def attempt(ok):
            sent = self.sent + ok
            if len(self.links) == 1:
                return End(sent, "Signal sent." if ok else "Signal lost.")
            evidence = list(self.evidence)
            if a == "P":
                evidence[grid] += "+" if ok else "-"
            return replace(
                self,
                links=self.links[1:],
                remote=self.remote[1:],
                index=self.index + 1,
                charges=self.charges - int(a == "R"),
                sent=sent,
                evidence=tuple(evidence),
            )

        return binary(chance, attempt(1), attempt(0))

    def resolve(self, a, world, branches):
        if a == "R":
            return int(not world.hit(self.remote[0], "remote", self.index))
        grid, n, p = self.links[0]
        powered = world.hit(self.initial_power(grid), "grid", grid)
        return int(
            not (
                powered and any(world.hit(p, "local", self.index, i) for i in range(n))
            )
        )
