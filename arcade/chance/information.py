"""Condition hidden facts on public reports before sampling a private world."""

from dataclasses import dataclass, replace

from .core import End, Q, State, binary, posterior

NO_DRIFT = Q(0)
PERFECT = Q(1)


@dataclass(frozen=True)
class Beacon(State):
    east: Q
    accuracy: Q
    reports: tuple
    listens: int = 0
    cost: int = 0
    drift: Q = NO_DRIFT
    heard: str = ""

    def options(self):
        return {"W": "West", "E": "East"} | ({"L": "Listen"} if self.listens else {})

    def rules(self):
        text = (
            f"Find the boat. Prior east {self.east}. Each distinct sensor is correct {self.accuracy} on either side. "
            "Same ID means a repeat. Independent sensors given location."
        )
        if self.cost:
            text += f" Rescue pays 100 if correct, 0 if wrong. Each L costs {self.cost} even if wrong and gives a fresh reading."
            if self.drift:
                text += (
                    f" Before each L the boat switches sides with chance {self.drift}."
                )
        else:
            text += " Correct rescue scores 1, miss 0."
        return text

    def summary(self):
        return (
            "Reports  "
            + " ".join(f"{name}={side}" for name, side in self.reports)
            + (
                f"\nFresh readings {self.heard or '-'}  L left {self.listens}  Paid {self.cost * len(self.heard)}"
                if self.cost
                else ""
            )
        )

    def initial(self):
        messages = list(dict(self.reports).values())
        return posterior(
            self.east, messages.count("E"), messages.count("W"), self.accuracy
        )

    def predict(self, p):
        return p * (1 - self.drift) + (1 - p) * self.drift

    def belief(self):
        p = self.initial()
        for report in self.heard:
            p = posterior(
                self.predict(p), int(report == "E"), int(report == "W"), self.accuracy
            )
        return p

    def branches(self, a):
        p = self.belief()
        if a == "L":
            p = self.predict(p)
            chance = p * self.accuracy + (1 - p) * (1 - self.accuracy)

            def hear(side):
                return replace(self, heard=self.heard + side, listens=self.listens - 1)

            return binary(chance, hear("E"), hear("W"))
        fee = len(self.heard) * self.cost

        def rescue(side):
            return End(
                (100 if self.cost else 1) * int(a == side) - fee,
                f"Boat was {'east' if side == 'E' else 'west'}.",
            )

        return binary(p, rescue("E"), rescue("W"))

    def resolve(self, a, world, branches):
        east = world.hit(self.initial(), "boat")
        for i in range(len(self.heard) + int(a == "L")):
            east ^= world.hit(self.drift, "drift", i)
        if a == "L":
            east ^= not world.hit(self.accuracy, "beacon", len(self.heard))
        return int(not east)


@dataclass(frozen=True)
class Scout(State):
    red: Q
    prize: int
    fee: int
    accuracy: Q = PERFECT
    scans: int = 1
    free: str = ""
    inspect: int = 0
    remaining: int = 1
    budget: int = 100
    index: int = 0
    earnings: int = 0
    readings: str = ""
    known: str = ""

    def options(self):
        opts = {"R": "Red", "B": "Blue"}
        if not self.known:
            if len(self.readings) < self.scans and self.budget >= self.fee:
                opts["S"] = "Scout"
            if self.readings and self.inspect and self.budget >= self.inspect:
                opts["I"] = "Inspect"
        return opts

    def rules(self):
        text = (
            f"Maximize points after fees. Prize {self.prize} in red with chance {self.red}, otherwise blue. "
            f"Pick one color. S costs {self.fee}"
        )
        if self.accuracy == 1:
            text += " and reveals the prize color."
        else:
            text += (
                f" for a report correct {self.accuracy} of the time on either color."
            )
        if self.free:
            text += " Free clue is correct 4/5."
        if self.inspect:
            text += f" After S, I costs {self.inspect} to reveal the truth."
        if self.scans > 1 or self.free:
            text += " Reports independent given prize."
        if self.remaining > 1 or self.index:
            text += " Independent rounds share one fee budget."
        return text

    def summary(self):
        return (
            f"Rounds {self.remaining}  Points {self.earnings}  Fee budget {self.budget}\n"
            f"Free {self.free or '-'}  Reports {self.readings or '-'}  S left {self.scans - len(self.readings)}  Revealed {self.known or '-'}"
        )

    def initial(self):
        return posterior(
            self.red, int(self.free == "R"), int(self.free == "B"), Q(4, 5)
        )

    def belief(self):
        if self.known:
            return Q(self.known == "R")
        return posterior(
            self.initial(),
            self.readings.count("R"),
            self.readings.count("B"),
            self.accuracy,
        )

    def branches(self, a):
        p = self.belief()
        if a in "SI":
            fee = self.fee if a == "S" else self.inspect
            accuracy = self.accuracy if a == "S" else Q(1)

            def hear(side):
                return replace(
                    self,
                    readings=self.readings + (side if a == "S" else ""),
                    known=side if accuracy == 1 else "",
                    budget=self.budget - fee,
                    earnings=self.earnings - fee,
                )

            return binary(p * accuracy + (1 - p) * (1 - accuracy), hear("R"), hear("B"))

        def pick(side):
            points = self.earnings + self.prize * int(side == a)
            if self.remaining == 1:
                return End(points, f"Prize was {'red' if side == 'R' else 'blue'}.")
            return replace(
                self,
                remaining=self.remaining - 1,
                earnings=points,
                index=self.index + 1,
                readings="",
                known="",
                free="",
            )

        return binary(p, pick("R"), pick("B"))

    def resolve(self, a, world, branches):
        red = world.hit(self.initial(), "chest", self.index)
        if a == "S":
            red ^= not world.hit(self.accuracy, "scout", self.index, len(self.readings))
        return int(not red)
