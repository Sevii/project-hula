"""Learning a persistent yield and deciding when to bank a haul."""

from dataclasses import dataclass, replace

from .core import End, Q, State, binary, certain, posterior

CERTAIN = Q(1)


@dataclass(frozen=True)
class Orchard(State):
    days: int
    safe: int = 5
    prize: int = 9
    rich: Q = CERTAIN
    travel: bool = False
    fruit: int = 0
    hits: int = 0
    misses: int = 0
    here: str = ""

    def options(self):
        if self.travel and self.here and self.days == 1:
            return {self.here: "Harvest here"}
        return {"F": "Familiar", "U": "Unknown"}

    def rules(self):
        text = f"Maximize fruit. Harvest once per day. F always gives {self.safe}. "
        if self.rich == 1:
            text += f"U always gives either 0 or {self.prize}, equally likely at the start. Its yield stays fixed."
        else:
            text += (
                f"U is rich or poor (half each, fixed). Each harvest independently gives {self.prize} fruit "
                f"with chance {self.rich} if rich or {1 - self.rich} if poor. Otherwise 0."
            )
        if self.travel:
            text += " Switching trees costs 1 extra day."
        return text

    def summary(self):
        return (
            f"Days {self.days}  Fruit {self.fruit}\nU hits {self.hits}  misses {self.misses}"
            + (f"  At {self.here or '-'}" if self.travel else "")
        )

    def branches(self, a):
        days = self.days - 1 - int(self.travel and self.here != "" and self.here != a)

        def take(amount):
            total = self.fruit + amount
            if not days:
                return End(total, f"Last harvest +{amount}.")
            return replace(
                self,
                days=days,
                fruit=total,
                here=a if self.travel else "",
                hits=self.hits + int(a == "U" and amount > 0),
                misses=self.misses + int(a == "U" and amount == 0),
            )

        if a == "F":
            return certain(take(self.safe))
        p = posterior(Q(1, 2), self.hits, self.misses, self.rich)
        return binary(
            p * self.rich + (1 - p) * (1 - self.rich), take(self.prize), take(0)
        )

    def resolve(self, a, world, branches):
        if a == "F":
            return 0
        rich = world.hit(Q(1, 2), "tree")
        return int(
            not world.hit(
                self.rich if rich else 1 - self.rich, "harvest", self.hits + self.misses
            )
        )


@dataclass(frozen=True)
class Lantern(State):
    turns: int
    haul: int
    # Each bag is (lights, smoke, keys, crystals per light).
    bags: tuple
    vault: int = 0
    shield: bool = False
    key: bool = False
    draws: tuple = (0, 0)

    def options(self):
        opts = {"B": "Bank"}
        for name, bag in zip("DE", self.bags):
            if sum(bag[:3]):
                opts[name] = f"Draw {name}"
        if self.key:
            opts["V"] = "Open vault"
        return opts

    def rules(self):
        text = "Max crystals. Bank now or draw without replacement. Smoke loses all. Auto-bank at 0 turns."
        if self.vault:
            text += f" Key unlocks V (+{self.vault} and bank on a later turn)."
        if self.shield:
            text += " Shield cancels one smoke."
        return text

    def summary(self):
        lines = [f"Turns {self.turns}  Haul {self.haul}"]
        if self.vault:
            lines[0] += f"  Key {int(self.key)}  Shield {int(self.shield)}"
        for name, (light, smoke, keys, gain) in zip("DE", self.bags):
            lines.append(
                f"{name}  {light} light (+{gain}), {smoke} smoke"
                + (f", {keys} key" if self.vault else "")
            )
        return "\n".join(lines)

    def branches(self, a):
        if a in "BV":
            return certain(
                End(
                    self.haul + (self.vault if a == "V" else 0),
                    "Vault opened." if a == "V" else "Banked.",
                )
            )
        i = "DE".index(a)
        bag = self.bags[i]

        def draw(k):
            if k == 1 and not self.shield:
                return End(0, "Smoke took the haul.")
            haul = self.haul + (bag[3] if k == 0 else 0)
            if self.turns == 1:
                return End(
                    haul,
                    ("Light.", "Shield used.", "Key found too late.")[k]
                    + " Auto-banked.",
                )
            bags = list(self.bags)
            bags[i] = tuple(v - int(j == k) for j, v in enumerate(bag))
            draws = list(self.draws)
            draws[i] += 1
            return replace(
                self,
                turns=self.turns - 1,
                haul=haul,
                bags=tuple(bags),
                draws=tuple(draws),
                key=self.key or k == 2,
                shield=self.shield and k != 1,
            )

        return tuple(
            (Q(count, sum(bag[:3])), draw(k))
            for k, count in enumerate(bag[:3])
            if count
        )

    def resolve(self, a, world, branches):
        if a in "BV":
            return 0
        i = "DE".index(a)
        total = sum(self.bags[i][:3])
        pick = world.rng("bag", a, self.draws[i]).randrange(total)
        for j, (p, _) in enumerate(branches):
            pick -= int(p * total)
            if pick < 0:
                return j
        raise RuntimeError("Invalid bag")
