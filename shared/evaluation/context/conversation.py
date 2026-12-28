"""Generate complete legal histories, branching on the model's own proposal."""


def scenario(rng, number, edit):
    family = ("workshop", "stock", "delivery", "orders")[number % 4]
    n, k = rng.randint(6, 13), rng.randint(2, 6)
    p, r = 10 * rng.randint(15, 34), rng.randint(6, 18)
    reserve = rng.choice([80, 100])
    budget = p + (n + k) * r + 145 - rng.randint(5, 19)
    amount, miles, oid = (
        rng.randint(131, 380),
        rng.randint(40, 110),
        rng.randint(110, 890),
    )
    a, b = rng.sample(
        [
            "Ash",
            "Elm",
            "Oak",
            "Reed",
            "Pine",
            "Lake",
            "Hill",
            "Snow",
            "Maple",
            "Tide",
            "June",
            "Rose",
        ],
        2,
    )
    cancel = rng.randint(1, 3) + int(edit == "control")
    if edit == "change":
        reserve = 180 - reserve
    owner = a if reserve == 80 else b
    paths = []
    for choice, other in [(a, b), (b, a)]:
        if family == "workshop":
            turns = [
                (
                    (
                        f"We have {budget} dollars. Keep {reserve} untouched. {a} seats {n} for {p - 60}. "
                        f"{b} seats {n + k + 2} for {p}. Suggest either suitable room for {n} people."
                    ),
                    choice,
                ),
                (
                    "Hold that room. What does the booking cost in dollars?",
                    p - 60 if choice == a else p,
                ),
                (
                    f"{k} more signed up. Switch only if necessary. Reply KEEP or SWITCH.",
                    "KEEP" if choice == b else "SWITCH",
                ),
                (
                    f"Order lunch for everyone at {r} dollars each. How many lunches did we order?",
                    n + k,
                ),
                (
                    f"{cancel} cancelled. Keep the room and lunches. How many spare meals?",
                    cancel,
                ),
                (
                    "Can we spend another 45 dollars on a projector and preserve the original reserve? YES or NO.",
                    "YES" if budget - reserve - p - (n + k) * r >= 45 else "NO",
                ),
            ]
        elif family == "stock":
            turns = [
                (
                    f"{a} and {b} each have {amount} units. We must leave {reserve} units at each. Choose either depot to ship from.",
                    choice,
                ),
                (f"Ship {r} units from your choice. Name the untouched depot.", other),
                (
                    f"At the untouched depot put {cancel} units aside for repairs. How many are under repair?",
                    cancel,
                ),
                (
                    f"Return {k} units from the shipment to its origin. Which depot receives them?",
                    choice,
                ),
                (
                    "How many more units could the original shipping depot send while respecting its minimum?",
                    amount - r + k - reserve,
                ),
            ]
        elif family == "delivery":
            turns = [
                (
                    f"Routes {a} and {b} are {miles} and {miles + k} miles respectively. Fuel costs {reserve} cents per mile. Choose either route.",
                    choice,
                ),
                (
                    "Reserve it. How many miles is the outgoing leg?",
                    miles if choice == a else miles + k,
                ),
                (
                    f"Pack {n} crates, then unload {cancel} before leaving. How many remain?",
                    n - cancel,
                ),
                ("Return via the route you did not reserve. Name it.", other),
                (
                    "What is the round trip fuel cost in cents for both legs combined?",
                    (2 * miles + k) * reserve,
                ),
            ]
        else:
            turns = [
                (
                    (
                        f"Order {oid} belongs to {a} for {n} boxes. Order {oid + 1} belongs to {b} for {n + k} boxes. "
                        "Both await pickup. Cancel one. Ask WHICH if the request is ambiguous."
                    ),
                    "WHICH",
                ),
                (
                    f"I mean {owner}'s order. Cancel it and tell me its order number.",
                    oid if owner == a else oid + 1,
                ),
                (
                    f"Add {cancel} labels to the remaining order. How many labels were added?",
                    cancel,
                ),
                (
                    f"Pickup costs {r} dollars per box. Which customer is still due?",
                    a if owner == b else b,
                ),
                (
                    "How many dollars are due for that pickup? Labels are free.",
                    r * (n if owner == b else n + k),
                ),
            ]
        path = [[q, str(v)] for q, v in turns]
        path[0][0] = (
            "Answer each request with just one name, number or requested word. No units.\n"
            + path[0][0]
        )
        paths.append(path)
        if family == "orders":
            break
    return {"family": family, "paths": paths}
