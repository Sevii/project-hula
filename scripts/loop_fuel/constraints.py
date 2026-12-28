"""Primitive C: `order_constraints` — 3-5 entity total-order deduction across 8 domains."""

from __future__ import annotations

import itertools
import re

from .schema import check, record

CONSTRAINTS = "order_constraints"
TRIGGER = "\nAnswer:"

ENTITIES = (
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "M", "N", "P", "R", "S", "T",
)

# (domain_id, clue_lt_template, rank_labels_for_3_to_5)
DOMAINS = (
    ("shelf", "{x} is to the left of {y}", ("leftmost", "second from the left", "third from the left", "fourth from the left", "rightmost")),
    ("race", "{x} finished ahead of {y}", ("first", "second", "third", "fourth", "last")),
    ("age", "{x} is younger than {y}", ("youngest", "second youngest", "third youngest", "fourth youngest", "oldest")),
    ("height", "{x} is shorter than {y}", ("shortest", "second shortest", "third shortest", "fourth shortest", "tallest")),
    ("price", "{x} is cheaper than {y}", ("cheapest", "second cheapest", "third cheapest", "fourth cheapest", "most expensive")),
    ("weight", "{x} is lighter than {y}", ("lightest", "second lightest", "third lightest", "fourth lightest", "heaviest")),
    ("score", "{x} scored lower than {y}", ("lowest", "second lowest", "third lowest", "fourth lowest", "highest")),
    ("arrival", "{x} arrived before {y}", ("earliest", "second earliest", "third earliest", "fourth earliest", "latest")),
)

TEMPLATES = tuple(f"{d[0]}_{fmt}" for d in DOMAINS for fmt in ("mc", "direct"))


def _rank_phrase(domain_idx: int, n: int, rank: int) -> str:
    labels = DOMAINS[domain_idx][2]
    if rank == n - 1:
        return labels[-1]
    return labels[rank]


def constraint_prompts(rng, template_id, paired):
    """Generate a uniquely solvable 3-5 entity total-order puzzle (MC or direct)."""
    dom_name, fmt = template_id.rsplit("_", 1)
    d_idx = next(i for i, d in enumerate(DOMAINS) if d[0] == dom_name)
    clue_t = DOMAINS[d_idx][1]
    n = rng.randint(3, 5)
    ents = rng.sample(ENTITIES, n)
    # True total order: ents[0] < ents[1] < ... < ents[n-1]
    # Adjacent pairs guarantee a unique total order; add 0-1 redundant clue and shuffle!
    clues = [(ents[i], ents[i + 1]) for i in range(n - 1)]
    if n >= 4 and rng.random() < 0.5:
        i = rng.randrange(n - 2)
        clues.append((ents[i], ents[i + 2]))
    rng.shuffle(clues)

    rank = rng.randrange(n)
    options = list(ents)
    rng.shuffle(options)

    def _render(cl, q_rank):
        sent = ". ".join(clue_t.format(x=x, y=y) for x, y in cl) + "."
        phrase = _rank_phrase(d_idx, n, q_rank)
        if fmt == "mc":
            opt_lines = " ".join(f"({chr(65 + idx)}) {e}" for idx, e in enumerate(options))
            return f"{sent}\nWhich is {phrase}? {opt_lines}{TRIGGER}"
        return f"{sent}\nWhich is {phrase}?{TRIGGER}"

    p_a = _render(clues, rank)
    if not paired:
        return [p_a]
    # Pick an alternate rank whose phrase has matching word count (<= 1 diff) so twins stay token-aligned
    wc_a = len(_rank_phrase(d_idx, n, rank).split())
    same_wc = [r for r in range(n) if r != rank and len(_rank_phrase(d_idx, n, r).split()) == wc_a]
    close_wc = [r for r in range(n) if r != rank and abs(len(_rank_phrase(d_idx, n, r).split()) - wc_a) <= 1]
    alt_rank = rng.choice(same_wc or close_wc or [(rank + 1) % n])
    p_b = _render(clues, alt_rank)
    return [p_a, p_b]


def solve_constraints(prompt: str):
    """Parse constraints, solve all consistent total orders, assert uniqueness, emit trace."""
    check(prompt.endswith(TRIGGER), "invalid constraint trigger")
    body = prompt.removesuffix(TRIGGER)
    sent_line, q_line = body.split("\n", 1)
    clauses = [c.strip() for c in sent_line.rstrip(".").split(". ") if c.strip()]

    d_idx = None
    pairs: list[tuple[str, str]] = []
    for i, (_, clue_t, _) in enumerate(DOMAINS):
        pat = re.compile(clue_t.format(x=r"(?P<x>[A-Z])", y=r"(?P<y>[A-Z])"))
        if all(pat.fullmatch(c) for c in clauses):
            d_idx = i
            pairs = [(m["x"], m["y"]) for c in clauses if (m := pat.fullmatch(c))]
            break
    check(d_idx is not None and pairs, "unrecognized constraint domain")

    nodes = sorted({x for pair in pairs for x in pair})
    n = len(nodes)
    check(3 <= n <= 5, "expected 3..5 entities")

    # Brute-force CSP over n! <= 120 permutations to prove unique total order!
    valid_orders = [
        perm
        for perm in itertools.permutations(nodes)
        if all(perm.index(x) < perm.index(y) for x, y in pairs)
    ]
    check(len(valid_orders) == 1, "constraints do not define a unique total order")
    order = valid_orders[0]

    # Parse query line (direct or MC)
    qm = re.match(r"Which is ([^?]+)\?(?: (.*))?$", q_line)
    check(qm is not None, "invalid constraint query")
    phrase = qm[1].strip()
    rank = next((r for r in range(n) if _rank_phrase(d_idx, n, r) == phrase), None)
    check(rank is not None, f"unknown rank phrase: {phrase!r}")
    winner = order[rank]

    opt_str = (qm[2] or "").strip()
    if opt_str:
        fmt = "mc"
        opts = re.findall(r"\(([A-E])\) ([A-Z])", opt_str)
        check(len(opts) == n, "incomplete MC options")
        letter = next((ltr for ltr, ent in opts if ent == winner), None)
        check(letter is not None, "winner missing from MC options")
        answer = f" ({letter})"
    else:
        fmt = "direct"
        answer = f" {winner}"

    # Compact trace: adjacent chain steps + winner
    trace = [f"{order[i]}<{order[i + 1]}" for i in range(n - 1)] + [f"#{rank + 1}={winner}"]
    return record(CONSTRAINTS, n - 1, f"{DOMAINS[d_idx][0]}_{fmt}", prompt, trace, answer), (
        d_idx,
        fmt,
        pairs,
        rank,
    )


def verify_constraint_edit(left, right):
    check(left[0] == right[0] and left[1] == right[1], "mismatched constraint pair")
    check(left[2] == right[2] and left[3] != right[3], "expected rank shift on identical clues")
