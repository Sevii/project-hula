"""Primitive B: `entity_tracking_swaps` — object swaps and bAbI-style location tracking."""

from __future__ import annotations

import re

from .schema import check, record

TRACKING = "entity_tracking_swaps"
TRIGGER = "\nAnswer:"

PEOPLE = (
    "Alice", "Bob", "Carol", "Dana", "Eli", "Fay", "Gus", "Hana",
    "Ian", "Joy", "Ken", "Lia", "Max", "Nia", "Leo", "Zoe",
)
ITEMS = (
    "key", "coin", "book", "pen", "ring", "cup", "map", "hat",
    "bell", "card", "lamp", "gem", "box", "bag", "mask", "orb",
)
ROOMS = (
    "kitchen", "garden", "hallway", "office", "bedroom", "cellar",
    "attic", "porch", "lobby", "studio", "garage", "library",
)

# 5 object-swap templates + 5 room-tracking templates = 10 templates
SWAP_TEMPLATES = (
    ("{p} starts with the {i}", "{a} and {b} swap items", "What does {q} have?"),
    ("{p} holds the {i}", "{a} trades with {b}", "Which item does {q} hold?"),
    ("{p} begins with the {i}", "{a} and {b} exchange items", "What item is with {q}?"),
    ("{p} has the {i}", "{a} switches items with {b}", "What is {q} holding?"),
    ("{p} carries the {i}", "{a} and {b} trade items", "Which object does {q} carry?"),
)
ROOM_TEMPLATES = (
    ("{p} is in the {r}", "{p} picks up the {i}", "{p} moves to the {r}", "{p} drops the {i}", "Where is the {i}?"),
    ("{p} starts in the {r}", "{p} grabs the {i}", "{p} walks to the {r}", "{p} leaves the {i}", "Which room has the {i}?"),
    ("{p} enters the {r}", "{p} takes the {i}", "{p} goes to the {r}", "{p} puts down the {i}", "Where can you find the {i}?"),
    ("{p} waits in the {r}", "{p} lifts the {i}", "{p} heads to the {r}", "{p} sets down the {i}", "What room is the {i} in?"),
    ("{p} stands in the {r}", "{p} collects the {i}", "{p} travels to the {r}", "{p} releases the {i}", "Where is the {i} now?"),
)

TEMPLATES = tuple([f"swap_{i}" for i in range(len(SWAP_TEMPLATES))] + [f"room_{i}" for i in range(len(ROOM_TEMPLATES))])


def _compile_swap_pats():
    out = []
    for init_t, act_t, q_t in SWAP_TEMPLATES:
        out.append((
            re.compile(init_t.format(p=r"(?P<p>[A-Z][a-z]+)", i=r"(?P<i>[a-z]+)")),
            re.compile(act_t.format(a=r"(?P<a>[A-Z][a-z]+)", b=r"(?P<b>[A-Z][a-z]+)")),
            re.compile(q_t.replace("?", r"\?").format(q=r"(?P<q>[A-Z][a-z]+)")),
        ))
    return out


def _compile_room_pats():
    out = []
    for loc_t, pick_t, move_t, drop_t, q_t in ROOM_TEMPLATES:
        out.append((
            re.compile(loc_t.format(p=r"(?P<p>[A-Z][a-z]+)", r=r"(?P<r>[a-z]+)")),
            re.compile(pick_t.format(p=r"(?P<p>[A-Z][a-z]+)", i=r"(?P<i>[a-z]+)")),
            re.compile(move_t.format(p=r"(?P<p>[A-Z][a-z]+)", r=r"(?P<r>[a-z]+)")),
            re.compile(drop_t.format(p=r"(?P<p>[A-Z][a-z]+)", i=r"(?P<i>[a-z]+)")),
            re.compile(q_t.replace("?", r"\?").format(i=r"(?P<i>[a-z]+)")),
        ))
    return out


_SWAP_PATS = _compile_swap_pats()
_ROOM_PATS = _compile_room_pats()


def tracking_prompts(rng, template_id, paired):
    """Generate a single or counterfactual-paired entity_tracking_swaps prompt."""
    if template_id.startswith("swap_"):
        t_idx = int(template_id.split("_")[1])
        init_t, act_t, q_t = SWAP_TEMPLATES[t_idx]
        n_people = rng.randint(3, 5)
        n_swaps = rng.randint(2, 6)
        people = rng.sample(PEOPLE, n_people)
        items = rng.sample(ITEMS, n_people)
        query_p = rng.choice(people)

        # Ensure at least 2 swaps touch query_p or form a non-commutative adjacent pair
        swaps = []
        for s_i in range(n_swaps):
            if s_i == 0:
                other = rng.choice([p for p in people if p != query_p])
                a, b = (query_p, other) if rng.random() < 0.5 else (other, query_p)
            else:
                a, b = rng.sample(people, 2)
            swaps.append((a, b))

        def _render(sw):
            clauses = [init_t.format(p=p, i=it) for p, it in zip(people, items)]
            clauses.extend(act_t.format(a=a, b=b) for a, b in sw)
            clauses.append(q_t.format(q=query_p))
            return ". ".join(clauses) + TRIGGER

        p_a = _render(swaps)
        if not paired:
            return [p_a]
        # Try transposing two adjacent non-commutative swaps first, else replace one participant
        for idx in range(len(swaps) - 1):
            sw_b = list(swaps)
            sw_b[idx], sw_b[idx + 1] = sw_b[idx + 1], sw_b[idx]
            p_b = _render(sw_b)
            if p_b != p_a:
                rec_a, _ = solve_tracking(p_a)
                rec_b, _ = solve_tracking(p_b)
                if rec_a["answer"] != rec_b["answer"] and len(rec_a["trace"]) == len(rec_b["trace"]):
                    return [p_a, p_b]
        # Fallback: change one participant in a swap touching query_p's item path
        for idx in range(len(swaps) - 1, -1, -1):
            a, b = swaps[idx]
            for cand in people:
                if cand in (a, b):
                    continue
                sw_b = list(swaps)
                sw_b[idx] = (a, cand)
                p_b = _render(sw_b)
                rec_a, _ = solve_tracking(p_a)
                rec_b, _ = solve_tracking(p_b)
                if rec_a["answer"] != rec_b["answer"] and len(rec_a["trace"]) == len(rec_b["trace"]):
                    return [p_a, p_b]
        return [p_a]

    # Room/location tracking
    t_idx = int(template_id.split("_")[1])
    loc_t, pick_t, move_t, drop_t, q_t = ROOM_TEMPLATES[t_idx]
    n_people = rng.randint(2, 3)
    people = rng.sample(PEOPLE, n_people)
    carrier = people[0]
    others = people[1:]
    item = rng.choice(ITEMS)
    rooms = rng.sample(ROOMS, 6)
    init_rooms = {p: rooms[idx] for idx, p in enumerate(people)}
    n_moves = rng.randint(2, 5)

    # Sequence of events: initial rooms, carrier picks item, interleaved moves of carrier & distractors
    events = [("loc", p, init_rooms[p]) for p in people]
    events.append(("pick", carrier, item))
    cur_room = {p: init_rooms[p] for p in people}
    carrier_move_indices = []
    for step_i in range(n_moves):
        actor = carrier if (step_i in (0, n_moves - 1) or rng.random() < 0.6) else rng.choice(others)
        nxt = rng.choice([r for r in rooms if r != cur_room[actor]])
        cur_room[actor] = nxt
        events.append(("move", actor, nxt))
        if actor == carrier:
            carrier_move_indices.append(len(events) - 1)

    def _render_ev(evs):
        clauses = []
        for kind, p, arg in evs:
            if kind == "loc":
                clauses.append(loc_t.format(p=p, r=arg))
            elif kind == "pick":
                clauses.append(pick_t.format(p=p, i=arg))
            elif kind == "move":
                clauses.append(move_t.format(p=p, r=arg))
            else:
                clauses.append(drop_t.format(p=p, i=arg))
        clauses.append(q_t.format(i=item))
        return ". ".join(clauses) + TRIGGER

    p_a = _render_ev(events)
    if not paired:
        return [p_a]
    # Mutate the last carrier move destination to a different room
    last_idx = carrier_move_indices[-1]
    _, act, old_r = events[last_idx]
    new_r = rng.choice([r for r in rooms if r != old_r])
    ev_b = list(events)
    ev_b[last_idx] = ("move", act, new_r)
    return [p_a, _render_ev(ev_b)]


def solve_tracking(prompt: str):
    """Deterministically parse and replay an entity_tracking_swaps prompt."""
    check(prompt.endswith(TRIGGER), "invalid tracking trigger")
    clauses = prompt.removesuffix(TRIGGER).split(". ")
    check(len(clauses) >= 5, "too few clauses")
    query_clause = clauses[-1]

    # Try swap templates
    for t_idx, (init_p, act_p, q_p) in enumerate(_SWAP_PATS):
        qm = q_p.fullmatch(query_clause)
        if not qm:
            continue
        query_person = qm["q"]
        holding: dict[str, str] = {}
        swaps: list[tuple[str, str]] = []
        in_actions = False
        for c in clauses[:-1]:
            if not in_actions and (im := init_p.fullmatch(c)):
                check(im["p"] not in holding, "duplicate person init")
                holding[im["p"]] = im["i"]
            elif am := act_p.fullmatch(c):
                in_actions = True
                check(am["a"] in holding and am["b"] in holding and am["a"] != am["b"], "invalid swap")
                swaps.append((am["a"], am["b"]))
            else:
                raise ValueError(f"unparsed swap clause: {c!r}")
        check(query_person in holding and 2 <= len(swaps) <= 6, "invalid swap problem")
        # Trace tracks what `query_person` holds after each swap (compact 2-3 tok steps!)
        trace = []
        for a, b in swaps:
            holding[a], holding[b] = holding[b], holding[a]
            trace.append(f"={holding[query_person]}")
        ans = holding[query_person]
        return record(TRACKING, len(swaps), f"swap_{t_idx}", prompt, trace, f" {ans}"), (
            "swap",
            t_idx,
            swaps,
            query_person,
        )

    # Try room templates
    for t_idx, (loc_p, pick_p, move_p, drop_p, q_p) in enumerate(_ROOM_PATS):
        qm = q_p.fullmatch(query_clause)
        if not qm:
            continue
        target_item = qm["i"]
        person_room: dict[str, str] = {}
        carrier: str | None = None
        item_room: str | None = None
        trace = []
        moves_parsed = []
        for c in clauses[:-1]:
            if lm := loc_p.fullmatch(c):
                person_room[lm["p"]] = lm["r"]
                moves_parsed.append(("loc", lm["p"], lm["r"]))
            elif pm := pick_p.fullmatch(c):
                check(pm["p"] in person_room, "pick before loc")
                if pm["i"] == target_item:
                    carrier = pm["p"]
                    item_room = person_room[carrier]
                    trace.append(f"@{carrier}")
                moves_parsed.append(("pick", pm["p"], pm["i"]))
            elif mm := move_p.fullmatch(c):
                check(mm["p"] in person_room, "move before loc")
                person_room[mm["p"]] = mm["r"]
                if mm["p"] == carrier:
                    item_room = mm["r"]
                    trace.append(f"@{mm['r']}")
                moves_parsed.append(("move", mm["p"], mm["r"]))
            elif dm := drop_p.fullmatch(c):
                if dm["i"] == target_item and dm["p"] == carrier:
                    item_room = person_room[carrier]
                    carrier = None
                moves_parsed.append(("drop", dm["p"], dm["i"]))
            else:
                raise ValueError(f"unparsed room clause: {c!r}")
        check(item_room is not None and 2 <= len(trace) <= 6, "invalid room trace")
        return record(TRACKING, len(trace), f"room_{t_idx}", prompt, trace, f" {item_room}"), (
            "room",
            t_idx,
            moves_parsed,
            target_item,
        )

    raise ValueError("unrecognized entity_tracking_swaps template")


def verify_tracking_edit(left, right):
    check(left[0] == right[0] and left[1] == right[1] and left[3] == right[3], "mismatched tracking pair")
    seq_a, seq_b = left[2], right[2]
    check(len(seq_a) == len(seq_b), "tracking length mismatch")
    diffs = [i for i, (a, b) in enumerate(zip(seq_a, seq_b)) if a != b]
    if left[0] == "swap":
        is_adj_swap = len(diffs) == 2 and diffs[1] == diffs[0] + 1 and seq_a[diffs[0]] == seq_b[diffs[1]] and seq_a[diffs[1]] == seq_b[diffs[0]]
        check(len(diffs) == 1 or is_adj_swap, "expected single edit or adjacent swap transpose")
    else:
        check(len(diffs) == 1, "expected single room move edit")
