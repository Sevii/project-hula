"""Five-family pilot and bridge allocations, screening and bounded sampling."""

import json
import random
import re
import sys
from collections import Counter, defaultdict
from itertools import batched, chain

from . import lua
from .overlap import normalize
from .reasoning import (
    RULES,
    SOLVERS,
    STORIES,
    bool_prompts,
    logic_pairs,
    math_prompts,
    paraphrase,
    pointer_prompts,
    verify_edit,
)
from .schema import (
    BOOL,
    BRIDGE,
    FAMILIES,
    LOGIC,
    LUA,
    MATH,
    PILOT_FAMILIES,
    PILOT_PROFILE,
    POINTER,
    PROFILE_PATHS,
    check,
    digest,
    group,
    sides,
    validate,
    with_split,
)
from .structure import lua_key

TEMPLATES = {
    LOGIC: [f"rule_{i}" for i in range(len(RULES))],
    MATH: [f"story_{i}" for i in range(len(STORIES))],
    POINTER: ["ptr"],
    BOOL: ["boolean"],
    LUA: [f"{name}_{i}" for name in lua.KINDS for i in range(len(lua.FRAMES))],
}


BRIDGE_ROWS = {LOGIC: 96_000, POINTER: 24_000, BOOL: 40_000, MATH: 40_000, LUA: 20_000}
# Equal length draws consumed 27% of full-trace and 31% of direct tokens at
# bridge quotas. Sample the same three lengths 12:3:1 to center both near 20%.
BRIDGE_POINTER_LENGTHS = (128,) * 12 + (256,) * 3 + (448,)


def allocation(profile=PILOT_PROFILE, split="train"):
    """Number of JSONL groups per (family, template, paired) cell."""
    check(profile in PROFILE_PATHS, f"unknown profile: {profile}")
    if split == "reserve":
        return dict.fromkeys(allocation(profile), 1)
    check(split == "train" or (split == "val" and profile == BRIDGE), "invalid split")
    quotas = {}
    for family in PILOT_FAMILIES:
        rows = BRIDGE_ROWS[family] if profile == BRIDGE else 2000
        pairs = rows * FAMILIES[family][2] // 200
        singles = rows - 2 * pairs
        if split == "val":
            # Give paired accuracy a denominator of at least 100 per family.
            pairs, singles = (200, 0) if family == LOGIC else (100, 100)
        for paired, count in [(True, pairs), (False, singles)]:
            if not count:
                continue
            if family == LOGIC:
                quotas[family, "mixed", True] = count // 5
                count -= count // 5
            base, extra = divmod(count, len(TEMPLATES[family]))
            for i, template in enumerate(TEMPLATES[family]):
                quotas[family, template, paired] = base + int(i < extra)
    return quotas


def cell(item):
    return item["family"], sides(item)[0]["template_id"], "a" in item


def solve_group(family, prompts, *, boolean_work=None, profile=PILOT_PROFILE):
    kwargs = {"work": boolean_work} if family == BOOL else {}
    if family == LOGIC and profile == BRIDGE:
        kwargs["explicit_positive"] = True
    solved = [SOLVERS[family](p, **kwargs) for p in prompts]
    if len(solved) == 2:
        (a, left), (b, right) = solved
        if family == LOGIC:
            check(
                a["rule_templates"] == b["rule_templates"], "mismatched rule templates"
            )
        verify_edit(family, left, right)
    return group(*(row for row, _ in solved))


class Screening:
    def __init__(self, tok, exclusions, profile=PILOT_PROFILE):
        self.tok = tok
        self.exclusions = exclusions
        self.seen = set()
        self.proofs = set()
        self.lua_keys = set() if profile == BRIDGE else None

    def accept(self, item, *, split="train"):
        sizes = validate(item, self.tok, split=split)
        rows = sides(item)
        keys = [self.exclusions.screen(r) for r in rows]
        check(
            len(set(keys)) == len(rows) and self.seen.isdisjoint(keys),
            "duplicate prompt",
        )
        if item["family"] == LOGIC:
            family_id = rows[0]["family_id"]
            check(family_id not in self.proofs, "duplicate proof family")
            self.proofs.add(family_id)
        if item["family"] == LUA and self.lua_keys is not None:
            signatures = {lua_key(lua.unwrap(r["prompt"])[1]) for r in rows}
            check(
                len(signatures) == len(rows) and self.lua_keys.isdisjoint(signatures),
                "duplicate renamed Lua program",
            )
            self.lua_keys.update(signatures)
        self.seen.update(keys)
        return sizes


# The reviewed v1 baseline is immutable. Derive repairs from the current checks,
# including the reserve, so a missed issue or an added input cannot slip through.
V1_FILES = {
    "train": "c699cbd738f499be90124af34867d96c29f81be0f30700095a73a006332ad89a",
    "reserve": "2c7301ee21406aa4021d5d51b78c96ae1a753b8bfd8f528533b98cb618a24281",
}


def _baseline(root, screening):
    records, edits = {}, []
    for split, expected in V1_FILES.items():
        path = root / f"{split}.jsonl"
        check(digest(path) == expected, f"unexpected v1 {split} file")
        with path.open() as stream:
            records[split] = list(map(json.loads, stream))
        for i, item in enumerate(records[split]):
            rows = sides(item)
            updated = item
            if item["family"] == MATH and any(
                "One tree in " in r["prompt"] for r in rows
            ):
                prompts = [
                    re.sub(
                        r"One tree in (\d+) remains\.",
                        lambda m: STORIES[8][4].format(m[1]) + ".",
                        r["prompt"],
                    )
                    for r in rows
                ]
                updated = solve_group(MATH, prompts)
                check(
                    all(
                        (a["answer"], a["trace"]) == (b["answer"], b["trace"])
                        for a, b in zip(rows, sides(updated), strict=True)
                    ),
                    "changed orchard math",
                )
                reason = "orchard wording"
            try:
                screening.accept(updated)
            except ValueError as exc:
                reason = str(exc)
                updated = None
            if updated is item:
                continue
            records[split][i] = updated
            edits.append(
                {
                    "split": split,
                    "line": i + 1,
                    "reason": reason,
                    "before": [r["record_id"] for r in rows],
                    "cell": cell(item),
                    "depth": item["depth"],
                }
            )
            # Do not recycle the otherwise clean side of a discarded pair.
            for row in rows:
                text = row["prompt"]
                if item["family"] == LUA:
                    text = lua.unwrap(text)[1]
                screening.seen.add(normalize(text))
                if item["family"] == LOGIC:
                    screening.proofs.add(row["family_id"])
    return records, edits


def generate(tok, exclusions, binary, seed, repair_from=None):
    """Backwards-compatible pilot API."""
    splits, rejected, edits = generate_splits(
        tok, exclusions, binary, seed, repair_from
    )
    return splits["train"], splits["reserve"], rejected, edits


def generate_splits(
    tok, exclusions, binary, seed, repair_from=None, *, profile=PILOT_PROFILE
):
    check(not repair_from or profile == PILOT_PROFILE, "repair requires pilot_10k")
    rng = random.Random(seed)
    screening = Screening(tok, exclusions, profile)
    pointer_lengths = BRIDGE_POINTER_LENGTHS if profile == BRIDGE else (128, 256, 448)
    val = allocation(profile, "val") if profile == BRIDGE else {}
    if repair_from:
        records, edits = _baseline(repair_from, screening)
        needs = Counter(
            (*e["cell"], e["depth"])
            for e in edits
            if records[e["split"]][e["line"] - 1] is None
        )
    else:
        # Include one independent spare group per allocation.
        needs = Counter(
            {
                (*key, None): n + val.get(key, 0) + 1
                for key, n in allocation(profile).items()
            }
        )
        edits = []
    pools, rejected = defaultdict(list), Counter()
    proofs = iter(logic_pairs())

    def add(key, item):
        check(key[:3] == cell(item), "wrong template cell")
        check(key[3] in (None, item["depth"]), "wrong task depth")
        screening.accept(item)
        pools[key].append(item)

    for key, count in needs.items():
        family, template, paired, depth = key
        if family == LUA:
            continue
        for _ in range(max(2000, 100 * count)):
            if len(pools[key]) == count:
                break
            try:
                if family == LOGIC:
                    proof = next(proofs, None)
                    if proof is None:
                        break
                    a, b, hops = proof
                    if depth and hops != depth:
                        continue
                    indices = (
                        rng.sample(range(len(RULES)), 2 * hops)
                        if template == "mixed"
                        else [int(template.split("_")[1])] * (2 * hops)
                    )
                    prompts = [paraphrase(p, indices) for p in (a, b)]
                elif family == BOOL:
                    prompts = bool_prompts(rng, depth or rng.randint(2, 6), paired)
                elif family == MATH:
                    prompts = math_prompts(rng, int(template.split("_")[1]), paired)
                else:
                    prompts = pointer_prompts(
                        rng,
                        depth or rng.randint(2, 6),
                        rng.choice(pointer_lengths),
                        paired,
                    )
                add(key, solve_group(family, prompts, profile=profile))
            except ValueError as error:
                rejected[family, str(error).split(":")[0]] += 1
        check(
            len(pools[key]) == count,
            f"insufficient capacity: {key}, rejected {rejected}",
        )

        if profile == BRIDGE:
            print(f"filled {key[:3]} ({count} groups)", file=sys.stderr, flush=True)

    # Dispatch only requested Lua frames to WASM. The executed depth becomes
    # available after instrumentation, especially for the builtins family.
    pending = {key for key in needs if key[0] == LUA}

    def needed():
        # Only a small fraction of truthiness pairs survive the frozen 12-gram
        # screen. Keep the pilot seed range intact and bound bridge retries.
        streams = (
            lua.candidates(binary, seed + offset, pairs_only=all(k[2] for k in pending))
            for offset in range(48 if profile == BRIDGE else 4)
        )
        for kind, paired, prompts in chain.from_iterable(streams):
            if not pending:
                break
            frame = lua.unwrap(prompts[0][0])[0]
            if not any(key[1:3] == (f"{kind}_{frame}", paired) for key in pending):
                continue
            if any(exclusions.overlaps(p) for p, _ in prompts):
                rejected[LUA, "held-out prompt or 12-word span"] += 1
            else:
                yield kind, paired, prompts

    if pending:
        for batch in batched(needed(), 256):
            for kind, paired, rows in lua.capture(batch):
                item = group(*rows)
                key = (*cell(item), item["depth"] if repair_from else None)
                if key not in pending:
                    continue
                try:
                    if paired:
                        lua.edit([lua.unwrap(r["prompt"])[1] for r in rows], kind)
                    add(key, item)
                    if len(pools[key]) == needs[key]:
                        pending.remove(key)
                except ValueError as error:
                    rejected[LUA, str(error).split(":")[0]] += 1
    shortfalls = {key: needs[key] - len(pools[key]) for key in sorted(pending)}
    check(not pending, f"insufficient Lua capacity: {shortfalls}")
    if repair_from:
        for e in edits:
            split, i = e["split"], e["line"] - 1
            if records[split][i] is None:
                records[split][i] = pools[(*e["cell"], e["depth"])].pop()
            e["after"] = [r["record_id"] for r in sides(records[split][i])]
    else:
        records = {"train": [], "reserve": []}
        if val:
            records["val"] = []
        for key in needs:
            pool = pools[key]
            rng.shuffle(pool)
            spare = pool.pop()
            records["reserve"].append(with_split(spare, "reserve") if val else spare)
            for _ in range(val.get(key[:3], 0)):
                records["val"].append(with_split(pool.pop(), "val"))
            records["train"].extend(pool)
        rng.shuffle(records["train"])
        if val:
            rng.shuffle(records["val"])
    return (
        records,
        {f"{f}: {reason}": n for (f, reason), n in rejected.items()},
        edits,
    )
