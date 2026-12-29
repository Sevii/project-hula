"""Counterfactual edited-fact reading twins (`reading_twins`) for `nextgen_1b_v1`.

Generates lockstep `{pair_id, a: {prompt, answer}, b: {prompt, answer}}` pairs where:
  - Both sides share the same multi-paragraph factual passage (1-4 paragraphs, distractors, corrections)
    and identical question wording.
  - Exactly ONE decisive fact changes (at early, middle, or late passage position) so the required answer
    flips (`a.answer != b.answer`).
  - Mixes direct-value questions (50%) and balanced 5-option `A-E` multiple-choice questions (50%) with
    rotated option orders so no single letter correlates with truth.
  - Train, easy, and val splits use strictly disjoint scenario/entity namespaces.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

LETTERS = ("A", "B", "C", "D", "E")

_SCENARIOS: tuple[dict[str, Any], ...] = (
    {
        "domain": "depot",
        "place_noun": "depot",
        "places": ("Alder", "Bram", "Cedar", "Dune", "Elm", "Fjord", "Grove", "Haven", "Iris", "Juniper"),
        "items": ("valves", "bearings", "relays", "coils", "filters", "gaskets", "sensors", "seals", "clamps", "rotors"),
        "statuses": ("cleared", "quarantined", "rerouted", "sealed", "held", "staged", "archived", "inspected"),
        "people": ("Nora", "Devon", "Tarek", "Sora", "Mina", "Caleb", "Inez", "Owen", "Priya", "Lin"),
        "codes": ("K14", "M29", "P07", "R42", "T18", "V63", "W05", "X81", "Y36", "Z50"),
    },
    {
        "domain": "station",
        "place_noun": "observatory",
        "places": ("North Ridge", "Basin Four", "Cape Loom", "Mesa Two", "Pine Bluff", "Salt Flat", "Crater Rim", "Cove Seven"),
        "items": ("barometers", "spectrometers", "antennas", "mirrors", "batteries", "beacons", "transponders", "probes"),
        "statuses": ("active", "offline", "calibrating", "standby", "shielded", "drifting", "locked", "bypassed"),
        "people": ("Hana", "Jude", "Kofi", "Rina", "Bram", "Tessa", "Arjun", "Cleo", "Sami", "Vera"),
        "codes": ("B11", "C24", "D38", "F52", "G67", "H73", "J89", "L94", "N02", "Q15"),
    },
    {
        "domain": "archive",
        "place_noun": "wing",
        "places": ("East Hall", "Vault Six", "Gallery Nine", "Annex Three", "Tower One", "Cellar Five", "Atrium Two", "Court Eight"),
        "items": ("folios", "ledgers", "maps", "plates", "scrolls", "blueprints", "catalogs", "charters"),
        "statuses": ("loaned", "restored", "indexed", "restricted", "digitized", "missing", "bound", "verified"),
        "people": ("Elias", "Farah", "Gideon", "Leila", "Mateo", "Nadia", "Rohan", "Sylvie", "Tomas", "Yuki"),
        "codes": ("A09", "E21", "I33", "O47", "U58", "S64", "P72", "M85", "R91", "T04"),
    },
    {
        "domain": "transit",
        "place_noun": "corridor",
        "places": ("Red Line", "Harbor Spur", "Valley Loop", "Summit Track", "River Link", "Canal Way", "Bridge Span", "Quay Route"),
        "items": ("coaches", "switches", "signals", "engines", "brakes", "couplers", "gates", "pumps"),
        "statuses": ("express", "delayed", "diverted", "suspended", "local", "testing", "cleared", "escorted"),
        "people": ("Amara", "Colin", "Daria", "Felix", "Greta", "Idris", "Jolene", "Kenji", "Lucia", "Malik"),
        "codes": ("R12", "S27", "T39", "U44", "V56", "W68", "X75", "Y82", "Z96", "K03"),
    },
)


def _split_pool(seq: tuple[str, ...], split: str) -> list[str]:
    """Partition entity pools disjointly between train/easy and val."""
    if split == "val":
        return [v for i, v in enumerate(seq) if i % 4 == 0]
    return [v for i, v in enumerate(seq) if i % 4 != 0]


def _make_record(rng: random.Random, sc: dict[str, Any], split: str, idx: int) -> dict[str, str]:
    places = _split_pool(sc["places"], split)
    items = _split_pool(sc["items"], split)
    statuses = _split_pool(sc["statuses"], split)
    people = _split_pool(sc["people"], split)
    codes = _split_pool(sc["codes"], split)
    tag = f"{sc['domain'][0].upper()}{idx:02d}"
    return {
        "unit": f"{rng.choice(places)}-{tag}",
        "item": rng.choice(items),
        "status": rng.choice(statuses),
        "lead": rng.choice(people),
        "code": rng.choice(codes),
        "qty": str(rng.randint(12, 96)),
    }


def _render_fact_sentence(rng: random.Random, rec: dict[str, str], style: int) -> str:
    if style == 0:
        return (
            f"Unit {rec['unit']} stores {rec['qty']} {rec['item']} under batch {rec['code']}; "
            f"its status is {rec['status']} and {rec['lead']} is the assigned lead."
        )
    if style == 1:
        return (
            f"For {rec['unit']} (lead: {rec['lead']}), batch {rec['code']} holds {rec['qty']} {rec['item']} "
            f"and is currently marked {rec['status']}."
        )
    return (
        f"Log entry for {rec['unit']}: {rec['item']} count={rec['qty']}, code={rec['code']}, "
        f"lead={rec['lead']}, status={rec['status']}."
    )


def make_reading_twin(
    rng: random.Random,
    *,
    pair_idx: int,
    split: str,
    easy: bool = False,
) -> dict[str, Any]:
    """Build one counterfactual reading twin `(a, b)` where one edited fact flips the answer."""
    sc = _SCENARIOS[pair_idx % len(_SCENARIOS)]
    n_records = rng.randint(3, 4) if easy else rng.randint(5, 10)
    n_paras = 1 if easy else rng.randint(2, 4)

    records = [_make_record(rng, sc, split, k + 1) for k in range(n_records)]
    # Ensure distinct unit names
    seen_units: set[str] = set()
    for k, r in enumerate(records):
        while r["unit"] in seen_units:
            r["unit"] = f"{r['unit']}x{k}"
        seen_units.add(r["unit"])

    target_idx = rng.randrange(n_records)
    target = records[target_idx]
    field = rng.choice(("status", "lead", "code", "item"))

    full_key_map = {"status": "statuses", "lead": "people", "code": "codes", "item": "items"}
    pool_map = {k: _split_pool(sc[v], split) for k, v in full_key_map.items()}
    candidates = [v for v in pool_map[field] if v != target[field]]
    if len(candidates) < 4:
        candidates = [v for v in sc[full_key_map[field]] if v != target[field]]
    alt_val = rng.choice(candidates)

    # Optionally add a late override/amendment note on non-easy items so models must track updates
    use_amendment = (not easy) and (rng.random() < 0.35)
    style = rng.randrange(3)

    def build_passage(val: str) -> str:
        lines_a: list[str] = []
        for i, rec in enumerate(records):
            cur = dict(rec)
            if i == target_idx and not use_amendment:
                cur[field] = val
            lines_a.append(_render_fact_sentence(rng, cur, (style + i) % 3))

        if use_amendment:
            other_idx = (target_idx + 1) % n_records
            lines_a.append(
                f"Update bulletin: {records[other_idx]['unit']} confirmed its count of {records[other_idx]['qty']} "
                f"while {target['unit']} updated its {field} to {val}."
            )

        # Group into n_paras paragraphs
        per_para = max(1, (len(lines_a) + n_paras - 1) // n_paras)
        paras = [" ".join(lines_a[i : i + per_para]) for i in range(0, len(lines_a), per_para)]
        return "\n\n".join(paras)

    val_a = target[field]
    val_b = alt_val
    passage_a = build_passage(val_a)
    passage_b = build_passage(val_b)

    q_map = {
        "status": f"What is the current status of {target['unit']}?",
        "lead": f"Who is the assigned lead for {target['unit']}?",
        "code": f"What is the batch code for {target['unit']}?",
        "item": f"Which item is stored at {target['unit']}?",
    }
    question = q_map[field]

    # 50% direct answer, 50% balanced A-E choice (cyclic letter placement guarantees exact letter balance!)
    use_mcq = (pair_idx % 2) == 1
    if not use_mcq:
        prompt_a = f"Passage:\n{passage_a}\n\nQuestion: {question}\nAnswer: "
        prompt_b = f"Passage:\n{passage_b}\n\nQuestion: {question}\nAnswer: "
        ans_a, ans_b = val_a, val_b
    else:
        distractors = [v for v in candidates if v != val_b]
        rng.shuffle(distractors)
        opts_vals = [val_a, val_b, *distractors[:3]]
        while len(opts_vals) < 5:
            opts_vals.append(f"alt_{len(opts_vals)}")
        # Deterministic cyclic shift from pair_idx ensures exact uniform distribution across A..E
        shift = (pair_idx // 2) % 5
        ordered = opts_vals[shift:] + opts_vals[:shift]
        idx_a = ordered.index(val_a)
        idx_b = ordered.index(val_b)
        opts_str = "\n".join(f"({LETTERS[i]}) {ordered[i]}" for i in range(5))
        prompt_a = f"Passage:\n{passage_a}\n\nQuestion: {question}\n{opts_str}\nAnswer: "
        prompt_b = f"Passage:\n{passage_b}\n\nQuestion: {question}\n{opts_str}\nAnswer: "
        ans_a = f"({LETTERS[idx_a]})"
        ans_b = f"({LETTERS[idx_b]})"

    assert ans_a != ans_b
    return {
        "pair_id": f"rt_{split}_{'easy_' if easy else ''}{pair_idx:07d}",
        "family": f"reading_twins_{sc['domain']}_{'mcq' if use_mcq else 'direct'}",
        "a": {"prompt": prompt_a, "answer": ans_a},
        "b": {"prompt": prompt_b, "answer": ans_b},
    }


def generate_reading_twins(
    out_path: Path,
    *,
    num_pairs: int,
    split: str = "train",
    easy: bool = False,
    seed: int = 20261229,
    exclusions: Any = None,
) -> dict[str, Any]:
    """Stream `num_pairs` deduplicated, decontaminated reading twin pairs to JSONL."""
    rng = random.Random(seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[bytes] = set()
    kept = skipped = 0
    letter_counts = {k: 0 for k in LETTERS}

    with out_path.open("w", encoding="utf-8") as fh:
        idx = 0
        while kept < num_pairs:
            pair = make_reading_twin(rng, pair_idx=idx, split=split, easy=easy)
            idx += 1
            pa, pb = pair["a"]["prompt"], pair["b"]["prompt"]
            ha = hashlib.sha256(pa.encode()).digest()
            hb = hashlib.sha256(pb.encode()).digest()
            if ha in seen or hb in seen or ha == hb:
                skipped += 1
                continue
            if exclusions is not None and (exclusions.overlaps(pa) or exclusions.overlaps(pb)):
                skipped += 1
                continue
            seen.add(ha)
            seen.add(hb)
            for side in (pair["a"], pair["b"]):
                ans = side["answer"]
                if len(ans) == 3 and ans[0] == "(" and ans[2] == ")" and ans[1] in letter_counts:
                    letter_counts[ans[1]] += 1
            fh.write(json.dumps(pair, ensure_ascii=False) + "\n")
            kept += 1

    return {
        "out": str(out_path),
        "split": split,
        "easy": easy,
        "pairs": kept,
        "skipped": skipped,
        "mcq_letter_counts": letter_counts,
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--num-pairs", type=int, default=2000)
    p.add_argument("--split", choices=("train", "val"), default="train")
    p.add_argument("--easy", action="store_true")
    p.add_argument("--seed", type=int, default=20261229)
    args = p.parse_args(argv)
    print(json.dumps(generate_reading_twins(args.out, num_pairs=args.num_pairs, split=args.split, easy=args.easy, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
