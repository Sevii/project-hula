"""Recheck the 300M graft comparison and optionally export a separate Lua roster.

Run from the Hula root. Uses archived outputs only, with no training or inference.
"""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

from tokenizers import Tokenizer

from scripts.loop_fuel.lua import unwrap
from scripts.loop_fuel.structure import lua_key
from scripts.stage_kestrel_bc import lua_inputs
from shared.evaluation.manifest import digest, fingerprint

CURVES = Path("tmp/curves_300m")
ARMS = {"S": "S_rsmuon", "E": "E384_rsmuon", "G": "G_v2_wide_rsmuon"}
PANEL_SHA = "a036675a3b2abc344339037657d3275c6af50742010979569c207a93d6de1cfe"


def read(path):
    return json.loads(path.read_text())


def first_lookup(side):
    """Evaluate the first iteration of either pointer template, checking the full answer."""
    code = unwrap(side["prompt"])[1]
    table, start, hops = re.match(
        r"local \w+ = \{([\d, ]+)\}\nlocal \w+ = (\d+)\n(?:local total = 0\n)?for \w+ = 1, (\d+) do",
        code,
    ).groups()
    values = list(map(int, table.split(",")))
    pointer = int(start)
    first = values[pointer - 1]
    total = 0
    for _ in range(int(hops)):
        pointer = values[pointer - 1]
        total += pointer
    expected = total if code.endswith("return total") else pointer
    if expected != int(side["answer"]):
        raise ValueError("Pointer trace disagrees with the reference answer")
    return first == expected, len(values)


def slices(row):
    yield "all"
    family = row["family"]
    yield family
    if family == "lua_builtins" and "string.sub(" in row["a"]["prompt"]:
        yield "substring"
        return
    if family == "table_pointer":
        a, b = (first_lookup(row[s]) for s in "ab")
        yield f"table size {a[1]}"
        if a[0] and b[0]:
            yield "one lookup suffices"
            return
        yield "other pointer"
    yield "remaining"


def score_slices(bank, ids, audit, kestrel):
    files = {key: CURVES / f"{name}_lua.json" for key, name in ARMS.items()}
    if kestrel:
        hashes = read(Path("docs/audits/kestrel50_qwen_300m_v1.json"))["modal"][
            "sha256"
        ]
        for arm in ("S", "Q"):
            rel = f"{arm}/lua.json"
            if digest(kestrel / rel) != hashes[rel]:
                raise ValueError(f"Unexpected Kestrel results in {rel}")
            files[f"K50-{arm}"] = kestrel / rel
    groups = defaultdict(set)
    for pid in ids:
        for key in slices(bank[pid]):
            groups[key].add(pid)
    wins = {}
    for key, path in files.items():
        records = read(path)
        if [r["pair_id"] for r in records] != ids or any(
            r["both"] != (r["a"] and r["b"]) for r in records
        ):
            raise ValueError(f"Invalid pair results in {path}")
        wins[key] = {r["pair_id"] for r in records if r["both"]}
        if key in ARMS and len(wins[key]) != audit[ARMS[key]]["lua_correct_pairs"]:
            raise ValueError(f"Pair count disagrees with audit in {path}")
    print("slice | pairs |", *wins, "| G gained/lost vs S, E")
    for name, group in groups.items():
        g = group & wins["G"]
        flips = [f"{len(g - wins[k])}/{len((group & wins[k]) - g)}" for k in ("S", "E")]
        print(
            name,
            "|",
            len(group),
            "|",
            *(len(group & w) for w in wins.values()),
            "|",
            *flips,
        )


def crossings(audit):
    """Interpolate cumulative step time at the same BPB as the reference endpoint."""
    curves = {}
    histories = set()
    for key, arm in ARMS.items():
        rows = sorted(read(CURVES / f"{arm}.json").values(), key=lambda r: r["step"])
        if rows[-1]["prose_code_bpb"] != audit[arm]["prose_code_bpb"]:
            raise ValueError(f"Unexpected final BPB for {arm}")
        curves[key] = rows
        histories.add(
            tuple((r["step"], r["tokens_seen"], r["cursor_hash"]) for r in rows)
        )
    if len(histories) != 1:
        raise ValueError("Unpaired training histories")
    for arm, ref in (("E", "S"), ("G", "S"), ("G", "E")):
        target = curves[ref][-1]["prose_code_bpb"]
        for a, b in pairwise(curves[arm]):
            high, low = a["prose_code_bpb"], b["prose_code_bpb"]
            if high > target >= low:
                f = (high - target) / (high - low)
                n, t = (
                    a[k] + f * (b[k] - a[k])
                    for k in ("tokens_seen", "training_steps_s")
                )
                print(
                    f"{arm} at final {ref} BPB ~ {n / 1e6:.2f}M positions, {t:.2f} step seconds"
                )
                break
        else:
            raise ValueError(f"No crossing for {arm} against {ref}")


def check_offsets(gemma_path):
    """Replay nearest character ends with local tokenizers, without a donor model."""
    pins = read(Path("docs/audits/kestrel25_gemma_base_overlap_v1.json"))
    hula_path = Path("data/lua_sft/tokenizer.json")
    if (
        digest(gemma_path) != pins["tokenizer_sha256"]
        or digest(hula_path) != pins["hula_tokenizer_sha256"]
    ):
        raise ValueError("Unexpected tokenizer")
    hula = Tokenizer.from_file(str(hula_path))
    gemma = Tokenizer.from_file(str(gemma_path))
    folder = Path("tmp/hf_donor_bundles/hula_anchors_v1_g8_r384_t192")
    counts = {"fit": Counter(), "validation": Counter()}
    for i, ids in enumerate(read(folder / "donors_manifest.json")["t_ids_list"]):
        text = hula.decode(ids, skip_special_tokens=False)
        enc = hula.encode(text, add_special_tokens=False)
        if enc.ids != ids:
            raise ValueError(f"Anchor {i} did not round-trip")
        ends = [end for _, end in enc.offsets]
        donor = [end for _, end in gemma.encode(text, add_special_tokens=False).offsets]
        count = counts["validation" if i % 7 == 5 else "fit"]
        for end, following in pairwise(ends):
            nearest = min(donor, key=lambda offset: abs(offset - end))
            count["positions"] += 1
            count["ahead"] += int(nearest > end)
            count["through_next_end"] += int(nearest >= following > end)
    print("Gemma character offsets", json.dumps(counts))


def confirmation_ids(bank, original):
    """Reject overlap under identifier renaming and across the three prompt frames."""

    def keys(pid):
        return {lua_key(unwrap(bank[pid][s]["prompt"])[1]) for s in "ab"}

    def order(pid):
        return bank[pid]["family"], hashlib.sha256(f"1729|{pid}".encode()).digest()

    used = set().union(*(keys(pid) for pid in original))
    counts = Counter()
    selected = []
    for pid in sorted(bank, key=order):
        family = bank[pid]["family"]
        pair = keys(pid)
        if len(pair) == 2 and used.isdisjoint(pair):
            used.update(pair)
            counts[family] += 1
            if counts[family] <= 200:
                selected.append(pid)
    if len(selected) != 1200 or fingerprint(selected) != PANEL_SHA:
        raise ValueError("Confirmation panel changed")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gemma-tokenizer", type=Path, help="Optional Gemma 4 E2B tokenizer.json"
    )
    parser.add_argument(
        "--kestrel", type=Path, help="Optional Kestrel-50M results directory"
    )
    parser.add_argument(
        "--export", type=Path, help="New file for score_lua_loop30 inputs"
    )
    args = parser.parse_args()
    # lua_inputs verifies the bank, tokenizer and original roster hashes.
    ids = [p["pair_id"] for p in lua_inputs()]
    path = Path("data/loop_fuel/lua_eval_v1/eval/val_pairs.jsonl")
    bank = {r["pair_id"]: r for r in map(json.loads, path.read_text().splitlines())}
    audit = read(Path("docs/audits/loop30_stage0_300m_v2.json"))["arms"]
    score_slices(bank, ids, audit, args.kestrel)
    crossings(audit)
    if args.gemma_tokenizer:
        check_offsets(args.gemma_tokenizer)
    selected = confirmation_ids(bank, ids)
    print("Candidate panel", len(selected), fingerprint(selected))
    if args.export:
        tok = Tokenizer.from_file("data/lua_sft/tokenizer.json")
        tok.no_truncation()
        tok.no_padding()
        pairs = []
        for pid in selected:
            row = bank[pid]
            item = {"pair_id": pid, "hops": row["family"]}
            for s in "ab":
                prompt = tok.encode(row[s]["prompt"], add_special_tokens=False)
                item[s] = [prompt.ids, row[s]["answer"]]
            pairs.append(item)
        with args.export.open("x") as out:
            json.dump(pairs, out)


if __name__ == "__main__":
    main()
