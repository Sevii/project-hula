"""Frozen, tokenizer-independent prompts. Grading keys are loaded separately."""

import hashlib
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from ..manifest import digest, records

VERSION = "math_lua_v1"
DEFAULT = Path("data/eval") / VERSION
BBH = ("boolean_expressions", "logical_deduction_three_objects", "tracking_shuffled_objects_three_objects")
CORE = ("gsm8k", *BBH, "mbpp-lua")
LUA = ("mbpp-lua", "humaneval-lua")
DIAG = ("sum2", "sum5", "swap1", "swap3", "lua_literal", "lua_expression")
SIZES = dict(
    zip((*CORE, "humaneval-lua", *DIAG), (1319, 250, 250, 250, 397, 161, *([16] * 6)), strict=True)
)
SPLITS = ("smoke", "pilot", "confirm", "full", "diagnostics", "humaneval", "bbh3")
# Native-runner diagnostics derived from pilot IDs, outside the frozen manifest.
CHOICE_SPLITS = ("choice-shuffle", "choice-orders")
CHOICE_LABELS = ("(A)", "(B)", "(C)")
ORDERS = tuple("".join(order) for order in itertools.permutations("ABC"))
CONSTANT = dict(zip(BBH, ("True", "(B)", "(B)"), strict=True))
LUA_STOPS = ["\nlocal", "\nfunction", "\n--"]
POLICY = {
    "gsm8k": (256, ["Q:", "</s>", "<|im_end|>"]),
    **{t: (16, ["\n"]) for t in (*BBH, *DIAG)},
    **{t: (256, LUA_STOPS) for t in LUA},
    "lua_expression": (32, ["\n"]),
    "bbh3": (256, ["\n\n"]),
}


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def line(row):
    return json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(line(row))


def split_ids(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["task"]][row["group"]].append(row["id"])
    smoke, pilot, confirm, diag, human, bbh3 = [], [], [], [], [], []
    for task in SIZES:
        ordered = sorted(groups[task], key=lambda g: sha(f"1729|{task}|{g}"))
        chosen = []
        for group in ordered:
            ids = sorted(groups[task][group])
            if task in DIAG:
                diag.extend(ids)
            elif task == "humaneval-lua":
                human.extend(ids)
            elif len(chosen) + len(ids) <= 100:
                chosen.extend(ids)
            else:
                confirm.extend(ids)
        if task in CORE:
            if len(chosen) != 100:
                raise ValueError(f"Insufficient groups for {task}")
            pilot.extend(chosen)
            smoke.extend(chosen[:5])
            if task in BBH:
                bbh3.extend(chosen)
    return {
        "smoke": smoke,
        "pilot": pilot + diag,
        "confirm": confirm,
        "full": pilot + confirm,
        "diagnostics": diag,
        "humaneval": human,
        "bbh3": bbh3,
    }


def choice_variants(item, split, seed):
    """Order letters identify the original options now displayed at A, B and C."""
    stem, sep, block = item["prompt"].rpartition("\nOptions:\n")
    match = re.fullmatch(r"\(A\) (.+)\n\(B\) (.+)\n\(C\) (.+)\nA:", block)
    if not sep or not match or len(set(match.groups())) != 3:
        raise ValueError(f"Malformed choice options for {item['id']}")
    options = dict(zip("ABC", match.groups(), strict=True))
    # Hash per question so filtering or changing the batch order cannot affect the shuffle.
    orders = sorted(ORDERS, key=lambda order: sha(f"{seed}|{item['id']}|{order}"))
    if split == "choice-shuffle":
        orders = orders[:1]
    for order in orders:
        lines = [f"({label}) {options[orig]}" for label, orig in zip("ABC", order, strict=True)]
        yield dict(
            item,
            id=f"{item['id']}:{order}",
            source_id=item["id"],
            option_order=order,
            prompt=stem + sep + "\n".join(lines) + "\nA:",
        )


def load_prompts(folder, split, *, seed=1729):
    manifest = json.loads((folder / "manifest.json").read_text())
    path = folder / "prompts.jsonl"
    if (
        manifest["version"] != VERSION
        or manifest["policy"] != json.loads(line(POLICY))
        or digest(path) != manifest["prompts"]
    ):
        raise ValueError("Incompatible manifest or changed prompts")
    rows = list(records(path))
    index = {row["id"]: row for row in rows}
    if len(index) != len(rows) or Counter(row["task"] for row in rows) != SIZES:
        raise ValueError("Prompt coverage mismatch")
    if manifest["splits"] != split_ids(rows):
        raise ValueError("Invalid or changed split IDs")
    selected = []
    source_split = "pilot" if split in CHOICE_SPLITS else split
    for identity in manifest["splits"][source_split]:
        item = index[identity]
        if set(item) != {"id", "group", "task", "prompt"} or not item["prompt"].strip():
            raise ValueError("Malformed public prompt")
        task = item["task"]
        cap, stops = POLICY["bbh3" if split == "bbh3" else task]
        text = item["prompt"]
        if split == "bbh3":
            spec = manifest["examples"][task]
            question = text.removeprefix(spec["description"] + "Q: ").removesuffix("\nA:")
            text = spec["prefix"] + spec["template"].replace("{{input}}", question)
        prompt = dict(item, prompt=text, cap=cap, stops=stops)
        if split in CHOICE_SPLITS:
            if task in BBH[1:]:
                selected.extend(choice_variants(prompt, split, seed))
        else:
            selected.append(prompt)
    return manifest, selected


def load_keys(folder, manifest, prompts=()):
    path = folder / "keys.jsonl"
    if digest(path) != manifest["keys"]:
        raise ValueError("Changed grading keys")
    rows = list(records(path))
    keys = {row["id"]: row for row in rows}
    ids = set(
        manifest["splits"]["full"] + manifest["splits"]["diagnostics"] + manifest["splits"]["humaneval"]
    )
    if len(keys) != len(rows) or set(keys) != ids:
        raise ValueError("Missing, extra or duplicate key")
    for item in prompts:
        if "option_order" in item:
            key = keys[item["source_id"]]
            original = "ABC"[CHOICE_LABELS.index(key["answer"])]
            position = item["option_order"].index(original)
            keys[item["id"]] = dict(key, id=item["id"], answer=CHOICE_LABELS[position])
    return keys
