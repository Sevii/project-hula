"""Reproducible development set. Never pass a case dictionary to the policy."""

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .conversation import scenario
from .reading import reviewed_books, synthetic
from .worlds import INTERFACES, world

VERSION = "context-trial-1"
TOKENIZER = Path("data/lua_sft/tokenizer.json")
DEFAULT = Path("data/eval/context_v1/trial")
EDITS = ("base", "change", "control")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))


def fingerprint(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(encode(obj) + "\n")
    temp.replace(path)


def generate(seed, books):
    cases = []

    def add(track, group, edit, record):
        identity = fingerprint([VERSION, seed, track, group, edit])[:20]
        cases.append(dict(id=identity, track=track, group=group, edit=edit, **record))

    for name, fn, total in (
        ("conversation", scenario, 90),
        ("synthetic", synthetic, 100 - len(books) // 3),
        ("world", world, 50),
    ):
        for i in range(total):
            group = f"{name}-{i}"
            edits = ("single",) if name == "conversation" and i >= 80 else EDITS
            for edit in edits:
                record = fn(random.Random(f"{seed}-{group}"), i, edit)
                for track in INTERFACES if name == "world" else (name,):
                    add(track, group, edit, record)
    for book in books:
        add("books", "book-" + book["source_id"], "single", book)
    random.Random(seed).shuffle(cases)
    return cases


def validate(cases):
    counts = Counter(c["track"] for c in cases)
    if len(cases) != 1000 or len({c["id"] for c in cases}) != 1000:
        raise ValueError("Expected 1,000 unique episodes")
    if (
        counts["conversation"] != 250
        or counts["books"] + counts["synthetic"] != 300
        or any(counts[t] != 150 for t in INTERFACES)
    ):
        raise ValueError("Incorrect track counts")
    variants = defaultdict(dict)
    shared = defaultdict(list)
    for c in cases:
        if c["track"] == "conversation":
            if len({path[0][1] for path in c["paths"]}) != len(c["paths"]):
                raise ValueError("Ambiguous branch")
            answers = {path[-1][1] for path in c["paths"]}
            if len(answers) != 1:
                raise ValueError("Cannot compare final answers across branches")
            answer = answers.pop()
        else:
            answer = c["answer"]
        if c["track"] in INTERFACES:
            shared[c["group"], c["edit"]].append(
                fingerprint({k: v for k, v in c.items() if k not in {"id", "track"}})
            )
        if c["edit"] != "single":
            variants[c["track"], c["group"]][c["edit"]] = answer
    if any(len(v) != 3 or len(set(v)) != 1 for v in shared.values()):
        raise ValueError("Interface fixtures differ")
    for key, v in variants.items():
        if (
            set(v) != set(EDITS)
            or v["base"] == v["change"]
            or v["base"] != v["control"]
        ):
            raise ValueError(f"Broken matched group {key}")
    return dict(counts)


def build(folder, seed, tokenizer, books=None):
    cases = generate(seed, reviewed_books(books))
    meta = {
        "version": VERSION,
        "seed": seed,
        "counts": validate(cases),
        "tokenizer": digest(tokenizer),
        "books": digest(books) if books else None,
        "roster": fingerprint(cases),
    }
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    (folder / "cases.jsonl").write_text("".join(encode(c) + "\n" for c in cases))
    save(folder / "manifest.json", meta)
    return meta


def load(folder, tokenizer):
    meta = json.loads((folder / "manifest.json").read_text())
    cases = [json.loads(s) for s in (folder / "cases.jsonl").read_text().splitlines()]
    if (
        meta["version"] != VERSION
        or meta["tokenizer"] != digest(tokenizer)
        or meta["roster"] != fingerprint(cases)
    ):
        raise ValueError("Bundle version, tokenizer or case digest mismatch")
    if validate(cases) != meta["counts"]:
        raise ValueError("Incorrect manifest")
    return meta, cases
