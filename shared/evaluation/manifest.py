"""Freeze both suites together. No network access or live training state needed."""

import argparse
import hashlib
import io
import itertools
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import zstandard
from tokenizers import Tokenizer

from .python_tasks import problems

VERSION = "hula-1"
MIX = {"prose": 0.6, "code": 0.3, "synth": 0.1}
LENGTHS = (128, 256, 512, 1024)
HOPS = (2, 4, 6, 8, 10)
LANGS = ("Python", "Java", "TypeScript", "Ruby")
FAMILIES = ("arithmetic", "perm_s5", "var_tracking", "pointer_chasing", "dyck_counter")
BLIMP = ("regular_plural_subject_verb_agreement_1", "anaphor_number_agreement")
GYM = ("chain_sum", "letter_counting", "spell_backward")
ROOMS = ("bathroom", "bedroom", "garden", "hallway", "kitchen", "office")
CAP = {
    "synth": 24,
    "grid": 24,
    "edit": 24,
    "babi": 12,
    "gym": 12,
    "lambada": 16,
    "code": 64,
    "prose": 64,
    "expression": 24,
    "body": 64,
}


def quotas():
    """Per stratum (Quick, Mid). Group names also define the reporting hierarchy."""
    q = {
        "prose": (4, 16),
        "lambada": (64, 512),
        "hellaswag": (0, 256),
        "expression": (4, 24),
        "body": (4, 24),
    }
    for domain in MIX:
        q[f"loss/{domain}"] = (2, 32)
    for split in ("id", "ood"):
        for family in FAMILIES:
            q[f"synth/{split}/{family}"] = (10, 100)
    for length in LENGTHS:
        for depth in HOPS:
            q[f"grid/{length}/{depth}"] = (4, 50)
    for depth in (2, 8):
        q[f"edit/{depth}"] = (0, 64)
    for task in ("qa1", "qa2", "qa3", "qa6"):
        q[f"babi/{task}"] = (12, 96)
    for task in GYM:
        for level in ("easy", "hard"):
            q[f"gym/{task}/{level}"] = (8, 64)
    for name in BLIMP:
        q[f"blimp/{name}"] = (32, 256)
    for lang in LANGS:
        q[f"code/{lang}"] = (4, 32)
    return q


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def records(path):
    with Path(path).open("rb") as f:
        stream = zstandard.ZstdDecompressor().stream_reader(f) if path.suffix == ".zst" else f
        for line in io.TextIOWrapper(stream):
            if line.strip():
                yield json.loads(line)


def graph(rng, depth, edges):
    """Build two paths plus independent distractors. Derive labels by walking the rendered graph."""
    nodes = iter(f"n{x:03}" for x in rng.sample(range(1000), 1000))
    pairs = []
    starts = []
    for _ in range(2):
        path = [next(nodes) for _ in range(depth + 1)]
        pairs.extend(itertools.pairwise(path))
        starts.append(path[0])
    pairs.extend((next(nodes), next(nodes)) for _ in range(edges - len(pairs)))
    a, b = pairs[-2:]
    rng.shuffle(pairs)
    edited = dict(pairs)
    edited[a[0]], edited[b[0]] = b[1], a[1]

    def walk(edges, start):
        mapping = dict(edges)
        prompt = (
            "PTR:" + "".join(f" {u}>{v};" for u, v in mapping.items()) + f" | START={start} HOPS={depth} ="
        )
        node = start
        for _ in range(depth):
            node = mapping[node]
        return {"prompt": prompt, "target": node}

    first, second, control = walk(pairs, starts[0]), walk(pairs, starts[1]), walk(edited.items(), starts[0])
    assert first["target"] != second["target"] and first["target"] == control["target"]
    return dict(**first, other=second, control=control)


def code_lines(path, rng, tok):
    seen = set()
    for doc in records(path):
        parts = re.split(r"(?m)^# repo: [^\n]+\n# file: [^\n]+\n# lang: ([^\n]+)\n\n", doc["text"])
        if len(parts) // 2 != doc["meta"]["file_count"]:
            raise ValueError("Cannot identify holdout file boundaries")
        for lang, src in zip(parts[1::2], parts[2::2]):
            if lang not in LANGS:
                continue
            candidates = list(re.finditer(r"(?m)^.+\n", src))
            rng.shuffle(candidates)
            for match in candidates:
                target = match[0]
                line = target.strip()
                if (
                    match.start() < 256
                    or line in seen
                    or not 8 <= len(line) <= 60
                    or line.startswith(("#", "//", "/*", "*", "import ", "package ", "from "))
                    or not re.search("[a-zA-Z]", line)
                    or len(tok.encode(target).ids) > 64
                ):
                    continue
                ids = tok.encode(src[: match.start()]).ids[-512:]
                seen.add(line)
                yield f"code/{lang}", {"prefix": ids, "target": target}
                break


def bucket(prompt):
    if prompt.startswith("CALC:"):
        return "chain" if "(" in prompt else prompt.split()[2]
    if prompt.startswith("PERM5:"):
        return "all" if "ALL" in prompt else "one"
    if prompt.startswith(("STACK:", "CNT(")):
        return prompt[:3]
    return "all"


def build(args):
    from shared.data import DomainShardStream

    tok = Tokenizer.from_file(str(args.tokenizer))
    eos = tok.token_to_id("<|eos|>")
    if eos is None:
        raise ValueError("Missing EOS")
    rng = random.Random(args.seed)
    sources = {}
    pools = defaultdict(lambda: defaultdict(list))
    rejects = Counter()
    seen = set()

    def rows(path):
        sources[path.name] = digest(path)
        return records(path)

    def add(group, item, stratum="all"):
        kind = group.split("/")[0]
        if kind != "loss":
            for variant in [item] + [item[k] for k in ("other", "control") if k in item]:
                prefix = variant.get("prefix") or tok.encode(variant["prompt"]).ids or [eos]
                space = max(
                    [CAP.get(kind, 0)]
                    + [
                        len(tok.encode(" " + x).ids)
                        for x in variant.get("choices", [variant.get("target", "")])
                    ]
                )
                if len(prefix) + space > 4096:
                    rejects["context"] += 1
                    return
                key = fingerprint([prefix, variant.get("choices")])
                if key in seen:
                    rejects["duplicate"] += 1
                    return
                seen.add(key)
                variant["length"] = len(prefix)
        pools[group][stratum].append(item)

    calibration = {}
    for d in MIX:
        sub = args.data_dir / d / "val"
        stream = DomainShardStream(sub, 4096)
        sources[f"{d}/manifest"] = digest(sub / "manifest.json")
        if (
            stream.manifest.get("eos_id", eos) != eos
            or stream.manifest.get("vocab_size", tok.get_vocab_size()) != tok.get_vocab_size()
        ):
            raise ValueError(f"{d} tokenizer mismatch")
        if stream.num_blocks < 33:
            raise ValueError(f"Need 33 validation blocks of 4096 tokens in {sub}")
        # Keep one extra block per domain for disjoint calibration.
        blocks = rng.sample(range(stream.num_blocks), 33)
        for i, b in enumerate(blocks):
            ids = stream._read_slice(b * 4096, 4097).tolist()
            if max(ids) >= tok.get_vocab_size():
                raise ValueError(f"{d} vocabulary mismatch")
            if not i:
                calibration[d] = ids[:-1]
            else:
                add(f"loss/{d}", {"offset": b * 4096, "ids": ids})
        if d == "prose":
            # Start after EOS. Only take one prefix per document.
            for b in range(stream.num_blocks - 1):
                if b in (blocks[0], blocks[0] - 1):
                    continue
                ids = stream._read_slice(b * 4096, 4096 + 128).tolist()
                for i, x in enumerate(ids[:4096]):
                    if x == eos and eos not in ids[i + 1 : i + 129]:
                        add("prose", {"prefix": ids[i + 1 : i + 129]})
                if len(pools["prose"]["all"]) >= 128:
                    break
    forbidden = set()
    if args.synth_train:
        for file in sorted(args.synth_train.glob("*.jsonl.zst")):
            for row in rows(file):
                forbidden.add(hashlib.sha256(row["text"].rsplit(" ", 1)[0].encode()).digest())
        if not forbidden:
            raise ValueError("Empty synthetic training corpus")
    for split in ("id", "ood", "grid"):
        name = "pointer_grid" if split == "grid" else "val_" + split
        for r in rows(args.synth_eval_dir / (name + ".jsonl")):
            prompt = r["prompt"]
            if forbidden and hashlib.sha256(prompt.encode()).digest() in forbidden:
                rejects["training"] += 1
                continue
            group = (
                f"grid/{r['target_tokens']}/{r['hops']}" if split == "grid" else f"synth/{split}/{r['task']}"
            )
            add(group, {"prompt": prompt, "target": r["answer"]}, bucket(prompt))
    for depth in (2, 8):
        sample = graph(rng, depth, 40)
        edges = max(20, round(40 * 512 / len(tok.encode(sample["prompt"]).ids)))
        for _ in range(64):
            add(f"edit/{depth}", graph(rng, depth, edges))
    for r in rows(args.sources / "babi.jsonl"):
        question = f"Question: {r['question'].strip()}\nAnswer:"
        add(
            "babi/" + r["task"],
            {"prompt": r["story"] + "\n" + question, "blind": question, "target": r["target"]},
            r["target"],
        )
    for r in rows(args.sources / "gym.jsonl"):
        add(
            f"gym/{r['task']}/{r['level']}",
            {
                "prompt": r["demo"] + "Q: " + r["question"] + "\nA:",
                "target": r["target"],
                "metadata": r["metadata"],
            },
        )
    for r in rows(args.sources / "harness.jsonl"):
        group = r.pop("task")
        if group == "blimp":
            group += "/" + r.pop("name")
        add(group, r)
    sources["holdout"] = digest(args.holdout)
    for group, item in code_lines(args.holdout, rng, tok):
        add(group, item)
    for group, item in problems():
        add(group, item)
    items = []
    for group, (quick, mid) in quotas().items():
        parts = pools[group]
        required = {
            "arithmetic": {"+", "-", "*", "mod", "chain"},
            "perm_s5": {"one", "all"},
            "dyck_counter": {"STA", "CNT"},
        }
        family = group.split("/")[-1]
        if family in required and set(parts) != required[family]:
            raise ValueError(f"Missing task variants in {group}")
        if group.startswith("babi/"):
            expected = ("yes", "no") if group.endswith("qa6") else ROOMS
            if set(parts) != set(expected):
                raise ValueError(f"Missing answer category in {group}")
        if not parts or mid % len(parts) or quick % len(parts):
            raise ValueError(f"Invalid strata for {group}: {list(parts)}")
        for key, data in sorted(parts.items()):
            n = mid // len(parts)
            if len(data) < n:
                raise ValueError(f"{group} {key}: need {n}, have {len(data)}")
            if group not in ("body", "expression"):
                rng.shuffle(data)
            if group.startswith("grid/"):
                # Keep actual lengths near each nominal row's median, irrespective of depth.
                row = group.rsplit("/", 1)[0]
                lengths = sorted(x["length"] for h in HOPS for x in pools[f"{row}/{h}"]["all"])
                median = lengths[len(lengths) // 2]
                data.sort(key=lambda x: abs(x["length"] - median))
            for i, item in enumerate(data[:n]):
                item.update(group=group, quick=i < quick // len(parts), stratum=key)
                item["id"] = fingerprint(item)
                items.append(item)
    return {
        "version": VERSION,
        "seed": args.seed,
        "tokenizer": digest(args.tokenizer),
        "tokenizer_json": args.tokenizer.read_bytes().decode(),
        "sources": sources,
        "calibration": calibration,
        "items": items,
        "rejected": dict(rejects),
        "overlap": {"synthetic": "checked" if forbidden else "unverified", "other": "unverified"},
    }


def validate(manifest, suite):
    if manifest["version"] != VERSION:
        raise ValueError("Manifest version mismatch")
    all_items = manifest["items"]
    if len({x["id"] for x in all_items}) != len(all_items):
        raise ValueError("Duplicate item IDs")
    if any(x["id"] != fingerprint({k: v for k, v in x.items() if k != "id"}) for x in all_items):
        raise ValueError("Manifest item contents changed")
    for idx in [1, 0]:
        items = [x for x in all_items if idx or x["quick"]]
        actual = Counter(x["group"] for x in items)
        expected = Counter({k: v[idx] for k, v in quotas().items()})
        if actual != expected:
            raise ValueError(f"Invalid quotas: missing {expected - actual}, excess {actual - expected}")
    return items if suite == "quick" else all_items


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data-dir", "tokenizer", "synth-eval-dir", "sources", "holdout", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--synth-train", type=Path)
    p.add_argument("--seed", type=int, default=1729)
    args = p.parse_args()
    manifest = build(args)
    for suite in ("quick", "mid"):
        print(suite, len(validate(manifest, suite)), "base items")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(manifest, f, sort_keys=True)
    print(args.out, digest(args.out), manifest["rejected"], manifest["overlap"])


if __name__ == "__main__":
    main()
