"""Replay paired Hula proofs from English only. No generator or model dependencies."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def fingerprint(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


def normalized_prompt(question: str) -> str:
    context, _, query = " ".join(question.lower().split()).partition("true or false:")
    return fingerprint(
        sorted(s.strip() for s in context.split(".") if s.strip()), query.strip()
    )


def family_id(prop: str, left, right) -> str:
    return fingerprint(prop, [sorted(level) for level in zip(left, right, strict=True)])


def partition(family: str, hops: int) -> str:
    """Reserve evaluation families before drawing any training data."""
    if hops >= 4:
        return "test_depth"
    bucket = int(family[:8], 16) % 5
    return {0: "test_in_range", 1: "dev"}.get(bucket, "train")


def _noun(phrase: str) -> str:
    match = re.fullmatch(r"(an?) ([a-z]+)", phrase)
    if not match or (match[1] == "an") != (match[2][0] in "aeiou"):
        raise ValueError(f"invalid class phrase {phrase!r}")
    return match[2]


@dataclass(frozen=True)
class Solution:
    query: str
    negated: bool
    template: str
    # Each path lists the classes encountered before the signed terminal property.
    paths: tuple[tuple[str, ...], tuple[str, ...]]
    subjects: tuple[str, ...]
    initial_fact: str
    steps: list[dict]
    answer: bool
    family: str


def solve(question: str) -> Solution:
    """Check the entire two-chain graph, including the unqueried entity."""
    context, sep, query = question.partition("\nTrue or false: ")
    q = re.fullmatch(r"([A-Z][a-z]+) is (not )?([a-z]+)\.", query)
    if not sep or not q or not context.endswith("."):
        raise ValueError("malformed context or query")
    entity, negation, prop = q.groups()
    facts, rules = {}, {}
    templates, subjects = set(), []
    for slot, clause in enumerate(context[:-1].split(". "), 1):
        if fact := re.fullmatch(r"([A-Z][a-z]+) is (an? [a-z]+)", clause):
            name = fact[1]
            require(name not in facts, "duplicate entity fact")
            facts[name] = (_noun(fact[2]), clause + ".")
            subjects.append(name)
            continue
        if simple := re.fullmatch(r"(Every|Each) ([a-z]+) is (.+)", clause):
            templates.add(simple[1].lower())
            source, dest = simple[2], simple[3]
        elif conditional := re.fullmatch(
            r"If someone is (an? [a-z]+), then they are (.+)", clause
        ):
            templates.add("if_then")
            source, dest = _noun(conditional[1]), conditional[2]
        else:
            raise ValueError(f"malformed rule {clause!r}")
        require(source not in rules, "repeated or contradictory rule")
        rules[source] = (slot, clause + ".", dest)
        subjects.append(source)
    require(len(templates) == 1, "missing or mixed rule templates")
    require(
        len(facts) == 2 and entity in facts,
        "expected two entities including the query subject",
    )
    require(prop not in rules, "property reused as a class")

    def follow(name):
        current, state = facts[name]
        path, proof = [], []
        while True:
            require(current in rules and current not in path, "missing rule or cycle")
            path.append(current)
            slot, rule, dest = rules[current]
            result = f"{name} is {dest}."
            proof.append(
                {
                    "input_fact": state,
                    "rule_id": slot,
                    "rule": rule,
                    "derived_fact": result,
                }
            )
            if dest in (prop, "not " + prop):
                return tuple(path), proof, dest != prop
            current, state = _noun(dest), result

    left, steps, negative = follow(entity)
    right, _, other_negative = follow(next(name for name in facts if name != entity))
    require(
        len(left) == len(right)
        and len(set(left + right)) == len(rules) == 2 * len(left),
        "unequal, overlapping or unused paths",
    )
    require(negative != other_negative, "paths must imply opposite signed properties")
    return Solution(
        query,
        bool(negation),
        templates.pop(),
        (left, right),
        tuple(subjects),
        facts[entity][1],
        steps,
        negative == bool(negation),
        family_id(prop, left, right),
    )


def verify_record(row: dict) -> Solution:
    """Require exact rule citations, intermediate states, polarity and depth."""
    solution = solve(row["question"])
    require(
        type(row["hops"]) is int and row["hops"] == len(solution.steps),
        "wrong hop count",
    )
    require(row["answer"] is solution.answer, "incorrect Boolean answer")
    require(row["initial_fact"] == solution.initial_fact, "wrong starting fact")
    require(
        row["steps"] == solution.steps
        and all(type(s["rule_id"]) is int for s in row["steps"]),
        "proof differs from checked deductions",
    )
    require(row["template_id"] == solution.template, "wrong rule template")
    require(row["family_id"] == solution.family, "wrong family")
    require(row["problem_id"] == fingerprint(row["question"]), "wrong problem ID")
    require(row["pair_id"] == fingerprint("pair", solution.family), "wrong pair ID")
    return solution


def verify_view(row, view, mode):
    """Check the actual text a supervised trainer will consume, including both boundaries."""
    require(mode in ("reason", "direct"), "unknown mode")
    require(view["problem_id"] == row["problem_id"], "unaligned training views")
    prompt = f"<|bos|><|user|>{row['question']}\n<|assistant|><|{mode}|>"
    require(
        view["prefix"] == prompt,
        "prompt differs from the question or leaks supervision",
    )
    proof = ""
    if mode == "reason":
        lines = [row["initial_fact"]]
        for step in row["steps"]:
            lines += [step["rule"], step["derived_fact"]]
        proof = "<think>" + "\n".join(lines) + "</think>"
    expected = proof + f"<answer>{row['answer']}</answer><|eos|>"
    require(view["target"] == expected, "wrong completion or malformed delimiters")


def verify_pair(first: dict, second: dict) -> Solution:
    a, b = verify_record(first), verify_record(second)
    for key in ("pair_id", "family_id", "split", "edit_position", "template_id"):
        require(first[key] == second[key], f"pair mismatch in {key}")
    require(first["problem_id"] != second["problem_id"], "repeated problem ID")
    require(
        a.answer != b.answer and a.query == b.query,
        "expected identical query and flipped label",
    )
    require(a.subjects == b.subjects, "changed sentence order or subjects")
    require(
        Counter(first["question"].split()) == Counter(second["question"].split()),
        "word counts changed",
    )
    k = first["edit_position"]
    require(type(k) is int and 0 <= k < len(a.steps), "out-of-range edit")
    left, right = a.paths
    require(
        b.paths == (left[:k] + right[k:], right[:k] + left[k:]), "wrong swap position"
    )
    x, y = (r["question"].split(". ") for r in (first, second))
    require(
        sum(s != t for s, t in zip(x, y, strict=True)) == 2,
        "expected one two-slot swap",
    )
    return a


def edit_counts(pairs: int, hops: int) -> Counter:
    """Alternate query sign and rotate the extra edits between positions."""
    return Counter((bool(i % 2), (i // 2 + i % 2) % hops) for i in range(pairs))


def verify_dataset(rows, quotas: dict[str, int], split="train") -> dict:
    pending, complete, families, ids, prompts = {}, set(), set(), set(), set()
    counts = Counter()
    for row in rows:
        require(row["split"] == split, "wrong data split")
        pid = row["pair_id"]
        key = normalized_prompt(row["question"])
        require(
            row["problem_id"] not in ids and key not in prompts,
            "duplicate problem or prompt",
        )
        ids.add(row["problem_id"])
        prompts.add(key)
        require(pid not in complete, "more than two members in pair")
        if pid not in pending:
            pending[pid] = row
            continue
        solution = verify_pair(pending.pop(pid), row)
        require(
            partition(solution.family, row["hops"]) == split,
            "reserved family in wrong split",
        )
        require(solution.family not in families, "duplicate family")
        families.add(solution.family)
        complete.add(pid)
        counts[row["hops"], solution.negated, row["edit_position"]] += 1
    require(not pending, "incomplete pair")
    expected = {
        (int(h), sign, k): n
        for h, total in quotas.items()
        for (sign, k), n in edit_counts(total, int(h)).items()
    }
    require(counts == expected, "incorrect depth, query sign or edit quotas")
    return {
        "pairs": len(complete),
        "prompts": len(ids),
        "deductions": sum(2 * h * n for (h, _, _), n in counts.items()),
        "pairs_by_edit": {
            f"{h}/{int(sign)}/{k}": n for (h, sign, k), n in sorted(counts.items())
        },
    }


def verify_release(root: Path) -> dict:
    manifest = json.loads((root / "manifest.json").read_text())

    def records():
        with (
            (root / "train.jsonl").open() as stream,
            (root / "reason.jsonl").open() as reason,
            (root / "direct.jsonl").open() as direct,
        ):
            for raw, proof, answer in zip(stream, reason, direct, strict=True):
                row = json.loads(raw)
                verify_view(row, json.loads(proof), "reason")
                verify_view(row, json.loads(answer), "direct")
                yield row

    report = verify_dataset(records(), manifest["train_pairs_by_hop"])
    for field, value in report.items():
        require(
            manifest["splits"]["train"][field] == value,
            f"incorrect manifest field {field}",
        )
    for path, digest in manifest["files"].items():
        with (root / path).open("rb") as stream:
            require(
                hashlib.file_digest(stream, "sha256").hexdigest() == digest,
                f"hash mismatch for {path}",
            )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "release", type=Path, help="Directory containing manifest.json and train.jsonl"
    )
    print(json.dumps(verify_release(parser.parse_args().release), indent=2))
