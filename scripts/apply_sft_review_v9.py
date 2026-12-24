"""Replay the v8 Lua solution and assistant theme review, then validate and export v9."""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import apply_sft_review as base
from scripts import apply_sft_review_v8 as prior
from scripts import audit_sft_diversity as diversity
from scripts import generate_assistant_sft as gen
from scripts import generate_lua_sft as lua
from scripts import validate_sft as audit

LEDGER = base.LEDGER.with_name("expansion_v9.json")
OUT = audit.DATA / "sft_reviewed_v9"
QUEUE = prior.OUT / "diversity/pairs.csv"
SIGNALS = {"lua": "similar_solution", "assistant": "shared_theme"}
BATCHES = ("tests", "code", "assistant")
RULES = {
    "exact",
    "json_value",
    "contains",
    "avoid",
    "question",
    "sentences",
    "lines",
    "max_words",
    "exact_words",
    "start",
    "verbs",
    "line_words",
}


def selected(path):
    """A pair can have several reasons. Match the requested reason exactly."""
    with path.open(encoding="utf-8", newline="") as f:
        return [
            (p["dataset"], p["left"], p["right"])
            for p in csv.DictReader(f)
            if SIGNALS.get(p["dataset"]) in p["reasons"].split()
        ]


def components(pairs):
    neighbors = defaultdict(set)
    for a, b in pairs:
        neighbors[a].add(b)
        neighbors[b].add(a)
    groups = []
    while neighbors:
        pending = [next(iter(neighbors))]
        group = set()
        while pending:
            key = pending.pop()
            if key not in group:
                group.add(key)
                pending.extend(neighbors.pop(key))
        groups.append(sorted(group))
    return sorted(groups, key=lambda group: (-len(group), group[0]))


def assignments(ledger):
    if lua.digest(QUEUE.read_bytes()) != ledger["pairs_sha256"]:
        raise ValueError("Source diversity audit changed")
    pairs = selected(QUEUE)
    if (
        Counter(ds for ds, _, _ in pairs) != {"lua": 90, "assistant": 77}
        or len(set(pairs)) != 167
    ):
        raise ValueError("Incomplete pair queue")
    owners = {}
    for ds in SIGNALS:
        groups = components([(a, b) for dataset, a, b in pairs if dataset == ds])
        for i, ids in enumerate(groups, 1):
            name = ds[0].upper() + str(i)
            group = ledger["groups"].get(name, {})
            if (
                group.get("ids") != ids
                or not group.get("reason", "").strip()
                or group.get("batch")
                not in (("assistant",) if ds == "assistant" else ("tests", "code"))
                or all(k in ledger["changes"] for k in ids)
            ):
                raise ValueError(
                    f"Missing review, changed members or no retained example in {name}"
                )
            owners.update(dict.fromkeys(ids, name))
    if (
        set(owners.values()) != ledger["groups"].keys()
        or not ledger["changes"].keys() <= owners.keys()
    ):
        raise ValueError("Unknown group or replacement outside review")
    return pairs, owners


def assistant_row(row, patch, tok):
    ds, n, old, _ = row
    key = old["id"]
    multi = old["primary_intent"] == "multi_turn"
    turns = (
        ["user", "first_answer", "followup", "answer"] if multi else ["user", "answer"]
    )
    private = patch["private"]
    required = {"criterion", "checks"}
    if multi:
        required.update({"first_checks", "requires_revision"})
    if (
        patch.keys() != {"topic", "difficulty", "reason", "private", *turns}
        or private.keys() != required
        or not private["criterion"].strip()
        or patch["difficulty"] not in {"easy", "medium", "hard"}
        or not patch["topic"].strip()
        or not patch["reason"].strip()
    ):
        raise ValueError(f"Invalid replacement or grading fields at {key}")
    for name in ("checks", "first_checks") if multi else ("checks",):
        rules = private[name]
        if not isinstance(rules, dict) or not rules or rules.keys() - RULES:
            raise ValueError(f"Missing or unsupported rules at {key}")
    if multi and private["requires_revision"] is not True:
        raise ValueError(f"Missing revision check at {key}")
    messages = [
        {"role": m["role"], "content": patch[field]}
        for m, field in zip(old["messages"], turns, strict=True)
    ]
    if any(a == b for a, b in zip(old["messages"], messages, strict=True)):
        raise ValueError(f"Partial replacement at {key}")
    record = {
        k: old[k] for k in ("id", "split", "primary_intent", "check_id", "execution")
    }
    record.update(
        topic=patch["topic"],
        difficulty=patch["difficulty"],
        messages=messages,
        tokens=gen.measure(messages, tok),
        review_status="diversity_reviewed",
        edits=[patch["reason"]],
    )
    return ds, n, record, {"id": key, **private}


# Keep implementations and tests of the same contract in one split.
RELATED = {
    "I345": "rotation",
    "T169": "rotation",
    "I245": "interleave",
    "T185": "interleave",
}


def substitute(row, patch, batch, tok, author):
    ds, n, old, _ = row
    key = old["id"]
    if n <= 100 or (batch == "assistant") != (ds == "assistant"):
        raise ValueError(f"Unexpected batch or pilot edit at {key}")
    if ds == "lua":
        new = prior.substitute(row, patch, batch, tok, author=author)
    else:
        new = assistant_row(row, patch, tok)
    record = new[2]
    record["family_id"] = f"{ds}-v9-{RELATED.get(key, key)}"
    record["provenance"] = {
        "provider": "Codex",
        "model": author,
        "review": "Codex expansion_v9",
        "batch": batch,
        "replaces_v8": gen.digest(old["messages"]),
    }
    return new


def prepare(ledger, tok):
    pairs, owners = assignments(ledger)
    rows = base.load_rows(dict(ledger, changes={}), tok, source=prior.OUT, batches={})
    changes = ledger["changes"]
    if not set(ledger["codex_authored"]) <= changes.keys() or not owners.keys() <= {
        r["id"] for _, _, r, _ in rows
    }:
        raise ValueError("Unexpected authorship or unknown source IDs")
    for i, row in enumerate(rows):
        key = row[2]["id"]
        if key in changes:
            batch = ledger["groups"][owners[key]]["batch"]
            author = "Codex" if key in ledger["codex_authored"] else prior.MODEL
            rows[i] = substitute(row, changes[key], batch, tok, author)
    repeated = {
        key for ids in prior.shapes(rows).values() for key in ids
    } & changes.keys()
    if repeated:
        raise ValueError(
            f"Repeated Lua solution shapes in replacements: {sorted(repeated)}"
        )
    return rows, pairs, owners


def export(rows, ledger):
    base.export(
        rows,
        ledger,
        destination=OUT,
        ledger_path=LEDGER,
        scope="Reviewed Lua and general assistant diversity batches. Supervise the last answer and EOS.",
    )
    for ds in SIGNALS:
        for scope in ("expansion_900", "candidates_1000"):
            path = OUT / f"{ds}_sft" / scope / "manifest.json"
            meta = json.loads(path.read_text())
            meta["model"] = "mixed"
            meta["models"] = dict(
                Counter(
                    r["provenance"]["model"]
                    for dataset, n, r, _ in rows
                    if dataset == ds and (n > 100 or scope == "candidates_1000")
                )
            )
            gen.atomic(path, json.dumps(meta, indent=2) + "\n")


def report(ledger, rows, pairs, owners, results):
    root = OUT / "sft_validation"
    audit.report(rows, results, root / "all", "all")
    expansion = [(ds, n - 100, r, c) for ds, n, r, c in rows if n > 100]
    audit.report(
        expansion,
        [dict(r, line=r["line"] - 100) for r in results if r["line"] > 100],
        root / "expansion",
        "expansion",
    )
    changes = ledger["changes"]
    current = set(selected(OUT / "diversity/pairs.csv"))
    lines = [
        "# V9 pair review",
        "",
        f"Reviewed {len(pairs)} pairs in {len(ledger['groups'])} groups covering {len(owners)} conversations. Replaced {len(changes)} and retained {len(owners) - len(changes)}. Both 100-row pilots are unchanged.",
        "",
        "| Review | V8 pairs | Rows reviewed | Replacements | V9 pairs | V9 pairs involving replacements |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for ds, signal in SIGNALS.items():
        ids = {k for dataset, a, b in pairs if dataset == ds for k in (a, b)}
        after = [(a, b) for dataset, a, b in current if dataset == ds]
        changed = sum(a in changes or b in changes for a, b in after)
        lines.append(
            f"| {ds} · {signal} | {sum(dataset == ds for dataset, _, _ in pairs)} | {len(ids)} | {len(ids & changes.keys())} | {len(after)} | {changed} |"
        )
    lines.extend(
        [
            "",
            "The [pair decisions](decisions.csv) track every original pair by ID. A retained pair can teach different requirements. Topic scores can shift when the corpus changes, even for unchanged prompts. See the [fresh audit](diversity/report.md) and [full validation](sft_validation/all/report.md).",
            "",
        ]
    )
    with (OUT / "decisions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "dataset",
                "group",
                "left",
                "right",
                "replaced_ids",
                "still_matches",
                "rationale",
            ]
        )
        for ds, a, b in pairs:
            label = owners[a]
            writer.writerow(
                [
                    ds,
                    label,
                    a,
                    b,
                    " ".join(k for k in (a, b) if k in changes),
                    (ds, a, b) in current,
                    ledger["groups"][label]["reason"],
                ]
            )
    for batch in BATCHES:
        groups = {k: g for k, g in ledger["groups"].items() if g["batch"] == batch}
        count = sum(k in changes for g in groups.values() for k in g["ids"])
        lines.extend([f"## {batch.title()} batch · {count} replacements", ""])
        for name, g in groups.items():
            kept = ", ".join(k for k in g["ids"] if k not in changes)
            lines.extend([f"### {name} · retained {kept}", "", g["reason"], ""])
            for key in g["ids"]:
                if key in changes:
                    item = changes[key]
                    lines.append(f"- **{key}** · {item['topic']} — {item['reason']}")
            lines.append("")
    gen.atomic(OUT / "review.md", "\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=6)
    args = parser.parse_args()
    ledger = json.loads(LEDGER.read_text(), object_pairs_hook=gen.unique_keys)
    tok = audit.tokenizer()
    rows, pairs, owners = prepare(ledger, tok)
    for batch in BATCHES:
        subset = [
            row
            for row in rows
            if row[2]["id"] in ledger["changes"]
            and ledger["groups"][owners[row[2]["id"]]]["batch"] == batch
        ]
        print(f"Validating {batch} batch", flush=True)
        prior.verify(subset, tok, args.workers)
    results = prior.verify(rows, tok, args.workers)
    export(rows, ledger)
    diversity.run(OUT, OUT / "diversity")
    report(ledger, rows, pairs, owners, results)
    print(OUT / "review.md")


if __name__ == "__main__":
    main()
