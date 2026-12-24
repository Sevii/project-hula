"""Read-only, offline validation and triage of Hula SFT exports."""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_build.build_corpus import check_secret_content
from scripts import generate_assistant_sft as gen
from scripts import generate_lua_sft as lua
from scripts.expand_sft import WASM, tokenizer
from scripts.review_sft_sample import SEED
from scripts.sft_assistant_checks import validate_assistant
from scripts.sft_contract_checks import assistant_contracts, lua_contracts
from scripts.sft_lua_checks import validate_lua

LEVELS = ["fail", "review", "grader", "unflagged"]
DATA = gen.ROOT / "data"


def read_bundle(folder, ds):
    meta = json.loads((folder / "manifest.json").read_text())

    def load(name):
        raw = (folder / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != meta["sha256"][name]:
            raise ValueError(f"Checksum mismatch in {folder / name}")
        return [
            json.loads(line, object_pairs_hook=gen.unique_keys)
            for line in raw.splitlines()
        ]

    records, checks, pairs = map(
        load, ["records.jsonl", "checks.jsonl", "candidates.jsonl"]
    )
    if not (
        meta["dataset"] == ds
        and len(records) == len(checks) == len(pairs) == meta["count"] > 0
    ):
        raise ValueError(f"Dataset or row count mismatch in {folder}")
    if meta["tokenizer_sha256"] != lua.digest(gen.TOKENIZER.read_bytes()):
        raise ValueError("Tokenizer mismatch")
    if ds == "lua" and meta["lua_wasm_sha256"] != lua.digest(WASM.read_bytes()):
        raise ValueError("Lua worker mismatch")
    if Counter(r["primary_intent"] for r in records) != meta["counts"]:
        raise ValueError("Category counts differ from manifest")
    for n, (r, c, pair) in enumerate(zip(records, checks, pairs), 1):
        key = r["id"]
        if (
            c["id"] != key
            or r["check_id"] != key
            or pair != {"id": key, "messages": r["messages"]}
        ):
            raise ValueError(f"Misaligned row in {folder} at line {n}")
        yield ds, n, r, c


def select(rows, scope):
    if scope != "sample":
        return rows
    groups = defaultdict(list)
    for ds, _, r, _ in rows:
        key = r["id"]
        groups[ds, r["primary_intent"]].append((lua.digest((SEED + key).encode()), key))
    keys = {k for g in groups.values() for _, k in sorted(g)[: len(g) // 15]}
    return [row for row in rows if row[2]["id"] in keys]


def validate(row, tok, *, contracts=True):
    ds, n, r, c = row
    key = r["id"]
    ran = ["structure"]
    issues = []

    def flag(level, rule, detail, probe=None):
        issue = {"level": level, "rule": rule, "detail": detail}
        if probe:
            issue["probe"] = probe
        issues.append(issue)

    intent = r["primary_intent"]
    messages = r["messages"]
    expected = ["user", "assistant"] * (2 if intent == "multi_turn" else 1)
    if ds == "lua":
        category = lua.INTENTS.get(key[:1])
        pattern = r"[IFETPXC]\d+"
    else:
        category = gen.CATEGORIES.get(key[3:4], (None,))[0]
        pattern = r"GA-[A-Z]\d+"
    if not re.fullmatch(pattern, key) or intent != category or r["split"] != "train":
        flag("fail", "identity", "ID, split or category is inconsistent.")
    if (
        not isinstance(messages, list)
        or len(messages) != len(expected)
        or any(
            not isinstance(m, dict)
            or set(m) != {"role", "content"}
            or m["role"] != role
            or not isinstance(m["content"], str)
            or not m["content"].strip()
            for m, role in zip(messages, expected)
        )
    ):
        flag(
            "fail",
            "messages",
            "Invalid roles, message shape, turn count or empty text.",
        )
    elif any(
        check_secret_content(m["content"])
        or re.search(
            r"(?i)<\||\x00|</?think>|use this objective:|private grading focus|vary the user's wording|GA-[A-Z]\d{3}\b",
            m["content"],
        )
        for m in messages
    ):
        flag(
            "fail",
            "sensitive_or_leak",
            "Secret pattern, control marker or authoring text. Inspect locally.",
        )
    if not issues:
        try:
            ran.append("tokens")
            if gen.measure(messages, tok) != r["tokens"]:
                flag(
                    "fail",
                    "token_count",
                    "Recomputed token counts differ from metadata.",
                )
            if ds == "lua":
                validate_lua(r, c, WASM, flag, ran)
                if contracts:
                    lua_contracts(r, c, WASM, flag, ran)
            else:
                validate_assistant(r, c, flag, ran)
                if contracts:
                    assistant_contracts(r, c, flag, ran)
        except gen.Retry as exc:
            flag("fail", "validation_failed", str(exc))
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            flag(
                "fail", "invalid_check", type(exc).__name__ + " while applying checks."
            )
    return {
        "id": key,
        "dataset": ds,
        "line": n,
        "intent": intent,
        "checks": ran,
        "issues": issues,
    }


def status(issues):
    return min((i["level"] for i in issues), key=LEVELS.index, default="unflagged")


def combine(rows, results, prior):
    seen = {}
    for (_, _, r, _), result in zip(rows, results, strict=True):
        if result["id"] != r["id"]:
            raise ValueError("Results out of order")
        if any(i["rule"] == "messages" for i in result["issues"]):
            continue
        norm = " ".join(r["messages"][0]["content"].lower().split())
        if norm in seen:
            other = seen[norm]
            for a, b in ((result, other), (other, result)):
                a["issues"].append(
                    {
                        "level": "fail",
                        "rule": "duplicate",
                        "detail": f"Same normalized prompt as {b['id']}.",
                    }
                )
        else:
            seen[norm] = result
    for (_, _, r, _), result in zip(rows, results, strict=True):
        result["automatic"] = status(result["issues"])
        note = prior.get(r["id"])
        if note and note["messages"] == r["messages"]:
            decision = note["decision"]
            result["prior_decision"] = decision
            if decision != "Keep":
                result["issues"].append(
                    {
                        "level": "grader" if decision == "Grader" else "review",
                        "rule": "prior_" + decision.lower(),
                        "detail": note["note"],
                    }
                )
        result["status"] = status(result["issues"])


def report(rows, results, out, scope):
    out.mkdir(parents=True, exist_ok=True)
    counts = {
        ds: {
            k: Counter(r["status"] for r in results if r["dataset"] == ds)[k]
            for k in LEVELS
        }
        for ds in ("lua", "assistant")
    }
    checks = Counter(name for r in results for name in set(r["checks"]))
    grouped = defaultdict(list)
    for r in results:
        for rule in {i["rule"] for i in r["issues"]}:
            grouped[rule].append(r["id"])
    queue = [r for r in results if r["issues"]]

    def sort_key(r):
        primary = next(i for i in r["issues"] if i["level"] == r["status"])
        return LEVELS.index(r["status"]), primary["rule"], r["id"]

    queue.sort(key=sort_key)
    known = [r for r in results if r.get("prior_decision") in ("Prompt", "Answer")]
    missed = [r["id"] for r in known if r["automatic"] == "unflagged"]
    stats = {
        "scope": scope,
        "rows": len(rows),
        "queue": len(queue),
        "counts": counts,
        "automatic": Counter(r["automatic"] for r in results),
        "checks": checks,
        "by_rule": dict(sorted(grouped.items())),
        "prior_content_edits": len(known),
        "prior_edits_without_automatic_signal": missed,
    }
    lines = [
        "# SFT validation",
        f"Checked {len(rows)} conversations. {len(queue)} have findings, including any previous review decisions. Unflagged rows can still contain semantic errors.",
        "| Dataset | Failed check | Review content | Grader only | Unflagged |",
        "|---|---:|---:|---:|---:|",
    ]
    for ds, values in counts.items():
        lines.append(
            "| " + ds + " | " + " | ".join(str(v) for v in values.values()) + " |"
        )
    lines += [
        "",
        "## Issues by rule",
        "A row can appear in more than one group. Each row appears only once in the [review queue](queue.md).",
        "",
    ]
    for name, keys in sorted(
        grouped.items(), key=lambda pair: (-len(pair[1]), pair[0])
    ):
        lines.append(
            f"- **{name}** ({len(keys)}) "
            + " ".join(f"[{k}](queue.md#{k.lower()})" for k in sorted(keys))
        )
    lines += [
        "",
        "## Checks run",
        "Counts are distinct conversations per check.",
        "",
    ] + [f"- {k} · {v}" for k, v in sorted(checks.items())]
    if known:
        lines += [
            "",
            "## Comparison with the prior sample",
            f"{len(known) - len(missed)} of {len(known)} previously marked for content edits had an automated signal. This includes targeted regression probes and does not estimate accuracy on unseen data.",
            "",
            "Prior edits with no automatic signal include "
            + (", ".join(missed) or "none")
            + ".",
        ]
    detail = [
        "# SFT review queue",
        "Sorted by severity, then rule. Evidence and notes are for review only.",
    ]
    source = {r["id"]: (r, c) for _, _, r, c in rows}
    for result in queue:
        k = result["id"]
        r, c = source[k]
        detail.extend(
            [
                f"## {k}",
                f"{result['status']} · {result['intent']} · line {result['line']}",
            ]
        )
        for issue in result["issues"]:
            detail.append("**" + issue["rule"] + "** — " + issue["detail"])
            if "probe" in issue:
                detail.append("```lua\n" + issue["probe"] + "\n```")
        if any(
            i["rule"] in {"messages", "sensitive_or_leak"} for i in result["issues"]
        ):
            continue
        for m in r["messages"]:
            detail.append(f"**{m['role'].title()}**\n\n````text\n{m['content']}\n````")
        if any(i["level"] == "grader" for i in result["issues"]):
            detail.append(
                "**Private check**\n\n````text\n"
                + c.get("criterion", c.get("tests", ""))
                + "\n````"
            )
    for name, items in [("results", results), ("queue", queue)]:
        gen.atomic(
            out / (name + ".jsonl"),
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items),
        )
    gen.atomic(out / "summary.json", json.dumps(stats, indent=2) + "\n")
    gen.atomic(out / "queue.md", "\n\n".join(detail) + "\n")
    gen.atomic(out / "report.md", "\n".join(lines) + "\n")
    print(json.dumps({k: v for k, v in stats.items() if k != "by_rule"}, indent=2))
    print(out / "report.md")


def run_checks(rows, tok, workers, prior, *, contracts=True):
    print(f"Checking {len(rows)} conversations offline", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda r: validate(r, tok, contracts=contracts), rows))
    # A busy machine can consume the worker wall-clock budget on process startup.
    # Replay timeouts once with no other validation workers running.
    for i, result in enumerate(results):
        if any(
            x["rule"] == "validation_failed" and x["detail"] == "Lua timeout"
            for x in result["issues"]
        ):
            results[i] = validate(rows[i], tok, contracts=contracts)
            results[i]["checks"].append("timeout_recheck")
    combine(rows, results, prior)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--scope", choices=["sample", "expansion", "all"], default="expansion"
    )
    p.add_argument("--workers", type=int, choices=range(1, 13), default=6)
    p.add_argument("--data-root", type=Path, default=DATA)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 on any finding, including review notes",
    )
    args = p.parse_args()
    folder = "candidates_1000" if args.scope == "all" else "expansion_900"
    data = args.data_root
    tok = tokenizer()
    if lua.run_lua("print(_VERSION)", WASM) != ["ok", "Lua 5.4"]:
        raise ValueError("Lua worker unavailable")
    rows = [
        row
        for ds in ("lua", "assistant")
        for row in read_bundle(data / f"{ds}_sft" / folder, ds)
    ]
    if len({r["id"] for _, _, r, _ in rows}) != len(rows):
        raise ValueError("Duplicate IDs")
    rows = select(rows, args.scope)
    if not rows:
        raise ValueError("No rows to validate")
    ledger = data / "sft_sample_review" / "review.jsonl"
    prior = (
        {r["id"]: r for r in map(json.loads, ledger.read_text().splitlines())}
        if ledger.exists()
        else {}
    )
    results = run_checks(rows, tok, args.workers, prior)
    report(rows, results, args.out or data / "sft_validation" / args.scope, args.scope)
    if any(r["status"] == "fail" or (args.strict and r["issues"]) for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, gen.Retry) as exc:
        raise SystemExit(f"Validation incomplete: {exc}") from None
