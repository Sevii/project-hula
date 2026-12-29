"""Offline diversity review for a pair of reviewed SFT bundles. No model calls."""

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import validate_sft as validation

DEFAULT = validation.DATA / "sft_reviewed_v7"
FENCE = re.compile(r"```lua\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)
WORDS = re.compile(r"\w+(?:['’]\w+)*")
# Match comments before operators, but quoted strings before their contents.
LUA_TOKEN = re.compile(
    r"""(?P<comment>--\[(=*)\[.*?\]\2\]|--[^\n]*)"""
    r"""|(?P<string>\[(=*)\[.*?\]\4\]|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')"""
    r"""|(?P<number>0[xX][\da-fA-F]+(?:\.[\da-fA-F]*)?(?:[pP][+-]?\d+)?"""
    r"""|(?:\d+(?:\.(?!\.)\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"""
    r"""|(?P<name>[a-zA-Z_]\w*)|\.\.\.|\.\.|==|~=|<=|>=|//|<<|>>|::|\S""",
    re.DOTALL,
)
RESERVED = {
    "and",
    "break",
    "do",
    "else",
    "elseif",
    "end",
    "false",
    "for",
    "function",
    "goto",
    "if",
    "in",
    "local",
    "nil",
    "not",
    "or",
    "repeat",
    "return",
    "then",
    "true",
    "until",
    "while",
    "assert",
    "error",
    "getmetatable",
    "ipairs",
    "next",
    "pairs",
    "pcall",
    "print",
    "rawequal",
    "rawget",
    "rawlen",
    "rawset",
    "select",
    "setmetatable",
    "tonumber",
    "tostring",
    "type",
    "xpcall",
    "coroutine",
    "math",
    "string",
    "table",
    "utf8",
    "io",
    "os",
    "_G",
    "_ENV",
}


def lua_tokens(source, *, mask=False):
    """Canonicalize names by first occurrence. Preserve repeated uses and operators."""
    names = {}
    result = []
    for match in LUA_TOKEN.finditer(source):
        value = match[0]
        kind = match.lastgroup
        if kind == "comment":
            continue
        library_member = (
            len(result) >= 2
            and result[-1] == "."
            and result[-2]
            in {"string", "math", "table", "utf8", "io", "os", "coroutine"}
        )
        if (
            kind == "name"
            and value not in RESERVED
            and not library_member
            and not value.startswith("__")
        ):
            value = names.setdefault(value, f"@{len(names)}")
        elif mask and kind in {"number", "string"}:
            value = f"<{kind}>"
        result.append(value)
    return tuple(result)


def features(record):
    messages = record["messages"]
    users = [m["content"] for m in messages if m["role"] == "user"]
    answer = messages[-1]["content"]
    fmt = record.get("output_format")
    code = ""
    if fmt == "code":
        code = answer
    elif fmt == "sentence_and_code":
        code = validation.lua.fenced(answer)
    # Do not let a pasted function swamp the wording of its question.
    question = "\n".join(users)
    snippets = FENCE.findall(question)
    prompt = tuple(WORDS.findall(FENCE.sub(" ", question).casefold()))
    return {
        "context": tuple((m["role"], m["content"]) for m in messages[:-1]),
        "prompt": prompt,
        "answer": tuple(WORDS.findall(answer.casefold())) if not code else (),
        "solution": lua_tokens(code),
        "shape": lua_tokens(code, mask=True),
        "snippet": tuple(t for block in snippets for t in lua_tokens(block, mask=True)),
    }


def unit_rows(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms > 0, norms, 1)


def text_scores(documents, *, latent=False):
    """Cosine on TF-IDF words and adjacent pairs. Project prompts onto corpus topics."""
    n = len(documents)
    counts = [Counter(words) + Counter(pairwise(words)) for words in documents]
    df = Counter(t for c in counts for t in c)
    # Terms exclusive to one document affect length but cannot contribute to a dot product.
    shared = {t: k for k, t in enumerate(t for t in df if df[t] > 1)}
    matrix = np.zeros((n, len(shared)), dtype=np.float32)
    for i, c in enumerate(counts):
        weights = {
            t: (1 + np.log(v)) * (1 + np.log((1 + n) / (1 + df[t])))
            for t, v in c.items()
        }
        norm = np.linalg.norm(list(weights.values())) or 1
        for t, weight in weights.items():
            if t in shared:
                matrix[i, shared[t]] = weight / norm
    gram = matrix @ matrix.T
    if not latent:
        return gram
    # Truncated SVD via XX^T. Omit the leading general-language direction.
    values, vectors = np.linalg.eigh(gram)
    space = unit_rows(vectors[:, -129:-1] * np.sqrt(values[-129:-1].clip(min=0)))
    return gram, space @ space.T


def code_scores(documents):
    """Cosine of four-token count vectors for similarly structured Lua fragments."""
    counts = [
        Counter(zip(d, d[1:], d[2:], d[3:])) if len(d) >= 16 else {} for d in documents
    ]
    vocab = {t: k for k, t in enumerate(dict.fromkeys(t for c in counts for t in c))}
    matrix = np.zeros((len(counts), len(vocab)), dtype=np.float32)
    for i, c in enumerate(counts):
        for t, v in c.items():
            matrix[i, vocab[t]] = v
    matrix = unit_rows(matrix)
    return matrix @ matrix.T


def similarities(items):
    prompt, latent = text_scores([x["prompt"] for x in items], latent=True)
    return {
        "prompt": prompt,
        "latent": latent,
        "answer": text_scores([x["answer"] for x in items]),
        "solution": code_scores([x["shape"] for x in items]),
        "snippet": code_scores([x["snippet"] for x in items]),
    }


def find_pairs(rows, items, matrices):
    """One record per pair. Similarity is evidence for inspection, never a rejection."""
    flags = defaultdict(list)

    def add(reason, mask):
        for i, j in zip(*np.nonzero(np.triu(mask, 1))):
            flags[i, j].append(reason)

    def enough(field, count):
        valid = np.array([len(x[field]) >= count for x in items])
        return valid[:, None] & valid[None, :]

    prompt = matrices["prompt"]
    snippet = matrices["snippet"]
    # For code questions, require evidence beyond a shared wrapper such as
    # "Predict the output". Repeated instructions are separately counted in groups.
    plain = np.array([not x["snippet"] for x in items])
    comparable = enough("prompt", 8) & (
        (plain[:, None] & plain[None, :]) | (snippet >= 0.55)
    )
    add("similar_prompt", comparable & (prompt >= 0.62))
    add("shared_theme", comparable & (matrices["latent"] >= 0.88) & (prompt >= 0.20))
    add("similar_answer", enough("answer", 12) & (matrices["answer"] >= 0.62))
    add("similar_input_code", snippet >= 0.92)
    add("similar_solution", matrices["solution"] >= 0.90)
    seen = defaultdict(list)
    for j, item in enumerate(items):
        previous = seen[item["context"]]
        for i in previous:
            flags[i, j].append("identical_context")
        previous.append(j)
    pairs = []
    for (i, j), reasons in flags.items():
        a, b = rows[i], rows[j]
        scores = {
            key: round(min(1.0, float(matrix[i, j])), 4)
            for key, matrix in matrices.items()
        }
        queue = "inspect" if "identical_context" in reasons else "compare"
        if "similar_solution" in reasons and items[i]["shape"] == items[j]["shape"]:
            reasons.remove("similar_solution")
            reasons.append(
                "renamed_solution"
                if items[i]["solution"] == items[j]["solution"]
                else "changed_literals"
            )
            queue = "inspect"
        pairs.append(
            dict(
                queue=queue,
                left=a["id"],
                right=b["id"],
                dataset=a["dataset"] if a["dataset"] == b["dataset"] else "mixed",
                same_family=a["family_id"] == b["family_id"]
                and a["dataset"] == b["dataset"],
                same_intent=a["primary_intent"] == b["primary_intent"],
                reasons=" ".join(reasons),
                **scores,
            )
        )
    return sorted(
        pairs,
        key=lambda p: (
            p["queue"] != "inspect",
            p["same_family"],
            -max(p["solution"], p["snippet"], p["prompt"], p["answer"]),
            p["left"],
            p["right"],
        ),
    )


def load(root):
    rows = []
    for ds in ("lua", "assistant"):
        folder = root / f"{ds}_sft" / "candidates_1000"
        for _, line, r, _ in validation.read_bundle(folder, ds):
            rows.append(dict(r, dataset=ds, line=line))
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Repeated row ID")
    return rows


def repeated_groups(rows, items, pairs):
    by_id = {r["id"]: r for r in rows}
    family_hits = Counter(
        (p["dataset"], by_id[p["left"]]["family_id"]) for p in pairs if p["same_family"]
    )
    groups = defaultdict(list)
    for r, x in zip(rows, items, strict=True):
        ds = r["dataset"]

        groups[ds, "family", r["family_id"]].append(r)
        if len(x["shape"]) >= 16:
            groups[ds, "solution_shape", x["shape"]].append(r)
        if len(x["prompt"]) >= 5:
            groups[ds, "opening", " ".join(x["prompt"][:5])].append(r)
            groups[ds, "ending", " ".join(x["prompt"][-5:])].append(r)
        groups[ds, "exact_answer", r["messages"][-1]["content"]].append(r)
    records = []
    for (ds, kind, key), members in groups.items():
        if len(members) < (5 if kind in {"opening", "ending"} else 2):
            continue
        label = key if kind in {"family", "opening", "ending"} else members[0]["id"]
        records.append(
            {
                "dataset": ds,
                "kind": kind,
                "label": label,
                "count": len(members),
                "family_pairs": family_hits[ds, key] if kind == "family" else "",
                "families": len({r["family_id"] for r in members}),
                "intents": " ".join(sorted({r["primary_intent"] for r in members})),
                "ids": " ".join(r["id"] for r in members),
            }
        )
    return sorted(
        records, key=lambda g: (g["dataset"], g["kind"], -g["count"], g["label"])
    )


def ids(pairs):
    return {p[side] for p in pairs for side in ("left", "right")}


def summarize(rows, pairs, groups):
    result = {
        "rows": len(rows),
        "comparisons": len(rows) * (len(rows) - 1) // 2,
        "pairs": len(pairs),
        "matched_rows": len(ids(pairs)),
        "mixed_pairs": sum(p["dataset"] == "mixed" for p in pairs),
        "identical_contexts": sum("identical_context" in p["reasons"] for p in pairs),
        "datasets": {},
    }
    for ds in sorted({r["dataset"] for r in rows}):
        subset = [r for r in rows if r["dataset"] == ds]
        local = [p for p in pairs if p["dataset"] == ds]
        shapes = [
            g for g in groups if g["dataset"] == ds and g["kind"] == "solution_shape"
        ]
        result["datasets"][ds] = {
            "rows": len(subset),
            "families": len({r["family_id"] for r in subset}),
            "repeated_shapes": len(shapes),
            "shape_rows": sum(g["count"] for g in shapes),
            "matched_rows": len(ids(local)),
            "pairs": len(local),
            "cross_family_pairs": sum(not p["same_family"] for p in local),
            "inspect_pairs": sum(p["queue"] == "inspect" for p in local),
            "reasons": Counter(
                reason for p in local for reason in p["reasons"].split()
            ),
        }
    return result


def report(summary, groups, rows, pairs):
    lines = [
        "# SFT diversity audit",
        "",
        (
            f"Compared {summary['rows']:,} conversations across {summary['comparisons']:,} unordered pairs. "
            f"{summary['identical_contexts']} pairs have identical full contexts. "
            f"{summary['mixed_pairs']} cross-dataset pairs met a review threshold."
        ),
        "",
        (
            f"The queue covers **{summary['matched_rows']} distinct rows in {summary['pairs']} pairs**. "
            "Review each cluster together. A match can represent a useful contrast or a common idiom. No training examples were changed."
        ),
        "",
        "| Dataset | Rows | Families | Matched rows | Pairs | Across families | Inspect first |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ds, d in summary["datasets"].items():
        lines.append(
            f"| {ds} | {d['rows']} | {d['families']} | {d['matched_rows']} | {d['pairs']} | {d['cross_family_pairs']} | {d['inspect_pairs']} |"
        )
    lines += [
        "",
        "The table counts within-dataset pairs. Reasons below can overlap.",
        "",
        "| Signal | Lua pairs | Assistant pairs |",
        "|---|---:|---:|",
    ]
    for reason in sorted({k for p in pairs for k in p["reasons"].split()}):
        counts = [
            sum(reason in p["reasons"].split() and p["dataset"] == ds for p in pairs)
            for ds in ("lua", "assistant")
        ]
        lines.append(f"| {reason} | {counts[0]} | {counts[1]} |")
    lines += ["", "## Largest repeated Lua solution shapes", ""]
    shapes = [g for g in groups if g["kind"] == "solution_shape"]
    topics = {r["id"]: r["topic"] for r in rows}
    lines.append(
        f"{sum(g['count'] for g in shapes)} rows share {len(shapes)} shapes. "
        "The topic describes the first example in each group. Compare the original requirements and bug before replacing a variant."
    )
    lines.append("")
    for g in shapes[:10]:
        lines.append(f"- {topics[g['label']]} ({g['count']} rows) — {g['ids']}")
    lines += [
        "",
        "## Families with the most matching pairs",
        "",
        "These rankings include weaker topic matches. Read the original examples together to check whether the variants add a new requirement, strategy or edge case.",
        "",
    ]
    for ds in summary["datasets"]:
        families = [
            g
            for g in groups
            if g["dataset"] == ds and g["kind"] == "family" and g["family_pairs"]
        ]
        for g in sorted(families, key=lambda g: -g["family_pairs"])[:5]:
            total = g["count"] * (g["count"] - 1) // 2
            first = g["ids"].split()[0]
            label = g["label"]
            if ds == "lua":
                label += " · " + topics[first]
            lines.append(
                f"- {label} — {g['family_pairs']} of {total} pairs ({g['ids']})"
            )
    lines += [
        "",
        "## Repeated prompt wording",
        "",
        "Most common five-word openings and endings after removing fenced Lua. Shared formatting instructions are often intentional.",
        "",
    ]
    for ds in summary["datasets"]:
        for kind in ("opening", "ending"):
            for g in [g for g in groups if g["kind"] == kind and g["dataset"] == ds][
                :3
            ]:
                lines.append(f"- {ds} {kind} · `{g['label']}` · {g['count']} rows")
    lines += [
        "",
        "## Review files",
        "",
        "- [Pairs](pairs.csv) lists identical contexts and repeated Lua solution shapes first. Compare other pairs for similar code, phrasing or subject matter.",
        "- [Groups](groups.csv) collects repeated solution shapes, stored families, exact answers and common phrases by ID.",
        "- [Rows](rows.csv) maps every ID to the source line, intent, family, topic, target token count and review counts.",
        "- [Summary](summary.json) records counts and source hashes.",
        "",
        (
            "All scores use only this corpus. Prompt similarity uses user turns, with pasted Lua scored separately. "
            "The latent score estimates related topics from word co-occurrence and can miss paraphrases or overvalue shared wording. "
            "Code matching normalizes identifiers and optionally literals. It cannot establish functional equivalence. "
            "See the diversity section in docs/reviews/sft_validation.md for the thresholds and limitations."
        ),
        "",
    ]
    return "\n".join(lines)


def run(root, out):
    rows = load(root)
    items = list(map(features, rows))
    matrices = similarities(items)
    pairs = find_pairs(rows, items, matrices)
    groups = repeated_groups(rows, items, pairs)
    summary = summarize(rows, pairs, groups)
    summary["records_sha256"] = {
        ds: hashlib.sha256(
            (root / f"{ds}_sft" / "candidates_1000" / "records.jsonl").read_bytes()
        ).hexdigest()
        for ds in summary["datasets"]
    }
    counts = Counter((p[side], p["queue"]) for p in pairs for side in ("left", "right"))
    index = []
    for r in rows:
        key = r["id"]
        index.append(
            {
                "dataset": r["dataset"],
                "line": r["line"],
                "id": key,
                "intent": r["primary_intent"],
                "family": r["family_id"],
                "topic": r["topic"],
                "target_tokens": r["tokens"]["target_with_eos"],
                "inspect": counts[key, "inspect"],
                "compare": counts[key, "compare"],
            }
        )
    out.mkdir(exist_ok=True, parents=True)
    for name, records, fields in [
        ("rows", index, list(index[0])),
        (
            "pairs",
            pairs,
            [
                "queue",
                "left",
                "right",
                "dataset",
                "same_family",
                "same_intent",
                "reasons",
                *matrices,
            ],
        ),
        (
            "groups",
            groups,
            [
                "dataset",
                "kind",
                "label",
                "count",
                "family_pairs",
                "families",
                "intents",
                "ids",
            ],
        ),
    ]:
        with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    (out / "report.md").write_text(report(summary, groups, rows, pairs))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    output = args.out or args.root / "diversity"
    print(json.dumps(run(args.root, output), indent=2))
    print(output / "report.md")
