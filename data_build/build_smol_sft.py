"""Build a compact assistant candidate bundle from the pinned Smol-SmolTalk train split."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from data_build.build_corpus import check_secret_content
from scripts.sft_assistant_checks import validate_assistant
from shared.evaluation.instructions import load_panel_prompts
from shared.posttrain.contracts import load_v9_bundles, sha256_file
from shared.posttrain.format import render_conversation

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TOKENIZER = DATA / "lua_sft/tokenizer.json"
REVISION = "f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc"
SHARDS = {
    f"train-{i:05d}-of-00004.parquet": digest
    for i, digest in enumerate(
        [
            "498cd4580014f42c40cfde066573564ed28e3e1548a5566715b615f5ea932856",
            "5412c03df579fc7dd7d06c7f5249627d99d0621882fb8f2cd5c13582eb2a80f6",
            "aefcac6571abf275b4e1629baa01f326c0fe279d35cd0349b7439319923815a7",
            "c15edfca888c9924a626dad7b7f4e9f08d8f406f997ac13be46bc9be0a6192db",
        ]
    )
}
# The spelling "contraints" is the upstream source label.
SOURCES = {
    "smol-magpie-ultra-short": "instruction",
    "smol-contraints": "constraints",
    "smollm-rewrite-30k": "rewrite",
    "explore-instruct-rewrite": "short_edit",
    "smol-summarize-20k": "summary",
}
QUOTAS = {
    "instruction": 7000,
    "multi_turn": 2000,
    "summary": 4000,
    "rewrite": 3000,
    "short_edit": 2000,
    "constraints": 2000,
}
EXCLUDE = re.compile(
    r"(?im)^(?:user|assistant|system)\s*$|\b[\w.+-]+@[\w.-]+\.\w+|https?://|"
    r"\b(?:as an ai|as a language model|role.?play|role of|play the role|play a role|"
    r"pretend|you are|act as|interview you|respond as|imagine (?:that )?you|"
    r"assume (?:that )?you|no question was provided)\b|[\x00-\x08\x0b-\x1f\ufffd]"
)
BOILERPLATE = re.compile(
    r"(?i)go ahead|happy to help|i['’]m ready|what['’]s on your mind|i['’]m here|"
    r"i hope this (?:message|email) finds|^please (?:provide|share|paste|submit)"
)


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def phrases(normalized):
    words = normalized.split()
    for i in range(len(words) - 11):
        yield " ".join(words[i : i + 12])


class Exclusions:
    """Compare user text only. No instruction answer keys are loaded."""

    def __init__(self):
        self.requests = set()
        self.answers = set()
        self.openings = Counter()
        self.questions = set()
        self.eval_phrases = set()
        self.hashes = {}

    def reserve(self, text):
        key = normalize(text)
        if key:
            self.requests.add(key)
            self.eval_phrases.update(phrases(key))

    def overlaps(self, text):
        key = normalize(text)
        return key in self.requests or not self.eval_phrases.isdisjoint(phrases(key))

    @classmethod
    def local(cls):
        blocked = cls()
        v9 = load_v9_bundles(DATA / "sft_reviewed_v9", tokenizer_path=TOKENIZER)
        blocked.hashes["v9"] = v9.manifest_hashes
        for row in v9.rows:
            blocked.requests.update(normalize(m["content"]) for m in row.messages[::2])
            blocked.answers.add(normalize(row.messages[-1]["content"]))
        for split in ("dev", "test"):
            prompts, manifest = load_panel_prompts(
                DATA / "eval/instructions_v1" / split
            )
            blocked.hashes[split] = manifest["sha256"]["prompts.jsonl"]
            for row in prompts:
                for msg in row["messages"][::2]:
                    blocked.reserve(msg["content"])
        for name in ("gym", "harness", "babi"):
            path = DATA / "eval/sources" / f"{name}.jsonl"
            blocked.hashes[name] = sha256_file(path)
            with path.open() as f:
                for row in map(json.loads, f):
                    for key in ("prompt", "question", "story"):
                        blocked.reserve(row.get(key, ""))
                    for choice in row.get("choices", []):
                        blocked.reserve(choice)
        return blocked


def variants(row):
    """Prefer a complete follow-up if it fits. Never cut the text of a message."""
    intent = SOURCES[row["source"]]
    turns = [
        {"role": m["role"], "content": m["content"].strip()} for m in row["messages"]
    ]
    if not turns:
        return
    if turns[0]["role"] == "system":
        if intent not in {"rewrite", "short_edit", "summary"} or len(turns) != 3:
            return
        system = turns.pop(0)["content"]
        # Move the actual task to the user turn. The generic editor persona is redundant.
        if intent != "short_edit":
            task = system.removeprefix("You're an AI assistant for text re-writing. ")
            turns[0]["content"] = task + "\n\n" + turns[0]["content"]
    if intent == "constraints":
        text = turns[0]["content"]
        if "?" not in text or "[" in text or text.lower().startswith("your "):
            return
    if intent == "instruction":
        if len(turns) >= 4:
            yield "multi_turn", turns[:4]
        yield intent, turns[:2]
    else:
        yield intent, turns


def passes_checks(intent, messages):
    # The public data has no private grading rubric. Apply only content checks.
    flags = []

    def flag(level, rule, detail):
        if level != "grader":
            flags.append(rule)

    validate_assistant(
        {"primary_intent": intent, "messages": messages},
        {"checks": {}, "criterion": ""},
        flag,
        [],
    )
    if intent in {"summary", "rewrite"}:
        prompt, answer = (m["content"] for m in messages)
        if "make it more concise" in prompt and len(answer.split()) >= len(
            prompt.partition("\n\n")[2].split()
        ):
            return False
    return not flags


def select(row, rid, remaining, blocked, tokenizer):
    intent = SOURCES[row["source"]]
    if not remaining[intent] and not (
        intent == "instruction" and remaining["multi_turn"]
    ):
        return None
    first = next((m["content"] for m in row["messages"] if m["role"] == "user"), "")
    first_key = normalize(first)
    if len(first.strip()) < 12 or first_key in blocked.requests:
        return None
    question = normalize(first.partition("?")[0])
    if intent == "constraints" and question in blocked.questions:
        return None
    for bucket, messages in variants(row):
        if not remaining[bucket] or len(messages) < 2:
            continue
        answer = messages[-1]["content"]
        if (
            not 12 <= len(answer) <= 850
            or sum(len(m["content"]) for m in messages) > 2400
        ):
            continue
        if any(
            EXCLUDE.search(m["content"]) or check_secret_content(m["content"])
            for m in messages
        ):
            continue
        if BOILERPLATE.search(answer) or answer.endswith((":", "...", "…")):
            continue
        if answer.count("```") % 2 or any(
            blocked.overlaps(m["content"]) for m in messages[::2]
        ):
            continue
        answer_key = normalize(answer)
        opening = tuple(answer_key.split()[:7])
        if (
            not answer_key
            or answer_key in blocked.answers
            or blocked.openings[opening] >= 8
            or answer_key == normalize(messages[-2]["content"])
        ):
            continue
        try:
            rendered = render_conversation(rid, messages, tokenizer, max_tokens=512)
        except ValueError:
            continue
        label = "rewrite" if bucket == "short_edit" else bucket
        if rendered.supervised_tokens > 160 or not passes_checks(label, messages):
            continue
        blocked.requests.update([first_key, normalize(messages[0]["content"])])
        blocked.answers.add(answer_key)
        blocked.openings[opening] += 1
        if intent == "constraints":
            blocked.questions.add(question)
        remaining[bucket] -= 1
        return {
            "id": rid,
            "messages": messages,
            "split": "train",
            "family_id": "smol-" + hashlib.sha256(first_key.encode()).hexdigest(),
            "primary_intent": label,
            "review_status": "automated_screen_only",
            "tokens": {
                "prompt": len(rendered.prompt_ids),
                "target_with_eos": rendered.supervised_tokens,
            },
        }
    return None


def source_rows(source):
    for name, digest in SHARDS.items():
        if sha256_file(source / name) != digest:
            raise ValueError(f"Unexpected Smol-SmolTalk shard checksum: {name}")
    # Read the shuffled shards in round-robin batches, preserving the original row index.
    files = [pq.ParquetFile(source / name) for name in SHARDS]
    batches = [
        f.iter_batches(batch_size=1024, columns=["source", "messages"]) for f in files
    ]
    for batch_index, group in enumerate(zip(*batches, strict=False)):
        for shard, batch in enumerate(group):
            for offset, row in enumerate(batch.to_pylist()):
                if row["source"] in SOURCES:
                    yield shard, batch_index * 1024 + offset, row


def build(source, out):
    if out.exists():
        raise FileExistsError(f"Choose a fresh output directory: {out}")
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    blocked = Exclusions.local()
    remaining = Counter(QUOTAS)
    counts, totals, sources = Counter(), Counter(), Counter()
    longest = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp)
        with (
            (folder / "records.jsonl").open("w") as records,
            (folder / "candidates.jsonl").open("w") as candidates,
        ):
            for shard, index, row in source_rows(source):
                rid = f"SMOL1-{shard}-{index:06d}"
                record = select(row, rid, remaining, blocked, tokenizer)
                if record is None:
                    continue
                record["provenance"] = {
                    "source": row["source"],
                    "file": list(SHARDS)[shard],
                    "row": index,
                }
                counts[record["primary_intent"]] += 1
                sources[row["source"]] += 1
                totals.update(record["tokens"])
                longest = max(longest, sum(record["tokens"].values()))
                print(json.dumps(record, ensure_ascii=False), file=records)
                print(
                    json.dumps(
                        {"id": rid, "messages": record["messages"]}, ensure_ascii=False
                    ),
                    file=candidates,
                )
                if not remaining.total():
                    break
        if remaining.total():
            raise ValueError(f"Insufficient eligible rows: {remaining}")
        manifest = {
            "dataset": "smol",
            "count": counts.total(),
            "counts": counts,
            "upstream": "HuggingFaceTB/smol-smoltalk",
            "revision": REVISION,
            "split": "train",
            "source_sha256": SHARDS,
            "sources": sources,
            "exclusion_hashes": blocked.hashes,
            "review_status": "automated_screen_only",
            "tokens": totals,
            "maximum_sequence_tokens": longest,
            "tokenizer_sha256": sha256_file(TOKENIZER),
            "sha256": {f.name: sha256_file(f) for f in sorted(folder.glob("*.jsonl"))},
        }
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        folder.rename(out)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=ROOT.parent / "llms/smol-smoltalk" / REVISION
    )
    parser.add_argument("--out", type=Path, default=DATA / "smol_sft_v1")
    args = parser.parse_args()
    build(args.source, args.out)
