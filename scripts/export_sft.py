"""Revalidate both 900-row caches offline and export new and cumulative candidates."""

import argparse
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_build.build_corpus import check_secret_content
from scripts import generate_assistant_sft as gen
from scripts import generate_lua_sft as lua
from scripts.assistant_expansion import specifications
from scripts.expand_sft import WASM, lua_candidate, lua_tasks, output, tokenizer
from scripts.opencode_client import MODEL


def load(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def lua_record(folder, key, task, tok):
    entry = lua.cached_row(key, task, folder / "cache" / f"{key}.json")
    row = lua_candidate(key, entry["row"])
    checks, counts = lua.validate(key, row, tok)
    messages = [{"role": role, "content": row[role]} for role in ("user", "assistant")]
    if counts != gen.measure(messages, tok):
        raise ValueError(f"Inconsistent token counts at {key}")
    execution = lua.verify(key, row, WASM)
    return {
        "id": key,
        "split": "train",
        "primary_intent": lua.INTENTS[key[0]],
        "family_id": f"lua-{key[0]}-{(int(key[1:]) - 101) % lua.COUNTS[key[0]] + 1}",
        "runtime": "Lua 5.4",
        "output_format": lua.answer_format(key),
        "edits": ["clarified prediction prompt"] if row != entry["row"] else [],
        "topic": row["topic"],
        "difficulty": row["difficulty"],
        "messages": messages,
        "check_id": key,
        "tokens": counts,
        "usage": entry["usage"],
        "execution": execution,
        "provenance": {
            "model": MODEL,
            "provider": "OpenCode",
            "prompt_sha256": entry["fingerprint"],
        },
    }, {"id": key, "focus": task[1], **checks}


def assistant_record(folder, key, spec, tok):
    task = load(folder / "briefs" / f"{key}.json")
    if any(task[k] != v for k, v in spec.items()):
        raise ValueError(f"Changed task at {key}")
    record = gen.conversation(task, folder / "cache", tok)
    if record is None:
        raise ValueError(f"Incomplete conversation {key}")
    for turn in range(1, len(task["requests"]) + 1):
        entry = load(folder / "cache" / f"{key}-{turn}.json")
        if entry["model"] != MODEL:
            raise ValueError(f"Unexpected model at {key}")
    record["family_id"] = f"assistant-{task['category']}-{task['objective']}"
    record["edits"] = [task["revision"]] if "revision" in task else []
    record["provenance"]["author_sha256"] = task["author_sha256"]
    record["execution"] = (
        "exact"
        if task["category"] == "E"
        else "json"
        if task["category"] == "J"
        else "format"
    )
    return record, {k: task[k] for k in ("id", "criterion", "checks")}


def check_unique(rows):
    ids = set()
    seen = {}
    for r in rows:
        key = r["id"]
        if key in ids:
            raise ValueError(f"Duplicate ID {key}")
        ids.add(key)
        normalized = " ".join(r["messages"][0]["content"].casefold().split())
        if normalized in seen:
            raise ValueError(f"Duplicate prompts {key} and {seen[normalized]}")
        seen[normalized] = key
        for m in r["messages"]:
            if check_secret_content(m["content"]) or re.search(
                r"(?i)<\||\x00|</?think>|use this objective:|vary the user's wording|private grading focus|GA-[A-Z]\d{3}\b",
                m["content"],
            ):
                raise ValueError(f"Check content at {key}")


def write(folder, rows, checks, quotas, scale, tok_hash, ds):
    counts = Counter(r["primary_intent"] for r in rows)
    if counts != {k: v * scale for k, v in quotas.items()}:
        raise ValueError("Incorrect category counts")
    check_unique(rows)
    if [r["id"] for r in rows] != [c["id"] for c in checks]:
        raise ValueError("Misaligned checks")
    candidates = [{"id": r["id"], "messages": r["messages"]} for r in rows]
    manifest = {
        "dataset": ds,
        "model": MODEL,
        "count": len(rows),
        "counts": counts,
        "assistant_turns": sum(len(r["messages"]) // 2 for r in rows),
        "review_status": Counter(r["review_status"] for r in rows),
        "execution": Counter(r.get("execution", "pilot_review") for r in rows),
        "tokens": {
            k: sum(r["tokens"][k] for r in rows) for k in ("prompt", "target_with_eos")
        },
        "maximum_sequence_tokens": max(sum(r["tokens"].values()) for r in rows),
        "tokenizer_sha256": tok_hash,
        "sha256": {},
        "scope": "Candidate pool. New rows have automated checks only. Supervise the last answer and EOS.",
    }
    if ds == "lua":
        manifest["lua_wasm_sha256"] = lua.digest(WASM.read_bytes())
    folder.mkdir(exist_ok=True)
    for filename, data in [
        ("records", rows),
        ("checks", checks),
        ("candidates", candidates),
    ]:
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data)
        gen.atomic(folder / f"{filename}.jsonl", text)
        manifest["sha256"][filename + ".jsonl"] = lua.digest(text.encode())
    gen.atomic(folder / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    print(folder, manifest["tokens"], manifest["execution"], flush=True)


def export(ds, workers):
    folder = output(ds)
    pilot = folder.parent / "reviewed_v1"
    tok = tokenizer()
    tok_hash = lua.digest(gen.TOKENIZER.read_bytes())
    prior = load(pilot / "manifest.json")
    if prior["tokenizer_sha256"] != tok_hash:
        raise ValueError("Different pilot tokenizer")
    for name, expected in prior["sha256"].items():
        if lua.digest((pilot / name).read_bytes()) != expected:
            raise ValueError(f"Pilot file changed: {name}")
    base = lines(pilot / ("candidates.jsonl" if ds == "lua" else "train.jsonl"))
    by_id = {r["id"]: r for r in lines(pilot / "records.jsonl")}
    checks_by_id = {r["id"]: r for r in lines(pilot / "checks.jsonl")}
    old = [by_id[r["id"]] for r in base]
    old_checks = [checks_by_id[r["id"]] for r in base]
    if any(record["messages"] != pair["messages"] for record, pair in zip(old, base)):
        raise ValueError("Pilot records do not match training messages")
    tasks = lua_tasks() if ds == "lua" else specifications()
    quotas = prior["counts"]

    def one(key):
        record, check = (lua_record if ds == "lua" else assistant_record)(
            folder, key, tasks[key], tok
        )
        result = load(folder / "screen" / f"{key}.json")
        if (
            result["hash"] != gen.digest([m["content"] for m in record["messages"]])
            or result["model"] != MODEL
        ):
            raise ValueError(f"Stale screen at {key}")
        if result["assessment"].lower().strip(" .") != "ok":
            path = folder / "decisions" / f"{key}.json"
            if not path.exists():
                raise ValueError(f"Unresolved model flag at {key}")
            decision = load(path)
            if (
                decision["screen_sha256"] != gen.digest(result)
                or decision["decision"] != "keep"
            ):
                raise ValueError(f"Unresolved model flag at {key}")
            check["resolution"] = decision
        record["review_status"] = "automated_checks"
        check["model_assessment"] = result["assessment"]
        return record, check

    with ThreadPoolExecutor(workers) as pool:
        records, checks = map(list, zip(*pool.map(one, tasks)))
    write(folder, records, checks, quotas, 9, tok_hash, ds)
    write(
        folder.parent / "candidates_1000",
        old + records,
        old_checks + checks,
        quotas,
        10,
        tok_hash,
        ds,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["lua", "assistant"])
    p.add_argument("--workers", type=int, choices=range(1, 13), default=6)
    args = p.parse_args()
    export(args.dataset, args.workers)
