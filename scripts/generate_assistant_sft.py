"""Build Hula's general assistant pilot from independent prompts and grading criteria."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tokenizers import Tokenizer

if __name__ == "__main__" and not __package__:
    from opencode_client import MODEL, Retry, api_key, chat
else:
    from scripts.opencode_client import MODEL, Retry, api_key, chat

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "data_build/assistant_sft/pilot.json"
OUT = ROOT / "data/assistant_sft/pilot"
TOKENIZER = ROOT / "data/lua_sft/tokenizer.json"
CATEGORIES = {
    "G": ("instruction", 20),
    "Q": ("explanation", 15),
    "S": ("summary", 10),
    "W": ("rewrite", 10),
    "E": ("extraction", 10),
    "J": ("json", 10),
    "M": ("multi_turn", 10),
    "C": ("clarification", 5),
    "U": ("uncertainty", 5),
    "K": ("constraints", 5),
}
SYSTEM = """You are a helpful general assistant. Answer the user's request directly in concise, natural English.
Honor the exact requested format, including case, line breaks and punctuation. For JSON give raw JSON only.
Use only the supplied facts and ordinary reasoning. Keep names, dates, quantities and uncertainty accurate.
If a missing detail blocks the task, ask just one focused question. Correct mistaken premises politely.
Do not invent details or claim to have taken external actions. Skip preambles, offers of further help and hidden reasoning."""


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def atomic(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def load_tasks():
    rows = json.loads(TASKS.read_text())
    expected = {
        f"GA-{c}{n:02}"
        for c, (_, size) in CATEGORIES.items()
        for n in range(1, size + 1)
    }
    if len(rows) != 100 or {r["id"] for r in rows} != expected:
        raise ValueError("Unexpected pilot IDs")
    for r in rows:
        if r["id"][3] != r["category"] or len(r["requests"]) != 1 + (
            r["category"] == "M"
        ):
            raise ValueError(r["id"])
    if len({r["requests"][0].lower().strip() for r in rows}) != len(rows):
        raise ValueError("Duplicate first request")
    return sorted(rows, key=lambda r: r["id"][-2:] != "01")


def unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def check(answer, rules):
    if (
        not isinstance(answer, str)
        or not answer.strip()
        or re.search(r"<\||</?think>|\x00", answer, re.IGNORECASE)
    ):
        raise Retry("invalid response or control token")
    if "exact" in rules and answer != rules["exact"]:
        raise Retry("exact match")
    if "json_value" in rules:
        try:
            parsed = json.loads(answer, object_pairs_hook=unique_keys)
        except ValueError:
            raise Retry("invalid JSON") from None
        if digest(parsed) != digest(rules["json_value"]):
            raise Retry("JSON value or type mismatch")
    for group in rules.get("contains", []):
        if not any(word.casefold() in answer.casefold() for word in group.split("|")):
            raise Retry("missing content")
    if any(word.casefold() in answer.casefold() for word in rules.get("avoid", [])):
        raise Retry("unwanted content")
    if rules.get("question") and (answer.count("?") != 1 or not answer.endswith("?")):
        raise Retry("one question expected")
    if "sentences" in rules:
        # Opt-in check for short English prose, including honorifics and times.
        text = re.sub(r"(?i)\b(mr|mrs|ms|dr|prof)\.(?=\s+\w)", r"\1", answer.strip())
        text = re.sub(r"\b([aApP])\.[mM]\.(?=\s+[a-z])", r"\1m", text)
        sentences = re.split(r"(?<=[.?!])\s+", text)
        if len(sentences) != rules["sentences"]:
            raise Retry("sentence count")
    if "lines" in rules and len(answer.splitlines()) != rules["lines"]:
        raise Retry("line count")
    if "max_words" in rules and len(answer.split()) > rules["max_words"]:
        raise Retry("word limit")
    if "exact_words" in rules and len(answer.split()) != rules["exact_words"]:
        raise Retry("word count")
    if not answer.startswith(rules.get("start", "")):
        raise Retry("prefix")
    if "verbs" in rules:
        lines = answer.splitlines()
        if len(lines) != len(rules["verbs"]) or any(
            len(line.split()) != rules["line_words"]
            or line.split()[0] != verb
            or not re.fullmatch("[A-Za-z ]+", line)
            for verb, line in zip(rules["verbs"], lines)
        ):
            raise Retry("imperative lines")


def measure(messages, tok):
    prefix = (
        "".join(f"{m['role'].title()}\n{m['content']}\n" for m in messages[:-1])
        + "Assistant\n"
    )
    answer = messages[-1]["content"]
    encoded = [tok.encode(s, add_special_tokens=False).ids for s in (prefix, answer)]
    if (
        tok.decode(encoded[0] + encoded[1], skip_special_tokens=False)
        != prefix + answer
    ):
        raise Retry("tokenizer round trip")
    counts = {"prompt": len(encoded[0]), "target_with_eos": len(encoded[1]) + 1}
    if sum(counts.values()) > 1024:
        raise Retry("pilot length limit")
    return counts


def conversation(task, cache, tok, token=None, attempts=3):
    key = task["id"]
    messages = []
    usage = Counter()
    traces = []
    system = SYSTEM
    if task["category"] == "C":
        system += " Respond with exactly one direct question ending with a question mark, without a preamble or additional suggestions."
    for turn, request in enumerate(task["requests"], 1):
        messages.append({"role": "user", "content": request})
        path = cache / f"{key}-{turn}.json"
        history = [{"role": "system", "content": system}, *messages]
        fingerprint = digest([MODEL, history])
        rules = (
            task["checks"]
            if turn == len(task["requests"])
            else task.get("first_checks", {})
        )
        if path.exists():
            row = json.loads(path.read_text())
            if row["hash"] != fingerprint:
                raise ValueError(f"{key} cached input changed, choose a fresh --out")
            check(row["answer"], rules)
        elif token is None:
            return None
        else:
            for attempt in range(1, attempts + 1):
                try:
                    answer, used = chat(token, history)
                    answer = answer.strip()
                    check(answer, rules)
                    measure([*messages, {"role": "assistant", "content": answer}], tok)
                    row = {
                        "hash": fingerprint,
                        "model": MODEL,
                        "answer": answer,
                        "usage": used,
                        "attempt": attempt,
                    }
                    atomic(path, json.dumps(row, ensure_ascii=False, indent=2) + "\n")
                    break
                except (
                    Retry,
                    OSError,
                    http.client.HTTPException,
                    json.JSONDecodeError,
                    KeyError,
                    IndexError,
                    TypeError,
                ) as e:
                    reason = str(e) if isinstance(e, Retry) else type(e).__name__
                    print(f"{key}/{turn} attempt {attempt}: {reason}", flush=True)
                    if attempt == attempts:
                        return None
                    if not isinstance(e, Retry) or reason.startswith("HTTP"):
                        time.sleep(2**attempt)
        messages.append({"role": "assistant", "content": row["answer"]})
        usage.update(row["usage"])
        traces.append(row["hash"])
    return {
        "id": key,
        "messages": messages,
        "split": "train",
        "family_id": key,
        "primary_intent": CATEGORIES[task["category"]][0],
        "topic": task["topic"],
        "difficulty": task["difficulty"],
        "check_id": key,
        "review_status": "pending",
        "tokens": measure(messages, tok),
        "usage": dict(usage),
        "provenance": {
            "provider": "OpenCode",
            "model": MODEL,
            "request_sha256": traces,
        },
    }


def export(out, tasks, tok, tok_path):
    records = []
    checks = []
    for task in tasks:
        r = conversation(task, out / "cache", tok)
        if r:
            records.append(r)
            checks.append(
                {
                    k: task[k]
                    for k in ("id", "criterion", "checks", "first_checks")
                    if k in task
                }
            )
    pairs = [{"id": r["id"], "messages": r["messages"]} for r in records]
    manifest = {
        "model": MODEL,
        "count": len(records),
        "review_status": "pending",
        "counts": Counter(r["primary_intent"] for r in records),
        "tokens": {
            k: sum(r["tokens"][k] for r in records)
            for k in ("prompt", "target_with_eos")
        },
        "assistant_turns": sum(len(r["messages"]) // 2 for r in records),
        "tokenizer_sha256": hashlib.sha256(tok_path.read_bytes()).hexdigest(),
        "briefs_sha256": hashlib.sha256(TASKS.read_bytes()).hexdigest(),
        "sha256": {},
    }
    for name, rows in [("records", records), ("checks", checks), ("candidates", pairs)]:
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        atomic(out / f"{name}.jsonl", text)
        manifest["sha256"][name + ".jsonl"] = hashlib.sha256(text.encode()).hexdigest()
    atomic(out / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    print(f"Exported {len(pairs)} candidates to {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--limit", type=int, choices=range(1, 101), metavar="1..100", default=100
    )
    p.add_argument("--workers", type=int, choices=range(1, 9), default=5)
    p.add_argument("--attempts", type=int, choices=range(1, 5), default=3)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    tasks = load_tasks()
    tok = Tokenizer.from_file(str(args.tokenizer))
    tok.no_padding()
    tok.no_truncation()
    cache = args.out / "cache"
    pending = [t for t in tasks[: args.limit] if conversation(t, cache, tok) is None]
    print(f"{MODEL}: {len(pending)} missing of first {args.limit}", flush=True)
    if args.dry_run:
        return
    cache.mkdir(parents=True, exist_ok=True)
    failed = [task["id"] for task in pending] if args.offline else []
    try:
        if pending and not args.offline:
            token = api_key()
            with ThreadPoolExecutor(args.workers) as pool:
                futures = {
                    pool.submit(conversation, t, cache, tok, token, args.attempts): t[
                        "id"
                    ]
                    for t in pending
                }
                try:
                    for job in as_completed(futures):
                        if job.result() is None:
                            failed.append(futures[job])
                finally:
                    for job in futures:
                        job.cancel()
    finally:
        export(args.out, tasks, tok, args.tokenizer)
    if failed:
        raise SystemExit("Incomplete conversations: " + ", ".join(sorted(failed)))


if __name__ == "__main__":
    try:
        main()
    except (Retry, RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None
