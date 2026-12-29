"""Generate the 100 Lua SFT pilot candidates with OpenCode. See docs/guides/lua_sft_generation.md."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

if __name__ == "__main__" and not __package__:
    from opencode_client import MODEL, Retry, api_key, chat
else:
    from scripts.opencode_client import MODEL, Retry, api_key, chat

ROOT = Path(__file__).resolve().parents[1]
BRIEFS = ROOT / "docs/reviews/lua_sft_pilot.md"
OUTPUT = ROOT / "data/lua_sft/pilot"
INTENTS = {
    "I": "implement",
    "F": "fix",
    "E": "edit",
    "T": "test",
    "P": "predict",
    "X": "explain",
    "C": "clarify",
}
COUNTS = {"I": 30, "F": 20, "E": 15, "T": 10, "P": 10, "X": 10, "C": 5}
FIRST = ["I01", "I02", "I03", "F01", "F02", "E01", "T01", "P01", "X01", "C01"]
SYSTEM = """Author one original English user/assistant exchange for a small model learning standard Lua 5.4.
Output a single JSON object. No outer Markdown or reasoning. Use the exact string fields requested.
Write a natural, self-contained request from a programmer. Omit internal IDs, rubrics and hidden
checks. Use small concrete names and explicit edge semantics. No third-party libraries, external
state, files, network, dynamic loading, debug, OS calls or non-determinism. No secrets or personal data.
Meet every instruction exactly. Prefer short idiomatic solutions, no filler or ellipses. Aim for
under 250 words across the conversation. Private verification code is separate and must be executable
Lua, not comments. Escape newlines, quotes and backslashes correctly for JSON. Use double quotes
for JSON keys. Do not use unsupported JSON escapes such as backslash followed by a single quote."""
COMMON = """Return fields "topic" (short), "difficulty" (easy, medium or hard), "user", "assistant",
and the extra fields below, all strings."""
GUIDE = {
    "I": """Ask for only raw Lua code without Markdown. Supply a clear API signature and return contract.
Assistant is the complete code. Also return "tests": executable Lua assertions for at least three
distinct cases appended directly after the answer in the same chunk. Include the requested edge case.""",
    "F": """Include a short broken Lua function inside exactly one fenced lua block in user. State the
desired behavior. Ask for a drop-in replacement with the same signature. Return "tests": Lua assertions
for at least three cases appended directly to the fixed code. The same tests must fail on the broken
function. Do not invoke the broken example in the prompt code. No top-level return.""",
    "E": """Include the working starting code inside exactly one fenced lua block in user. Ask for a full
replacement. Cover both new behavior and what must stay compatible. Return "tests": Lua assertions
for at least three cases appended directly after the replacement in the same chunk. No top-level return.""",
    "T": """User specifies an exact function name and full API contract, asks for executable plain Lua
assertions ONLY without fences. Assistant writes tests calling the supplied function, no implementation.
Also return "reference", "alternate", "mutant": three standalone Lua definitions of that function
(no top-level return), two different correct implementations and the specified defective one. Appending
the answer to either correct definition must pass and to the mutant must fail an assertion.""",
    "P": """Include a tiny complete program with print inside exactly one fenced lua block in user.
Use deterministic output, one value per print. Ask for only the literal stdout lines without fences.
Assistant gives exactly those lines, omitting the final newline. Also return "rubric" explaining why.""",
    "X": """Give a concrete example inside exactly one fenced lua block in user. Ask for a concise
explanation or review. Assistant gives 1-3 precise sentences, no fenced code. Also return "rubric"
with required facts and one incorrect claim to reject.""",
    "C": """Write a short natural request omitting the critical detail. Do not tell the assistant to
ask a question or mention ambiguity. Assistant asks just one focused question, no solution.
Also return "rubric" explaining what decision depends on the answer.""",
}


def briefs():
    rows = {}
    for line in BRIEFS.read_text(encoding="utf-8").splitlines():
        if not re.match(r"^\| [A-Z]\d\d ", line):
            continue
        key, request, check = (v.strip() for v in line.strip("|").split("|"))
        if key in rows:
            raise ValueError(f"Duplicate brief {key}")
        if key == "F01":
            check = "Keep the signature option(t, key, fallback). The buggy code returns t[key] or fallback."
        rows[key] = (request, check)
    expected = {f"{k}{i:02}" for k, n in COUNTS.items() for i in range(1, n + 1)}
    if rows.keys() != expected:
        raise ValueError("Expected exactly the planned 100 brief IDs")
    return {k: rows[k] for k in FIRST + [k for k in rows if k not in FIRST]}


# Additional constraints for briefs that admit easy-to-miss edge cases.
HINTS = {
    "I18": "Use median(xs), a sorted copy, and these cases: {3,1,2} -> 2, {2,1} -> 1.5, {7} -> 7. Verify original order.",
    "F03": "Use function clean(s) return s:gsub('x','y') end. Check select('#', clean('xx')) == 1 and test the text separately.",
    "F06": "Use local defaults={} and function newBag() return {items=defaults} end. Make two bags and insert into one before checking the other.",
    "F08": "Use function totals(rows) with a fresh map, rows have category and amount. Broken code adds amount to nil on first key. Include empty input.",
    "F12": "Use function memo(pred) returning a closure for ONE string key argument. Count calls via an injected predicate returning false twice for same key.",
    "F19": "Use function attempt(fn) returning exactly the two values status and value for one-result callbacks. Broken: local ok,v=pcall(fn) then return ok and v~=false,v. Test error('bad',0) without line numbers, successful false and successful 7.",
    "E08": "Use function run(cmd,n) with inc and dec, unknown returns nil,'unknown'. Supply FULL replacement including local handler table. Test run('inc',4) == 5, run('dec',4) == 3, and unknown.",
    "E11": "Use a single named function unsubscribe(handlers,fn) that removes first match in place. No module or top-level return. Use distinct local functions as callbacks.",
    "E12": "Use function build(...) return table.pack(...) end for new builder, test its n field and positions. Include build() and build(1,nil,3,nil).",
    "T04": "Percent escape spaces as %20 and percent as %25. Prefer explicit byte loops or plain lookup replacements. Defective version also changes newly emitted %20 to %2520. Assert escape(' ') == '%20'.",
    "X08": "Example snippet uses string.match with the pattern 'cat|dog'. Return EXACTLY topic, difficulty, user, assistant and rubric, each a non-empty JSON string.",
}


def prompt(key, brief):
    instruction = GUIDE[key[0]]
    if key[0] in "FE":
        if int(key[1:]) % 2:
            instruction += "\nUser asks for raw Lua code only without Markdown. Assistant outputs only code."
        else:
            instruction += "\nUser requests one explanatory sentence followed by exactly one fenced lua block. Use this format."
    if key[0] == "I" and key != "I30":
        instruction += """
Only define named functions. No module, no top-level return and no imports.
Example assistant: function add(x,y) return x+y end
Example tests: assert(add(1,2)==3) ... (only calls and assertions, never redefine the function).
"""
    if key == "I30":
        instruction += "\nReturn the module at the end. The harness sets local M to the returned table. In tests only call M.toCelsius and M.toFahrenheit. Never define M in tests."
    if key[0] in "IFE":
        instruction += """
STRICT separation: "tests" is a THIRD string field. User must NOT request tests, checks or assertions.
Assistant must NEVER include usage examples or test code. Put ALL verification exclusively in "tests".
No mention of grading, the chunk, test cases, or the private instructions in either message.
The user's request should sound conversational. If explaining, exactly one sentence, no preamble."""
    if key == "T01":
        instruction += (
            " For length three: index zero maps to 3, -1 to 2, -2 to 1, -3 to 3."
        )
    if key == "X01":
        instruction += " Focus on LOCAL recursion. A visible global or outer binding also permits recursion."
    if key[0] in "IFET":
        instruction += "\nNever redefine the answer in the private checks. Test by calling the defined name. All fields must be strings."
    if key in HINTS:
        instruction += "\nAuthor guidance: " + HINTS[key]
    if answer_format(key) == "sentence_and_code":
        instruction += "\nMANDATORY assistant string starts with one sentence of prose, THEN newline and ```lua, replacement code, closing ```. No other blocks."
    return f"{COMMON}\n{instruction}\nRequest brief: {brief[0]}\nPrivate grading focus: {brief[1]}"


class Exhausted(RuntimeError):
    pass


def complete(token, text):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": text},
    ]
    content, usage = chat(token, messages, json_mode=True, max_tokens=3200)
    result = json.loads(content)
    if token in json.dumps(result):
        raise RuntimeError("Refusing response containing API credential")
    return result, usage


def answer_format(key):
    if key[0] in "FE" and int(key[1:]) % 2 == 0:
        return "sentence_and_code"
    return {"P": "stdout", "X": "explanation", "C": "question"}.get(key[0], "code")


def fenced(text):
    blocks = re.findall(r"```lua\s*\n(.*?)\n```", text, re.DOTALL | re.IGNORECASE)
    if len(blocks) != 1 or not blocks[0].strip():
        raise Retry("expected one fenced Lua block")
    return blocks[0]


def validate(key, row, tokenizer=None):
    extra = (
        ("reference", "alternate", "mutant")
        if key[0] == "T"
        else ("tests",)
        if key[0] in "IFE"
        else ("rubric",)
    )
    if not isinstance(row, dict) or not all(
        isinstance(row.get(k), str) and row[k].strip()
        for k in ("topic", "difficulty", "user", "assistant", *extra)
    ):
        raise Retry("missing required string field")
    if row["difficulty"] not in ("easy", "medium", "hard"):
        raise Retry("invalid difficulty")
    user, answer = row["user"], row["assistant"]
    if re.search(
        "ask for only|grading focus|return fields|write a tiny complete program with print inside",
        user,
        re.IGNORECASE,
    ):
        raise Retry("User request leaked author instructions")
    if re.search(r"<\||<think>|\x00", user + answer, re.IGNORECASE):
        raise Retry("unexpected control marker")
    if key[0] in "FEPX":
        fenced(user)
    fmt = answer_format(key)
    if fmt == "sentence_and_code":
        fenced(answer)
        if answer.lstrip().startswith("```") or not answer.rstrip().endswith("```"):
            raise Retry("missing short explanation or trailing prose")
    elif "```" in answer:
        raise Retry("unexpected answer fence")
    if fmt == "question" and (
        answer.count("?") != 1 or not answer.strip().endswith("?")
    ):
        raise Retry("expected one question")
    if (
        key[0] in "IFE"
        and "assert" not in row["tests"]
        or key[0] == "T"
        and "assert" not in answer
    ):
        raise Retry("expected assertions")
    if key[0] in "IFE" and re.search(
        r"(?i)\b(assertions?|tests|test cases?|grading)\b",
        user.split("```")[0] + " " + user.split("```")[-1],
    ):
        raise Retry(
            "Separate tests from user and assistant, omit requests for assertions"
        )
    if key[0] in "IFE" and row["tests"].strip() in answer:
        raise Retry("Private tests copied into answer")
    counts = {}
    if tokenizer:
        counts = {
            "prompt": len(
                tokenizer.encode(f"User\n{user}\nAssistant\n", add_special_tokens=False)
            ),
            "target_with_eos": len(tokenizer.encode(answer, add_special_tokens=False))
            + 1,
        }
        if sum(counts.values()) > 1024:
            raise Retry("conversation exceeds 1024 tokens")
    return {k: row[k] for k in extra}, counts


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def run_lua(source, wasm):
    # Only the pinned isolated WASM worker runs generated strings, never a host Lua interpreter.
    try:
        proc = subprocess.run(
            ["node", ROOT / "scripts/lua_worker.mjs", wasm],
            input=source,
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
            env={"PATH": os.environ["PATH"]},
        )
    except subprocess.TimeoutExpired:
        raise Retry("Lua timeout") from None
    if proc.returncode:
        raise Retry("isolated worker failed")
    return json.loads(proc.stdout)


def verify(key, row, wasm):
    if not wasm or key[0] in "CX":
        return "pending"
    user, answer = row["user"], row["assistant"]

    def expect(src, label, broken=False):
        status, output = run_lua(src, wasm)
        if broken:
            if status != "error" or (key[0] == "T" and "assert" not in output):
                raise Retry(label + " must fail the checks at runtime")
        elif status != "ok":
            # Avoid echoing arbitrary output back to the provider.
            line = re.match(r"candidate:(\d+):", output)
            raise Retry(
                label
                + " failed Lua "
                + status
                + (" at line " + line[1] if line else "")
            )
        return output

    if key[0] == "P":
        if expect(fenced(user), "program") != answer:
            raise Retry(
                "prediction does not match stdout, choose a simple deterministic trace"
            )
    elif key[0] == "T":
        for name in ("reference", "alternate", "mutant"):
            expect(row[name] + "\n" + answer, name, name == "mutant")
    else:
        code = fenced(answer) if answer_format(key) == "sentence_and_code" else answer
        if key == "I30":
            code = "local M=(function()\n" + code + "\nend)()"
        if run_lua(row["tests"], wasm)[0] == "ok":
            raise Retry(
                "Tests pass without the answer. Remove all solution definitions from tests."
            )
        expect(code + "\n" + row["tests"], "solution plus tests")
        if key[0] == "F":
            expect(fenced(user) + "\n" + row["tests"], "original function", True)
    return "passed"


def prepare(key, row):
    if key[0] in "IFE":
        answer = row["assistant"]
        code = fenced(answer) if answer_format(key) == "sentence_and_code" else answer
        row["tests"] = row["tests"].strip().removeprefix(code.strip()).strip()


def cached_row(key, brief, file):
    cached = json.loads(file.read_text())
    if (
        cached["brief_sha256"] != digest(json.dumps(brief).encode())
        or cached["model"] != MODEL
    ):
        raise ValueError(
            f"Brief or model changed for {key}, use a new output directory"
        )
    return cached


def generate(key, brief, folder, token, tokenizer, attempts, wasm=None):
    text = prompt(key, brief)
    file = folder / f"{key}.json"
    if file.exists():
        return cached_row(key, brief, file)
    for attempt in range(attempts):
        try:
            row, usage = complete(token, text)
            validate(key, row)
            prepare(key, row)
            validate(key, row, tokenizer)
            verify(key, row, wasm)
            entry = {
                "model": MODEL,
                "brief_sha256": digest(json.dumps(brief).encode()),
                "fingerprint": digest((MODEL + SYSTEM + text).encode()),
                "row": row,
                "usage": usage,
            }
            atomic(file, json.dumps(entry, ensure_ascii=False, indent=2) + "\n")
            return entry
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
            print(f"{key} attempt {attempt + 1}: {reason}", file=sys.stderr, flush=True)
            if attempt + 1 == attempts:
                raise Exhausted(f"{key} failed after {attempts} attempts") from None
            if isinstance(e, Retry) and not reason.startswith("HTTP"):
                text = (
                    prompt(key, brief)
                    + "\nCorrect the following problem in your new answer: "
                    + reason
                )
                text += "\nMake the task smaller. No top-level returns. Ensure the input and output examples are consistent."
            else:
                time.sleep(2 ** (attempt + 1))


def export(out, tasks, tokenizer, tok_hash, wasm=None):
    records, checks, candidates = [], [], []
    seen = set()
    for key, brief in tasks.items():
        path = out / "cache" / f"{key}.json"
        if not path.exists():
            continue
        entry = cached_row(key, brief, path)
        row = entry["row"]
        private, counts = validate(key, row, tokenizer)
        normalized = " ".join(row["user"].lower().split())
        if normalized in seen:
            raise ValueError(f"Duplicate prompt at {key}")
        seen.add(normalized)
        messages = [
            {"role": role, "content": row[role]} for role in ("user", "assistant")
        ]
        candidates.append({"id": key, "messages": messages})
        records.append(
            {
                "id": key,
                "split": "train",
                "family_id": key,
                "primary_intent": INTENTS[key[0]],
                "topic": row["topic"],
                "difficulty": row["difficulty"],
                "runtime": "Lua 5.4",
                "output_format": answer_format(key),
                "messages": messages,
                "provenance": {
                    "model": MODEL,
                    "provider": "OpenCode",
                    "brief": key,
                    "prompt_sha256": entry["fingerprint"],
                },
                "edits": entry.get("edits", []),
                "review_status": "pending",
                "check_id": key,
                "tokens": counts,
                "execution": verify(key, row, wasm),
                "usage": entry["usage"],
            }
        )
        checks.append({"id": key, "focus": brief[1], **private})
    manifest = {
        "model": MODEL,
        "count": len(records),
        "review_status": "pending",
        "counts": Counter(r["primary_intent"] for r in records),
        "execution": Counter(r["execution"] for r in records),
        "tokens": {
            k: sum(r["tokens"].get(k, 0) for r in records)
            for k in ("prompt", "target_with_eos")
        }
        if tokenizer
        else None,
        "lua_wasm_sha256": digest(wasm.read_bytes()) if wasm else None,
        "tokenizer_sha256": tok_hash,
        "briefs_sha256": digest(BRIEFS.read_bytes()),
        "sha256": {},
    }
    for name, rows in [
        ("records", records),
        ("checks", checks),
        ("candidates", candidates),
    ]:
        content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        atomic(out / f"{name}.jsonl", content)
        manifest["sha256"][name + ".jsonl"] = digest(content.encode())
    atomic(out / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    print(f"{len(records)} candidates in {out}")


def default_file(name):
    path = OUTPUT.parent / name
    return path if path.exists() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument(
        "--limit", type=int, choices=range(1, 101), metavar="1..100", default=100
    )
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--attempts", type=int, choices=range(1, 6), default=3)
    parser.add_argument(
        "--tokenizer", type=Path, default=default_file("tokenizer.json")
    )
    parser.add_argument("--lua-wasm", type=Path, default=default_file("lua.wasm"))
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect planned API calls without reading the key",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Rebuild exports from cached responses only",
    )
    args = parser.parse_args()
    tasks = briefs()
    out = args.out
    cache = out / "cache"
    pending = [
        k for k in list(tasks)[: args.limit] if not (cache / f"{k}.json").exists()
    ]
    print(f"{MODEL}: {len(pending)} missing of first {args.limit} briefs", flush=True)
    if args.dry_run:
        return
    tokenizer = tok_hash = None
    if args.tokenizer:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        tok_hash = digest(args.tokenizer.read_bytes())
    if not args.lua_wasm:
        print("No Lua WASM supplied. Execution checks pending.", file=sys.stderr)
    if not tokenizer:
        print("No Hula tokenizer supplied. Token lengths unchecked.", file=sys.stderr)
    if args.lua_wasm and run_lua("print(_VERSION)", args.lua_wasm) != ["ok", "Lua 5.4"]:
        raise RuntimeError("Lua 5.4 worker unavailable")
    cache.mkdir(parents=True, exist_ok=True)
    if pending and not args.offline:
        failed = []
        token = api_key()
        try:
            with ThreadPoolExecutor(args.workers) as pool:
                futures = {
                    pool.submit(
                        generate,
                        k,
                        tasks[k],
                        cache,
                        token,
                        tokenizer,
                        args.attempts,
                        args.lua_wasm,
                    ): k
                    for k in pending
                }
                try:
                    for job in as_completed(futures):
                        try:
                            job.result()
                        except Exhausted:
                            failed.append(futures[job])
                            continue
                        print(f"{futures[job]} saved", flush=True)
                finally:
                    for job in futures:
                        job.cancel()
        finally:
            export(out, tasks, tokenizer, tok_hash, args.lua_wasm)
        if failed:
            raise RuntimeError("Rerun to retry: " + ", ".join(failed))
    else:
        export(out, tasks, tokenizer, tok_hash, args.lua_wasm)


if __name__ == "__main__":
    try:
        main()
    except (Retry, RuntimeError, ValueError, OSError) as exc:
        sys.exit(str(exc))
