"""Generate a resumable 900-conversation extension of either reviewed pilot."""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))
from scripts import generate_assistant_sft as assistant
from scripts import generate_lua_sft as lua
from scripts.opencode_client import MODEL, api_key

WASM = lua.OUTPUT.parent / "lua.wasm"
LUA_DOMAINS = [
    "a music sequencer with tracks, notes and integer beats",
    "a warehouse inventory with product tags, counts and bins",
    "a tile map editor with rows, coordinates and terrain",
    "an event calendar with rooms and minute offsets",
    "a library catalog with loans and book codes",
    "a sports league with rounds, teams and points",
    "a command-line text formatter with tokens, lines and columns",
    "a sensor log with integer readings and device IDs",
    "a drawing tool with layers, paths and color labels",
]
# One different programming objective per slot within each 100-row batch.
LUA_SKILLS = {
    "I": """stable partition by a predicate|run-length encode consecutive values|find the longest qualifying span|group records into new buckets|merge two already sorted sequences|wrap a 1-based index|build an iterator closure with a stopping rule|copy nested arrays without sharing rows|parse a delimited ASCII record|compare two records with a tie break|sum selected values in a range|map through a callback preserving false|clamp and transform bounded integers|construct a small lookup with a metatable default|produce adjacent differences|pack arguments preserving nil|invert a one-to-many mapping|insert an item into sorted order|find the first repeated identifier|apply several substitutions literally|count distinct values in each group|check a sequence invariant and return first failing index|compute overlapping windows|split a sequence into balanced batches|zip two arrays through shorter length|compute a small histogram|remove matching entries in place|implement a stateful counter factory|trim and normalize ASCII spacing|compute the intersection of two sets""",
    "F": """skips last element|false replaced with default|unintentional global state between calls|wrong order for equal ranks|removing while traversing forward skips neighbors|uses pattern matching instead of literal search|loses extra return values|mixes up key and value|fails on negative values|nested table aliases another row|starts at index zero|resets accumulator inside loop|prints instead of returning result|incorrect boolean precedence|wrong floor division or remainder|uses wrong field in comparator|fails when target absent|off by one slicing a string|captures shared mutable upvalue|counts a repeated item twice""",
    "E": """add optional limit|allow a custom separator|also return a count|add case insensitive mode|replace in-place edits with copy|support an optional predicate|accept an optional starting index|add a second sorting key|return a diagnostic on missing input|support an optional default that can be false|allow lookup by a custom key|handle empty input explicitly|add reverse traversal flag|add an optional callback to a loop|return source indices alongside results""",
    "T": """boundary-inclusive filter|stable first match|aggregation with negative inputs|literal substring replacement|reverse a sequence without mutation|last occurrence of a repeated value|combine duplicate keys by summation|optional boolean default|fixed size chunks including last partial|count values matching a condition""",
    "P": """numeric for with a step|two closures sharing state|simultaneous assignment|short circuit with zero and false|string.sub with negative indices|multiple return adjustment|metatable __index fallback|nested loop with break|table insert and remove|select on variable arguments""",
    "X": """why an alias observes changes|how __index differs from rawget|local shadowing and scope|pattern capture in gsub|iterator state held by a closure|ipairs stopping at a hole|difference between colon and dot method calls|what pcall returns|how a table sort comparator works|why parentheses affect multiple returns""",
    "C": """mutate input or produce a copy|policy for repeated identifiers|tie ordering|inclusive versus exclusive endpoint|meaning of missing entry""",
}
LUA_VARIANTS = [
    "use small named records",
    "include a nontrivial boundary",
    "work with a short dense sequence",
    "use a clear before and after example",
    "use two interacting conditions",
    "make a compact beginner-friendly example",
    "emphasize preserving input order or state",
    "show a realistic corner case",
    "use short distinct string keys",
]


LUA_REFINEMENTS = {}
for _key in [
    "P120",
    "P121",
    "P129",
    "P132",
    "P133",
    "P140",
    "P147",
    "P152",
    "P159",
    "P160",
    "P168",
    "P175",
    "P180",
    "P182",
    "P183",
    "P184",
    "P186",
    "P187",
    "P188",
    "P190",
]:
    LUA_REFINEMENTS[_key] = (
        "Use a tiny concrete program printing simple integers. The user must actually contain a Lua code block with triple backticks and lua, then source and a closing fence. The assistant field must contain just literal output lines. Include the rubric field."
    )
for _key in [
    "F106",
    "F107",
    "F167",
    "F175",
    "F179",
    "F206",
    "F207",
    "F211",
    "F227",
    "F243",
    "F251",
    "F255",
    "F264",
    "F279",
]:
    LUA_REFINEMENTS[_key] = (
        "Use a simple demonstrably broken function. Put a direct assertion first that fails for the supplied original and passes for your replacement. No syntax errors in the original."
    )
for _key in ["E156", "E196", "E201", "E217"]:
    LUA_REFINEMENTS[_key] = (
        "Clearly specify all defaults. Add a new optional feature without contradicting any existing requirement."
    )
for _key in ["C107", "C112", "C141"]:
    LUA_REFINEMENTS[_key] = (
        "Make the request natural and omit a genuinely critical decision. Do not mention any authoring requirements. Ask about only that missing decision."
    )
for _key in ["T182", "T187", "T188"]:
    LUA_REFINEMENTS[_key] = (
        "Keep this example very simple and test boundary conditions."
    )
for _key in ["X152", "X188"]:
    LUA_REFINEMENTS[_key] = (
        "Ask an everyday question about a small concrete snippet and answer precisely. Never repeat any authoring directions."
    )
for _key in ["I283", "I314"]:
    LUA_REFINEMENTS[_key] = (
        "Pick a specific input and return schema and spell out exactly how each result is structured in the user request."
    )
LUA_REFINEMENTS["E109"] = (
    "Clearly specify all defaults. Add a new optional feature without contradicting any existing requirement. Only track and note are required. Beat is optional."
)
LUA_REFINEMENTS["C103"] = (
    "Make the request natural and omit a genuinely critical decision. Do not mention any authoring requirements. Ask about only that missing decision. Specify ordering by start beat, but leave ties unstated."
)
LUA_REFINEMENTS["C110"] = (
    "Make the request natural and omit a genuinely critical decision. Do not mention any authoring requirements. Ask about only that missing decision. Do not specify a fallback value in the user request."
)
LUA_REFINEMENTS["X125"] = (
    "Ask an everyday question about a small concrete snippet and answer precisely. Never repeat any authoring directions. Use a simple iterator over a 1D row."
)
LUA_REFINEMENTS["I243"] = (
    "Pick a specific input and return schema and spell out exactly how each result is structured in the user request. Specify an array of pairs of overlapping loan records."
)
LUA_REFINEMENTS["C130"] = (
    "Make the request natural and omit a genuinely critical decision. Do not mention any authoring requirements. Ask about only that missing decision. Use average, not sum, so missing values matter."
)
LUA_REFINEMENTS["C140"] = (
    "Make the request natural and omit a genuinely critical decision. Do not mention any authoring requirements. Ask about only that missing decision. Ask for a lookup by device key. Omit what to return if absent."
)
LUA_REFINEMENTS["I342"] = (
    "Pick a specific input and return schema and spell out exactly how each result is structured in the user request. Encode contiguous runs of colors into records with named fields color and length."
)


for _key in ["I117", "I147", "I207", "I267", "I327", "I357"]:
    LUA_REFINEMENTS[_key] = (
        "Require arrays of names sorted alphabetically in every result bucket, independent of pairs order. Use table.sort and assert exact order with several names."
    )
LUA_REFINEMENTS.update(
    {
        "E128": "The original only walks forward, with NO reverse parameter. Add an optional reverse parameter and check both orders.",
        "E230": "Original uses or incorrectly to choose a default. Starting code and replacement must differ. Check false explicitly.",
        "I183": "The input terrain is a rectangular 2D array with distinct height and width. Compute height with #terrain and width with #terrain[1]. Test non-square boundaries.",
        "F108": "Use a dense sequence of records, ipairs, numeric indices and a field on the record. No pairs iteration.",
        "F248": "Use a dense array of records and ipairs. The original returns the array index instead of the device ID.",
        "F150": "Require a fresh copy of each flat row in an array of rows of terrain strings. Test that edits to the copy cannot change the input.",
    }
)


def lua_tasks():
    result = {}
    for batch, domain in enumerate(LUA_DOMAINS):
        for c, size in lua.COUNTS.items():
            skills = LUA_SKILLS[c].split("|")
            assert len(skills) == size
            for i, skill in enumerate(skills):
                key = f"{c}{101 + batch * size + i}"
                variant = LUA_VARIANTS[(batch + i) % 9]
                focus = {
                    "C": "Omit that one detail in the request. Ask only for that detail.",
                    "P": "Print at least two deterministic values on separate lines. No addresses.",
                    "X": "Explain the example accurately using Lua 5.4 semantics.",
                    "T": "Use an actual mutant with a plausible bug. Include boundary and ordinary inputs.",
                    "F": "A failing assertion on the original must pass on the replacement. Keep signature.",
                    "E": "Exercise original and new behavior, including default arguments if relevant.",
                    "I": "Check different inputs and a boundary independently.",
                }[c]
                result[key] = (
                    (
                        f"In {domain}, use this objective: {skill}. When relevant, {variant}. "
                        "Use domain-specific names. Vary the user's wording. Keep it small and self-contained. "
                        "Use only standard Lua 5.4. Avoid undefined ordering, sparse length, and floating-point equality."
                    ),
                    (focus + " " + LUA_REFINEMENTS.get(key, "")).strip(),
                )
    return result


def lua_candidate(key, row):
    # Some generated requests asked to write the supplied program AND predict it.
    # Scope those requests to stdout. Preserve the exact program and model answer.
    if not key.startswith("P") or row["user"].startswith("Trace this Lua 5.4 program."):
        return row
    variants = (
        "What does this Lua 5.4 snippet print? Just the output, please.",
        "I'm tracing this Lua program by hand. Show only the lines printed.",
        "Predict the exact standard output in Lua 5.4. Skip the explanation.",
        "List the printed values in order, keeping the original line breaks. No Markdown.",
        "What will appear in the console when I run this in Lua? Return only the output.",
        "Can you trace this Lua code? I'd like the printed lines alone.",
        "I need the expected stdout for this Lua example. No formatting or commentary.",
        "Run through the following snippet using Lua 5.4 rules. Reply with only what it prints.",
        "Please show the exact output of this code, without a code fence.",
        "Which lines does this program print? Give the result as plain text only.",
        "For this Lua snippet, show stdout exactly as printed. Leave out the code itself.",
    )
    source = lua.fenced(row["user"])
    question = variants[int(key[1:]) % len(variants)]
    return {**row, "user": f"{question}\n\n```lua\n{source}\n```"}


def output(dataset):
    return ROOT / "data" / f"{dataset}_sft" / "expansion_900"


def tokenizer():
    tok = Tokenizer.from_file(str(assistant.TOKENIZER))
    tok.no_padding()
    tok.no_truncation()
    return tok


def run_jobs(pending, generate, workers):
    if not pending:
        return
    token = api_key()
    start = time.monotonic()
    failed = []
    with ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(generate, key, token): key for key in pending}
        try:
            for n, job in enumerate(as_completed(jobs), 1):
                try:
                    job.result()
                except lua.Exhausted:
                    failed.append(jobs[job])
                if n % 25 == 0 or n == len(jobs):
                    print(
                        f"{n}/{len(jobs)} completed, {len(failed)} unresolved, {time.monotonic() - start:.0f}s",
                        flush=True,
                    )
        finally:
            for job in jobs:
                job.cancel()
    if failed:
        raise SystemExit("Retry unresolved IDs: " + ", ".join(sorted(map(str, failed))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["lua", "assistant"])
    p.add_argument("--workers", type=int, choices=range(1, 25), default=10)
    p.add_argument("--limit", type=int, default=900)
    p.add_argument("--attempts", type=int, choices=range(1, 6), default=3)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not 1 <= args.limit <= 900:
        p.error("limit must be 1..900")
    out = output(args.dataset)
    tok = tokenizer()
    cache = out / "cache"
    if args.dataset == "lua":
        tasks = lua_tasks()
        if lua.run_lua("print(_VERSION)", WASM) != ["ok", "Lua 5.4"]:
            raise RuntimeError("Worker unavailable")

        def generate(key, token):
            lua.generate(key, tasks[key], cache, token, tok, args.attempts, WASM)

        pending = []
        for key in list(tasks)[: args.limit]:
            file = cache / f"{key}.json"
            if file.exists():
                lua.cached_row(key, tasks[key], file)
            else:
                pending.append(key)
    else:
        from scripts.assistant_expansion import assistant_jobs

        tasks, pending, generate = assistant_jobs(out, args, tok, run_jobs)
    if len(tasks) != 900:
        raise RuntimeError("Incorrect task count")
    print(
        f"{MODEL} {args.dataset}: {len(pending)} missing in first {args.limit}",
        flush=True,
    )
    if not args.dry_run:
        cache.mkdir(parents=True, exist_ok=True)
        assistant.atomic(
            out / "tasks.json", json.dumps(tasks, indent=2, ensure_ascii=False) + "\n"
        )
        run_jobs(pending, generate, args.workers)


if __name__ == "__main__":
    main()
