"""Freeze math_lua_v1 from the local benchmark checkouts and Hula's cached Gym export."""

from __future__ import annotations

import argparse
import io
import itertools
import json
import random
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shared.evaluation.manifest import digest, fingerprint, records
from shared.evaluation.math_lua.lua import Sandbox, lua_checks
from shared.evaluation.math_lua.suite import (
    BBH,
    DEFAULT,
    LUA,
    LUA_STOPS,
    POLICY,
    SIZES,
    VERSION,
    line,
    sha,
    split_ids,
    write_rows,
)

REVISIONS = {
    "grade-school-math": "3101c7d5072418e28b9008a6636bde82a006892c",
    "BIG-Bench-Hard": "9ee07bd481feebf959a6b59d61ea57bdcf30964d",
    "MultiPL-E": "982def08a2032df42e47603936d4dda520e6290d",
    "reasoning-gym": "e6afae9dd186f1590addfc58262f6d8fad031ba6",
    "lm-evaluation-harness": "65a25f43a712bceced763bcb2a1e31e16936253f",
}


def norm(s):
    return " ".join(s.casefold().split())


def overlap(texts, data):
    """Screen exact user turns and shared 12-word spans. Never read private eval keys."""
    files = [
        data / f"sft_reviewed_v9/{x}_sft/candidates_1000/candidates.jsonl" for x in ("assistant", "lua")
    ]
    files.append(data / "smol_sft_v1/records.jsonl")
    if not all(path.exists() for path in files):
        return {"sft": "unverified", "pretraining": "unverified"}

    def spans(text):
        words = text.split()
        return (" ".join(words[i : i + 12]) for i in range(len(words) - 11))

    phrases = defaultdict(set)
    whole = defaultdict(set)
    for identity, text in texts:
        text = norm(text)
        whole[text].add(identity)
        for chunk in spans(text):
            phrases[chunk].add(identity)
    exact, near, turns = set(), set(), 0
    for file in files:
        for row in records(file):
            for msg in row["messages"]:
                if msg["role"] != "user":
                    continue
                turns += 1
                text = norm(msg["content"])
                exact.update(whole.get(text, ()))
                for chunk in spans(text):
                    near.update(phrases.get(chunk, ()))
    return {
        "files": {str(f.relative_to(data)): digest(f) for f in files},
        "user_turns": turns,
        "exact": sorted(exact),
        "shared_12_words": sorted(near),
        "pretraining": "unverified",
    }


def translated(repo):
    builder = repo / "dataset_builder"
    with chdir(builder):
        sys.path.insert(0, str(builder))
        old = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            from generic_translator import list_originals, translate_prompt_and_tests
            from humaneval_to_lua import Translator
        finally:
            sys.path.pop(0)
            sys.dont_write_bytecode = old
        tr = Translator()
        if tr.stop() != LUA_STOPS:
            raise ValueError("Upstream stop tokens changed")
        for task, root in zip(LUA, ("mbpp-typed", "originals-with-cleaned-doctests"), strict=True):
            skipped = []
            for number, source in sorted(list_originals(root).items()):
                log = io.StringIO()
                with redirect_stdout(log), redirect_stderr(log):
                    result = translate_prompt_and_tests(
                        source,
                        tr,
                        "transform",
                        "reworded",
                        add_canonical_to_prompt=False,
                        panic_on_test_fail=True,
                    )
                if result is None:
                    if "does not currently support translating sets" not in log.getvalue():
                        raise ValueError(f"Unexpected translation failure {source.name}: {log.getvalue()}")
                    skipped.append(number)
                    continue
                prompt, tests = result
                n = tests.count("lu.assertEquals(")
                entry = re.search(r"local function (\w+)\([^\n]*\)\n$", prompt)
                if (
                    not entry
                    or f"local candidate = {entry[1]}\n" not in tests
                    or not n
                    or n
                    != sum(row.lstrip().startswith("assert ") for row in source.read_text().splitlines())
                ):
                    raise ValueError(f"Inconsistent translation for {source.stem}")
                desc = re.sub(r"^-- ?", "", prompt.split("local function ")[0], flags=re.MULTILINE)
                key = {"tests": tests, "assertions": n, "entry": entry[1]}
                yield task, source.stem, prompt, key, desc
            if skipped != ([115, 473, 582] if task == LUA[0] else []):
                raise ValueError(f"Unexpected skipped IDs {skipped}")


def diagnostics(gym, sandbox, add):
    for level, terms in (("easy", 2), ("hard", 5)):
        expressions = {
            r["metadata"]["expression"]: r
            for r in records(gym)
            if r["task"] == "chain_sum" and r["level"] == level
        }
        if len(expressions) < 16:
            raise ValueError("Need 16 unique arithmetic examples per level")
        for expr in sorted(expressions, key=lambda s: sha("1729|" + s))[:16]:
            row = expressions[expr]
            match = r"[0-9]" + r"(?: [+-] [0-9])" * (terms - 1)
            if not re.fullmatch(match, expr) or sum(
                map(int, re.findall(r"[+-]?\d", expr.replace(" ", "")))
            ) != int(row["target"]):
                raise ValueError(f"Bad chain sum {expr}")
            add(f"sum{terms}", "sum-" + sha(expr), f"Q: {row['question']}\nA:", {"answer": row["target"]})

    rng = random.Random(1729)
    names = ["Amy", "Ben", "Cy", "Dan"]
    colors = ["red", "blue", "green", "white"]
    pairs = [(a, b) for a in range(4) for b in range(a + 1, 4)]
    starts = rng.sample(list(itertools.permutations(colors)), 16)
    for i, start in enumerate(starts):
        who = rng.randrange(4)
        wanted = [i % 4, (i + 1 + (i // 4) % 3) % 4]
        while True:
            swaps = rng.sample(pairs, 3)
            state = list(start)
            outcomes = []
            for a, b in swaps:
                state[a], state[b] = state[b], state[a]
                outcomes.append(colors.index(state[who]))
            if [outcomes[0], outcomes[2]] == wanted:
                break
        group = f"pair-{i:02}"
        for k in (1, 3):
            facts = " ".join(f"{name} has {color}." for name, color in zip(names, start, strict=True))
            moves = " ".join(f"{names[a]} and {names[b]} swap." for a, b in swaps[:k])
            prompt = (
                f"Q: {facts} {moves} What does {names[who]} have?\n(A) red (B) blue (C) green (D) white\nA:"
            )
            add(f"swap{k}", f"swap{k}-{i}", prompt, {"answer": f"({'ABCD'[outcomes[k - 1]]})"}, group)

    # One literal task and one separate expression task for each arithmetic operation.
    for i in range(16):
        op = ("+", "-", "*", "%")[i % 4]
        value = 2 + i // 4

        def result(x, op=op, value=value):
            return {"+": x + value, "-": x - value, "*": x * value, "%": x % value}[op]

        x = rng.randint(6, 24)
        expression = f"x {op} {value}"
        comment = {"+": "add", "-": "subtract", "*": "multiply", "%": "remainder"}[op]
        desc = {
            "+": f"add {value} to x",
            "-": f"subtract {value} from x",
            "*": f"multiply x by {value}",
            "%": f"return the remainder of x divided by {value}",
        }[op]
        cases = [(v, result(v)) for v in (x, 0, 1, -7, 31)]
        key = {"entry": "f", "tests": lua_checks("f", cases), "assertions": len(cases), "answer": expression}
        prompt = f"-- {desc}. Complete only the expression.\nlocal function f(x)\n  return "
        for code, expected in ((expression, "pass"), ("9999", "assertion")):
            if sandbox.evaluate(prompt + code + "\nend", key)[0] != expected:
                raise ValueError(f"Lua diagnostic {comment} failed its {expected} control")
        add("lua_expression", f"expr-{i}", prompt, key)
        literal = f"What number does this Lua code print?\nlocal function f(x) return {expression} end\nprint(f({x}))\nA:"
        add("lua_literal", f"literal-{i}", literal, {"answer": str(result(x))})


def build(sources, harness, gym, out):
    repos = {name: (harness if name == "lm-evaluation-harness" else sources / name) for name in REVISIONS}
    for name, repo in repos.items():
        commit = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
        changes = subprocess.check_output(["git", "-C", repo, "status", "--porcelain"])
        if commit != REVISIONS[name] or changes:
            raise ValueError(f"Expected clean {name} at {REVISIONS[name]}")
    inputs = {"gym.jsonl": digest(gym)}
    public, keys, texts, examples = [], [], [], {}

    def add(task, identity, prompt, key, group=None):
        public.append({"task": task, "id": identity, "group": group or identity, "prompt": prompt})
        keys.append(dict(id=identity, **key))

    gsm = sources / "grade-school-math/grade_school_math/data/test.jsonl"
    inputs["gsm8k"] = digest(gsm)
    for row in records(gsm):
        question = row["question"]
        target = row["answer"].rsplit("#### ", 1)
        if len(target) != 2 or not re.fullmatch(r"-?(?:\d+|\d{1,3}(?:,\d{3})+)", target[1].strip()):
            raise ValueError("Invalid GSM8K reference")
        identity = "gsm8k-" + sha(question)
        texts.append((identity, question))
        add(
            "gsm8k",
            identity,
            f"Q: {question}\nA: Let's think step by step.",
            {"answer": target[1].strip().replace(",", "")},
        )

    for task in BBH:
        path = sources / f"BIG-Bench-Hard/bbh/{task}.json"
        config = harness / f"lm_eval/tasks/bbh/cot_fewshot/{task}.yaml"
        inputs[task] = digest(path)
        inputs[task + ".yaml"] = digest(config)
        spec = yaml.safe_load(config.read_text())
        demos = spec["fewshot_config"]["samples"]
        template = spec["doc_to_text"]
        examples[task] = {
            "description": spec["description"],
            "template": template,
            "prefix": spec["description"]
            + "".join(template.replace("{{input}}", x["input"]) + x["target"] + "\n\n" for x in demos),
        }
        for row in json.loads(path.read_text())["examples"]:
            question = row["input"]
            if any(x["input"] == question for x in demos):
                raise ValueError("BBH demonstration overlap")
            identity = task + "-" + sha(question)
            texts.append((identity, question))
            add(task, identity, spec["description"] + f"Q: {question}\nA:", {"answer": row["target"]})

    repo = sources / "MultiPL-E"
    unit = repo / "src/luaunit.lua"
    inputs["luaunit"] = digest(unit)
    for task, name, prompt, key, desc in translated(repo):
        add(task, name, prompt, key, sha(norm(desc)))
        texts.extend([(name, desc), (name, prompt)])
    inputs["lua_originals"] = fingerprint(
        {
            f.name: digest(f)
            for d in ("mbpp-typed", "originals-with-cleaned-doctests")
            for f in (repo / "datasets" / d).glob("*.py")
        }
    )
    sandbox = Sandbox(unit, backend="wasm")
    if not sandbox.info["available"]:
        raise RuntimeError(f"Need working Node and pinned WASM for diagnostic controls: {sandbox.info}")
    diagnostics(gym, sandbox, add)
    if Counter(r["task"] for r in public) != SIZES or len({r["id"] for r in public}) != len(public):
        raise ValueError("Task counts or unique IDs did not match the plan")
    if len({r["prompt"] for r in public}) != len(public):
        raise ValueError("Duplicate prompt")
    manifest = {
        "version": VERSION,
        "seed": 1729,
        "revisions": REVISIONS,
        "inputs": inputs,
        "policy": POLICY,
        "examples": examples,
        "splits": split_ids(public),
        "sizes": SIZES,
        "overlap": overlap(texts, ROOT / "data"),
        "unsupported_mbpp": [115, 473, 582],
        "review_none": [k["id"] for k in keys if re.search(r"\bNone\b", k.get("tests", ""))],
        "diagnostic_worker": sandbox.info,
    }
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for stem, rows in (("prompts", public), ("keys", keys)):
        file = out / f"{stem}.jsonl"
        write_rows(file, rows)
        manifest[stem] = digest(file)
    shutil.copyfile(unit, out / "luaunit.lua")
    (out / "manifest.json").write_text(line(manifest))
    print({k: len(v) for k, v in manifest["splits"].items()})
    print("SHA-256", digest(out / "manifest.json"), out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=ROOT.parent / "llms/mathandlua")
    parser.add_argument("--harness", type=Path, default=ROOT.parent / "llms/lm-evaluation-harness")
    parser.add_argument("--gym", type=Path, default=ROOT / "data/eval/sources/gym.jsonl")
    parser.add_argument("--out", type=Path, default=DEFAULT)
    args = parser.parse_args()
    build(args.sources.resolve(), args.harness.resolve(), args.gym, args.out)
