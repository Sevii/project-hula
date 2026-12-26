"""Build label-free evaluation inputs alongside private keys and training groups."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer

from scripts.loop_fuel.schema import check, digest, encode, fingerprint, group, sides
from scripts.prepare_icot_data import render_icot_target

from .. import TOKENIZER, TOKENIZER_SHA
from ..layouts import pack
from . import DEST, PARENT, SEED
from .positions import rows, sample, selection
from .programs import (
    HEADER,
    bank,
    fixtures,
    inputs,
    literal,
    pickers,
    verify_bugs,
    verify_lua,
)

REPLY = "Reply with N, E, S or W."
TRACE = "Give a compact state trace, then | and the direction."
PROGRAMS = ("synth", "repair")


def emit(path, items):
    with path.open("x") as out:
        for item in items:
            out.write(encode(item) + "\n")


def record(family, split, prompt, answer, *, case=None, spec=None, **extra):
    body = dict(
        family=family,
        split=split,
        prompt=prompt,
        answer=str(answer),
        trace=case.row["trace"] if family == "trace" else [],
        depth=case.row["depth"] if case else 1,
        template_id=case.tag if case else spec.name,
        source=case.id if case else spec.name,
        **extra,
    )
    return dict(body, record_id=fingerprint(body), pair_id=None)


def tasks(split, pairs):
    train = split == "train"
    helpers = bank(train)
    nav = pickers(train)
    rng = Random(f"{SEED}-{split}")
    rng.shuffle(pairs)
    rng.shuffle(helpers)
    rng.shuffle(nav)
    assigned = defaultdict(list)
    cases = {}
    jobs = []
    groups = []
    excluded = Counter()
    seen = set()
    for i, twins in enumerate(pairs):
        for family in ("direct", "trace"):
            instruction = REPLY if family == "direct" else TRACE
            groups.append(
                group(
                    *(
                        record(
                            family,
                            split,
                            t.row["prompt"].replace(REPLY, instruction),
                            t.answer,
                            case=t,
                        )
                        for t in twins
                    )
                )
            )
        # Both sides run the same program. Never select a predicate by its answer.
        histories = [inputs(t) for t in twins]
        for j in range(len(helpers)):
            spec = helpers[(i + j) % len(helpers)]
            prompts = [spec.execution(h) for h in histories]
            if not seen.intersection(prompts):
                break
        else:
            raise ValueError("no unique execution question")
        seen.update(prompts)
        execute = []
        for t, h, prompt in zip(twins, histories, prompts, strict=True):
            cases[t.id] = h
            assigned[spec.name].append(t.id)
            assigned[nav[i % len(nav)].name].append(t.id)
            value = spec.expected(h)
            jobs.append(
                (HEADER + spec.body() + "\nreturn scan(" + literal(h) + ")", value)
            )
            execute.append(
                record("execute", split, prompt, value, case=t, program=spec.name)
            )
        groups.append(group(*execute))
        choice = selection(twins)
        if choice is None:
            excluded[twins[0].tag] += 1
            continue
        (a, b), runs = choice
        instruction = (
            f"A {a}, B {b}. Pick A or B. Take first open direction, then seek visible goal or "
            "nearest unvisited cell (NESW ties). Reach goal without returning here."
        )
        groups.append(
            group(
                *(
                    record(
                        "select",
                        split,
                        t.row["prompt"].replace(REPLY, instruction),
                        "A" if results[0]["pass"] else "B",
                        case=t,
                        runs=results,
                    )
                    for t, results in zip(twins, runs, strict=True)
                )
            )
        )
    verify_lua(jobs)
    suites = {}
    stats = {"source_pairs": len(pairs), "selection_excluded_pairs": dict(excluded)}
    if split in ("train", "val"):
        specs = helpers + nav
        suites = fixtures(specs, cases, assigned)
        caught = verify_bugs(specs, suites)
        stats.update(
            helpers=len(helpers),
            pickers=len(nav),
            fixtures=sum(map(len, suites.values())),
            bugs_detected=len(caught),
            min_witnesses=min(caught.values()),
        )
        for spec in specs:
            for family in PROGRAMS:
                groups.append(
                    group(
                        record(
                            family,
                            split,
                            spec.prompt(family == "repair"),
                            spec.body(),
                            spec=spec,
                        )
                    )
                )
    rng.shuffle(groups)
    return groups, suites, stats


def lengths(tok, row):
    def width(s):
        return len(tok.encode(s, add_special_tokens=False).ids)

    base = width(row["prompt"]) + width(row["answer"]) + 1
    return [
        base + width(render_icot_target(row["trace"], row["answer"], d)[0])
        for d in range(len(row["trace"]) + 1)
    ]


def generate(folder, parent):
    check(digest(TOKENIZER) == TOKENIZER_SHA, "tokenizer changed")
    tok = Tokenizer.from_file(str(TOKENIZER))
    data = sample(parent)
    info = {
        "seed": SEED,
        "parent": digest(parent / "manifest.json"),
        "tokenizer": TOKENIZER_SHA,
        "splits": {},
    }
    prompts = set()
    bodies = set()
    training_code = {
        s.body(broken) for s in bank(True) + pickers(True) for broken in (False, True)
    }
    validation_code = {
        s.body(broken) for s in bank(False) + pickers(False) for broken in (False, True)
    }
    check(
        training_code.isdisjoint(validation_code),
        "overlap between training and validation code, including bugs",
    )
    for split, pairs in data.items():
        groups, suites, stats = tasks(split, pairs)
        files = folder / split
        files.mkdir()
        flat = [r for g in groups for r in sides(g)]
        counts = Counter()
        tokens = Counter()
        maxima = Counter()
        for r in flat:
            f = r["family"]
            check(r["prompt"] not in prompts, "duplicate task prompt")
            prompts.add(r["prompt"])
            if f == "synth":
                check(r["answer"] not in bodies, "program overlap")
                bodies.add(r["answer"])
            counts[f] += 1
            sizes = lengths(tok, r)
            check(max(sizes) <= 512, f"{split} {f} exceeds budget: {max(sizes)}")
            tokens[f] += sizes[0]
            maxima[f] = max(maxima[f], max(sizes))
        stats.update(rows=counts, tokens_with_eos=tokens, max_tokens=maxima)
        info["splits"][split] = stats
        if split == "train":
            emit(files / "groups.jsonl", groups)
            emit(
                files / "rewards.jsonl",
                (
                    [
                        {
                            "source": t.id,
                            "template": t.tag,
                            "board": pack(t.board, t.moves),
                        }
                        for t in pair
                    ]
                    for pair in pairs
                ),
            )
        else:
            # Use a hash of public fields only. Keep pair structure, source and answers private.
            questions = []
            keys = []
            for row in flat:
                q = {"family": row["family"], "prompt": row["prompt"]}
                key = fingerprint(q)
                questions.append(dict(q, id=key))
                keys.append(
                    dict(id=key, **{k: v for k, v in row.items() if k != "prompt"})
                )
            Random(f"{SEED}-blind-{split}").shuffle(questions)
            emit(files / "questions.jsonl", questions)
            emit(files / "keys.jsonl", keys)
        if suites:
            emit(
                files / "tests.jsonl",
                ({"program": n, "tests": tests} for n, tests in suites.items()),
            )
    info["files"] = {
        str(p.relative_to(folder)): digest(p) for p in sorted(folder.glob("*/*.jsonl"))
    }
    (folder / "manifest.json").write_text(
        json.dumps(info, indent=2, sort_keys=True) + "\n"
    )
    return info


def checked(folder, name):
    manifest = json.loads((folder / "manifest.json").read_text())
    path = folder / name
    check(digest(path) == manifest["files"][name], f"changed file: {name}")
    return path


def build(dest=DEST, parent=PARENT, audit=False):
    check(
        dest.is_dir() if audit else not dest.exists(),
        "audit requires an existing build, build requires a new name",
    )
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "dataset"
        folder.mkdir()
        info = generate(folder, parent)
        if audit:
            check(
                digest(folder / "manifest.json") == digest(dest / "manifest.json"),
                "manifest differs from rebuild",
            )
            for name in info["files"]:
                checked(dest, name)
        else:
            folder.rename(dest)
    return info


def panel(folder):
    """Prepare twelve blind smoke prompts, keyed together offline. Exclude all labels."""
    keys = list(rows(checked(folder, "val/keys.jsonl")))
    pid = next(
        row["pair_id"]
        for row in keys
        if row["family"] == "direct" and row["template_id"] == "memory"
    )
    sources = {row["source"] for row in keys if row["pair_id"] == pid}
    tests = list(rows(checked(folder, "val/tests.jsonl")))
    programs = set()
    for picker in (False, True):
        program = next(
            t["program"]
            for t in tests
            if t["program"].startswith("pick_") == picker
            and sources.issubset({f["source"] for f in t["tests"]})
        )
        programs.add(program)
    ids = {r["id"] for r in keys if r["source"] in sources | programs}
    questions = [
        q for q in rows(checked(folder, "val/questions.jsonl")) if q["id"] in ids
    ]
    check(len(questions) == 12, "missing panel prompts")
    emit(folder / "panel.jsonl", questions)
    return {"questions": len(questions)}


def example(folder):
    """A worked training pair. Both histories are fixtures for both programs."""
    pair = list(rows(checked(folder, "train/rewards.jsonl")))[10]
    sources = {r["source"] for r in pair}
    programs = {"count_longer_SE", "pick_fresh_NWES"}
    tests = {
        r["program"]: {t["source"] for t in r["tests"]}
        for r in rows(checked(folder, "train/tests.jsonl"))
    }
    check(all(sources <= tests[name] for name in programs), "example changed")
    items = [
        r
        for g in rows(checked(folder, "train/groups.jsonl"))
        for r in sides(g)
        if r["source"] in sources | programs
    ]
    check(
        len(items) == 12
        and all(r["program"] in programs for r in items if r["family"] == "execute"),
        "example incomplete",
    )
    return items
