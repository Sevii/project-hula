# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "scipy==1.18.1"]
# ///
"""Build a deterministic, independently verified PrOntoQA release. Defaults to 100 prompts."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from shared.posttrain.verifiers.prontoqa import (
    family_id,
    fingerprint,
    normalized_prompt,
    partition,
    require,
    verify_dataset,
    verify_release,
)

CONFIG = ROOT / "data_build/prontoqa_100k.json"
SOURCE = ROOT.parent / "Reference_Repositories/prontoqa"


@dataclass(frozen=True)
class Chain:
    entity: str
    classes: tuple[str, ...]
    prop: str
    negative: bool
    query_negative: bool


def seed(*parts):
    return int(fingerprint(*parts)[:8], 16)


def name_pool(config):
    pools = config["source"]["concept_pools"]
    return pools["fictional_default"] + pools["irrelevant_concept_names"]


def load_source(path, config):
    """Only called in the isolated command-line process, never on import."""
    commit = config["source"]["commit"]
    require(
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=path, text=True
        ).strip()
        == commit,
        f"expected PrOntoQA revision {commit}",
    )
    subprocess.run(
        [
            "git",
            "diff",
            "--quiet",
            "HEAD",
            "--",
            "*.py",
            "bad_patterns.txt",
            "generated_ood_data.zip",
        ],
        cwd=path,
        check=True,
    )
    sys.path.insert(0, str(path))
    import run_experiment as upstream

    names = name_pool(config)
    require(
        len(set(names)) == len(names)
        and all(upstream.morphology.is_noun(n) for n in names),
        "invalid fictional vocabulary",
    )
    return upstream


def draw(up, config, hops, names):
    """Validate upstream logical forms before discarding unused ontology text."""
    source = config["source"]
    n = hops + source["num_deduction_steps_including_axiom_offset"]
    with contextlib.redirect_stdout(io.StringIO()):
        context, query, given, sentences, label, proof = up.generate_question(
            n, names, **source["generate_question"]
        )
    if context is None:
        return None
    fol = up.fol
    conclusions = [step.conclusion for step in proof]
    require(
        len(sentences) == len(proof) == 2 * hops + 1, "incorrect upstream proof length"
    )
    for i, (sentence, step) in enumerate(zip(sentences, proof, strict=True)):
        require(
            up.parse_sentence(sentence[:-1], up.morphology, False) == step.conclusion,
            "upstream proof text and formula disagree",
        )
        if i == 0 or i % 2:
            require(
                step.step_type == up.ProofStepType.AXIOM and step.conclusion in given,
                "missing premise",
            )
        else:
            rule = conclusions[i - 1]
            instantiated = fol.substitute(
                rule.operand, fol.FOLVariable(rule.variable), conclusions[0].args[0]
            )
            require(
                step.step_type == up.ProofStepType.UNIVERSAL_INSTANTIATION
                and instantiated.antecedent == conclusions[i - 2]
                and instantiated.consequent == step.conclusion,
                "invalid upstream deduction",
            )

    final = conclusions[-1]
    question = up.parse_sentence(
        query.removeprefix("True or false: ")[:-1], up.morphology, False
    )
    negative = isinstance(final, fol.FOLNot)
    opposite = final.operand if negative else fol.FOLNot(final)
    require(
        label in ("True", "False")
        and question == (final if label == "True" else opposite),
        "unproved upstream answer",
    )
    prop = (final.operand if negative else final).function
    classes = tuple(f.function for f in conclusions[:-1:2])
    require(
        prop not in names and len(set(classes)) == hops and set(classes) <= set(names),
        "unexpected upstream path",
    )
    return Chain(
        conclusions[0].args[0].constant,
        classes,
        prop,
        negative,
        isinstance(question, fol.FOLNot),
    )


def noun(name):
    return ("an " if name[0] in "aeiou" else "a ") + name


def make_pair(chain, other, spare, k, order, template, split, provenance):
    """Render from the graph. Compute target steps from the chosen path before text verification."""
    left = chain.classes
    h = len(left)
    require(len(spare) == h and 0 <= k < h, "invalid twin dimensions")
    fam = family_id(chain.prop, left, spare)
    query = (
        f"True or false: {chain.entity} is "
        + ("not " if chain.query_negative else "")
        + chain.prop
        + "."
    )
    rows = []
    for twin in (False, True):
        paths = (
            (left, spare) if not twin else (left[:k] + spare[k:], spare[:k] + left[k:])
        )
        text = {}
        for entity, path in zip((chain.entity, other), paths, strict=True):
            text[entity] = f"{entity} is {noun(path[0])}."
            negative = chain.negative if path[-1] == left[-1] else not chain.negative
            for i, src in enumerate(path):
                dest = (
                    noun(path[i + 1])
                    if i + 1 < h
                    else ("not " if negative else "") + chain.prop
                )
                if template == "if_then":
                    text[src] = f"If someone is {noun(src)}, then they are {dest}."
                else:
                    text[src] = f"{template.title()} {src} is {dest}."
        question = " ".join(text[key] for key in order) + "\n" + query
        state = text[chain.entity]
        steps = []
        for i, src in enumerate(paths[0]):
            if i + 1 == h:
                predicate = ("not " if chain.negative != twin else "") + chain.prop
            else:
                predicate = noun(paths[0][i + 1])
            result = f"{chain.entity} is {predicate}."
            steps.append(
                {
                    "input_fact": state,
                    "rule_id": order.index(src) + 1,
                    "rule": text[src],
                    "derived_fact": result,
                }
            )
            state = result
        rows.append(
            {
                "problem_id": fingerprint(question),
                "pair_id": fingerprint("pair", fam),
                "family_id": fam,
                "split": split,
                "task_family": "prontoqa",
                "template_id": template,
                "hops": h,
                "edit_position": k,
                "question": question,
                "answer": (chain.negative != twin) == chain.query_negative,
                "initial_fact": text[chain.entity],
                "steps": steps,
                "provenance": provenance,
            }
        )
    return rows


def completion(row, remove=0):
    """Render a text target. Use 'all' for direct answers. No gold text goes in the prefix."""
    require(
        remove == "all" or (type(remove) is int and remove >= 0),
        "invalid removal count",
    )
    steps = [] if remove == "all" else row["steps"][remove:]
    lines = [row["initial_fact"]] if steps and remove == 0 else []
    for step in steps:
        lines.extend((step["rule"], step["derived_fact"]))
    trace = "<think>" + "\n".join(lines) + "</think>" if lines else ""
    return trace + f"<answer>{row['answer']}</answer><|eos|>"


def exclusions(up, config, path):
    # Recreate exploratory families with the original RNG call order.
    names = config["source"]["concept_pools"]["fictional_default"]
    families = {
        family_id("luminous", ("wumpus", "zumpus"), ("rompus", "tumpus")),
        family_id("luminous", ("impus", "rompus"), ("grimpus", "zumpus")),
    }
    for h in range(1, 6):
        random.seed(2700 + h)
        up.np.random.seed(2700 + h)
        rng = random.Random(3700 + h)
        pool = set()
        for _ in range(10000):
            chain = draw(up, config, h, names)
            if chain is None:
                continue
            rng.choice([n for n in up.available_entity_names if n != chain.entity])
            spare = rng.sample([c for c in names if c not in chain.classes], h)
            rng.shuffle(list(range(2 * h + 2)))
            pool.add(family_id(chain.prop, chain.classes, spare))
            if len(pool) == 50:
                break
        require(len(pool) == 50, "could not reconstruct exploratory families")
        families.update(pool)

    # Reserve previously sampled one-path questions too. OOD data contains proof-only queries.
    prompts = set()
    for h in range(1, 6):
        random.seed(88500 + h)
        up.np.random.seed(88500 + h)
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in range(1000):
                context, query, *_ = up.generate_question(
                    h + 1, name_pool(config), **config["source"]["generate_question"]
                )
                if context:
                    prompts.add(normalized_prompt(context + "\n" + query))
    with zipfile.ZipFile(path / "generated_ood_data.zip") as archive:
        for file in archive.namelist():
            if file.endswith(".json"):
                for group in json.loads(archive.read(file)).values():
                    for entry in group.values():
                        prompts.add(
                            normalized_prompt(entry["question"] + "\n" + entry["query"])
                        )
    files = sorted((ROOT / "data/eval/sources").glob("*.jsonl"))
    for file in files:
        with file.open() as stream:
            for line in stream:
                item = json.loads(line)
                prompt = item.get("prompt") or item.get("question")
                if prompt:
                    prompts.add(normalized_prompt(item.get("story", "") + " " + prompt))
    return families, prompts, {file.name: digest(file) for file in files}


def sample(up, config, split, milestones, families, prompts):
    names = name_pool(config)
    template = config["splits"][split]["template"]
    rows, stats = [], {}
    subsets = {name: [] for name in milestones}
    final_quotas = next(reversed(milestones.values()))
    for depth in final_quotas:
        h = int(depth)
        base = (config["seed"], split, h)
        source_seed = seed(*base, "source")
        random.seed(source_seed)
        up.np.random.seed(source_seed)
        rng = random.Random(seed(*base, "pair"))
        draws, signs, counts, ids = 0, Counter(), Counter(), []
        for stage, quotas in milestones.items():
            quota = quotas[depth]
            while len(ids) < quota * 2:
                draws += 1
                require(
                    draws <= quota * config["max_draws_per_requested_pair"],
                    f"{split} {h} hops short of {quota} pairs after {draws - 1} draws: {counts}",
                )
                chain = draw(up, config, h, names)
                if chain is None:
                    counts["null_draw"] += 1
                    continue
                sign = chain.query_negative
                if signs[sign] >= quota // 2:
                    counts["query_sign_full"] += 1
                    continue
                other = rng.choice(
                    [n for n in up.available_entity_names if n != chain.entity]
                )
                spare = tuple(
                    rng.sample([c for c in names if c not in chain.classes], h)
                )
                fam = family_id(chain.prop, chain.classes, spare)
                if partition(fam, h) != split:
                    counts["reserved_split"] += 1
                    continue
                if fam in families:
                    counts["known_family"] += 1
                    continue
                order = [chain.entity, other, *chain.classes, *spare]
                rng.shuffle(order)
                k = (signs[sign] + int(sign)) % h
                pair = make_pair(
                    chain,
                    other,
                    spare,
                    k,
                    order,
                    template,
                    split,
                    {"source_seed": source_seed, "draw": draws},
                )
                keys = [normalized_prompt(row["question"]) for row in pair]
                if any(key in prompts for key in keys):
                    counts["known_prompt"] += 1
                    continue
                prompts.update(keys)
                families.add(fam)
                signs[sign] += 1
                ids.extend(row["problem_id"] for row in pair)
                rows.extend(pair)
            subsets[stage].extend(ids)
        stats[depth] = {"draws": draws, "rejected": dict(counts)}
    report = verify_dataset(rows, final_quotas, split)
    for row in rows:
        row["verification_status"] = "verified"
    random.Random(seed(config["seed"], split, "shuffle")).shuffle(rows)
    return rows, stats, report, subsets


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as stream:
        for row in records:
            print(json.dumps(row, sort_keys=True, ensure_ascii=False), file=stream)


def save_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def review_text(rows):
    pairs = {}
    for index, row in enumerate(rows, 1):
        pairs.setdefault((row["hops"], row["pair_id"]), []).append((index, row))
    lines = [
        "# Paired proofs",
        "",
        "Numbers refer to lines in train.jsonl. Bold sentences change within a pair.",
        "",
    ]
    for number, ((h, _), pair) in enumerate(sorted(pairs.items()), 1):
        a, b = (item for _, item in pair)
        lines.extend(
            [
                f"## Pair {number} · {h} {'hop' if h == 1 else 'hops'} · edit {a['edit_position']}",
                "",
                a["question"].splitlines()[1],
                "",
            ]
        )
        contexts = [r["question"].splitlines()[0][:-1].split(". ") for r in (a, b)]
        for i, (index, item) in enumerate(pair):
            prompt = " ".join(
                s + "." if s == contexts[1 - i][j] else f"**{s}.**"
                for j, s in enumerate(contexts[i])
            )
            proof = [item["initial_fact"]]
            for step in item["steps"]:
                proof.extend([step["rule"], step["derived_fact"]])
            lines.extend(
                [
                    f"**Row {index}**  ",
                    prompt,
                    "",
                    "> " + " ".join(proof) + f" **{item['answer']}**",
                    "",
                ]
            )
    return "\n".join(lines)


def build(config, stage, out, path):
    up = load_source(path, config)
    import scipy

    families, prompts, checks = exclusions(up, config, path)
    manifest = {
        "dataset": config["dataset"],
        "stage": stage,
        "config_sha256": digest(CONFIG),
        "source_commit": config["source"]["commit"],
        "seed": config["seed"],
        "python": platform.python_version(),
        "numpy": up.np.__version__,
        "scipy": scipy.__version__,
        "generator_sha256": digest(Path(__file__)),
        "verifier_sha256": digest(ROOT / "shared/posttrain/verifiers/prontoqa.py"),
        "excluded_families": len(families),
        "excluded_prompts": len(prompts),
        "evaluation_sources": checks,
        "splits": {},
    }
    milestones = {}
    for key, values in config["nested_train_subsets"].items():
        milestones[key] = values
        if key == stage:
            break
    if stage == "full":
        milestones["full"] = config["splits"]["train"]["pairs_by_hop"]
        for split in ("test_in_range", "test_depth", "dev"):
            quotas = config["splits"][split]["pairs_by_hop"]
            rows, stats, report, _ = sample(
                up, config, split, {split: quotas}, families, prompts
            )
            manifest["splits"][split] = {"draws_by_hop": stats, **report}
            folder = out / split
            folder.mkdir()
            write_jsonl(
                folder / "prompts.jsonl",
                (
                    {"problem_id": r["problem_id"], "question": r["question"]}
                    for r in rows
                ),
            )
            write_jsonl(
                folder / "keys.jsonl",
                ({k: v for k, v in r.items() if k != "question"} for r in rows),
            )
    rows, stats, report, subsets = sample(
        up, config, "train", milestones, families, prompts
    )
    manifest["train_pairs_by_hop"] = milestones[stage]
    manifest["splits"]["train"] = {"draws_by_hop": stats, **report}
    write_jsonl(out / "train.jsonl", rows)
    (out / "subsets").mkdir()
    for key, ids in subsets.items():
        if key != "full":
            save_json(out / "subsets" / f"{key}.json", sorted(ids))
    # Keep row order identical between the two supervised views.
    for mode, remove in (("reason", 0), ("direct", "all")):
        write_jsonl(
            out / f"{mode}.jsonl",
            (
                {
                    "problem_id": row["problem_id"],
                    "prefix": f"<|bos|><|user|>{row['question']}\n<|assistant|><|{mode}|>",
                    "target": completion(row, remove),
                }
                for row in rows
            ),
        )
    if stage == "smoke":
        (out / "review.md").write_text(review_text(rows), encoding="utf-8")

    lines = [
        "# PrOntoQA training audit",
        "",
        (
            f"Verified {report['prompts']:,} prompts in {report['pairs']:,} pairs and replayed "
            f"{report['deductions']:,} deductions. Every pair has one true and one false answer."
        ),
        "",
        "| Hops | Pairs | Negated queries (pairs) | Edits by position from zero | Source draws |",
        "| --- | ---: | ---: | --- | ---: |",
    ]
    for h, amount in milestones[stage].items():
        edges = Counter(r["edit_position"] for r in rows if r["hops"] == int(h))
        counts = " / ".join(str(edges[k] // 2) for k in range(int(h)))
        lines.append(
            f"| {h} | {amount:,} | {amount // 2:,} | {counts} | {stats[h]['draws']:,} |"
        )
    lengths = [len(row["question"].split()) for row in rows]
    queries = {row["question"].splitlines()[1] for row in rows}
    lines.extend(
        [
            "",
            (
                f"Prompts contain {min(lengths)}–{max(lengths)} words. "
                f"There are {len(queries):,} distinct queries before adding the context."
            ),
        ]
    )
    lines.extend(
        [
            "",
            (
                "The verifier checked each starting fact, rule citation, intermediate fact and answer. "
                "Both members retain the same query, sentence subjects and word counts. "
                "The family partition reserves evaluation data before training selection."
            ),
            "",
            (
                "Overlap checks cover reconstructed pilot families, exploratory questions, the PrOntoQA OOD "
                "archive and the local evaluation sources listed in the manifest. "
                "Pretraining corpora were outside the overlap check."
            ),
            "",
        ]
    )
    (out / "audit.md").write_text("\n".join(lines), encoding="utf-8")
    manifest["files"] = {
        str(file.relative_to(out)): digest(file)
        for file in out.rglob("*")
        if file.is_file()
    }
    save_json(out / "manifest.json", manifest)
    return verify_release(out)


def main():
    config = json.loads(CONFIG.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=[*config["nested_train_subsets"], "full"], default="smoke"
    )
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument(
        "--out", type=Path, help="New release directory, or an identical previous build"
    )
    args = parser.parse_args()
    out = (args.out or ROOT / config["output_dir"] / args.stage).resolve()
    source = args.source.resolve()
    require(not out.is_relative_to(source), "do not write into the upstream checkout")
    if Path.cwd() != source or os.environ.get("PYTHONHASHSEED") != "0":
        # Upstream reads bad_patterns.txt relative to its working directory on import.
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "--stage",
                args.stage,
                "--source",
                str(source),
                "--out",
                str(out),
            ],
            cwd=source,
            check=True,
            env={**os.environ, "PYTHONHASHSEED": "0"},
        )
        return

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp) / "build"
        folder.mkdir()
        report = build(config, args.stage, folder, source)
        if out.exists():
            for file in folder.rglob("*"):
                if file.is_file():
                    saved = out / file.relative_to(folder)
                    require(
                        saved.is_file() and digest(file) == digest(saved),
                        f"existing build differs at {saved}, choose a new --out directory",
                    )
        else:
            folder.rename(out)
    print(
        f"Verified {report['prompts']} prompts, {report['pairs']} pairs, "
        f"{report['deductions']} deductions in {out}"
    )


if __name__ == "__main__":
    main()
