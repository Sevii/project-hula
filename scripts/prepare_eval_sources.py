"""One-time public task export. Run outside the training environment."""

import argparse
import hashlib
import io
import json
import runpy
import tarfile
import urllib.request
from pathlib import Path

BABI_URL = "https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz"
REVISIONS = {
    "EleutherAI/lambada_openai": "900124bf3b8235c6daf21033af9948b3f07346c4",
    "Rowan/hellaswag": "218ec52e09a7e7462a5400043bb9a69a41d06b76",
    "nyu-mll/blimp": "877fba0801ffb7cbd8c39c1ff314a46f053f6036",
}
BLIMP = ("regular_plural_subject_verb_agreement_1", "anaphor_number_agreement")


def babi_rows(text):
    """One final question per story, stripping line numbers, prior QAs and support IDs."""
    facts = []
    item = None
    for line in text.splitlines():
        if not line.strip():
            continue
        index, sentence = line.strip().split(" ", 1)
        if index == "1":
            if item:
                yield item
            item = None
            facts.clear()
        if "\t" in sentence:
            q, target, *_ = sentence.split("\t")
            item = {"story": "\n".join(facts), "question": q, "target": target.strip()}
        else:
            facts.append(sentence)
    if item:
        yield item


def stories(folder):
    if folder:
        for number in (1, 2, 3, 6):
            paths = list(folder.glob(f"qa{number}_*_test.txt")) or [folder / f"task_{number}.txt"]
            yield number, paths[0].read_text()
        return
    with urllib.request.urlopen(BABI_URL, timeout=60) as response:
        data = response.read(32_000_000)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for number in (1, 2, 3, 6):
            (name,) = [n for n in archive.getnames() if f"/en/qa{number}_" in n and n.endswith("_test.txt")]
            yield number, archive.extractfile(name).read().decode()


def gym_rows():
    from reasoning_gym import create_dataset

    for i, (task, attr, levels) in enumerate(
        [
            ("chain_sum", "terms", [(2, 2), (5, 5)]),
            ("letter_counting", "words", [(2, 2), (8, 8)]),
            ("spell_backward", "word_len", [(3, 4), (6, 8)]),
        ]
    ):
        demo = None
        for j, (lo, hi) in enumerate(levels):
            config = {f"min_{attr}": lo, f"max_{attr}": hi}
            if task == "chain_sum":
                config.update(max_digits=1)
            seed = 1729 + 10000 * i + 1000 * j
            ds = create_dataset(task, seed=seed, size=600, **config)
            if demo is None:
                demo = ds[0]
            for idx in range(1, len(ds)):
                entry = ds[idx]
                if entry["question"] == demo["question"]:
                    continue
                yield {
                    "task": task,
                    "level": ("easy", "hard")[j],
                    "seed": seed,
                    "index": idx,
                    "question": entry["question"],
                    "target": entry["answer"],
                    "metadata": entry["metadata"],
                    "demo": f"Q: {demo['question']}\nA: {demo['answer']}\n",
                }


def harness_rows(root):
    import yaml
    from datasets import load_dataset

    tasks = root / "lm_eval/tasks"

    def dataset(path, config, split):
        return load_dataset(path, config, split=split, token=False, revision=REVISIONS[path])

    spec = yaml.safe_load((tasks / "lambada/lambada_openai.yaml").read_text())
    for row in dataset(spec["dataset_path"], spec["dataset_name"], spec["test_split"]):
        prompt, word = row["text"].rsplit(" ", 1)
        yield {"task": "lambada", "prompt": prompt, "target": word}
    spec = yaml.safe_load((tasks / "blimp/_template_yaml").read_text())
    for name in BLIMP:
        for row in dataset(spec["dataset_path"], name, spec["validation_split"]):
            yield {
                "task": "blimp",
                "name": name,
                "prompt": "",
                "choices": [row["sentence_good"], row["sentence_bad"]],
                "gold": 0,
            }
    spec = yaml.load((tasks / "hellaswag/hellaswag.yaml").read_text(), Loader=yaml.BaseLoader)
    process = runpy.run_path(str(tasks / "hellaswag/utils.py"))["process_docs"]
    for row in process(dataset(spec["dataset_path"], None, spec["validation_split"])):
        yield {
            "task": "hellaswag",
            "prompt": row["query"],
            "choices": row["choices"],
            "gold": int(row["label"]),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--babi", type=Path, help="English 1k test directory or generated task_N.txt files")
    p.add_argument("--harness", type=Path, default=Path("../llms/lm-evaluation-harness"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    def save(name, rows):
        path = args.out / f"{name}.jsonl"
        temp = path.with_suffix(".tmp")
        with temp.open("w") as out:
            for row in rows:
                print(json.dumps(row, sort_keys=True), file=out)
        temp.replace(path)
        print(path, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)

    save("gym", gym_rows())
    save(
        "babi",
        (
            dict(task=f"qa{n}", source="local" if args.babi else BABI_URL, **item)
            for n, text in stories(args.babi)
            for item in babi_rows(text)
        ),
    )
    save("harness", harness_rows(args.harness))


if __name__ == "__main__":
    main()
