"""Nine-cycle held-out diagnostics for choices_v1, including exact answer validity."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import batched
from pathlib import Path

import torch
from torch.nn import functional as F

from models import load_model_from_ckpt
from scripts.choice_curriculum import ORDERS, OUT, TASKS, render
from scripts.loop_fuel.overlap import tokenizer
from scripts.loop_fuel.schema import TOKENIZER_SHA, check, digest
from shared.evaluation.math_lua.report import choice_summary
from shared.evaluation.runner import check_tokenizer
from shared.model_api import evaluation_kwargs, final_hidden


def views(family):
    for variant in ("base", "change", "irrelevant"):
        for order in ORDERS:
            yield make_view(family, variant, order, "abc")
            yield make_view(family, variant, order, "xyz")
            if variant == "base":
                yield make_view(family, variant, order, "options_only")
        yield make_view(family, variant, None, "object")


def make_view(family, variant, order, interface):
    labels = "XYZ" if interface == "xyz" else "ABC"
    prompt, answer = render(
        family, variant, order, labels, options_only=interface == "options_only"
    )
    candidates = (
        [" " + item for item in family["options"]]
        if order is None
        else [f" ({label})" for label in labels]
    )
    return {
        "task": family["task"],
        "family": family["family"],
        "variant": variant,
        "interface": interface,
        "order": order,
        "prompt": prompt,
        "candidates": candidates,
        "target": candidates.index(answer),
    }


def decision(view, logp, greedy, letter_logits):
    candidate = max(range(3), key=logp.__getitem__)
    check(sum(greedy) <= 1, "inconsistent greedy scores")
    actual = greedy.index(True) if any(greedy) else None
    target = view["target"]
    return {k: v for k, v in view.items() if k not in ("prompt", "candidates")} | {
        "prediction": actual,
        "valid": actual is not None,
        "correct": actual == target,
        "ranked": candidate,
        "rank_hit": candidate == target,
        "logp_with_eos": logp,
        "letter_logits": letter_logits,
    }


@torch.inference_mode()
def score_batch(model, tok, rows, kw):
    """Check greedy completion by exact argmax at every token including EOS."""
    device = model.tok_emb.weight.device
    eos = tok.token_to_id("<|eos|>")
    pad = tok.token_to_id("<|pad|>")

    def ids(text):
        return tok.encode(text, add_special_tokens=False).ids

    inputs = []
    targets = []
    for row in rows:
        prefix = ids(row["prompt"])
        for option in row["candidates"]:
            suffix = ids(option)
            inputs.append(prefix + suffix)
            targets.append(suffix + [eos])
    width = max(map(len, inputs))
    check(width <= model.cfg.max_seq_len, "choice exceeds model context")
    x = torch.tensor([p + [pad] * (width - len(p)) for p in inputs], device=device)
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        hidden, _ = final_hidden(model, x, **kw)
    # Project only the completion positions into the vocabulary.
    selected = torch.cat(
        [
            hidden[i, len(p) - len(t) : len(p)]
            for i, (p, t) in enumerate(zip(inputs, targets, strict=True))
        ]
    )
    logits = F.linear(selected.float(), model.tok_emb.weight.float())
    check(torch.isfinite(logits).all().item(), "nonfinite choice logits")
    gold = torch.tensor([y for t in targets for y in t], device=device)
    lp = logits.log_softmax(-1).gather(1, gold[:, None]).flatten()
    hits = logits.argmax(-1) == gold
    lengths = list(map(len, targets))
    scores = torch.stack([t.sum() for t in lp.split(lengths)]).tolist()
    valid = torch.stack([t.all() for t in hits.split(lengths)]).tolist()
    spans = logits.split(lengths)
    output = []
    for i, row in enumerate(rows):
        j = 3 * i
        letter = None
        if row["order"] is not None:
            t = targets[j : j + 3]
            check(
                all(len(y) == 4 and y[:1] == t[0][:1] and y[2:] == t[0][2:] for y in t),
                "unexpected label tokenization",
            )
            letter = spans[j][1, [y[1] for y in t]].tolist()
        output.append(decision(row, scores[j : j + 3], valid[j : j + 3], letter))
    return output


def metrics(rows):
    output = {}
    for task in TASKS:
        group = [r for r in rows if r["task"] == task]
        if not group:
            continue
        result = {}
        for interface in ("abc", "xyz", "object", "options_only"):
            selected = [r for r in group if r["interface"] == interface]
            if not selected:
                continue
            counts = Counter()
            by_family = defaultdict(list)
            for r in selected:
                by_family[r["family"]].append(r)
                counts["decisions"] += 1
                for key in ("valid", "correct", "rank_hit"):
                    counts[key] += int(r[key])
                if r["letter_logits"] is not None:
                    counts["letter_hits"] += int(
                        r["letter_logits"].index(max(r["letter_logits"])) == r["target"]
                    )
            for family in by_family.values():
                variants = (
                    ("base",)
                    if interface == "options_only"
                    else ("base", "change", "irrelevant")
                )
                orders = (None,) if interface == "object" else ORDERS
                expected = {(v, o) for v in variants for o in orders}
                check(
                    len(family) == len(expected)
                    and {(r["variant"], r["order"]) for r in family} == expected,
                    "missing or duplicate family variant",
                )
                counts["families"] += 1
                for subset, vs in (
                    ("base", ["base"]),
                    ("base_and_change", ["base", "change"]),
                    ("all", variants),
                ):
                    if not set(vs) <= set(variants):
                        continue
                    part = [r for r in family if r["variant"] in vs]
                    counts[subset + "_correct"] += all(r["correct"] for r in part)
                    counts[subset + "_ranked_correct"] += all(
                        r["rank_hit"] for r in part
                    )
            result[interface] = dict(counts)

        def label(i):
            return None if i is None else "(" + "ABC"[i] + ")"

        plain = [
            {
                "source_id": r["family"],
                "option_order": r["order"],
                "valid": r["valid"],
                "prediction": label(r["prediction"]),
                "ranked": label(r["ranked"]),
                "correct": r["correct"],
                "rank_hit": r["rank_hit"],
                "constant": r["target"] == 1,
            }
            for r in group
            if r["interface"] == "abc" and r["variant"] == "base"
        ]
        if plain:
            result["base_permutations"] = choice_summary(plain)
        output[task] = result
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--expected-sha256")
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()
    if args.expected_sha256 is not None:
        check(digest(args.ckpt) == args.expected_sha256, "wrong reference checkpoint")
    torch.set_num_threads(4)
    manifest = OUT / "manifest.json"
    check(digest(manifest) == args.manifest_sha256, "wrong choice release")
    path = OUT / "dev.jsonl"
    check(
        digest(path) == json.loads(manifest.read_text())["files"][path.name],
        "changed dev families",
    )
    families = [json.loads(line) for line in path.open()]
    tok = tokenizer()
    model, state = load_model_from_ckpt(
        args.ckpt,
        torch.device(args.device),
        kernel_backend="custom" if args.device == "cuda" else "torch",
    )
    check(check_tokenizer(model.cfg, state, TOKENIZER_SHA, tok), "wrong tokenizer")
    del state
    model.eval()
    kw = evaluation_kwargs(model)
    check(kw["cycles"] == 9, "unexpected cycle count")
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    with (args.out / "decisions.jsonl").open("x") as stream:
        for subset in batched((v for f in families for v in views(f)), args.batch_size):
            for row in score_batch(model, tok, subset, kw):
                print(json.dumps(row, allow_nan=False), file=stream)
                records.append(row)
    summary = {
        "checkpoint": str(args.ckpt),
        "sha256": digest(args.ckpt),
        "inference": kw,
        "release": args.manifest_sha256,
        "scores": metrics(records),
        "decisions": digest(args.out / "decisions.jsonl"),
    }
    with (args.out / "report.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
