"""Paired PrOntoQA validation on the frozen v3 blocks shared by graft recipients."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from shared.evaluation.manifest import digest, fingerprint

V3_MANIFEST = "2f623c4b590c17b8656b3f6cccf2d336e96b12e90d7a77c3a6449ac9d0a8832d"
PAIR_COUNT = 588
ROSTER_SHA256 = "74fcc975027170723612b59bf643ff1c8d6588045e4c16f9a179ad70c98c3e1c"


def roster_hash(docs):
    return fingerprint([d[0].tolist() for d in docs])


def validation_documents(root, tokenizer):
    """Use the trainer's 24 paired blocks. Never sample or filter one side independently."""
    root = Path(root)
    path = root / "MANIFEST.json"
    if digest(path) != V3_MANIFEST:
        raise ValueError("Unexpected v3 manifest")
    manifest = json.loads(path.read_text())
    blocks = manifest["validation_blocks"]["prontoqa_2048"]

    def read(side):
        key = f"prontoqa_2048/val/twin_{side}/tokens.bin"
        if digest(root / key) != manifest["sha256"][key]:
            raise ValueError(f"Unexpected shard {key}")
        # Pinned v3 binpack rows have 2048 inputs plus one shifted target.
        rows = np.memmap(root / key, dtype="<u2", mode="r").reshape(-1, 2049)
        for block in blocks:
            row = rows[block]
            start = 0
            for end in np.flatnonzero(row == 1):
                yield row[start:end].tolist()
                start = end + 1

    docs = pair_documents(read("a"), read("b"), tokenizer)
    if len(docs) != 2 * PAIR_COUNT or roster_hash(docs) != ROSTER_SHA256:
        raise ValueError("Incorrect v3 PrOntoQA validation roster")
    return docs


def pair_documents(true_side, false_side, tokenizer):
    """Return interleaved true/false documents after checking labels and pair alignment."""
    docs = []
    seen = set()
    newline = tokenizer.encode("\n", add_special_tokens=False).ids
    if len(newline) != 1:
        raise ValueError("Unexpected newline tokenization")
    for a, b in zip(true_side, false_side, strict=True):
        for ids, label in ((a, " True"), (b, " False")):
            facts, query, answer = tokenizer.decode(
                ids, skip_special_tokens=False
            ).split("\n")
            n = facts.count(".")
            if (
                answer != "Answer:" + label
                or not query.startswith("True or false: ")
                or ids[-2:] != tokenizer.encode(label, add_special_tokens=False).ids
                or tokenizer.encode(
                    facts + "\n" + query + "\n" + answer, add_special_tokens=False
                ).ids
                != ids
            ):
                raise ValueError("Unexpected PrOntoQA prompt or answer")
            if label == " True":
                first = (facts, query, n)
            elif (query, n) != first[1:] or facts == first[0]:
                raise ValueError("Mismatched PrOntoQA pair")
            prompt = tuple(ids[:-2])
            if prompt in seen:
                raise ValueError("Duplicate PrOntoQA prompt")
            seen.add(prompt)
            split = ids.index(newline[0])
            if tokenizer.decode(ids[:split]) != facts:
                raise ValueError("Unexpected facts delimiter")
            lengths = [
                len(tokenizer.decode(part).encode())
                for part in (ids[1:split], ids[split:-2], ids[-2:])
            ]
            if sum(lengths) != len(tokenizer.decode(ids[1:]).encode()):
                raise ValueError("PrOntoQA byte count mismatch")
            docs.append((torch.tensor(ids), split, lengths, n))
    if not docs:
        raise ValueError("Empty PrOntoQA roster")
    return docs


@torch.inference_mode()
def score_documents(model, docs, *, batch_size=32, forward_kwargs=None):
    """Score exact two-token greedy answers, with text likelihood kept separately."""
    if not docs or batch_size < 1:
        raise ValueError("Expected documents and a positive batch size")
    device = next(model.parameters()).device
    kwargs = dict(forward_kwargs or {}, intra_doc_mask=False, use_flex_mask=False)
    was_training = model.training
    rows = []
    model.eval()
    try:
        for offset in range(0, len(docs), batch_size):
            batch = docs[offset : offset + batch_size]
            # One independent sequence per row. Right padding follows the answer.
            ids = pad_sequence(
                [d[0] for d in batch], batch_first=True, padding_value=2
            ).to(device)
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                logits = model(ids[:, :-1], **kwargs)[0]
            bits = F.cross_entropy(
                logits.float().transpose(1, 2), ids[:, 1:], reduction="none"
            ).double().cpu() / math.log(2)
            if not torch.isfinite(bits).all():
                raise ValueError("Nonfinite PrOntoQA loss")
            # The first prediction sees only the prompt. The second sees the gold
            # prefix, which equals the greedy prefix precisely when the first matched.
            ends = torch.tensor([len(d[0]) - 1 for d in batch], device=device)
            ix = ends[:, None] - torch.tensor([2, 1], device=device)
            pred = (
                logits[torch.arange(len(batch), device=device)[:, None], ix]
                .argmax(-1)
                .cpu()
            )
            for j, (seq, split, lengths, n) in enumerate(batch):
                loss = bits[j, : len(seq) - 1]
                rows.append(
                    {
                        "bytes": lengths,
                        "clauses": n,
                        "bits": [
                            float(loss[: split - 1].sum()),
                            float(loss[split - 1 : -2].sum()),
                            float(loss[-2:].sum()),
                        ],
                        "correct": torch.equal(pred[j], seq[-2:]),
                        "first": int(pred[j, 0]),
                    }
                )
    finally:
        model.train(was_training)
    return rows


def summarize(docs, rows):
    """Keep pair outcomes together for comparison across arms and by difficulty."""
    if not docs or len(rows) != len(docs) or len(rows) % 2:
        raise ValueError("Incomplete PrOntoQA pairs")
    if any(
        r["bytes"] != d[2] or r["clauses"] != d[3]
        for r, d in zip(rows, docs, strict=True)
    ):
        raise ValueError("PrOntoQA scores do not match the documents")
    correct = np.array([r["correct"] for r in rows], dtype=bool).reshape(-1, 2)
    clauses = np.array([r["clauses"] for r in rows]).reshape(-1, 2)
    if not np.array_equal(clauses[:, 0], clauses[:, 1]):
        raise ValueError("Mismatched PrOntoQA difficulty")

    def stats(group):
        return {
            "pairs": len(group),
            "accuracy_pct": float(100 * group.mean()),
            "correct_true": int(group[:, 0].sum()),
            "correct_false": int(group[:, 1].sum()),
            "both_correct": int(group.all(axis=1).sum()),
            "both_wrong": int((~group).all(axis=1).sum()),
        }

    return {
        **stats(correct),
        "roster_sha256": roster_hash(docs),
        "balanced_bpb": sum(sum(r["bits"]) for r in rows)
        / sum(sum(r["bytes"]) for r in rows),
        "mean_label_bits": sum(r["bits"][-1] for r in rows) / len(rows),
        "by_fact_count": {
            str(n): stats(correct[clauses[:, 0] == n]) for n in np.unique(clauses)
        },
        "pair_correct": correct.tolist(),
    }


def paired_difference(reference, trial, seed=1729):
    if (
        reference["roster_sha256"] != ROSTER_SHA256
        or trial["roster_sha256"] != ROSTER_SHA256
    ):
        raise ValueError("PrOntoQA roster mismatch")
    a, b = (np.asarray(r["pair_correct"], dtype=bool) for r in (reference, trial))
    if a.shape != b.shape or a.shape != (PAIR_COUNT, 2):
        raise ValueError("Incomplete PrOntoQA pairs")
    rng = np.random.default_rng(seed)
    delta = np.column_stack(
        [b.mean(1) - a.mean(1), b.all(1).astype(int) - a.all(1).astype(int)]
    )
    draws = np.empty((10000, 2))
    for start in range(0, len(draws), 500):
        idx = rng.integers(len(a), size=(500, len(a)))
        draws[start : start + 500] = 100 * delta[idx].mean(1)
    return {
        k: {
            "delta_pp": float(100 * delta[:, i].mean()),
            "ci95_pp": np.percentile(draws[:, i], [2.5, 97.5]).tolist(),
        }
        for i, k in enumerate(("accuracy", "both_correct"))
    }
