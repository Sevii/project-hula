"""CPU smoke tests. No checkpoint writes, model updates or execution of generated code."""

from collections import Counter

import torch
from tokenizers import Tokenizer

from models import load_model_from_ckpt
from models.trapdoor24.icot import LoopFuelBatchSampler
from scripts.loop_fuel.schema import check, digest, sides
from shared.evaluation.instructions import greedy_generate_one
from shared.evaluation.runner import check_tokenizer
from shared.model_api import evaluation_kwargs

from .. import PATH_A_SHA, TOKENIZER, TOKENIZER_SHA
from ..train import batch
from . import SEED
from .build import checked, emit
from .positions import rows


def collate(folder):
    """Pass every row through Hula's actual sampler and training collator once."""
    torch.set_num_threads(2)
    tok = Tokenizer.from_file(str(TOKENIZER))
    groups = list(rows(checked(folder, "train/groups.jsonl")))
    families = sorted({g["family"] for g in groups})
    tokens = Counter()
    counts = Counter()
    for family in families:
        subset = [g for g in groups if g["family"] == family]
        sampler = LoopFuelBatchSampler(
            subset, tok, seed=SEED, buckets=(512,), balance_mode="row"
        )
        check(not sampler.rejected_count, "rejected by sampler")
        wanted = {r["prompt"] for group in subset for r in sides(group)}
        while wanted:
            n = min(20, len(wanted))
            items, _, _, _ = sampler.sample_microbatch(n, 0, 250, 750)
            check(len(items) == n, "incomplete microbatch")
            for prompt, _, _, drop in items:
                check(drop == 0, "expected full traces")
                wanted.remove(prompt)
            _, _, weights, mask, _, total = batch(tok, items, torch.device("cpu"))
            check(
                (weights.sum(dim=1) > 0).all() and (mask.sum(dim=1) > 0).all(),
                "empty supervised row",
            )
            tokens[family] += total
            counts[family] += n
    return {"rows": counts, "nonpad_input": tokens, "total": sum(counts.values())}


@torch.inference_mode()
def predict(folder, ckpt, name, split):
    """Each question gets an independent context. Score the file in a separate process."""
    check(name.isidentifier(), "expected a new run name")
    if split == "panel":
        questions = list(rows(folder / "panel.jsonl"))
        public = {r["id"]: r for r in rows(checked(folder, "val/questions.jsonl"))}
        check(
            len(questions) == 12 and all(q == public[q["id"]] for q in questions),
            "invalid panel",
        )
    else:
        questions = list(rows(checked(folder, split + "/questions.jsonl")))
    device = torch.device("cpu")
    torch.set_num_threads(2)
    tok = Tokenizer.from_file(str(TOKENIZER))
    checksum = digest(ckpt)
    check(digest(TOKENIZER) == TOKENIZER_SHA, "unexpected tokenizer")
    model, state = load_model_from_ckpt(ckpt, device)
    check(
        check_tokenizer(model.cfg, state, TOKENIZER_SHA, tok) or checksum == PATH_A_SHA,
        "unknown tokenizer",
    )
    model.eval()
    out = folder / (name + ".jsonl")
    check(not out.exists(), "choose a new output name")
    completions = []
    for q in questions:
        ids = tok.encode(q["prompt"], add_special_tokens=False).ids
        cap = {
            "direct": 1,
            "select": 1,
            "execute": 5,
            "trace": 80,
            "synth": 256,
            "repair": 256,
        }[q["family"]]
        cap = min(cap, model.cfg.max_seq_len - len(ids))
        result = greedy_generate_one(model, tok, ids, cap, device)
        completions.append(
            {
                "id": q["id"],
                "output": result["raw_text"],
                "stop": result["stop"],
                "tokens": result["new_tokens"],
            }
        )
    emit(out, completions)
    return {
        "model": model.ARCH,
        "sha256": checksum,
        "inference": evaluation_kwargs(model),
        "questions": len(questions),
        "split": split,
        "predictions": str(out),
    }


def smoke_update(folder):
    """Single in-memory optimizer update on the worked example with equal family weights."""
    from .. import PATH_A
    from ..train import initialize, update
    from .build import example

    device = torch.device("cpu")
    torch.set_num_threads(2)
    model, tok, optimizer = initialize(PATH_A, device)
    before = model.tok_emb.weight.detach().clone()
    items = example(folder)
    batches = []
    for family in sorted({r["family"] for r in items}):
        subset = [
            (r["prompt"], r["trace"], r["answer"], 0)
            for r in items
            if r["family"] == family
        ]
        check(len(subset) == 2, "expected two examples per family")
        batches.append(batch(tok, subset, device))
    report = update(model, optimizer, 0, 8, batches)
    delta = (before - model.tok_emb.weight.detach()).norm().item()
    check(0 < delta < float("inf"), "no finite update")
    return {**report, "embedding_delta_norm": delta, "rows": len(items), "saved": False}
