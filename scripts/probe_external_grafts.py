"""Offline screen of three public input tables against four raw Hula checkpoints.

Run from the repository root with python -m scripts.probe_external_grafts CACHE OUTPUT.
"""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import asdict
from itertools import accumulate
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from models.kestrel50 import Kestrel50ModelConfig, Kestrel50Transformer
from models.mantis_hive import MantisHiveModelConfig, MantisHiveTransformer
from models.mantis_prime import MantisPrimeModelConfig, MantisPrimeTransformer
from models.mantis_raptor import MantisRaptorModelConfig, MantisRaptorTransformer
from scripts.fetch_graft_embeddings import SOURCES
from shared.spectral_graft.initialization import pca

MODELS = {
    "raptor": (MantisRaptorModelConfig, MantisRaptorTransformer),
    "prime": (MantisPrimeModelConfig, MantisPrimeTransformer),
    "hive": (MantisHiveModelConfig, MantisHiveTransformer),
    "kestrel50": (Kestrel50ModelConfig, Kestrel50Transformer),
}
K50 = {
    "path": "runs/kestrel50/kestrel50_1b_h100_v1/ckpt_final.pt",
    "sha256": "7af6b410b342dc29064ab5cc1ad5498035947d08851f2f806ee5654ed765e86e",
    "arch": "kestrel50",
}
MANIFEST = Path("data/eval/quick_mid_2048_v1.json")
MANIFEST_SHA = "6493756dbe402d0b5815422fc57f8d660f5e479e1e7f48d9fed67e0e8e57b819"
GROUPS = ("prose", "code/Python", "code/Java", "code/TypeScript", "code/Ruby")
SEED, RANK, RIDGE, ANGLE = 1729, 128, 0.01, 0.10
TABLE_SHA = {
    "ink": "86afe04b91893883cf823392f1c954bbf0881988e0b6c5f34ed7b2f938fe0a30",
    "nano": "61037c8bddc418f73bce3794aaf0ae7d5a3364c8219641e0cc517b67d0c8c896",
    "qwen": "2a68153b498532801ab605bb03fe617c57b3e6a3ba019301fb70ada0c864a2f7",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Content mismatch for {path}")


def tokenizer(path, expected):
    verify(path, expected)
    raw = json.loads(path.read_bytes())
    if raw["model"]["type"] != "BPE" or raw["decoder"]["type"] != "ByteLevel":
        raise ValueError("Expected byte-level BPE")
    added = {t["content"] for t in raw["added_tokens"]}
    pieces = {k: v for k, v in raw["model"]["vocab"].items() if k not in added}
    tok = Tokenizer.from_file(str(path))
    tok.no_padding()
    tok.no_truncation()
    return tok, pieces


def lua_prompts(audit):
    path = Path("data/loop_fuel/lua_eval_v1/eval/val_pairs.jsonl")
    verify(path, audit["lua_source"])
    groups = defaultdict(list)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        groups[row["family"]].append(row)

    def order(row):
        return hashlib.sha256(f"{SEED}|{row['pair_id']}".encode()).digest()

    sample = [
        row for name in sorted(groups) for row in sorted(groups[name], key=order)[:100]
    ]
    ids = [r["pair_id"] for r in sample]
    if hashlib.sha256(json.dumps(ids).encode()).hexdigest() != audit["lua_sample"]:
        raise ValueError("Unexpected evaluation roster")
    return [r[side]["prompt"] for r in sample for side in ("a", "b")]


def endings(tok, text):
    enc = tok.encode(text, add_special_tokens=False)
    ends = dict(zip(accumulate(map(len, enc.tokens)), enc.tokens, strict=True))
    if (
        max(ends) != len(text.encode())
        or tok.decode(enc.ids, skip_special_tokens=False) != text
    ):
        raise ValueError("Token boundaries do not refer to original bytes")
    return ends


def inputs(cache, audit):
    hula, vocab = tokenizer(Path("data/lua_sft/tokenizer.json"), audit["tokenizer"])
    prompts = lua_prompts(audit)
    refs = [endings(hula, s) for s in prompts]
    total = sum(map(len, refs))
    vocabs = {"hula": vocab}
    stats = {}
    for name, src in SOURCES.items():
        tok, other = tokenizer(cache / name / "tokenizer.json", src.tokenizer_sha256)
        vocabs[name] = other
        count = matched = identical = 0
        for text, ref in zip(prompts, refs, strict=True):
            ends = endings(tok, text)
            same = ends.keys() & ref.keys()
            count += len(ends)
            matched += len(same)
            identical += sum(ref[i] == ends[i] for i in same)
        stats[name] = dict(
            **asdict(src),
            shared_vocab=len(vocab.keys() & other.keys()),
            same_id=sum(other.get(k) == v for k, v in vocab.items()),
            lua_tokens=count,
            shared_ends=matched,
            identical_spans=identical,
        )
        print(
            name,
            "shared vocabulary",
            stats[name]["shared_vocab"],
            "Lua end coverage",
            round(matched / total, 4),
            flush=True,
        )
    common = set.intersection(*(set(v) for v in vocabs.values()))
    pieces = sorted(
        common, key=lambda s: hashlib.sha256(f"{SEED}|{s}".encode()).digest()
    )
    ids = {key: torch.tensor([v[p] for p in pieces]) for key, v in vocabs.items()}
    meta = {
        "hula_pieces": len(vocab),
        "hula_tokenizer": audit["tokenizer"],
        "lua_prompts": len(refs),
        "lua_sample": audit["lua_sample"],
        "lua_hula_tokens": total,
        "donors": stats,
        "common": len(pieces),
        "ordered_ids_sha256": hashlib.sha256(ids["hula"].numpy().tobytes()).hexdigest(),
    }
    return pieces, ids, meta


RESERVE_GROUPS = ("code/Python", "code/Java")


def select_prefixes(items, groups, count, exclude=()):
    used = {tuple(p) for p in exclude}
    selected = []
    for name in groups:
        group = []
        for item in sorted(items, key=lambda i: i["id"]):
            if item["group"] != name:
                continue
            prefix = tuple(item["prefix"][:65])
            if len(prefix) == 65 and min(prefix) >= 8 and prefix not in used:
                group.append(prefix)
                used.add(prefix)
            if len(group) == count:
                break
        if len(group) != count:
            raise ValueError(f"Insufficient distinct prefixes for {name}")
        selected.extend(group)
    return selected


def prefixes(tokenizer_sha, reserve_code=False):
    verify(MANIFEST, MANIFEST_SHA)
    data = json.loads(MANIFEST.read_bytes())
    if data["tokenizer"] != tokenizer_sha:
        raise ValueError("Different Hula tokenizer")
    primary = select_prefixes(data["items"], GROUPS, 16)
    if not reserve_code:
        return torch.tensor(primary)
    # The exploratory follow-up must not score a prefix from the primary set.
    return torch.tensor(select_prefixes(data["items"], RESERVE_GROUPS, 14, primary))


def target_model(key, ck):
    path = Path(ck["path"])
    verify(path, ck["sha256"])
    with torch.serialization.safe_globals(
        [
            np._core.multiarray._reconstruct,
            np.ndarray,
            np.dtype,
            type(np.dtype(np.uint32)),
        ]
    ):
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    config, cls = MODELS[key]
    if state["arch"] != ck["arch"] or state["tokens_seen"] != 1_000_013_824:
        raise ValueError("Wrong model or training budget")
    model = cls(
        config(**{k: v for k, v in state["model_config"].items() if k != "arch"})
    ).eval()
    model.load_state_dict(state["model_state_dict"], strict=True)
    if tuple(model.tok_emb.weight.shape) != (8192, 512):
        raise ValueError("Unexpected target shape")
    return model


def donor_rows(path, shape, indices):
    if path.stat().st_size != 2 * math.prod(shape):
        raise ValueError("Incorrect BF16 table length")
    if indices.min() < 0 or indices.max() >= shape[0]:
        raise ValueError("Donor index outside the table")
    table = np.memmap(path, mode="r", dtype="<u2", shape=shape)
    rows = torch.from_numpy(table[indices.numpy()]).view(torch.bfloat16).float()
    if not torch.isfinite(rows).all():
        raise ValueError("Non-finite embedding")
    return rows


def usable_rows(tables):
    # Some byte pieces have effectively zero weights. Never amplify their noise
    # or give a different donor the advantage of an easier check set.
    valid = {key: rows.double().norm(dim=1) >= 1e-9 for key, rows in tables.items()}
    return torch.stack(list(valid.values())).all(0), {
        k: int((~v).sum()) for k, v in valid.items()
    }


def spelling(pieces):
    """A weight-free control using only the spelling of each byte-level BPE piece."""
    counts = np.zeros((len(pieces), 2048), dtype=np.float32)
    for i, piece in enumerate(pieces):
        text = "\x02" + piece + "\x03"
        for n in (1, 2, 3):
            for j in range(len(text) - n + 1):
                gram = text[j : j + n].encode()
                bucket = (
                    int.from_bytes(hashlib.sha256(gram).digest()[:2], "little")
                    % counts.shape[1]
                )
                counts[i, bucket] += 1
    return torch.from_numpy(counts)


def features(rows, n_fit, rank=RANK):
    # One depth. Reuse the fit-only normalization and PCA from the initialization pilot.
    return pca(rows.unsqueeze(0), rows, n_fit, components=rank).table


def predict(x, target_fit):
    """Project check rows into centered Hula space without using their target vectors."""
    train, test = x[: len(target_fit)].double(), x[len(target_fit) :].double()
    y = F.normalize(target_fit.double(), dim=-1)
    mean = y.mean(0)
    gram = train.T @ train
    gram.diagonal().add_(RIDGE * gram.diagonal().mean())
    direction = test @ torch.linalg.solve(gram, train.T @ (y - mean))
    return direction.float(), mean.float()


def shuffle(pieces):
    """Derange the held-out predictions within byte-length groups, pooling 8+."""
    gen = torch.Generator().manual_seed(SEED)
    bins = defaultdict(list)
    for i, p in enumerate(pieces):
        bins[min(len(p), 8)].append(i)
    perm = torch.empty(len(pieces), dtype=torch.long)
    for bucket in bins.values():
        if len(bucket) < 2:
            raise ValueError("Cannot derange a singleton group")
        order = torch.tensor(bucket)[torch.randperm(len(bucket), generator=gen)]
        perm[order] = order.roll(1)
    return perm


def rotate(rows, pred, angle=ANGLE):
    """Preserve the norm and use the same angular displacement for every intervention."""
    unit = F.normalize(rows, dim=-1)
    tangent = pred - unit * (pred * unit).sum(-1, keepdim=True)
    if (tangent.norm(dim=-1) < 1e-9).any():
        raise ValueError("Indeterminate rotation")
    return rows * math.cos(angle) + F.normalize(tangent, dim=-1) * rows.norm(
        dim=-1, keepdim=True
    ) * math.sin(angle)


def geometry(pred, truth):
    scores = F.normalize(pred, dim=-1) @ F.normalize(truth, dim=-1).T
    hits = scores.argmax(1) == torch.arange(len(pred))
    return {
        "centered_cosine": scores.diag().mean().item(),
        "top1_hits": int(hits.sum()),
        "top1": hits.float().mean().item(),
    }


def forward_loss(model, seqs):
    losses = []
    for batch in seqs.split(16):
        logits = model(batch[:, :-1], cycles=9, use_flex_mask=False)[0]
        loss = F.cross_entropy(
            logits.flatten(0, 1), batch[:, 1:].flatten(), reduction="none"
        )
        losses.append(loss.reshape(len(batch), -1).double())
    result = torch.cat(losses)
    if not torch.isfinite(result).all():
        raise ValueError("Invalid scores")
    return result


@torch.no_grad()
def intervene(model, seqs, ids, pred, angle=ANGLE):
    table = model.tok_emb.weight
    rows = table[ids].clone()
    try:
        table[ids] = rotate(rows, pred, angle)
        return forward_loss(model, seqs)
    finally:
        table[ids] = rows


def paired(loss, ref, groups=GROUPS):
    delta = (loss - ref).mean(dim=1).reshape(len(groups), -1).numpy()
    rng = np.random.default_rng(SEED)
    indices = rng.integers(delta.shape[1], size=(5000, *delta.shape))
    draws = delta[np.arange(len(groups))[:, None], indices].mean(axis=(1, 2))
    return {
        "mean": float(delta.mean()),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "by_group": dict(zip(groups, delta.mean(1).tolist(), strict=True)),
    }


def score_model(model, seqs, ids, n_fit, donors, perm, angle, groups):
    table = model.tok_emb.weight
    initial = table.clone()
    held = ids[n_fit:]
    mask = torch.isin(seqs[:, 1:], held)
    baseline = forward_loss(model, seqs)
    results = {
        "nll": baseline.mean().item(),
        "held_nll": baseline[mask].mean().item(),
        "arms": {},
    }
    for name, x in donors.items():
        direction, mean = predict(x, initial[ids[:n_fit]])
        truth = F.normalize(initial[held], dim=-1) - mean
        aligned = intervene(model, seqs, held, direction + mean, angle)
        sham = intervene(model, seqs, held, direction[perm] + mean, angle)
        results["arms"][name] = {
            "aligned": geometry(direction, truth),
            "shuffled": geometry(direction[perm], truth),
            "nll": aligned.mean().item(),
            "shuffled_nll": sham.mean().item(),
            "delta_original": paired(aligned, baseline, groups),
            "delta_shuffled": paired(aligned, sham, groups),
            "held_delta_original": (aligned - baseline)[mask].mean().item(),
        }
        arm = results["arms"][name]
        print(
            name,
            "cos",
            round(arm["aligned"]["centered_cosine"], 4),
            "vs original",
            round(arm["delta_original"]["mean"], 5),
            "vs shuffled",
            round(arm["delta_shuffled"]["mean"], 5),
            flush=True,
        )
    if not torch.equal(initial, table):
        raise RuntimeError("Failed to restore the original Hula table")
    return results


@torch.no_grad()
def run(cache, output, angle=ANGLE, reserve_code=False):
    torch.manual_seed(SEED)
    torch.set_num_threads(5)
    audit = json.loads(
        Path("docs/audits/mantis50_1b_design_comparison_v1.json").read_text()
    )
    pieces, ids, meta = inputs(cache, audit["evaluation"])
    seqs = prefixes(meta["hula_tokenizer"], reserve_code)
    groups = RESERVE_GROUPS if reserve_code else GROUPS
    tables = {}
    for key, src in SOURCES.items():
        path = cache / key / f"{src.revision}.bf16"
        verify(path, TABLE_SHA[key])
        meta["donors"][key]["bf16_sha256"] = TABLE_SHA[key]
        tables[key] = donor_rows(path, src.shape, ids[key])
    keep, excluded = usable_rows(tables)
    pieces = [p for p, ok in zip(pieces, keep.tolist(), strict=True) if ok]
    ids = {k: v[keep] for k, v in ids.items()}
    meta.update(
        excluded_by_donor=excluded,
        usable=len(pieces),
        usable_ids_sha256=hashlib.sha256(ids["hula"].numpy().tobytes()).hexdigest(),
    )
    n_fit = len(pieces) * 4 // 5
    held = ids["hula"][n_fit:]
    perm = shuffle(pieces[n_fit:])
    target = seqs[:, 1:]
    touched = target[torch.isin(target, held)]
    meta.update(
        seed=SEED,
        rank=RANK,
        ridge=RIDGE,
        angle_radians=angle,
        cycles=9,
        torch=torch.__version__,
        fit=n_fit,
        held=len(held),
        manifest_sha256=MANIFEST_SHA,
        groups=groups,
        prefixes=len(seqs),
        targets=target.numel(),
        held_targets=touched.numel(),
        distinct_held_targets=touched.unique().numel(),
        bootstrap_draws=5000,
        targets_sha256=hashlib.sha256(seqs.numpy().tobytes()).hexdigest(),
    )
    donors = {}
    for key, rows in tables.items():
        donors[key] = features(rows[keep], n_fit)
        print(key, "projected", flush=True)
    donors["spelling"] = features(spelling(pieces), n_fit)
    result = {"protocol": meta, "recipients": {}}
    for key in MODELS:
        ck = K50 if key == "kestrel50" else audit["checkpoints"][key + "_raw"]
        print("Scoring", key, flush=True)
        model = target_model(key, ck)
        scores = score_model(
            model, seqs, ids["hula"], n_fit, donors, perm, angle, groups
        )
        result["recipients"][key] = dict(path=ck["path"], sha256=ck["sha256"], **scores)
        del model
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--angle", type=float, default=ANGLE, help="Rotation in radians"
    )
    parser.add_argument(
        "--reserve-code",
        action="store_true",
        help="Score unused Python and Java prefixes",
    )
    args = parser.parse_args()
    run(args.cache, args.output, args.angle, args.reserve_code)
