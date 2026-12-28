"""Capture native activations. Only load trusted Hula checkpoints."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

from models import load_model_from_ckpt
from shared.inspection.probes import get_diagnostic_probes

from .artifacts import digest, fingerprint, publish, save_json
from .sites import collect, sites


def samples(files, split, seed):
    if not files:
        if split != "diagnostic":
            raise ValueError("A non-diagnostic split requires --documents")
        for item in get_diagnostic_probes():
            yield item["id"], item["domain"], item["prompt"]
        return
    if split == "diagnostic":
        raise ValueError("Choose a document split")
    docs = {}
    for path in files:
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                text = (
                    row.get("text")
                    or row.get("prompt")
                    or "\n".join(m["content"] for m in row["messages"])
                )
                key = fingerprint(text.strip())
                bucket = int(key[:8], 16) % 100
                partition = (
                    "train"
                    if bucket < 70
                    else "val"
                    if bucket < 80
                    else "discovery"
                    if bucket < 90
                    else "test"
                )
                if partition == split:
                    docs[key] = (
                        str(row.get("id", "doc"))[:64] + "-" + key[:10],
                        str(row.get("domain", row.get("primary_intent", path.stem)))[
                            :80
                        ],
                        text,
                    )
    ordered = list(docs.values())
    random.Random(seed).shuffle(ordered)
    yield from ordered


def capture(args):
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    model, ckpt = load_model_from_ckpt(args.ckpt, args.device)
    tok_hash = digest(args.tokenizer)
    if ckpt.get("tokenizer_sha256") and ckpt["tokenizer_sha256"] != tok_hash:
        raise ValueError("Checkpoint tokenizer mismatch")
    tok = Tokenizer.from_file(str(args.tokenizer))
    if tok.get_vocab_size() != model.cfg.vocab_size:
        raise ValueError("Tokenizer vocabulary size mismatch")
    registry, kwargs, depth = sites(model, args.cycles)
    chosen = list(registry) if args.sites == "all" else args.sites.split(",")
    if set(chosen) - registry.keys() or len(set(chosen)) != len(chosen):
        raise ValueError("Select distinct sites from " + ", ".join(registry))
    remaining = args.max_tokens
    if remaining < 1 or (args.split != "train" and remaining > 8192):
        raise ValueError("Use 1–8192 tokens for an interactive capture")
    # Restrict each row to the causal context actually evaluated.
    docs = []
    for label, domain, text in samples(args.documents, args.split, args.seed):
        enc = tok.encode(text)
        n = min(len(enc.ids), remaining, model.cfg.max_seq_len)
        if n < 2:
            continue
        docs.append(
            (
                label,
                domain,
                enc.ids[:n],
                enc.offsets[:n],
                fingerprint(text.strip()),
                text,
            )
        )
        remaining -= n
        if remaining < 2:
            break
    if not docs:
        raise ValueError("No documents for this split")
    count = args.max_tokens - remaining
    meta = {
        "schema": 1,
        "arch": model.ARCH,
        "mode": getattr(model.cfg, "mode", getattr(model.cfg, "memory_mode", "")),
        "depth": depth,
        "step": int(ckpt.get("step", 0)),
        "ema": bool(ckpt.get("is_ema", False)),
        "checkpoint": digest(args.ckpt),
        "tokenizer": tok_hash,
        "seed": args.seed,
        "device": args.device,
        "split": args.split,
        "corpus": fingerprint(docs),
        "count": count,
        "text": not args.no_text,
        "width": model.cfg.d_model,
        "sites": {name: registry[name].width for name in chosen},
        "implementation": fingerprint(
            [digest(Path(__file__)), digest(Path(__file__).with_name("sites.py"))]
        ),
        "dtype": "float32",
        "policy": "document prefixes, no padding, causal, no added targets",
    }
    del ckpt
    identity = fingerprint(meta)[:24]
    root = args.output or args.ckpt.parent
    if args.split == "train":
        if not args.output:
            raise ValueError(
                "Use --output for private training data outside the dashboard"
            )
        target = root / "training" / identity
    else:
        target = root / "research" / str(meta["step"]) / identity
    print(
        f"{count:,} rows, {count * sum(meta['sites'].values()) * 4 / 2**20:.2f} MiB of activations",
        flush=True,
    )
    if target.exists():
        if json.loads((target / "manifest.json").read_text())["id"] != identity:
            raise ValueError("Conflicting output")
        return target
    with publish(target) as tmp:
        arrays = {
            name: np.lib.format.open_memmap(
                tmp / (name + ".npy"), mode="w+", dtype="float32", shape=(count, width)
            )
            for name, width in meta["sites"].items()
        }
        start = 0
        writer = None
        try:
            for label, domain, ids, offsets, source, text in docs:
                batch = torch.tensor([ids], device=args.device)
                values = collect(model, batch, registry, chosen, kwargs)
                n = len(ids)
                for key, value in values.items():
                    if not np.isfinite(value).all():
                        raise ValueError("Nonfinite activations")
                    arrays[key][start : start + n] = value[0]
                table = pa.table(
                    {
                        "sample": [label if not args.no_text else source[:16]] * n,
                        "source": [source] * n,
                        "domain": [domain] * n,
                        "pos": list(range(n)),
                        "token": ids,
                        "piece": [
                            text[max(a, offsets[i - 1][1] if i else 0) : b]
                            if not args.no_text
                            else ""
                            for i, (a, b) in enumerate(offsets)
                        ],
                        "begin": [a for a, b in offsets],
                        "end": [b for a, b in offsets],
                    }
                )
                if writer is None:
                    writer = pq.ParquetWriter(tmp / "tokens.parquet", table.schema)
                writer.write_table(table)
                start += n
        finally:
            if writer:
                writer.close()
        for array in arrays.values():
            array.flush()
        if args.split != "train":
            summaries = []
            for key, arr in arrays.items():
                summaries.append(
                    pa.table(
                        {
                            "site": [key] * arr.shape[1],
                            "unit": np.arange(arr.shape[1]),
                            "mean_abs": np.abs(arr).mean(0),
                            "std": arr.std(0),
                            "peak": np.abs(arr).max(0),
                        }
                    )
                )
            pq.write_table(pa.concat_tables(summaries), tmp / "units.parquet")
        save_json(
            tmp / "manifest.json",
            meta
            | {
                "id": identity,
                "created": time.time(),
                "files": {p.name: digest(p) for p in tmp.iterdir()},
            },
        )
    return target


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--cycles", type=int)
    p.add_argument("--sites", default="all")
    p.add_argument("--probes", choices=["diagnostic"])
    p.add_argument("--documents", type=Path, nargs="+")
    p.add_argument(
        "--split",
        choices=["diagnostic", "train", "val", "discovery", "test"],
        default="diagnostic",
    )
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--no-text", action="store_true")
    p.add_argument("--output", type=Path)
    print(capture(p.parse_args()))


if __name__ == "__main__":
    main()
