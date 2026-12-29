"""Rebuild the original common piece mask locally. Only Qwen supplies features."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from scripts.fetch_graft_embeddings import SOURCES
from scripts.probe_external_grafts import (
    donor_rows,
    features,
    shuffle,
    tokenizer,
    usable_rows,
    verify,
)


@torch.no_grad()
def prepare(cache, output):
    start = time.monotonic()
    screen = json.loads(Path("docs/audits/external_graft_screen_v1.json").read_bytes())[
        "protocol"
    ]
    vocabs = {
        "hula": tokenizer(
            Path("data/lua_sft/tokenizer.json"), screen["hula_tokenizer"]
        )[1]
    }
    for key, src in SOURCES.items():
        vocabs[key] = tokenizer(cache / key / "tokenizer.json", src.tokenizer_sha256)[1]
    common = set.intersection(*(set(d) for d in vocabs.values()))
    pieces = sorted(common, key=lambda p: hashlib.sha256(f"1729|{p}".encode()).digest())
    ids = {k: torch.tensor([v[p] for p in pieces]) for k, v in vocabs.items()}
    tables = {}
    for key, src in SOURCES.items():
        path = cache / key / f"{src.revision}.bf16"
        verify(path, screen["donors"][key]["bf16_sha256"])
        tables[key] = donor_rows(path, src.shape, ids[key])
    mask, excluded = usable_rows(tables)
    selected = ids["hula"][mask]
    if (
        excluded != screen["excluded_by_donor"]
        or hashlib.sha256(selected.numpy().tobytes()).hexdigest()
        != screen["usable_ids_sha256"]
    ):
        raise ValueError("Screen vocabulary changed")
    order = shuffle([p for p, ok in zip(pieces, mask.tolist(), strict=True) if ok])
    projected = features(tables["qwen"][mask], screen["fit"], rank=128)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        torch.save(
            {
                "ids": selected,
                "qwen": projected.contiguous(),
                "perm": order,
                "fit": screen["fit"],
                "revision": SOURCES["qwen"].revision,
                "seconds": time.monotonic() - start,
            },
            f,
        )
    print(output, tuple(projected.shape), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    prepare(args.cache, args.output)
