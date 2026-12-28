"""Publish the v3 training links and cleaned, fixed validation cohort atomically."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from scripts.audit_kestrel_pretrain import _pool_docs
from scripts.prepare_kestrel_data import BASE, TOKENIZER_SHA, T
from scripts.prepare_trapdoor_data import _sha256
from shared.data import DomainShardStream


def write_split(source, dest, excluded, consumed):
    """Keep complete stream docs and matched binpack blocks, including both twins."""
    streams = [
        DomainShardStream(p.parent, T) for p in sorted(source.rglob("manifest.json"))
    ]
    if not streams:
        raise FileNotFoundError(source)
    paired = (source / "paired_manifest.json").exists()
    if len(streams) != (2 if paired else 1):
        raise ValueError(f"Bad split at {source}")
    keep = []
    rejected = 0
    if streams[0].pack_mode == "binpack":
        for i in range(streams[0].num_blocks):
            docs = []
            for stream in streams:
                row = stream._read_slice(i * (T + 1), T + 1).astype(np.uint16)
                start = 0
                for end in np.flatnonzero(row == stream.eos_id):
                    docs.append(row[start:end].tobytes())
                    start = end + 1
            if (
                not docs
                or len(set(docs)) != len(docs)
                or any(d in excluded or d in consumed for d in docs)
            ):
                rejected += 1
                continue
            consumed.update(docs)
            keep.append(i)
    for stream in streams:
        path = dest / stream.domain_dir.relative_to(source)
        path.mkdir(parents=True)
        manifest = stream.manifest.copy()
        if stream.pack_mode == "binpack":
            tokens = np.concatenate(stream.shards).reshape(-1, T + 1)[keep].ravel()
            roles = np.concatenate(stream.role_shards).reshape(-1, T + 1)[keep].ravel()
            roles.tofile(path / "roles.bin")
            manifest["total_blocks"] = len(keep)
        else:
            chunks = []
            for doc, _, _ in _pool_docs(stream, minimum=1):
                if doc in excluded or doc in consumed:
                    rejected += 1
                    continue
                consumed.add(doc)
                chunks.append(doc + np.uint16(stream.eos_id).tobytes())
            tokens = np.frombuffer(b"".join(chunks), dtype=np.uint16)
        tokens.tofile(path / "tokens.bin")
        shard = {"file": "tokens.bin", "tokens": len(tokens)}
        if stream.pack_mode == "binpack":
            shard["role_file"] = "roles.bin"
        manifest.update(
            shards=[shard],
            total_tokens=len(tokens),
            total_docs=int((tokens == stream.eos_id).sum()),
        )
        (path / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if paired:
        meta = json.loads((source / "paired_manifest.json").read_text())
        meta.update(total_blocks=len(keep), total_pairs=manifest["total_docs"])
        (dest / "paired_manifest.json").write_text(json.dumps(meta, indent=2))
    return rejected


def fixed_blocks(path, rows=48):
    streams = [
        DomainShardStream(m.parent, T) for m in sorted(path.rglob("manifest.json"))
    ]
    rng = np.random.default_rng(999)
    selected = []
    seen = set()
    for i in rng.permutation(streams[0].num_blocks):
        pair = {
            s._read_slice(int(i) * s.block_stride, T + 1).tobytes() for s in streams
        }
        if len(pair) != len(streams) or not pair.isdisjoint(seen):
            continue
        seen.update(pair)
        selected.append(int(i))
        if len(seen) == rows:
            return selected
    raise ValueError(f"Insufficient distinct validation rows at {path}")


def publish(train, source, out):
    build = json.loads((train / "BUILD.json").read_text())
    if build["tokenizer_sha256"] != TOKENIZER_SHA:
        raise ValueError("Unexpected training tokenizer")
    domains = sorted(p.name for p in train.iterdir() if p.is_dir())
    val = [d for d in domains if d != "lua_exec_pairs_2048"]
    candidates = set()
    for d in val:
        for file in (source / d / "val").rglob("manifest.json"):
            stream = DomainShardStream(file.parent, T)
            candidates.update(doc for doc, _, _ in _pool_docs(stream, minimum=1))
    matches = set()
    fingerprints = {}
    for d in domains:
        (out / d).mkdir()
        for split in sorted((train / d).iterdir()):
            link = out / d / split.name
            link.symlink_to(split.resolve(strict=True), target_is_directory=True)
            print(f"Checking {d}/{split.name}", flush=True)
            for file in link.rglob("manifest.json"):
                stream = DomainShardStream(file.parent, T)
                for doc, _, _ in _pool_docs(stream, minimum=1):
                    if doc in candidates:
                        matches.add(doc)
    ids = {}
    removed = {}
    consumed = set()
    for d in val:
        dest = out / d / "val"
        removed[d] = write_split(source / d / "val", dest, matches, consumed)
        ids[d] = fixed_blocks(dest)
    for d in domains:
        for split in sorted((out / d).iterdir()):
            for file in sorted(split.rglob("*")):
                if file.is_file():
                    fingerprints[file.relative_to(out).as_posix()] = _sha256(file)
    report = {
        "recipe": "kestrel_v3",
        "tokenizer_sha256": TOKENIZER_SHA,
        "distinct_source_docs": len(candidates),
        "matching_train_docs": len(matches),
        "retained_validation_docs": len(consumed),
        "removed_docs_or_packed_blocks": removed,
        "validation_blocks": ids,
        "sha256": fingerprints,
        "build": build,
    }
    (out / "MANIFEST.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("sha256", "validation_blocks", "build")
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=BASE / "shards_8k")
    parser.add_argument("--training", type=Path, default=BASE / "kestrel_v3_train")
    parser.add_argument("--output", type=Path, default=BASE / "shards_8k_kestrel_v3")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    os.nice(12)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as work:
        publish(args.training, args.source, Path(work))
        Path(work).rename(args.output)


if __name__ == "__main__":
    main()
