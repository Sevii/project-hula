"""Replay a Kestrel data schedule on CPU and report exposure, without executing the model.

Run from the matching training snapshot with python -m scripts.audit_kestrel_pretrain.
Reports projections over the configured run, including any steps not yet trained.
"""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import fields
from pathlib import Path

import numpy as np

from models.kestrel25.config import Kestrel25ModelConfig, Kestrel25TrainConfig
from models.kestrel25.data import (
    budget_plan,
    training_loader,
    validation_data,
    validation_kind,
    verify_manifest,
)
from models.mantis50.nextgen_data import (
    build_role_weights_for_cfg,
    easy_domains_for_cfg,
)
from shared.data import (
    ROLE_ANSWER,
    DomainShardStream,
    PairedDomainShardStream,
    resolve_domain_dir,
)
from shared.kernels.registry import KernelConfig


def load_config(path):
    raw = json.loads(path.read_text())
    cfg = Kestrel25TrainConfig(
        **{f.name: raw[f.name] for f in fields(Kestrel25TrainConfig) if f.name in raw}
    )
    cfg.model = Kestrel25ModelConfig(**raw["model"])
    cfg.kernels = KernelConfig(**raw["kernels"])
    return cfg


def _documents(row, stream):
    """Complete documents of at least 16 tokens before EOS. Skip partial stream edges."""
    start = 0 if stream.pack_mode == "binpack" else None
    for end in np.flatnonzero(row == stream.eos_id):
        if start is not None and end - start >= 16:
            yield row[start:end].tobytes()
        start = end + 1


def _row(x, y):
    return np.concatenate((x, y[-1:])).astype(np.uint16)


def validation_sample(cfg, root):
    mix, loader, fixed = validation_data(cfg, "cpu")
    report = {}
    rows_by_domain = {}
    docs_by_domain = {}
    for name, stream in loader.streams.items():
        check_pool(stream, cfg)
        batches = fixed[name]
        rows = [
            _row(a.numpy(), b.numpy())
            for xs, ys, _ in batches
            for a, b in zip(xs, ys, strict=True)
        ]
        rows_by_domain[name] = {row.tobytes() for row in rows}
        docs_by_domain[name] = {doc for row in rows for doc in _documents(row, stream)}
        report[name] = {
            "weight": mix[name],
            "rows": len(rows),
            "distinct_rows": len(rows_by_domain[name]),
            "distinct_complete_docs_16plus": len(docs_by_domain[name]),
            "valid": sum(int(v.sum()) for _, _, v in batches),
            "blocks_per_stream": stream.num_blocks,
        }
    return report, rows_by_domain, docs_by_domain


def _pool_docs(stream, minimum=16):
    """Yield exact pre-EOS bytes and inclusive token offsets, joining stream shard edges."""
    if stream.manifest.get("continuations"):
        # Long traces share one context token across consecutive packed rows.
        pending = b""
        first = 0
        for i in range(stream.num_blocks):
            row = stream._read_slice(
                i * stream.block_stride, stream.block_stride
            ).astype(np.uint16)
            start = int(bool(pending))
            if pending and row[0].tobytes() != pending[-2:]:
                raise ValueError("Broken trace continuation")
            for end in np.flatnonzero(row == stream.eos_id):
                doc = pending + row[start:end].tobytes()
                if len(doc) >= 2 * minimum:
                    yield (
                        doc,
                        first if pending else i * stream.block_stride + start,
                        i * stream.block_stride + end - 1,
                    )
                start, pending = end + 1, b""
            if start < len(row) and row[start] != stream.pad_id:
                if not pending:
                    first = i * stream.block_stride + start
                pending += row[start:].tobytes()
        if pending:
            raise ValueError("Truncated trace")
        return
    start = 0
    for offset, shard in zip(stream.cum_lengths[:-1], stream.shards, strict=True):
        for stop in np.flatnonzero(shard == stream.eos_id).tolist():
            end = offset + stop
            if stream.pack_mode == "binpack":
                start = max(start, end - end % stream.block_stride)
            if end - start >= minimum:
                if start < offset:
                    doc = (
                        stream._read_slice(start, end - start)
                        .astype(np.uint16)
                        .tobytes()
                    )
                else:
                    doc = shard[start - offset : stop].tobytes()
                yield doc, start, end - 1
            start = end + 1


def pool_overlap(cfg, pools):
    """Compare distinct complete validation documents with every resolved training pool.

    A covered match requires all of its pre-EOS positions in drawn blocks, which
    can be drawn on different steps. This does not imply contiguous context.
    """
    root = Path(cfg.data_dir)
    seeds = {
        resolve_domain_dir(root, d, cfg.seq_len, prefer_binpack=True): cfg.seed
        + 1000 * i
        for i, d in enumerate(cfg.domain_weights, 1)
    }
    index = {}
    totals = {}
    _, fixed_rows, _ = validation_sample(cfg, root)
    sampled = {
        resolve_domain_dir(root, d, cfg.seq_len, prefer_binpack=True): rows
        for d, rows in fixed_rows.items()
    }
    touched = set()
    for directory in seeds:
        val = directory / "val"
        docs = set()
        for path in sorted(val.rglob("manifest.json")):
            stream = DomainShardStream(path.parent, cfg.seq_len)
            rows = sampled.get(directory, set())
            selected = set()
            if rows:
                for i in range(stream.num_blocks):
                    x, y, _ = stream._read_block_by_id(i)
                    if _row(x, y).tobytes() in rows:
                        selected.add(i)
            for doc, start, end in _pool_docs(stream):
                docs.add(doc)
                # Include row edges, even the extra target token of a stream block.
                lo = max(
                    0,
                    (start - cfg.seq_len + stream.block_stride - 1)
                    // stream.block_stride,
                )
                hi = end // stream.block_stride
                if any(i in selected for i in range(lo, hi + 1)):
                    touched.add((directory.name, doc))
        if val.is_dir():
            totals[directory.name] = len(docs)
        for doc in docs:
            index.setdefault(doc, []).append(directory.name)
    matches = {}
    for pool, stats in pools.items():
        path = root / pool
        manifests = sorted(path.rglob("manifest.json"))
        if not manifests or stats["rows"] % len(manifests):
            raise ValueError(f"Unexpected training pool structure at {pool}")
        for manifest in manifests:
            stream = DomainShardStream(
                manifest.parent, cfg.seq_len, shuffle_seed=seeds[path.parent]
            )
            if stream.num_blocks * len(manifests) != stats["capacity_rows"]:
                raise ValueError(f"Unexpected capacity at {pool}")
            drawn = np.zeros(stream.num_blocks, dtype=bool)
            drawn[stream.block_perm[: stats["rows"] // len(manifests)]] = True
            for doc, start, end in _pool_docs(stream):
                if doc not in index:
                    continue
                lo, hi = start // stream.block_stride, end // stream.block_stride
                covered = hi < len(drawn) and drawn[lo : hi + 1].all()
                for domain in index[doc]:
                    hits = matches.setdefault((domain, pool), {})
                    hits[doc] = bool(covered or hits.get(doc, False))
    return {
        "distinct_validation_docs_16plus": totals,
        "matches": [
            {
                "validation": domain,
                "train_pool": pool,
                "distinct_docs": len(hits),
                "covered_by_drawn_blocks": sum(hits.values()),
                "touching_fixed_validation_rows": sum(
                    (domain, doc) in touched for doc in hits
                ),
            }
            for (domain, pool), hits in sorted(matches.items())
        ],
    }


def check_pool(stream, cfg):
    parts = (
        (stream.twin_a, stream.twin_b)
        if isinstance(stream, PairedDomainShardStream)
        else (stream,)
    )
    for part in parts:
        m = part.manifest
        if (
            m["vocab_size"] != cfg.model.vocab_size
            or part.eos_id != cfg.model.eos_id
            or m["total_tokens"] != part.total_tokens
            or m["dtype"] != "uint16"
            or any(
                s["tokens"] != len(a)
                for s, a in zip(m["shards"], part.shards, strict=True)
            )
        ):
            raise ValueError(f"Inconsistent manifest at {part.domain_dir}")
        if part.pack_mode == "binpack" and (
            not part.has_roles or part.total_tokens % part.block_stride
        ):
            raise ValueError(f"Invalid packed data at {part.domain_dir}")


def replay(cfg):
    root = Path(cfg.data_dir)
    t = cfg.seq_len
    micro = cfg.micro_batch_size
    if any(x % (micro * t) for x in (cfg.initial_batch_tokens, cfg.batch_tokens)):
        raise ValueError("Batch sizes must be divisible by a microbatch")
    easy = cfg.easy_split_end_tokens > 0
    loader = training_loader(cfg, build_role_weights_for_cfg(cfg))
    plan = budget_plan(cfg)
    validation_steps = {}
    schedule = cfg.build_depth_schedule()
    validation, val_rows, val_docs = validation_sample(cfg, root)
    row_index = set().union(*val_rows.values())
    doc_index = set().union(*val_docs.values())
    shared_rows = set()
    shared_docs = set()
    seen = 0
    cooldown = False
    phases = []
    exposure = {}
    by_domain = {
        d: Counter(
            slots=0, valid=0, eos_inputs_scored=0, ce_share=0.0, answer_ce_share=0.0
        )
        for d in loader.domains
    }
    depth_slots = Counter()
    cursors = {}
    max_target = 0
    for update in range(1, len(schedule) + 1):
        if easy and seen >= cfg.easy_split_end_tokens:
            for d in easy_domains_for_cfg(cfg):
                if d in loader.streams:
                    loader.switch_domain_split(d, "train")
            easy = False
        size = cfg.current_batch_tokens(seen)
        if size != loader.global_batch_seqs * t:
            loader.set_global_batch_seqs(size // t)
        if not cooldown and seen >= cfg.stable_end_tokens:
            loader.set_domain_weights(cfg.cooldown_domain_weights)
            cooldown = True
        depth = schedule.next_depth()
        depth_slots[depth] += size
        if not phases or (
            phases[-1]["easy"],
            phases[-1]["batch_slots"],
            phases[-1]["cooldown"],
        ) != (easy, size, cooldown):
            for stream in loader.streams.values():
                check_pool(stream, cfg)
            phases.append(
                {
                    "easy": easy,
                    "batch_slots": size,
                    "cooldown": cooldown,
                    "first_step": update,
                    "start_slots": seen,
                    "rows": dict(
                        zip(loader.domains, loader.counts_per_global, strict=True)
                    ),
                }
            )
            if loader.cumulative:
                phases[-1].pop("rows")
                phases[-1]["total_rows"] = Counter()
        phase = phases[-1]
        batch = loader.next_step_batch(device="cpu")
        drawn = Counter()
        for mb in batch.microbatches:
            ids, targets = mb.input_ids.numpy(), mb.targets.numpy()
            valid, weights, roles = (
                mb.valid_mask.numpy(),
                mb.token_weights.numpy(),
                mb.roles.numpy(),
            )
            max_target = max(max_target, int(targets.max()))
            if ids.max() >= cfg.model.vocab_size or max_target >= cfg.model.vocab_size:
                raise ValueError(f"Out-of-range token at update {update}")
            if not np.array_equal(ids[:, 1:], targets[:, :-1]) or np.any(
                weights[~valid]
            ):
                raise ValueError(f"Invalid shift or weights at update {update}")
            sums = weights.sum(axis=1, dtype=np.float64)
            answers = np.where(roles == ROLE_ANSWER, weights, 0).sum(
                axis=1, dtype=np.float64
            )
            valid_per_row = valid.sum(axis=1)
            transitions = (valid & (ids == cfg.model.eos_id)).sum(axis=1)
            for i, d in enumerate(mb.domains):
                stream = loader.streams[d]
                row = _row(ids[i], targets[i])
                key = row.tobytes()
                if key in row_index:
                    shared_rows.add(key)
                for doc in _documents(row, stream):
                    if doc in doc_index:
                        shared_docs.add(doc)
                drawn[d] += 1
                stat = by_domain[d]
                stat["slots"] += t
                stat["valid"] += int(valid_per_row[i])
                stat["eos_inputs_scored"] += int(transitions[i])
                stat["ce_share"] += (
                    float(sums[i]) / batch.global_weight_sum / len(schedule)
                )
                stat["answer_ce_share"] += (
                    float(answers[i]) / batch.global_weight_sum / len(schedule)
                )
        if loader.cumulative:
            phase["total_rows"].update(drawn)
        expected = dict(zip(loader.domains, loader.counts_per_global, strict=True))
        if drawn != Counter(expected) or loader.state_dict()["queue"]:
            raise ValueError(f"Unexpected global batch at update {update}")
        for d, stream in loader.streams.items():
            paired = isinstance(stream, PairedDomainShardStream)
            key = (
                (stream.paired_dir if paired else stream.domain_dir)
                .relative_to(root)
                .as_posix()
            )
            pool = exposure.setdefault(
                key,
                {"rows": 0, "capacity_rows": stream.num_blocks * (2 if paired else 1)},
            )
            pool["rows"] += drawn[d]
        kind = validation_kind(cfg, update, len(schedule), seen, seen + size)
        if kind:
            validation_steps[update] = kind
        seen += size
        phase.update(last_step=update, end_slots=seen)
        if cfg.ckpt_every and update % cfg.ckpt_every == 0:
            cursors[update] = {
                d: (
                    s.twin_a if isinstance(s, PairedDomainShardStream) else s
                ).block_cursor
                for d, s in loader.streams.items()
            }
    if plan and plan != exposure:
        raise ValueError("Draws diverged from the preflight budget")
    for d, res in validation.items():
        res["rows_seen_in_training"] = len(val_rows[d] & shared_rows)
        res["complete_docs_16plus_seen_in_training"] = len(val_docs[d] & shared_docs)
    for d, stat in by_domain.items():
        stat["target_slots"] = round(
            cfg.stable_end_tokens * cfg.domain_weights[d]
            + (cfg.total_tokens - cfg.stable_end_tokens)
            * cfg.cooldown_domain_weights[d]
        )
    return {
        "configured_tokens": cfg.total_tokens,
        "validation_steps": validation_steps,
        "scheduled_slots": seen,
        "updates": len(schedule),
        "max_target_id": max_target,
        "valid_targets": sum(v["valid"] for v in by_domain.values()),
        "depth_slots": depth_slots,
        "phases": phases,
        "domains": by_domain,
        "pools": exposure,
        "validation": validation,
        "checkpoint_cursors": cursors,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path, nargs="?")
    p.add_argument("--v3", action="store_true")
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--all-pools",
        action="store_true",
        help="Also scan entire training and validation pools for exact document overlap",
    )
    args = p.parse_args()
    if bool(args.config) == args.v3:
        p.error("Specify one run config or --v3")
    cfg = Kestrel25TrainConfig() if args.v3 else load_config(args.config)
    digest = verify_manifest(cfg)
    report = replay(cfg)
    if args.all_pools:
        report["pool_overlap"] = pool_overlap(cfg, report["pools"])
    if digest:
        report["manifest_sha256"] = digest
    if args.config:
        report["config_sha256"] = hashlib.sha256(args.config.read_bytes()).hexdigest()
    report["loader_sha256"] = hashlib.sha256(
        Path("shared/data.py").read_bytes()
    ).hexdigest()
    result = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        if (
            cfg.data_mix in ("v3_1b", "nextgen_1b_v1")
            and args.all_pools
            and report["pool_overlap"]["matches"]
        ):
            raise ValueError("Remaining train/validation matches")
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("x") as dest:
            print(result, file=dest)
    else:
        print(result)


if __name__ == "__main__":
    main()
