"""Deterministic complete documents for the Kestrel experiment, kept on the training host."""

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from models.kestrel25.data import budget_plan, training_loader
from shared.data import DomainShardStream, PairedDomainShardStream, resolve_domain_dir
from shared.evaluation.manifest import fingerprint

DOMAINS = ("prose", "lua_starcoder", "prontoqa")
PILOT_SEEDS = (1729, 1730, 1731)


def documents(stream, blocks):
    """Yield only whole EOS-delimited documents. Never stitch across sampled blocks."""
    for index in blocks:
        index = int(index)
        if not 0 <= index < stream.num_blocks:
            raise ValueError("Invalid block ID")
        x, y, _ = stream._read_block_by_id(index)
        seq = np.append(x, y[-1])
        start = 0 if stream.pack_mode == "binpack" or index == 0 else None
        for end in np.flatnonzero(seq == stream.eos_id).tolist():
            if start is not None and end - start >= 16:
                yield (index, start, end), seq[start:end].tolist()
            start = end + 1


def scored_bytes(tokenizer, ids):
    """The first token supplies context only. Reject lossy UTF-8 decodes and split codepoints."""
    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    first = tokenizer.decode(ids[:1], skip_special_tokens=False)
    rest = tokenizer.decode(ids[1:], skip_special_tokens=False)
    if first + rest != decoded or "\ufffd" in decoded:
        return 0
    if tokenizer.encode(decoded, add_special_tokens=False).ids != ids:
        return 0
    return len(rest.encode("utf8"))


def pack(docs, length, eos=1, pad=2):
    """Pack without slicing through documents. Model attention resets after each EOS."""
    tokens, masks = [], []
    cursor = length
    for ids, count in docs:
        if not 0 < count < len(ids) < length:
            raise ValueError("Invalid span or mask length")
        if cursor + len(ids) + 1 > length:
            tokens.append(torch.full((length,), pad, dtype=torch.long))
            masks.append(torch.zeros(length, dtype=torch.bool))
            cursor = 0
        tokens[-1][cursor : cursor + len(ids)] = torch.tensor(ids)
        masks[-1][cursor + 1 : cursor + 1 + count] = True
        cursor += len(ids)
        tokens[-1][cursor] = eos
        cursor += 1
    return torch.stack(tokens), torch.stack(masks)


def build_cohorts(cfg, tokenizer, *, fit=65536, check=8192, val_per_domain=8192):
    """Build calibration data and the historical BPB roster.

    The frozen validation mask includes only twin A. Keep it for legacy BPB
    comparisons. Use prontoqa.validation_documents for reasoning evaluation.
    """
    # Hold the calibration roster fixed even if the two confirmation seeds are run.
    loaders = [
        training_loader(replace(cfg, seed=seed), {})
        for seed in sorted({*PILOT_SEEDS, cfg.seed})
    ]
    plan = budget_plan(cfg)
    root = Path(cfg.data_dir)
    frozen = json.loads((root / "MANIFEST.json").read_text())["validation_blocks"]
    special = set(tokenizer.get_added_tokens_decoder())
    seen = set()
    # Keep the original selection and hashes unchanged for historical replays.
    docs = {s: [] for s in ("fit", "check", "val")}
    roster = {s: [] for s in docs}
    counts = {}
    total_bytes = 0
    for i, domain in enumerate(DOMAINS):
        for loader in loaders:
            loader.switch_domain_split(domain, "train")
        stream = loaders[0].streams[domain]
        paired = isinstance(stream, PairedDomainShardStream)
        train = stream.twin_a if paired else stream
        folder = resolve_domain_dir(root, domain, cfg.seq_len, prefer_binpack=True)
        used = plan[f"{folder.name}/train"]["rows"] // (2 if paired else 1)
        excluded = set()
        for loader in loaders:
            source = loader.streams[domain]
            if paired:
                source = source.twin_a
            excluded.update(map(int, source.block_perm[:used]))
        # Stream blocks share a boundary token. Keep both neighbours out too.
        if train.pack_mode != "binpack":
            excluded.update(b + d for b in list(excluded) for d in (-1, 1))
        candidates = [
            int(b)
            for b in np.random.default_rng(812 + i).permutation(train.num_blocks)
            if b not in excluded
        ]
        val_path = folder / "val"
        if paired:
            val_path /= json.loads((val_path / "paired_manifest.json").read_text()).get(
                "twin_a", "twin_a"
            )
        val = DomainShardStream(val_path, cfg.seq_len)
        counts[domain] = {
            "pilot_blocks_per_seed": used,
            "excluded_blocks": len(excluded),
        }
        blocked = set()
        for split, size in [("val", val_per_domain), ("fit", fit), ("check", check)]:
            is_val = split == "val"
            goal = (
                size if is_val else size // len(DOMAINS) + int(i < size % len(DOMAINS))
            )
            ids = (
                frozen[folder.name]
                if is_val
                else (b for b in candidates if b not in blocked)
            )
            n = nbytes = 0
            selected_blocks = set()
            for (bid, start, end), seq in documents(val if is_val else train, ids):
                if len(seq) >= cfg.seq_len or special.intersection(seq):
                    continue
                checksum = fingerprint(seq)
                if checksum in seen:
                    continue
                if is_val:
                    length = scored_bytes(tokenizer, seq)
                    if not length:
                        continue
                    nbytes += length
                seen.add(checksum)
                selected_blocks.add(bid)
                take = len(seq) - 1 if is_val else min(goal - n, len(seq) - 1)
                docs[split].append((seq, take))
                roster[split].append([domain, bid, start, end, take, checksum])
                n += take
                if n >= goal:
                    break
            if n < goal:
                raise ValueError(
                    f"Insufficient complete {domain}/{split} positions: {n}/{goal}"
                )
            if not is_val:
                blocked.update(selected_blocks)
            counts[domain][split] = n
            total_bytes += nbytes
            if is_val:
                counts[domain]["bytes"] = nbytes
    packed = {s: pack(docs[s], cfg.seq_len) for s in docs}
    return packed, {
        "roster": roster,
        "counts": counts,
        "bytes": total_bytes,
        "hash": fingerprint(roster),
    }


def measure_at(step, previous, current, kind, *, total=100_000_000):
    # Keep the extra historical 72M point on the original schedule.
    return (
        step == 0
        or (total == 100_000_000 and step == 1556)
        or kind == "full"
        or any(previous < total * p // 100 <= current for p in range(66, 81, 2))
        or (
            total in (270_000_000, 300_000_000)
            and any(
                previous < p * 1_000_000 <= current
                for p in (30, 50, 90, 100, 150, 200, 240, 270, 285)
            )
        )
    )


@torch.no_grad()
def bits_per_byte(
    model, cohort, *, depth=12, batch_size=2, document_bits=None, forward_kwargs=None
):
    x, mask, nbytes = cohort["tokens"], cohort["mask"], cohort["bytes"]
    if (
        x.shape != mask.shape
        or mask.dtype != torch.bool
        or not nbytes > 0
        or mask[:, 0].any()
        or not mask.any()
        or (x[mask] <= 2).any()
        or ((x[:, :-1] == model.cfg.eos_id) & mask[:, 1:]).any()
    ):
        raise ValueError("Invalid BPB cohort")
    device = next(model.parameters()).device
    was_training = model.training
    nll = torch.zeros((), device=device, dtype=torch.float64)
    model.eval()
    try:
        for ids, eligible in zip(
            x.split(batch_size), mask.split(batch_size), strict=True
        ):
            ids = ids.to(device)
            valid = eligible[:, 1:].to(device)
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                if forward_kwargs is not None or getattr(model, "ARCH", None) in (
                    "loop30",
                    "gemma48",
                ):
                    # Recipient heads may scale or cap logits after the tied projection.
                    kwargs = dict(
                        forward_kwargs or {}, intra_doc_mask=True, use_flex_mask=False
                    )
                    logits = model(ids[:, :-1], **kwargs)[0][valid]
                else:
                    h = model.forward_hidden(
                        ids[:, :-1],
                        r_burrow=depth,
                        intra_doc_mask=True,
                        use_flex_mask=False,
                    )[0]
                    logits = F.linear(h[valid], model.tok_emb.weight)
            losses = F.cross_entropy(
                logits.float(), ids[:, 1:][valid], reduction="none"
            ).double()
            nll += losses.sum()
            if document_bits is not None:
                # Each document contributes one contiguous run of scored targets.
                lengths = document_lengths(eligible)
                document_bits.extend(
                    float(part.sum()) / math.log(2)
                    for part in losses.cpu().split(lengths)
                )
    finally:
        model.train(was_training)
    result = nll.item() / (math.log(2) * nbytes)
    if not math.isfinite(result):
        raise ValueError("Nonfinite validation loss")
    return result


def document_lengths(mask):
    """Lengths of complete scored spans in the order used by boolean indexing."""
    edges = F.pad(mask.to(torch.int8), (1, 1)).diff(dim=1)
    return ((edges == -1).nonzero()[:, 1] - (edges == 1).nonzero()[:, 1]).tolist()
