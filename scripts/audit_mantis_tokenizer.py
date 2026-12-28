"""Compare BPEs on the same text. Run with python -m scripts.audit_mantis_tokenizer."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import batched
from pathlib import Path

import numpy as np
import tokenizers
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

from maze_loop_fuel import TOKENIZER, TOKENIZER_SHA
from models.mantis50.data import MANIFEST_SHA256, MIX_PERCENT
from scripts.eval_mantis_lua_pairs import select_pairs
from scripts.train_tokenizer import SPECIAL_TOKENS

FUEL = Path("data/loop_fuel")
MIX = {d: (0.8 * a + 0.2 * b) / 100 for d, (a, b) in MIX_PERCENT.items()}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def train_sample(root, spec, domain, blocks):
    """Read equally spaced windows in each shard, proportional to its size."""
    files = sorted(
        root / p
        for p in spec["sha256"]
        if p.split("/")[0].removesuffix("_2048") == domain
        and "/train/" in p
        and p.endswith(".bin")
        and "role" not in p
    )
    stride = 2049 * 2
    sizes = [p.stat().st_size // stride for p in files]
    if not sizes or min(sizes) == 0 or sum(sizes) < blocks:
        raise ValueError(domain)
    parts = []
    start = 0
    for path, size in zip(files, sizes, strict=True):
        end = round(blocks * (start + size) / sum(sizes))
        count = end - round(blocks * start / sum(sizes))
        start += size
        n = min(32, count)
        with path.open("rb") as f:
            for i in range(n):
                width = count // n + int(i < count % n)
                offset = round((i + 0.5) * size / n - width / 2)
                f.seek(offset * stride)
                parts.append(f.read(width * stride))
    data = b"".join(parts)
    if len(data) != blocks * stride:
        raise ValueError(domain)
    return data


def documents(ids):
    """Separate at EOS and padding, preserving whitespace within each document."""
    if ids.max() >= 8192 or np.any((ids < 8) & (ids != 1) & (ids != 2)):
        raise ValueError("Unexpected ID in v3 data")
    cuts = np.r_[-1, np.flatnonzero(ids <= 2), ids.size]
    for i in np.flatnonzero(np.diff(cuts) > 1):
        yield ids[cuts[i] + 1 : cuts[i + 1]]


def fit(root, spec, base, samples=None):
    # Fit only on train/. Keep the same digit rule, pre-tokenizer and special IDs.
    hashes = {}

    def corpus():
        for domain, share in MIX.items():
            blocks = round(10_000 * share)
            raw = (
                (samples / f"{domain}.sample").read_bytes()
                if samples
                else train_sample(root, spec, domain, blocks)
            )
            hashes[domain] = sha(raw)
            for row in np.frombuffer(raw, "<u2").reshape(blocks, 2049):
                for part in documents(row):
                    yield base.decode(part.tolist(), skip_special_tokens=False)

    full = Tokenizer(models.BPE(byte_fallback=True))
    full.pre_tokenizer, full.decoder = base.pre_tokenizer, base.decoder
    full.post_processor = base.post_processor
    trainer = trainers.BpeTrainer(
        vocab_size=16384,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    full.train_from_iterator(corpus(), trainer=trainer)
    if full.get_vocab_size() != 16384:
        raise ValueError("Insufficient data to fit BPE")
    # Take prefixes of the same merge list so only size changes across refits.
    fitted = {}
    for size in (8192, 12288, 16384):
        data = json.loads(full.to_str())
        m = data["model"]
        m["vocab"] = {k: i for k, i in m["vocab"].items() if i < size}
        m["merges"] = [pair for pair in m["merges"] if "".join(pair) in m["vocab"]]
        fitted[f"v3_{size}"] = Tokenizer.from_str(json.dumps(data))
    return fitted, hashes


def lengths(tok, texts, verify=False):
    result = []
    for batch in batched(texts, 64):
        enc = tok.encode_batch_fast(list(batch), add_special_tokens=False)
        if verify and tok.decode_batch(
            [x.ids for x in enc], skip_special_tokens=False
        ) != list(batch):
            raise ValueError("Failed text round trip")
        result.extend(map(len, enc))
    return np.array(result)


def measure(toks, texts, source=None):
    sizes = {}
    differences = Counter()
    for k, tok in toks.items():
        if k != "current" or source is None:
            sizes[k] = lengths(tok, texts, k == "current")
            continue
        # Compare packed IDs directly. Separate prompt/target encoding can
        # prevent a valid merge, so also check the text of every difference.
        counts = []
        for group in batched(zip(texts, source, strict=True), 64):
            strings, stored = zip(*group, strict=True)
            for text, old, enc in zip(
                strings,
                stored,
                tok.encode_batch_fast(list(strings), add_special_tokens=False),
                strict=True,
            ):
                counts.append(len(enc))
                new = enc.ids
                if new != old.tolist():
                    if tok.decode(new, skip_special_tokens=False) != text:
                        raise ValueError("Failed validation round trip")
                    i = next(i for i, (a, b) in enumerate(zip(old, new)) if a != b)
                    differences[
                        f"{tok.id_to_token(int(old[i]))} -> {tok.id_to_token(new[i])}"
                    ] += 1
        sizes[k] = np.array(counts)
    totals = {k: int(v.sum()) for k, v in sizes.items()}
    result = {
        "rows": len(texts),
        "bytes": sum(len(s.encode()) for s in texts),
        "tokens": totals,
        "p95": {
            k: int(np.percentile(v, 95, method="higher")) for k, v in sizes.items()
        },
        "max_current": int(sizes["current"].max()),
    }

    if source is not None:
        result["first_changed_piece"] = dict(differences)
    return result


def validation(root, spec, toks):
    # No train-derived text is used as a validation example.
    counts = np.zeros(8192, dtype=np.int64)
    domains = {}
    for domain in MIX:
        if domain == "lua_exec_pairs":
            continue  # separate held-out pair suite, below
        blobs = []
        for path, digest in sorted(spec["sha256"].items()):
            if (
                path.split("/")[0].removesuffix("_2048") == domain
                and path.endswith("/tokens.bin")
                and "/val/" in path
            ):
                raw = (root / path).read_bytes()
                if sha(raw) != digest:
                    raise ValueError(path)
                blobs.append(raw)
        ids = np.frombuffer(b"".join(blobs), "<u2")
        docs = list(documents(ids))
        texts = [
            toks["current"].decode(row.tolist(), skip_special_tokens=False)
            for row in docs
        ]
        counts += np.bincount(ids, minlength=8192)
        stats = measure(toks, texts, source=docs)
        stats["source_text_ids"] = int((ids >= 8).sum())
        domains[domain] = stats
        print(domain, stats["tokens"], stats["first_changed_piece"], flush=True)
    if sum(row["rows"] for row in domains.values()) != spec["retained_validation_docs"]:
        raise ValueError("Incomplete validation data")
    return domains, {
        "ordinary_ids_used": int(np.count_nonzero(counts[8:])),
        "ordinary_ids_under_10": int((counts[8:] < 10).sum()),
        "special_counts": counts[:8].tolist(),
    }


def maze(toks, path):
    """Compare an invertible one-digit format to the actual v3 renderer."""
    base = toks["current"]

    @lru_cache(None)
    def ids(s):
        return base.encode(s, add_special_tokens=False).ids

    raw, compact = [], []
    observations, mismatches = 0, 0
    for row in map(json.loads, path.read_text().splitlines()):
        prompt = row["prompt"]
        lines = prompt.splitlines(keepends=True)
        header = "".join(lines[:5])
        packed = lines[:4] + ["xy NESW move (one digit each)\n"]
        separate = ids(header).copy()
        for line in lines[5:-1]:
            match = re.fullmatch(r"\((\d),(\d)\) (\d) (\d) (\d) (\d)( [NESW])?\n", line)
            if not match:
                raise ValueError("Need single-digit maze coordinates and distances")
            x, y, n, e, s, w, action = match.groups("")
            packed.append(f"{x}{y} {n}{e}{s}{w}{action}\n")
            # Publishing after the fourth distance must not require the next action.
            observation = line.removesuffix(action + "\n")
            separate += ids(observation) + ids(action) + ids("\n")
            observations += 1
        separate += ids(lines[-1])
        mismatches += separate != base.encode(prompt, add_special_tokens=False).ids
        raw.append(prompt)
        compact.append("".join(packed) + lines[-1])
    stats = measure(toks, raw)
    small = lengths(base, compact, verify=True)
    stats.update(
        observations=observations,
        boundary_mismatches=mismatches,
        compact_tokens=int(small.sum()),
        compact_max=int(small.max()),
        compact_p95=int(np.percentile(small, 95, method="higher")),
    )
    return stats


def m5_audit(toks, path):
    rows = list(map(json.loads, path.read_text().splitlines()))
    totals = {}
    mismatch = defaultdict(int)
    for k, tok in toks.items():
        sizes = []
        for r in rows:
            p, a = r["prompt"], r["completion"]
            ids = (
                tok.encode(p, add_special_tokens=False).ids
                + tok.encode(a, add_special_tokens=False).ids
            )
            if k == "current":
                if tok.decode(ids, skip_special_tokens=False) != p + a or min(ids) < 8:
                    raise ValueError("M5 round trip")
                if ids != tok.encode(p + a, add_special_tokens=False).ids:
                    mismatch[r["category"]] += 1
            sizes.append(len(ids))
        totals[k] = {
            "tokens": sum(sizes),
            "over_512": sum(n > 512 for n in sizes),
            "maximum": max(sizes),
        }
    return {
        "rows": len(rows),
        "by_tokenizer": totals,
        "joint_encoding_changes": dict(mismatch),
    }


def tasks(toks, m5):
    from shared.evaluation.context import worlds
    from shared.evaluation.context.runner import render
    from shared.evaluation.math_lua.suite import DEFAULT, load_prompts

    def rows(path):
        return map(json.loads, path.read_text().splitlines())

    base = toks["current"]
    pairs = select_pairs(FUEL / "lua_eval_v1/eval/val_pairs.jsonl", 100)
    lua = [pair[side] for pair in pairs for side in ("a", "b")]
    out = {
        "lua_prompts": measure(toks, [r["prompt"] for r in lua]),
        "lua_answers": measure(toks, [r["answer"] for r in lua]),
        "lua_pairs": measure(toks, [r["prompt"] + r["answer"] for r in lua]),
    }
    for split in ("test_in_range", "test_depth"):
        folder = Path("data/prontoqa/100k_v1/full") / split
        # Same sorted 200 pairs as prepare_icot_data.export_prontoqa_split.
        groups = defaultdict(list)
        for r in rows(folder / "keys.jsonl"):
            groups[r["pair_id"]].append(r["problem_id"])
        keep = {pid for key in sorted(groups)[:200] for pid in groups[key]}
        prompts = [
            r["question"].rstrip() + "\nAnswer:"
            for r in rows(folder / "prompts.jsonl")
            if r["problem_id"] in keep
        ]
        out[split] = measure(toks, prompts)
    _, pilot = load_prompts(DEFAULT, "pilot")
    out["math_lua_pilot"] = measure(toks, [r["prompt"] for r in pilot])
    out["math_lua_pilot"]["over_context_with_cap"] = sum(
        len(base.encode(r["prompt"])) + r["cap"] > 2048 for r in pilot
    )
    cases = rows(Path("data/eval/context_v1/trial/cases.jsonl"))
    prompts = [
        render([("User", worlds.prompt(r))])
        for r in cases
        if r["track"] in worlds.INTERFACES
    ]
    out["tool_first_turn"] = measure(toks, prompts)
    out["m5"] = m5_audit(toks, m5)
    for name in ("maze_rollouts_v3", "maze_rollouts_v3_hard"):
        out[name] = maze(toks, FUEL / name / "train_rollouts.jsonl")
    return out


def compare(toks, domains):
    """Model the cost of encoding the same text at fixed 2048-position packing."""
    from models.mantis_hive.config import MantisHiveModelConfig
    from models.mantis_prime.config import MantisPrimeModelConfig
    from models.mantis_raptor.config import MantisRaptorModelConfig

    # The pilot spends 65/15% at 6/12 cycles. Cooldown averages 9.
    def cost(cfg, before, cooldown):
        f = cfg.training_flops_per_token
        return before * (0.65 * f(2048, 6) + 0.15 * f(2048, 12)) + cooldown * 0.2 * f(
            2048, 9
        )

    result = {}
    base = toks["current"]
    for key, tok in toks.items():
        ratios = {
            d: row["tokens"][key] / row["tokens"]["current"]
            for d, row in domains.items()
        }
        ratios["lua_exec_pairs"] = ratios["lua_exec"]
        early, late = [
            sum(mix[i] * ratios[d] / 100 for d, mix in MIX_PERCENT.items())
            for i in (0, 1)
        ]
        size = tok.get_vocab_size()
        models_by_arch = {}
        for cls in (
            MantisPrimeModelConfig,
            MantisHiveModelConfig,
            MantisRaptorModelConfig,
        ):
            cfg = cls(vocab_size=size)
            models_by_arch[cfg.arch] = {
                "parameters": cfg.expected_param_count(),
                "equal_text_flops_ratio": round(
                    cost(cfg, early, late) / cost(cls(), 1, 1), 6
                ),
            }
        result[key] = {
            "size": size,
            "same_ids": sum(
                base.id_to_token(i) == tok.id_to_token(i) for i in range(8192)
            ),
            "tokenizer_json_sha256": sha(tok.to_str().encode()),
            "early_ratio": round(early, 6),
            "cooldown_ratio": round(late, 6),
            "weighted_token_ratio": round(0.8 * early + 0.2 * late, 6),
            "models": models_by_arch,
        }
    return result


def probes(toks):
    examples = [
        " True",
        " False",
        " (A)",
        " (B)",
        " (C)",
        *"NESW",
        *(" " + d for d in "NESW"),
        "Answer:",
        "User\n",
        "Assistant\n",
        "RUN\n",
        "FINAL\n",
        " ipairs",
        " zumpus",
        "(0,0) 0 1 3 0 E\n",
        "00 0130 E\n",
        "RUN\nSELECT SUM(qty) FROM stock WHERE warehouse=7 AND color='blue'",
        "RUN\nselect SUM(qty) from stock where warehouse=7 and color='blue'",
    ]
    out = {}
    for key, tok in toks.items():
        specials = tok.get_added_tokens_decoder()
        if key != "gecko" and any(
            tok.token_to_id(s) != i for i, s in enumerate(SPECIAL_TOKENS)
        ):
            raise ValueError("Mantis special IDs changed")
        ordinary = set(tok.get_vocab()) - {v.content for v in specials.values()}
        if not set(pre_tokenizers.ByteLevel.alphabet()) <= ordinary:
            raise ValueError("Incomplete byte alphabet")
        if any(len(w) > 1 and re.search("[0-9]", w) for w in ordinary):
            raise ValueError("Found merged digits")
        for text in (
            "00123.456789",
            "n007>n091",
            "π ≤ √𝑥",
            "e\u0301\r\n\t🦗",
            *examples,
        ):
            enc = tok.encode(text, add_special_tokens=False)
            if tok.decode(
                enc.ids, skip_special_tokens=False
            ) != text or not specials.keys().isdisjoint(enc.ids):
                raise ValueError("Lossy probe")
        out[key] = {s: tok.encode(s, add_special_tokens=False).tokens for s in examples}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    projects = Path.home() / "Projects"
    parser.add_argument(
        "--shards", type=Path, default=projects / "hula_shards/shards_8k_kestrel_v3"
    )
    parser.add_argument(
        "--samples",
        type=Path,
        help="Optional staged DOMAIN.sample windows from train_sample",
    )
    parser.add_argument(
        "--gecko",
        type=Path,
        default=projects / "trainingdata/gecko50_tokenizer/tokenizer.json",
    )
    parser.add_argument("--m5", type=Path, default=FUEL / "m5_sft_v1/sft_train.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = (args.shards / "MANIFEST.json").read_bytes()
    spec = json.loads(manifest)
    if (
        sha(manifest) != MANIFEST_SHA256
        or sha(TOKENIZER.read_bytes()) != TOKENIZER_SHA
        or spec["tokenizer_sha256"] != TOKENIZER_SHA
    ):
        raise ValueError("Expected the pinned Mantis v3 shards and tokenizer")
    base = Tokenizer.from_file(str(TOKENIZER))
    fitted, hashes = fit(args.shards, spec, base, args.samples)
    toks = {"current": base, **fitted, "gecko": Tokenizer.from_file(str(args.gecko))}
    checks = probes(toks)
    domains, coverage = validation(args.shards, spec, toks)
    result = {
        "tokenizers_version": tokenizers.__version__,
        "manifest_sha256": MANIFEST_SHA256,
        "current_file_sha256": TOKENIZER_SHA,
        "gecko_file_sha256": sha(args.gecko.read_bytes()),
        "train_sample_sha256": hashes,
        "m5_sha256": sha(args.m5.read_bytes()),
        "comparison": compare(toks, domains),
        "validation": domains,
        "coverage": coverage,
        "tasks": tasks(toks, args.m5),
        "probes": checks,
    }
    with args.output.open("x") as f:
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
