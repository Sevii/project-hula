"""Kestrel training preflight, physical pool budgets and immutable validation cohorts."""

import hashlib
import itertools
import json
from pathlib import Path

from models.trapdoor24.train import _resolve_val_weights
from shared.data import (
    MultiDomainDataLoader,
    PairedDomainShardStream,
    cumulative_counts,
    resolve_domain_dir,
)

EASY_DOMAINS = ("prontoqa", "lua_exec", "lua_exec_pairs")


def _easy_domains(cfg):
    if getattr(cfg, "data_recipe", getattr(cfg, "recipe", None)) == "nextgen_1b_v1":
        return ("prontoqa", "lua_exec", "lua_exec_pairs", "reading_twins")
    return EASY_DOMAINS


def _expected_manifest_recipe(cfg):
    if getattr(cfg, "data_recipe", getattr(cfg, "recipe", None)) == "nextgen_1b_v1":
        return "nextgen_1b_v1"
    return "kestrel_v3"


def file_sha(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def verify_manifest(cfg, tokenizer=Path("data/lua_sft/tokenizer.json")):
    if cfg.data_mix != "v3_1b":
        return None
    root = Path(cfg.data_dir)
    path = root / "MANIFEST.json"
    manifest = json.loads(path.read_text())
    expected_recipe = _expected_manifest_recipe(cfg)
    tok_path = Path(manifest["tokenizer_path"]) if "tokenizer_path" in manifest and Path(manifest["tokenizer_path"]).is_file() else tokenizer
    if (
        manifest["recipe"] != expected_recipe
        or file_sha(tok_path) != manifest["tokenizer_sha256"]
    ):
        raise ValueError("Wrong v3 dataset or tokenizer")
    easy_domains = _easy_domains(cfg)
    for d in cfg.domain_weights:
        directory = resolve_domain_dir(root, d, cfg.seq_len, prefer_binpack=True)
        required = ["train"]
        if d in easy_domains and cfg.easy_split_end_tokens:
            required.append("train_easy")
        if d != "lua_exec_pairs":
            required.append("val")
        for split in required:
            folder = directory / split
            if (
                not (folder / "manifest.json").exists()
                and not (folder / "paired_manifest.json").exists()
            ):
                raise FileNotFoundError(f"Missing v3 pool {folder}")
            for file in folder.rglob("*"):
                if (
                    file.is_file()
                    and file.relative_to(root).as_posix() not in manifest["sha256"]
                ):
                    raise ValueError(f"Unpinned data file {file}")
    for relative, digest in manifest["sha256"].items():
        if file_sha(root / relative) != digest:
            raise ValueError(f"Changed data file {relative}")
    return file_sha(path)


def training_loader(cfg, role_weights):
    v3 = cfg.data_mix == "v3_1b"
    loader = MultiDomainDataLoader(
        cfg.data_dir,
        cfg.seq_len,
        cfg.micro_batch_size,
        cfg.current_batch_tokens(0) // cfg.seq_len,
        weights=cfg.domain_weights,
        seed=cfg.seed,
        split="train_easy" if cfg.easy_split_end_tokens else "train",
        role_weights=role_weights,
        mask_eos_transitions=cfg.mask_eos_transitions,
        mask_all_eos_transitions=getattr(cfg, "mask_all_eos_transitions", False),
        prefer_binpack=True,
        cumulative=v3,
        single_pass=v3,
    )
    return loader


def budget_plan(cfg, checkpoint=None):
    """Dry-run the actual quota allocator, checking easy and full pools separately."""
    if any(
        n % (cfg.seq_len * cfg.micro_batch_size)
        for n in (cfg.initial_batch_tokens, cfg.batch_tokens)
    ):
        raise ValueError("Batch sizes must be divisible by a microbatch")
    if cfg.data_mix != "v3_1b":
        return {}
    loader = training_loader(cfg, {})
    plan, debt = {}, {}
    seen = 0
    easy = bool(cfg.easy_split_end_tokens)
    easy_domains = _easy_domains(cfg)
    active = {}
    for step in range(1, len(cfg.build_depth_schedule()) + 1):
        if easy and seen >= cfg.easy_split_end_tokens:
            for d in easy_domains:
                if d in loader.streams:
                    loader.switch_domain_split(d, "train")
            easy = False
            active.clear()
        if not active:
            for name, stream in loader.streams.items():
                paired = isinstance(stream, PairedDomainShardStream)
                directory = stream.paired_dir if paired else stream.domain_dir
                key = directory.relative_to(loader.root).as_posix()
                if name in easy_domains and directory.name != (
                    "train_easy" if easy else "train"
                ):
                    raise ValueError(f"Missing required curriculum split for {name}")
                if name not in easy_domains and directory.name != "train":
                    raise ValueError(f"Unexpected training split for {name}")
                active[name] = plan.setdefault(
                    key,
                    {
                        "rows": 0,
                        "capacity_rows": stream.num_blocks * (2 if paired else 1),
                    },
                )
        weights = cfg.domain_weights_at(seen)
        size = cfg.current_batch_tokens(seen)
        counts = cumulative_counts(
            weights, loader.paired_domains, size // cfg.seq_len, debt
        )
        for name, count in counts.items():
            active[name]["rows"] += count
        seen += size
        if checkpoint and step == checkpoint["step"]:
            saved = checkpoint["loader_state"]
            if saved["row_debt"] != debt or saved["rows_used"] != {
                key: info["rows"] for key, info in plan.items()
            }:
                raise ValueError("Checkpoint quotas disagree with scheduled draws")
            for name, info in active.items():
                state = saved["streams"][name]
                paired = name in loader.paired_domains
                width = 2 if paired else 1
                cursor = (info["rows"] % info["capacity_rows"]) // width
                parts = (state["twin_a"], state["twin_b"]) if paired else (state,)
                if any(p["block_cursor"] != cursor for p in parts):
                    raise ValueError(f"Checkpoint cursor mismatch for {name}")
    for key, info in plan.items():
        if info["rows"] > info["capacity_rows"]:
            raise ValueError(
                f"Repetition budget exceeded for {key}: {info['rows']} > {info['capacity_rows']} rows"
            )
    if not cfg.total_tokens <= seen < cfg.total_tokens + cfg.batch_tokens:
        raise ValueError(f"Schedule and batch ramp disagree on token budget: {seen}")
    return plan


def validation_data(cfg, device):
    root = Path(cfg.data_dir)
    v3 = cfg.data_mix == "v3_1b"
    weights = _resolve_val_weights(
        root, {d: w for d, w in cfg.domain_weights.items() if w}, cfg.seq_len
    )
    blocks = {}
    if v3:
        # Preserve the aggregate evaluation mix while separately tracking trace loss.
        if "openfrontier" in cfg.domain_weights:
            weights["openfrontier"] = 0.0
        if set(weights) != set(cfg.domain_weights) - {"lua_exec_pairs"}:
            raise ValueError("Incomplete validation mix")
        blocks = json.loads((root / "MANIFEST.json").read_text())["validation_blocks"]
    batch_size = 4 if v3 else cfg.micro_batch_size
    loader = MultiDomainDataLoader(
        root,
        cfg.seq_len,
        batch_size,
        cfg.batch_tokens // cfg.seq_len,
        weights=weights,
        seed=cfg.seed + 99,
        split="val",
        mask_eos_transitions=cfg.mask_eos_transitions,
        mask_all_eos_transitions=getattr(cfg, "mask_all_eos_transitions", False),
        prefer_binpack=True,
    )
    batches = {}
    for name, stream in loader.streams.items():
        ids = None
        if v3:
            directory = resolve_domain_dir(root, name, cfg.seq_len, prefer_binpack=True)
            n = (
                cfg.val_batches
                * batch_size
                // (2 if isinstance(stream, PairedDomainShardStream) else 1)
            )
            ids = blocks[directory.name][:n]
        batches[name] = loader.domain_val_batches_masked(
            name, cfg.val_batches, batch_size, device=device, block_ids=ids
        )
    return weights, loader, batches


def validation_kind(cfg, step, last_step, previous, current):
    if step == last_step:
        return "full"
    if cfg.val_every is not None or cfg.data_mix != "v3_1b":
        interval = cfg.val_every if cfg.val_every is not None else 500
        return "full" if interval > 0 and step % interval == 0 else None
    # Evaluate the final weights before each curriculum transition. Scale milestones for pilots.
    total = cfg.total_tokens
    full = {
        cfg.warmup_tokens,
        cfg.growth_tokens,
        cfg.stable_end_tokens,
        cfg.easy_split_end_tokens,
        cfg.batch_ramp_tokens,
        total,
    }
    # On a 100M pilot the transitions alone give six full measurements.
    full.update(range(100_000_000, total, 100_000_000))
    milestones = sorted(t for t in full if 0 < t <= total)
    if any(previous < t <= current for t in milestones):
        return "full"
    if previous < cfg.growth_tokens + round(total / 100) <= current:
        return "growth"
    if any(
        previous < (a + b) // 2 <= current for a, b in itertools.pairwise(milestones)
    ):
        return "quick"
    return None
