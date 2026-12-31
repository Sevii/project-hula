"""Replay the nine-cycle Path A validation probes and test the same rule grader on unseen wording."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from tokenizers import Tokenizer

from maze_loop_fuel import TOKENIZER_SHA
from models import load_model_from_ckpt
from models.trapdoor24.icot import eval_loop_fuel_families, eval_prontoqa_icot
from scripts.loop_fuel.schema import MATH
from shared.evaluation.manifest import digest, records
from shared.evaluation.runner import check_tokenizer
from shared.model_api import MANTIS_ARCHES


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--pairs",
        type=Path,
        default=Path.home() / "Projects/trainingdata/trapdoor24_icot",
    )
    parser.add_argument(
        "--release", type=Path, default=Path("data/loop_fuel/release_v1")
    )
    parser.add_argument(
        "--tokenizer", type=Path, default=Path("data/lua_sft/tokenizer.json")
    )
    parser.add_argument("--cycles", type=int, default=9)
    args = parser.parse_args()
    if digest(args.tokenizer) != TOKENIZER_SHA:
        parser.error("Expected the audited Mantis tokenizer")
    tok = Tokenizer.from_file(str(args.tokenizer))
    tok.no_padding()
    tok.no_truncation()
    val = args.release / "val.jsonl"
    audit = json.loads((args.release / "audit.json").read_text())
    if digest(val) != audit["files"]["val.jsonl"]["sha256"]:
        parser.error("Loop Fuel validation data differs from the audited release")
    families = defaultdict(list)
    for row in records(val):
        families[row["family"]].append(row)
    if set(families) != set(audit["validation"]) or any(
        len(rows) < 40 for rows in families.values()
    ):
        parser.error("Incomplete Loop Fuel sample")
    sizes = {"dev": 100, "test_in_range": 200, "test_depth": 200}
    paths = {split: args.pairs / f"prontoqa_{split}_pairs.jsonl" for split in sizes}
    pairs = {
        split: list(records(path))[: sizes[split]] for split, path in paths.items()
    }
    if any(len(pairs[k]) != n for k, n in sizes.items()):
        parser.error("Incomplete PrOntoQA split")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kernels = "custom" if device.type == "cuda" else "torch"
    report = {
        "inputs": {f.name: digest(f) for f in [val, *paths.values()]},
        "cycles": int(args.cycles),
        "tokenizer": TOKENIZER_SHA,
        "kernels": kernels,
        "groups_per_family": 40,
        "models": [],
    }
    kwargs = {"r_burrow": int(args.cycles), "device": device}
    for ckpt in args.checkpoints:
        model, state = load_model_from_ckpt(ckpt, device, kernel_backend=kernels)
        check_tokenizer(model.cfg, state, TOKENIZER_SHA, tok)
        # The iCoT grader handles Hive's three-cycle prefix before the nine-cycle answer.
        if model.ARCH not in MANTIS_ARCHES:
            raise ValueError(
                f"Unsupported architecture for the iCoT grader: {model.ARCH}"
            )
        result = {
            "arch": model.ARCH,
            "step": state["step"],
            "ckpt": str(ckpt),
            "checkpoint_hash": digest(ckpt),
        }
        del state
        result["prontoqa"] = {
            name: eval_prontoqa_icot(
                model, tok, rows, max_pairs=len(rows), allow_trace=False, **kwargs
            )
            for name, rows in pairs.items()
        }
        print(
            ckpt,
            {k: x["paired_acc"] for k, x in result["prontoqa"].items()},
            flush=True,
        )
        result["direct"] = eval_loop_fuel_families(
            model, tok, families, max_per_family=40, allow_trace=False, **kwargs
        )
        result["compact_math"] = eval_loop_fuel_families(
            model,
            tok,
            {MATH: families[MATH]},
            max_per_family=40,
            allow_trace=True,
            **kwargs,
        )[MATH]
        report["models"].append(result)
        del model
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.out)


if __name__ == "__main__":
    main()
