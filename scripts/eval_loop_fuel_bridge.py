"""M0.5 held-out depth sweep for the frozen Loop-Fuel bridge. Evaluation only."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import load_model_from_ckpt
from models.trapdoor24.eval import eval_lua_exec
from models.trapdoor24.icot import eval_loop_fuel_families, eval_prontoqa_icot
from scripts.loop_fuel.overlap import LUA_HASHES, tokenizer
from scripts.loop_fuel.schema import (
    BRIDGE,
    LUA_EVAL,
    MATH,
    PROFILE_PATHS,
    PRONTO,
    ROOT,
    check,
    digest,
)
from scripts.prepare_icot_data import export_prontoqa_split

RUN = ROOT / "runs/trapdoor24/trapdoor24_1B_loop_fuel_bridge5"
DEPTHS = (0, 4, 8, 12, 16, 20, 24, 32)
DEPTH_PAIRS_SHA = "c5666cf77f43906cb82252749423334aec013f9e994806cda93f06e9fff2b90d"


def bridge_inputs(run):
    gate = json.loads((run / "m0_gate.json").read_text())
    checkpoint = run / "ckpt_final_ema.pt"
    val = PROFILE_PATHS[BRIDGE] / "val.jsonl"
    check(digest(checkpoint) == gate["checkpoint_sha256"], "EMA changed since M0")
    check(digest(val) == gate["val_sha256"], "M0 holdout changed")
    with val.open() as stream:
        math = [r for r in map(json.loads, stream) if r["family"] == MATH]
    check(
        len(math) == 200 and sum("a" in r for r in math) == 100,
        "incomplete math holdout",
    )
    return gate, checkpoint, math


def depth_pairs():
    source = PRONTO / "test_depth"
    with TemporaryDirectory() as temp:
        path = Path(temp) / "pairs.jsonl"
        export_prontoqa_split(
            path,
            prompts_jsonl=source / "prompts.jsonl",
            keys_jsonl=source / "keys.jsonl",
        )
        check(
            digest(path) == DEPTH_PAIRS_SHA,
            "test_depth differs from the historical export",
        )
        with path.open() as stream:
            pairs = [json.loads(next(stream)) for _ in range(200)]
    check(Counter(p["hops"] for p in pairs) == {4: 104, 5: 96}, "wrong depth mix")
    return pairs


@torch.inference_mode()
def sweep(run, output, stage2_v2=False):
    check(not output.exists(), f"refusing to overwrite {output}")
    if stage2_v2:
        checkpoint = run.parent / "trapdoor24_1B_stage2_icot_v2/ckpt_final_ema.pt"
        report = {"checkpoint_sha256": digest(checkpoint)}
    else:
        gate, checkpoint, math = bridge_inputs(run)
        report = {key: gate[key] for key in ("checkpoint_sha256", "val_sha256")}
    pairs = depth_pairs()
    d4 = LUA_EVAL / "test_ood.jsonl"
    check(digest(d4) == LUA_HASHES["test_ood"], "D4 source changed")
    device = torch.device("cuda")
    tok = tokenizer()
    model, state = load_model_from_ckpt(checkpoint, device, kernel_backend="custom")
    report.update(
        step=state["step"],
        prontoqa_sha256=DEPTH_PAIRS_SHA,
        lua_sha256=LUA_HASHES["test_ood"],
        pairs_by_hop=dict(Counter(p["hops"] for p in pairs)),
        burrow_sweep={},
    )
    del state
    output.parent.mkdir(parents=True, exist_ok=True)
    for depth in (12, 16) if stage2_v2 else DEPTHS:
        kw = {"device": device, "r_burrow": depth}
        pq = eval_prontoqa_icot(
            model, tok, pairs, max_pairs=200, allow_trace=False, **kw
        )
        lua = eval_lua_exec(model, tok, d4, max_items=240, **kw)
        check(
            pq["n_pairs"] == 200
            and lua["n_items"] == 240
            and len(lua["by_family"]) == 6,
            "incomplete sweep",
        )
        result = {"prontoqa": pq, "lua_d4": lua}
        status = (
            f"Rb={depth}: PrOntoQA {pq['paired_acc']:.1%}, D4 {lua['exact_match']:.2%}"
        )
        if not stage2_v2:
            wm = eval_loop_fuel_families(
                model, tok, {MATH: math}, max_per_family=200, allow_trace=False, **kw
            )[MATH]
            if depth == 12:
                check(
                    wm == gate["families"][MATH], "M0 word math score did not reproduce"
                )
            result[MATH] = wm
            status += f", math {wm['row_acc']:.2%}"
        report["burrow_sweep"][str(depth)] = result
        print(status, flush=True)
        partial = output.with_suffix(".partial")
        partial.write_text(json.dumps(report, indent=2) + "\n")
    partial.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--stage2-v2",
        action="store_true",
        help="Score the prior EMA on the same OOD items at 12 and 16 loops",
    )
    args = parser.parse_args()
    filename = "stage2_v2.json" if args.stage2_v2 else "depth.json"
    sweep(args.run, args.output or args.run / "m05" / filename, args.stage2_v2)
