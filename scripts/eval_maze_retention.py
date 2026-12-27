"""Evaluate Tiny MazeEval (20 boards + 16 recovery + compass shortcut + 12 demo pairs)
AND Stage 2 `lua_exec` ID/OOD retention on one or more Mantis / Trapdoor24 checkpoints.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

from models import load_model_from_ckpt
from models.mantis_turbo.eval import eval_lua_exec as eval_lua_exec_mantis
from scripts.eval_maze_mantis_baseline import _eval_demo_pairs, _fit_compass_shortcut
from shared.benchmarks import resolve_depth_kwargs
from shared.evaluation.maze import (
    play,
    recovery,
    recovery_metrics,
    suite,
    summarize,
)
from shared.evaluation.maze.runner import model_policy
from shared.model_api import MANTIS_ARCHES


@torch.inference_mode()
def evaluate_checkpoint(
    label: str,
    ckpt: Path,
    tokenizer: Tokenizer,
    *,
    device: torch.device,
    kernels: str,
    eval_depth: int,
    demo_pairs: Path | None,
    lua_id: Path | None,
    lua_ood: Path | None,
    max_lua_items: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model, state = load_model_from_ckpt(
        ckpt, device, kernel_backend=kernels if device.type == "cuda" else "torch"
    )
    settings = resolve_depth_kwargs(model, eval_depth)
    mazes = suite()

    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        base_policy = model_policy(model, tokenizer, device, settings=settings)
        rec_four: list[tuple[tuple[str, ...], str]] = []
        rec_legal: list[tuple[tuple[str, ...], str]] = []
        rec_recovery: list[tuple[tuple[str, ...], str]] = []

        def _rec(bucket):
            def _pol(goal, history, choices):
                act = base_policy(goal, history, choices)
                bucket.append((tuple(choices), act))
                return act
            return _pol

        rows_four = [play(m, _rec(rec_four), legal_only=False) for m in mazes]
        rows_legal = [play(m, _rec(rec_legal), legal_only=True) for m in mazes]
        probes = [recovery(m, _rec(rec_recovery)) for m in mazes if m.size > 2]

        four_sum = summarize(rows_four)
        four_sum["actions"] = dict(Counter(h["action"] for r in rows_four for h in r["history"]))
        legal_sum = summarize(rows_legal)
        legal_sum["actions"] = dict(Counter(h["action"] for r in rows_legal for h in r["history"]))
        rec_sum = recovery_metrics(probes)
        shortcut = {
            "all_decisions": _fit_compass_shortcut(rec_four + rec_legal + rec_recovery),
            "four_only": _fit_compass_shortcut(rec_four),
            "legal_only": _fit_compass_shortcut(rec_legal),
            "recovery_only": _fit_compass_shortcut(rec_recovery),
        }
        demo_res = (
            _eval_demo_pairs(model, tokenizer, demo_pairs, device, settings)
            if (demo_pairs and demo_pairs.is_file())
            else None
        )

    lua_res: dict[str, Any] = {}
    if getattr(model, "ARCH", "") in MANTIS_ARCHES:
        if lua_id and lua_id.is_file():
            lua_res["val_id"] = eval_lua_exec_mantis(
                model, tokenizer, lua_id, cycles=eval_depth, max_items=max_lua_items, device=device
            )
        if lua_ood and lua_ood.is_file():
            lua_res["test_ood"] = eval_lua_exec_mantis(
                model, tokenizer, lua_ood, cycles=eval_depth, max_items=max_lua_items, device=device
            )

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "label": label,
        "ckpt": str(ckpt),
        "step": state.get("step", 0),
        "arch": getattr(model, "ARCH", "unknown"),
        "eval_depth": eval_depth,
        "inference": settings,
        "four": four_sum,
        "legal": legal_sum,
        "recovery": rec_sum,
        "compass_shortcut": shortcut,
        "demo_pairs": demo_res,
        "lua_exec": lua_res,
        "elapsed_s": elapsed,
    }
    id_acc = lua_res.get("val_id", {}).get("exact_match")
    ood_acc = lua_res.get("test_ood", {}).get("exact_match")
    print(
        f"[{label}] C={eval_depth} | four={four_sum['overall']['solved']}/20 (wall={four_sum['overall']['wall_rate']:.2f}) "
        f"| legal={legal_sum['overall']['solved']}/20 | rec={rec_sum['correct']}/16 (both={rec_sum['both_correct']}/8) "
        f"| shortcut={shortcut['all_decisions']['best_order']} ({shortcut['all_decisions']['match_rate']:.3f}) "
        + (f"| demo4={demo_res['four_way_correct']}/24 both4={demo_res['both_correct_four_way']}/12 " if demo_res else "")
        + (f"| lua_id={100*id_acc:.2f}% " if id_acc is not None else "")
        + (f"| lua_ood={100*ood_acc:.2f}% " if ood_acc is not None else "")
        + f"({elapsed}s)",
        flush=True,
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--entry",
        action="append",
        required=True,
        help="LABEL=CKPT_PATH pair (repeatable)",
    )
    parser.add_argument("--tokenizer", type=Path, default=Path("data/lua_sft/tokenizer.json"))
    parser.add_argument("--demo-pairs", type=Path, default=Path("runs/maze_loop_fuel_demo/pairs.jsonl"))
    parser.add_argument("--lua-id", type=Path, default=Path("data/loop_fuel/lua_eval_v1/eval/val_id.jsonl"))
    parser.add_argument("--lua-ood", type=Path, default=Path("data/loop_fuel/lua_eval_v1/eval/test_ood.jsonl"))
    parser.add_argument("--max-lua-items", type=int, default=200)
    parser.add_argument("--eval-depth", type=int, default=9)
    parser.add_argument("--kernels", choices=("torch", "custom"), default="custom")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = Tokenizer.from_file(str(args.tokenizer))

    results: dict[str, Any] = {"eval_depth": args.eval_depth, "kernels": args.kernels, "entries": {}}
    for spec in args.entry:
        label, path_str = spec.split("=", 1)
        results["entries"][label] = evaluate_checkpoint(
            label,
            Path(path_str),
            tokenizer,
            device=device,
            kernels=args.kernels,
            eval_depth=args.eval_depth,
            demo_pairs=args.demo_pairs,
            lua_id=args.lua_id,
            lua_ood=args.lua_ood,
            max_lua_items=args.max_lua_items,
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(f"Saved -> {args.out_json}")


if __name__ == "__main__":
    main()
