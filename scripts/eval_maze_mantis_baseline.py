"""Experiment 1: Zero-Shot Tiny MazeEval, Fixed Compass-Shortcut Check, and 12 A/B Demo Pairs Sweep.

Runs across arbitrary cycle depths (default: 0,6,9,12,15) on a Mantis-Turbo / Trapdoor24 checkpoint:
  1. Frozen Tiny MazeEval (20 four-way + 20 open-passages-only + 16 recovery probes)
  2. Exact 24-permutation fixed compass-order shortcut test (reproduces docs/guides/maze_eval.md)
  3. 12 illustrative counterfactual A/B demo pairs (runs/maze_loop_fuel_demo/pairs.jsonl)
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from models import load_model_from_ckpt
from shared.benchmarks import resolve_depth_kwargs
from shared.evaluation.maze import (
    DIRECTIONS,
    baselines,
    play,
    recovery,
    recovery_metrics,
    suite,
    summarize,
)
from shared.evaluation.maze.runner import model_policy
from shared.model_api import final_hidden


def _fit_compass_shortcut(decisions: list[tuple[tuple[str, ...], str]]) -> dict[str, Any]:
    """Check whether any fixed priority ordering over (N, E, S, W) reproduces all model decisions."""
    best_order: tuple[str, ...] | None = None
    best_hits = -1
    total = len(decisions)
    for perm in itertools.permutations(DIRECTIONS):
        hits = 0
        for choices, chosen in decisions:
            for d in perm:
                if d in choices:
                    if d == chosen:
                        hits += 1
                    break
        if hits > best_hits:
            best_hits = hits
            best_order = perm
    return {
        "best_order": "".join(best_order) if best_order else "",
        "matched": best_hits,
        "total": total,
        "match_rate": best_hits / max(1, total),
        "exact_shortcut": (total > 0 and best_hits == total),
    }


@torch.inference_mode()
def _eval_demo_pairs(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    pairs_path: Path,
    device: torch.device,
    settings: dict[str, Any],
) -> dict[str, Any]:
    tokenizer.no_padding()
    tokenizer.no_truncation()
    token_ids = {d: tokenizer.encode(d, add_special_tokens=False).ids[0] for d in DIRECTIONS}
    rows = [json.loads(line) for line in pairs_path.read_text().splitlines() if line.strip()]

    four_hits = 0
    two_hits = 0
    both_four = 0
    both_two = 0
    details = []

    for pair in rows:
        side_choices = (pair["a"]["answer"], pair["b"]["answer"])
        ok4 = []
        ok2 = []
        preds = {}
        for side_key in ("a", "b"):
            item = pair[side_key]
            ids = tokenizer.encode(item["prompt"], add_special_tokens=False).ids
            hidden, _ = final_hidden(model, torch.tensor([ids], device=device), **settings)
            logits = F.linear(hidden[0, -1], model.tok_emb.weight)
            scores4 = {d: float(logits[token_ids[d]].item()) for d in DIRECTIONS}
            pred4 = max(DIRECTIONS, key=lambda d: scores4[d])
            pred2 = max(side_choices, key=lambda d: scores4[d])
            gold = item["answer"]
            c4 = int(pred4 == gold)
            c2 = int(pred2 == gold)
            four_hits += c4
            two_hits += c2
            ok4.append(c4)
            ok2.append(c2)
            preds[side_key] = {"gold": gold, "pred4": pred4, "pred2": pred2}
        both_four += int(all(ok4))
        both_two += int(all(ok2))
        details.append({"pair_id": pair["pair_id"], "depth": pair["depth"], **preds})

    n_pairs = len(rows)
    return {
        "n_pairs": n_pairs,
        "n_items": 2 * n_pairs,
        "four_way_correct": four_hits,
        "two_branch_correct": two_hits,
        "both_correct_four_way": both_four,
        "both_correct_two_branch": both_two,
        "details": details,
    }


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--demo-pairs", type=Path, default=Path("runs/maze_loop_fuel_demo/pairs.jsonl"))
    parser.add_argument("--cycle-sweep", type=str, default="0,6,9,12,15")
    parser.add_argument("--kernels", choices=("torch", "custom"), default="custom")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    model, state = load_model_from_ckpt(
        args.ckpt, device, kernel_backend=args.kernels if device.type == "cuda" else "torch"
    )
    mazes = suite()
    depths = [int(x) for x in args.cycle_sweep.split(",") if x.strip()]

    report: dict[str, Any] = {
        "ckpt": str(args.ckpt),
        "step": state.get("step", 0),
        "tokens_seen": state.get("tokens_seen"),
        "arch": getattr(model, "ARCH", "unknown"),
        "mode": getattr(model.cfg, "mode", getattr(model, "ARCH", "unknown")),
        "kernels": args.kernels,
        "baselines": baselines(mazes),
        "cycle_sweep": {},
    }

    use_bf16 = device.type == "cuda"
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
        for d in depths:
            settings = resolve_depth_kwargs(model, d)
            base_policy = model_policy(model, tokenizer, device, settings=settings)

            # Wrap policy to record every (available_choices, chosen_action) for compass-shortcut analysis
            rec_four: list[tuple[tuple[str, ...], str]] = []
            rec_legal: list[tuple[tuple[str, ...], str]] = []
            rec_recovery: list[tuple[tuple[str, ...], str]] = []

            def _make_recorder(bucket: list[tuple[tuple[str, ...], str]]):
                def _pol(goal, history, choices):
                    act = base_policy(goal, history, choices)
                    bucket.append((tuple(choices), act))
                    return act
                return _pol

            rows_four = [play(m, _make_recorder(rec_four), legal_only=False) for m in mazes]
            rows_legal = [play(m, _make_recorder(rec_legal), legal_only=True) for m in mazes]
            probes = [recovery(m, _make_recorder(rec_recovery)) for m in mazes if m.size > 2]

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

            demo_res = None
            if args.demo_pairs and args.demo_pairs.is_file():
                demo_res = _eval_demo_pairs(model, tokenizer, args.demo_pairs, device, settings)

            slot = {
                "inference": settings,
                "four": four_sum,
                "legal": legal_sum,
                "recovery": rec_sum,
                "compass_shortcut": shortcut,
                "demo_pairs": demo_res,
            }
            report["cycle_sweep"][str(d)] = slot
            print(
                f"C={d:2d} | four={four_sum['overall']['solved']}/20 (wall={four_sum['overall']['wall_rate']:.2f}) "
                f"| legal={legal_sum['overall']['solved']}/20 "
                f"| rec={rec_sum['correct']}/16 (both={rec_sum['both_correct']}/8) "
                f"| shortcut={shortcut['all_decisions']['best_order']} ({shortcut['all_decisions']['matched']}/{shortcut['all_decisions']['total']}) "
                + (
                    f"| demo4={demo_res['four_way_correct']}/24 demo2={demo_res['two_branch_correct']}/24 both2={demo_res['both_correct_two_branch']}/12"
                    if demo_res
                    else ""
                ),
                flush=True,
            )

    report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Saved -> {args.out_json} ({report['elapsed_s']}s)")


if __name__ == "__main__":
    main()
