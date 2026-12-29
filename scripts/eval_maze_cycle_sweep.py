"""Sweep Mantis cycle depths (C=6,9,12,15) and causal ablations on Tiny MazeEval (20) & fresh() (36),
dumping exact step-by-step trajectories for every failing episode."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from maze_loop_fuel.evaluate import fresh, wilson
from models import load_model_from_ckpt
from shared.evaluation.maze import (
    DIRECTIONS,
    metrics,
    play,
    recovery,
    recovery_metrics,
    suite,
    summarize,
)
from shared.evaluation.maze.runner import prompt
from shared.model_api import causal_interventions, final_hidden, hidden_eval_kwargs


def make_policy(
    model,
    tokenizer,
    device,
    *,
    cycles: int,
    gear: str = "compare",
    collapse_lanes: bool = False,
    torus_mode: str | None = None,
    stack_mode: str | None = None,
    phase_mode: str | None = None,
    op_mode: str | None = None,
    skeptic_mode: str | None = None,
    canvas_mode: str | None = None,
    decode_mode: str | None = None,
    piston_mode: str | None = None,
    smc_mode: str | None = None,
    grad_mode: str | None = None,
    **extra_kwargs: Any,
):
    tokenizer.no_padding()
    tokenizer.no_truncation()
    token_ids = {d: tokenizer.encode(d, add_special_tokens=False).ids[0] for d in DIRECTIONS}
    fwd_kwargs = hidden_eval_kwargs(
        model,
        cycles=cycles,
        gear=gear,
        collapse_lanes=collapse_lanes,
        torus_mode=torus_mode,
        stack_mode=stack_mode,
        phase_mode=phase_mode,
        op_mode=op_mode,
        skeptic_mode=skeptic_mode,
        canvas_mode=canvas_mode,
        decode_mode=decode_mode,
        piston_mode=piston_mode,
        smc_mode=smc_mode,
        grad_mode=grad_mode,
        intra_doc_mask=False,
    )
    fwd_kwargs.update(extra_kwargs)

    def choose(goal, history, choices):
        text = prompt(goal, history)
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        x = torch.tensor([ids], device=device)
        h, _ = final_hidden(model, x, **fwd_kwargs)
        logits = F.linear(h[0, -1], model.tok_emb.weight)
        scores = logits[[token_ids[d] for d in choices]]
        return choices[int(scores.argmax().item())]

    return choose


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, default=Path("data/lua_sft/tokenizer.json"))
    p.add_argument("--cycles", nargs="+", type=int, default=[6, 9, 12, 15])
    p.add_argument("--fresh-n", type=int, default=36)
    p.add_argument("--kernels", choices=("torch", "custom"), default="custom")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()

    t0 = time.perf_counter()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(args.tokenizer))
    model, state = load_model_from_ckpt(
        args.ckpt, device, kernel_backend=args.kernels if device.type == "cuda" else "torch"
    )
    tiny_boards = suite()
    fresh_boards = fresh(args.pilot, args.fresh_n)

    c_causal, interventions = causal_interventions(model)
    causal_key = f"episode_causal_c{c_causal}"
    report: dict[str, Any] = {
        "ckpt": str(args.ckpt),
        "arch": getattr(model, "ARCH", "unknown"),
        "step": state.get("step", 0),
        "cycles": args.cycles,
        "sweep": {},
        "causal_cycles": c_causal,
        "episode_causal": {},
        causal_key: {},
    }

    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for c in args.cycles:
            pol = make_policy(model, tok, device, cycles=c)
            tiny_four = [play(m, pol, legal_only=False) for m in tiny_boards]
            tiny_legal = [play(m, pol, legal_only=True) for m in tiny_boards]
            tiny_rec = [recovery(m, pol) for m in tiny_boards if m.size > 2]
            fresh_runs = [play(m, pol, legal_only=False) for m in fresh_boards]

            tf_sum = summarize(tiny_four)
            tl_sum = summarize(tiny_legal)
            tr_sum = recovery_metrics(tiny_rec)
            fr_sum = metrics(fresh_runs)
            del fr_sum["pairs"], fr_sum["pairs_solved"]
            fr_sum["solve_95"] = wilson(fr_sum["solved"], len(fresh_runs))

            tiny_fails = [r for r in tiny_four if r["stop"] != "goal"]
            fresh_fails = [r for r in fresh_runs if r["stop"] != "goal"]

            report["sweep"][str(c)] = {
                "tiny_four": tf_sum,
                "tiny_legal": tl_sum,
                "tiny_recovery": tr_sum,
                "fresh": fr_sum,
                "tiny_four_failures": tiny_fails,
                "fresh_failures": fresh_fails,
            }
            print(
                f"C={c:2d} | tiny_four={tf_sum['overall']['solved']}/20 (wall={tf_sum['overall']['wall_rate']:.3f}, pairs={tf_sum['overall']['pairs_solved']}/8) "
                f"| tiny_legal={tl_sum['overall']['solved']}/20 "
                f"| rec={tr_sum['correct']}/16 (both={tr_sum['both_correct']}/8) "
                f"| fresh={fr_sum['solved']}/{args.fresh_n} (wall={fr_sum['wall_rate']:.3f}, eff={fr_sum['mean_efficiency']})",
                flush=True,
            )

        # Quick episode-level causal check using architecture-native interventions
        for label, kw in interventions:
            pol = make_policy(model, tok, device, cycles=c_causal, **kw)
            tf = summarize([play(m, pol, legal_only=False) for m in tiny_boards])["overall"]
            fr_runs = [play(m, pol, legal_only=False) for m in fresh_boards]
            fr = metrics(fr_runs)
            del fr["pairs"], fr["pairs_solved"]
            entry = {"tiny_four": tf, "fresh": fr}
            report["episode_causal"][label] = entry
            report[causal_key][label] = entry
            print(
                f"[CAUSAL C={c_causal} {label:19s}] tiny_four={tf['solved']}/20 (wall={tf['wall_rate']:.3f}) "
                f"| fresh={fr['solved']}/{args.fresh_n} (wall={fr['wall_rate']:.3f})",
                flush=True,
            )

    report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Saved -> {args.out_json} ({report['elapsed_s']}s)")


if __name__ == "__main__":
    main()
