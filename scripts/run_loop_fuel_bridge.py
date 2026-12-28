#!/usr/bin/env python3
"""Run the audited M0 bridge once, then score the final EMA at Rb=12."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import load_model_from_ckpt
from models.trapdoor24.eval import eval_lua_exec
from models.trapdoor24.icot import (
    LOOP_FUEL_TRACE_MAX_TOKS,
    ReplayMixer,
    Trapdoor24ICoTConfig,
    eval_loop_fuel_families,
    eval_prontoqa_icot,
    run_icot,
)
from scripts.audit_loop_fuel import audit
from scripts.loop_fuel.overlap import tokenizer
from scripts.loop_fuel.schema import (
    BOOL,
    BRIDGE,
    LOGIC,
    LUA_EVAL,
    MATH,
    PILOT_FAMILIES,
    PROFILE_PATHS,
    PRONTO,
    ROOT,
    TOKENIZER,
    check,
    digest,
)
from scripts.prepare_icot_data import export_prontoqa_split

RUN = "trapdoor24_1B_loop_fuel_bridge5"
M06_RUN = "trapdoor24_1B_loop_fuel_bridge5_m06"
M06_MATH_OVERRIDE = {
    MATH: {
        "phase2a_frac": 0.35,
        "phase2b_frac": 0.80,
        "full_trace_prob_2b": 0.25,
        "full_trace_prob_2c_start": 0.20,
        "full_trace_prob_2c_end": 0.10,
    }
}
LIMITS = {
    "prontoqa_dev_paired": 0.90,
    "prontoqa_test_in_range_paired": 0.80,
    "bool_expr_tree_paired": 0.60,
    "word_math_steps": 0.25,
    "lua_exec_id": 0.60,
}


def gate(pronto, families, lua):
    for split in ("dev", "test_in_range"):
        check(pronto[split]["n_pairs"] == 200, f"incomplete {split} evaluation")
    check(lua["n_items"] == 240, "incomplete Lua ID evaluation")
    for family in PILOT_FAMILIES:
        result = families[family]
        check(
            result["n_pairs"] == (200 if family == LOGIC else 100)
            and result["n_rows"] - result["n_pairs"] == 200,
            f"incomplete {family} evaluation",
        )
    scores = {
        "prontoqa_dev_paired": pronto["dev"]["paired_acc"],
        "prontoqa_test_in_range_paired": pronto["test_in_range"]["paired_acc"],
        "bool_expr_tree_paired": families[BOOL]["paired_acc"],
        "word_math_steps": families[MATH]["row_acc"],
        "lua_exec_id": lua["exact_match"],
    }
    passed = {name: scores[name] >= limit for name, limit in LIMITS.items()}
    return {
        "scores": scores,
        "thresholds": LIMITS,
        "passed": passed,
        "go": all(passed.values()),
    }


def score(checkpoint, corpus):
    device = torch.device("cuda")
    model, _ = load_model_from_ckpt(checkpoint, device, kernel_backend="custom")
    tok = tokenizer()
    settings = {"device": device, "r_burrow": 12, "allow_trace": False}
    val = {}
    with (corpus / "val.jsonl").open() as stream:
        for line in stream:
            group = json.loads(line)
            val.setdefault(group["family"], []).append(group)
    families = eval_loop_fuel_families(model, tok, val, max_per_family=200, **settings)
    pronto = {}
    # Reproduce the original sorted-pair slice from the pinned evaluation sources.
    with TemporaryDirectory() as temp:
        for split in ("dev", "test_in_range"):
            path = Path(temp) / f"{split}.jsonl"
            export_prontoqa_split(
                path,
                prompts_jsonl=PRONTO / split / "prompts.jsonl",
                keys_jsonl=PRONTO / split / "keys.jsonl",
                max_pairs=200,
            )
            with path.open() as stream:
                pairs = list(map(json.loads, stream))
            pronto[split] = eval_prontoqa_icot(
                model, tok, pairs, max_pairs=200, **settings
            )
    lua = eval_lua_exec(
        model,
        tok,
        LUA_EVAL / "val_id.jsonl",
        device=device,
        r_burrow=12,
        max_items=240,
    )
    report = {
        **gate(pronto, families, lua),
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": digest(checkpoint),
        "train_sha256": digest(corpus / "train.jsonl"),
        "val_sha256": digest(corpus / "val.jsonl"),
        "r_burrow": 12,
        "families": families,
        "prontoqa": pronto,
        "lua_exec_id": lua,
    }
    (checkpoint.parent / "m0_gate.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


def main():
    projects = Path.home() / "Projects"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROFILE_PATHS[BRIDGE])
    parser.add_argument(
        "--icot-data-dir", type=Path, default=projects / "trainingdata/trapdoor24_icot"
    )
    parser.add_argument(
        "--replay-shards-dir", type=Path, default=projects / "hula_shards/shards_8k"
    )
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs/trapdoor24")
    parser.add_argument(
        "--schedule",
        choices=("m0", "m06_math_trace"),
        default="m0",
        help="Trace schedule: original M0 or M0.6 (keeps complete word-math traces visible longer).",
    )
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Rescore the saved final EMA without training.",
    )
    args = parser.parse_args()
    run_name = M06_RUN if args.schedule == "m06_math_trace" else RUN
    run_dir = args.runs_dir / run_name
    checkpoint = run_dir / "ckpt_final_ema.pt"
    if args.score_only:
        check(checkpoint.is_file(), f"missing {checkpoint}")
    else:
        check(not run_dir.exists(), f"refusing to overwrite {run_dir}")
    check(torch.cuda.is_available(), "M0 requires CUDA")
    print(
        "Replaying bridge train, validation and reserve against pinned inputs...",
        flush=True,
    )
    report = audit(args.root)
    check(
        report["scope"] == BRIDGE
        and report["training_cleared"]
        and report["overlaps"] == 0,
        "bridge not cleared",
    )
    print("M0 audit cleared", report["files"], flush=True)
    if not args.score_only:
        for family, info in report["validation"].items():
            check(
                info["max_target_with_eos"] <= LOOP_FUEL_TRACE_MAX_TOKS[family],
                f"short trace budget for {family}",
            )
        cfg = Trapdoor24ICoTConfig(
            init_from=str(args.runs_dir / "trapdoor24_1B/ckpt_final.pt"),
            tokenizer_path=str(TOKENIZER),
            icot_data_dir=str(args.icot_data_dir),
            loop_fuel_jsonl=str(args.root / "train.jsonl"),
            loop_fuel_val_jsonl=str(args.root / "val.jsonl"),
            lua_exec_val_jsonl=str(LUA_EVAL / "val_id.jsonl"),
            replay_shards_dir=str(args.replay_shards_dir),
            run_name=run_name,
            runs_dir=str(args.runs_dir),
            total_steps=4000,
            eval_every=1000,
            kernels="custom",
            # 240k row slots cover the 220k corpus with 3 fuel batches per replay.
            lf_batch_size=20,
            balance_mode="row",
            kl_coeff=0.0,
            phase2c_anchor_prob=0.10,
            family_drop_overrides=M06_MATH_OVERRIDE if args.schedule == "m06_math_trace" else {},
            save_mid_phase2b_ckpt=(args.schedule == "m06_math_trace"),
        )
        check(
            (args.icot_data_dir / "prontoqa_dev_pairs.jsonl").is_file(),
            "missing PrOntoQA dev pairs",
        )
        mixer = ReplayMixer(
            args.replay_shards_dir,
            cfg.replay_seq_len,
            cfg.replay_batch_size,
            cfg.seed + 13,
        )
        domains = {name for name, *_ in mixer.streams}
        check(
            domains == {"lua_exec_pairs", "lua_exec", "synth", "prose", "code"},
            f"incomplete replay: {domains}",
        )
        del mixer
        run_icot(cfg)
    score(checkpoint, args.root)


if __name__ == "__main__":
    main()
