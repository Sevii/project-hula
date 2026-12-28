"""Unified `hula-bench` CLI bundling Hula's original evaluation suites and new comparison benchmarks.

Usage:
  uv run hula-bench list
  uv run hula-bench core --suite quick --ckpt <ckpt>
  uv run hula-bench math-lua run --ckpt <ckpt> --tokenizer <tok> --split pilot --lua wasm
  uv run hula-bench math500 prepare
  uv run hula-bench math500 run --ckpt <ckpt> --tokenizer <tok> --split pilot --samples 8
  uv run --with lm-eval hula-bench lm-eval --ckpt <ckpt> --tokenizer <tok>
  uv run --with transformers --with accelerate hula-bench hf-baseline --model plasmova/Superintelligence-1 --suite math-lua
  uv run hula-bench compare --name mantis_1B --lm-eval <json> --math-lua <dir> --math500 <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from shared.benchmarks import BENCHMARK_CATALOG


def _forward_sys_argv(target_main, prog: str, rest: list[str]) -> int:
    prev = sys.argv
    sys.argv = [prog, *rest]
    try:
        rc = target_main()
        return 0 if rc is None else int(rc)
    finally:
        sys.argv = prev


def _cmd_list(rest: list[str]) -> int:
    p = argparse.ArgumentParser(prog="hula-bench list", description="List all bundled Project Hula benchmarks")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(rest)
    if args.json:
        print(json.dumps(BENCHMARK_CATALOG, indent=2))
        return 0
    print("=== Project Hula Benchmark Suites (`hula-bench`) ===")
    for item in BENCHMARK_CATALOG:
        print(f"  {item['name']:14s} [{item['category']}]")
        print(f"     {item['description']}")
        print(f"     e.g. {item['command']}")
    return 0


def _cmd_lm_eval(rest: list[str]) -> int:
    from shared.benchmarks.lm_eval_adapter import DEFAULT_SI1_TASKS, run_lm_eval

    p = argparse.ArgumentParser(prog="hula-bench lm-eval", description="Run 0-shot lm-evaluation-harness on a Hula checkpoint")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--tasks", default=",".join(DEFAULT_SI1_TASKS), help="Comma-separated lm-eval tasks")
    p.add_argument("--num-fewshot", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--depth", type=int, default=None, help="Override recurrence depth (cycles / r_burrow / n_passes)")
    p.add_argument("--kernels", choices=("torch", "custom"), default="custom")
    p.add_argument("--device", default=None)
    p.add_argument("--limit", type=int, default=None, help="Optional per-task item limit for fast smoke checks")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args(rest)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    run_lm_eval(
        ckpt=args.ckpt,
        tokenizer=args.tokenizer,
        tasks=tasks,
        num_fewshot=args.num_fewshot,
        batch_size=args.batch_size,
        depth=args.depth,
        kernels=args.kernels,
        device_str=args.device,
        limit=args.limit,
        output_dir=args.output,
        seed=args.seed,
    )
    return 0


def _cmd_math500(rest: list[str]) -> int:
    from shared.benchmarks.math500 import (
        DEFAULT_MATH500_BUNDLE,
        MATH500_SPLITS,
        prepare_math500_bundle,
        run_math500,
    )

    p = argparse.ArgumentParser(prog="hula-bench math500", description="Prepare or run the frozen MATH-500 benchmark")
    sub = p.add_subparsers(dest="action", required=True)

    prep = sub.add_parser("prepare", help="Download and freeze HuggingFaceH4/MATH-500 test split")
    prep.add_argument("--bundle", type=Path, default=DEFAULT_MATH500_BUNDLE)
    prep.add_argument("--revision", default=None)

    run_p = sub.add_parser("run", help="Evaluate a native Hula checkpoint on MATH-500")
    run_p.add_argument("--ckpt", type=Path, required=True)
    run_p.add_argument("--tokenizer", type=Path, required=True)
    run_p.add_argument("--bundle", type=Path, default=DEFAULT_MATH500_BUNDLE)
    run_p.add_argument("--split", choices=MATH500_SPLITS, default="pilot")
    run_p.add_argument("--samples", type=int, default=1, help="Number of rollouts (pass 8 for maj@4/maj@8/pass@8)")
    run_p.add_argument("--temperature", type=float, default=0.6)
    run_p.add_argument("--top-p", type=float, default=0.95)
    run_p.add_argument("--seed", type=int, default=1729)
    run_p.add_argument("--cap", type=int, default=512)
    run_p.add_argument("--depth", type=int, default=None)
    run_p.add_argument("--kernels", choices=("torch", "custom"), default="custom")
    run_p.add_argument("--chat", action="store_true")
    run_p.add_argument("--no-strip-think", action="store_true")
    run_p.add_argument("--device", default=None)
    run_p.add_argument("--output", type=Path, default=None)

    args = p.parse_args(rest)
    if args.action == "prepare":
        prepare_math500_bundle(args.bundle, revision=args.revision)
        return 0
    run_math500(
        ckpt=args.ckpt,
        tokenizer=args.tokenizer,
        bundle_dir=args.bundle,
        split=args.split,
        samples=args.samples,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        cap=args.cap,
        depth=args.depth,
        kernels=args.kernels,
        chat=args.chat,
        strip_thinking=not args.no_strip_think,
        device_str=args.device,
        output_dir=args.output,
    )
    return 0


def _cmd_hf_baseline(rest: list[str]) -> int:
    from shared.benchmarks.hf_runner import run_hf_math_lua, run_hf_prontoqa
    from shared.evaluation.math_lua.lua import WASM
    from shared.evaluation.math_lua.suite import DEFAULT as MATH_LUA_DEFAULT, SPLITS

    p = argparse.ArgumentParser(
        prog="hula-bench hf-baseline",
        description="Evaluate a Hugging Face baseline (e.g. plasmova/Superintelligence-1) on Hula suites",
    )
    p.add_argument("--model", default="plasmova/Superintelligence-1")
    p.add_argument("--suite", choices=("math-lua", "prontoqa"), default="math-lua")
    p.add_argument("--split", choices=SPLITS, default="pilot")
    p.add_argument("--effort", choices=("none", "low", "medium", "high"), default="none")
    p.add_argument("--no-chat", action="store_true")
    p.add_argument("--bundle", type=Path, default=MATH_LUA_DEFAULT)
    p.add_argument("--pairs-jsonl", type=Path, default=Path("data/prontoqa/100k_v1/full/eval_pairs.jsonl"))
    p.add_argument("--lua", choices=("wasm", "none"), default="wasm")
    p.add_argument("--wasm", type=Path, default=WASM)
    p.add_argument("--max-items", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args(rest)

    if args.suite == "math-lua":
        run_hf_math_lua(
            model_id=args.model,
            bundle_dir=args.bundle,
            split=args.split,
            effort=args.effort,
            use_chat=not args.no_chat,
            lua_backend=args.lua,
            wasm_path=args.wasm,
            max_items=args.max_items,
            device_str=args.device,
            output_dir=args.output,
        )
    else:
        run_hf_prontoqa(
            model_id=args.model,
            pairs_jsonl=args.pairs_jsonl,
            effort=args.effort,
            use_chat=not args.no_chat,
            max_pairs=args.max_items or 200,
            device_str=args.device,
            output_dir=args.output,
        )
    return 0


def _cmd_compare(rest: list[str]) -> int:
    from shared.benchmarks.compare import (
        DEFAULT_SI1_BASELINE,
        extract_hula_row,
        extract_si1_row,
        render_comparison_markdown,
    )

    p = argparse.ArgumentParser(prog="hula-bench compare", description="Compare Hula benchmark results vs. Superintelligence-1")
    p.add_argument("--name", required=True, help="Display label for the Hula checkpoint")
    p.add_argument("--stage", default="base", help="Training stage label (e.g. base, sft, rl)")
    p.add_argument("--params-m", type=float, default=None)
    p.add_argument("--pretrain-tok-b", type=float, default=1.0)
    p.add_argument("--lm-eval", type=Path, default=None, help="Path to lm_eval_si1 summary.json or directory")
    p.add_argument("--math-lua", type=Path, default=None, help="Path to math_lua_v1 summary.json or directory")
    p.add_argument("--humaneval-lua", type=Path, default=None, help="Optional separate HumanEval-Lua summary.json or directory")
    p.add_argument("--math500", type=Path, default=None, help="Path to math500_v1 summary.json or directory")
    p.add_argument("--prontoqa", type=Path, default=None, help="Path to PrOntoQA eval summary.json")
    p.add_argument("--si1-baseline", type=Path, default=DEFAULT_SI1_BASELINE)
    p.add_argument("--si1-math-lua", type=Path, default=None, help="Optional Superintelligence-1 Track B math_lua summary.json")
    p.add_argument("--si1-prontoqa", type=Path, default=None, help="Optional Superintelligence-1 Track B PrOntoQA summary.json")
    p.add_argument("--json", action="store_true")
    p.add_argument("--out", type=Path, default=None, help="Optional output file path (.md or .json)")
    args = p.parse_args(rest)

    si1 = extract_si1_row(
        args.si1_baseline,
        hf_math_lua_path=args.si1_math_lua,
        hf_prontoqa_path=args.si1_prontoqa,
    )
    cand = extract_hula_row(
        name=args.name,
        stage=args.stage,
        params_m=args.params_m,
        pretrain_tok_b=args.pretrain_tok_b,
        lm_eval_path=args.lm_eval,
        math_lua_path=args.math_lua,
        humaneval_lua_path=args.humaneval_lua,
        math500_path=args.math500,
        prontoqa_path=args.prontoqa,
    )

    if args.json:
        text = json.dumps({"baseline": si1, "candidates": [cand]}, indent=2) + "\n"
    else:
        text = render_comparison_markdown(si1, [cand])

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"Wrote comparison report -> {args.out}")
    else:
        print(text, end="")
    return 0


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw or raw[0] in ("-h", "--help"):
        print(__doc__.strip())
        print("\nSubcommands: list | context | core | math-lua | math500 | lm-eval | instructions | maze | hf-baseline | compare")
        return 0

    subcmd, rest = raw[0], raw[1:]
    if subcmd == "list":
        return _cmd_list(rest)
    if subcmd == "context":
        from shared.evaluation.context.cli import main as context_main

        return context_main(rest)
    if subcmd == "core":
        from models.loop30.eval import main as core_main

        return _forward_sys_argv(core_main, "hula-bench core", rest)
    if subcmd == "math-lua":
        from shared.evaluation.math_lua.__main__ import main as ml_main

        ml_main(rest)
        return 0
    if subcmd == "instructions":
        from shared.evaluation.instructions import main as inst_main

        return int(inst_main(rest))
    if subcmd == "maze":
        from shared.evaluation.maze.__main__ import main as maze_main

        return _forward_sys_argv(maze_main, "hula-bench maze", rest)
    if subcmd == "lm-eval":
        return _cmd_lm_eval(rest)
    if subcmd == "math500":
        return _cmd_math500(rest)
    if subcmd == "hf-baseline":
        return _cmd_hf_baseline(rest)
    if subcmd == "compare":
        return _cmd_compare(rest)

    print(f"[ERROR] Unknown benchmark subcommand: {subcmd!r}. Run `hula-bench list`.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
