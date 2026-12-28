"""Command-line interface for `python -m shared.posttrain`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from shared.evaluation.instructions import DEFAULT_LUA_WASM
from shared.posttrain.contracts import discover_v9_bundles
from shared.posttrain.rloo import RLOOConfig, run_rloo
from shared.posttrain.sft import SFTConfig, run_sft


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m shared.posttrain", description="Project Hula post-training CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sft = sub.add_parser("sft", help="Run SFT dry-run, 16-row diagnostic, or full/resumed training")
    p_sft.add_argument("--ckpt", type=Path, required=True, help="Frozen parent checkpoint path")
    p_sft.add_argument("--tokenizer", type=Path, required=True, help="Tokenizer JSON path")
    p_sft.add_argument("--data-root", type=Path, required=True, help="Root containing lua_sft/ and assistant_sft/ v9 bundles")
    p_sft.add_argument(
        "--extra-bundle", nargs=2, action="append", metavar=("NAME", "DIR"),
        help="Append a train-only bundle to v9. NAME must match its manifest. Repeat for more bundles.",
    )
    p_sft.add_argument("--run-dir", type=Path, required=True, help="Distinct output run directory")
    p_sft.add_argument("--seed", type=int, default=1729)
    p_sft.add_argument("--batch-size", type=int, default=16)
    p_sft.add_argument("--microbatch-size", type=int, default=4)
    p_sft.add_argument("--epochs", type=int, default=1)
    p_sft.add_argument("--max-steps", type=int, default=None)
    p_sft.add_argument("--peak-lr", type=float, default=1e-5)
    p_sft.add_argument("--min-lr-ratio", type=float, default=0.1)
    p_sft.add_argument("--warmup-steps", type=int, default=6)
    p_sft.add_argument("--weight-decay", type=float, default=0.01)
    p_sft.add_argument("--grad-clip", type=float, default=1.0)
    p_sft.add_argument("--max-tokens", type=int, default=1024)
    p_sft.add_argument("--ce-chunk-tokens", type=int, default=1024)
    p_sft.add_argument("--save-every", type=int, default=25)
    p_sft.add_argument("--expert-probe-every", type=int, default=25)
    p_sft.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p_sft.add_argument("--no-bf16", action="store_true", help="Disable BF16 autocast even on CUDA")
    p_sft.add_argument("--kernels", choices=["torch", "custom"], default="torch")
    p_sft.add_argument("--dry-run", action="store_true", help="Audit data and print planned run summary only")
    p_sft.add_argument("--diagnostic-16", action="store_true", help="Run fixed 16-row overfit diagnostic and discard weights")
    p_sft.add_argument("--diagnostic-steps", type=int, default=100)
    p_sft.add_argument("--diagnostic-min-drop", type=float, default=0.20)
    p_sft.add_argument("--resume", type=Path, default=None, help="Resume from a completed SFT step checkpoint")

    p_rloo = sub.add_parser("rloo", help="Run verifiable RLOO probe or training (lua_exec, lua_sft, or lua_code)")
    p_rloo.add_argument("--task", choices=["lua_exec", "lua_sft", "lua_code"], required=True)
    p_rloo.add_argument("--ckpt", type=Path, required=True, help="Frozen parent checkpoint path")
    p_rloo.add_argument("--tokenizer", type=Path, required=True, help="Tokenizer JSON path")
    p_rloo.add_argument("--data-path", type=Path, required=True, help="Train-only lua_exec dir/file or v9 SFT root")
    p_rloo.add_argument("--run-dir", type=Path, required=True, help="Distinct output run directory")
    p_rloo.add_argument("--wasm", type=Path, default=DEFAULT_LUA_WASM)
    p_rloo.add_argument("--seed", type=int, default=1729)
    p_rloo.add_argument("--prompts-per-step", type=int, default=8)
    p_rloo.add_argument("--group-size", type=int, default=8)
    p_rloo.add_argument("--steps", type=int, default=60)
    p_rloo.add_argument("--max-prompts", type=int, default=4096)
    p_rloo.add_argument("--max-new-tokens", type=int, default=None)
    p_rloo.add_argument("--temperature", type=float, default=1.0)
    p_rloo.add_argument("--top-p", type=float, default=1.0, help="Nucleus sampling is probe-only")
    p_rloo.add_argument("--peak-lr", type=float, default=1e-5)
    p_rloo.add_argument("--min-lr-ratio", type=float, default=0.1)
    p_rloo.add_argument("--warmup-steps", type=int, default=6)
    p_rloo.add_argument("--weight-decay", type=float, default=0.0)
    p_rloo.add_argument("--grad-clip", type=float, default=1.0)
    p_rloo.add_argument("--kl-coeff", type=float, default=0.02)
    p_rloo.add_argument("--format-reward", type=float, default=0.0)
    p_rloo.add_argument("--syntax-reward", type=float, default=0.0)
    p_rloo.add_argument("--score-microbatch-size", type=int, default=8)
    p_rloo.add_argument("--wasm-workers", type=int, default=16)
    p_rloo.add_argument("--intents", type=str, default="implement,fix,edit,predict,test")
    p_rloo.add_argument("--save-every", type=int, default=20)
    p_rloo.add_argument("--probe-every", type=int, default=20)
    p_rloo.add_argument("--probe-only", action="store_true")
    p_rloo.add_argument("--probe-prompts", type=int, default=64)
    p_rloo.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p_rloo.add_argument("--no-bf16", action="store_true")
    p_rloo.add_argument("--kernels", choices=["torch", "custom"], default="torch")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "sft":
        bundles = None
        if args.extra_bundle:
            # Keep the pre-shuffle order stable even when flags are reordered on resume.
            bundles = discover_v9_bundles(args.data_root)
            bundles.extend((name, Path(path)) for name, path in sorted(args.extra_bundle))
        cfg = SFTConfig(
            parent_ckpt=args.ckpt,
            tokenizer_path=args.tokenizer,
            data_root=args.data_root,
            custom_bundles=bundles,
            run_dir=args.run_dir,
            seed=args.seed,
            batch_size=args.batch_size,
            microbatch_size=args.microbatch_size,
            epochs=args.epochs,
            max_steps=args.max_steps,
            peak_lr=args.peak_lr,
            min_lr_ratio=args.min_lr_ratio,
            warmup_steps=args.warmup_steps,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            max_tokens=args.max_tokens,
            ce_chunk_tokens=args.ce_chunk_tokens,
            save_every=args.save_every,
            expert_probe_every=args.expert_probe_every,
            device=args.device,
            use_bf16=False if args.no_bf16 else None,
            kernel_backend=args.kernels,
            dry_run=args.dry_run,
            diagnostic_16=args.diagnostic_16,
            diagnostic_steps=args.diagnostic_steps,
            diagnostic_min_drop=args.diagnostic_min_drop,
            resume=args.resume,
        )
        summary = run_sft(cfg)
        print(json.dumps(summary, indent=2, sort_keys=True))
        if cfg.diagnostic_16 and not summary.get("passed"):
            return 2
        return 0
    if args.cmd == "rloo":
        cfg = RLOOConfig(
            task=args.task,
            parent_ckpt=args.ckpt,
            tokenizer_path=args.tokenizer,
            data_path=args.data_path,
            run_dir=args.run_dir,
            wasm_path=args.wasm,
            seed=args.seed,
            prompts_per_step=args.prompts_per_step,
            group_size=args.group_size,
            steps=args.steps,
            max_prompts=args.max_prompts,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            peak_lr=args.peak_lr,
            min_lr_ratio=args.min_lr_ratio,
            warmup_steps=args.warmup_steps,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            kl_coeff=args.kl_coeff,
            format_reward=args.format_reward,
            syntax_reward=args.syntax_reward,
            score_microbatch_size=args.score_microbatch_size,
            wasm_workers=args.wasm_workers,
            lua_sft_intents=tuple(x.strip() for x in args.intents.split(",") if x.strip()),
            save_every=args.save_every,
            probe_every=args.probe_every,
            probe_only=args.probe_only,
            probe_prompts=args.probe_prompts,
            device=args.device,
            use_bf16=False if args.no_bf16 else None,
            kernel_backend=args.kernels,
        )
        summary = run_rloo(cfg)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 2 if summary.get("status") == "no_updates" else 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
