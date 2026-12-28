"""Acceptance & scientific evaluation suite for ProbeLoop-50M.

Includes:
  1. Shared frozen Quick/Mid benchmark suites (--suite quick|mid)
  2. Held-out cross-entropy loss (overall + per-domain)
  3. Exact-match accuracy on val_id, val_ood, 2D pointer-chasing grid, and paired edit_sensitivity triples
  4. Response-scrambling & zero-U falsification ablations (same checkpoint, zero extra training)
  5. Round-count extrapolation sweep (e.g. R in {1, 2, 4, 6})
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

from models import load_model_from_ckpt
from shared.data import MultiDomainDataLoader
from shared.eval_harness import eval_edit_sensitivity_file, eval_exact_match_file
from shared.optim import evaluate_val_losses


def main() -> None:
    p = argparse.ArgumentParser(description="ProbeLoop-50M Acceptance & Scientific Evaluation Suite")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--suite", choices=("quick", "mid"))
    p.add_argument("--manifest", type=Path, default=Path("data/eval/manifest.json"))
    p.add_argument("--sandbox-image", help="Explicit local Docker Python image for isolated execution")
    p.add_argument("--output", type=Path, help="Separate suite output root (defaults to checkpoint directory)")
    p.add_argument("--data-dir")
    p.add_argument("--synth-eval-dir")
    p.add_argument("--tokenizer")
    p.add_argument("--val-batches", type=int, default=12)
    p.add_argument("--max-em", type=int, default=300)
    p.add_argument("--eval-rounds", type=int, default=None, help="Override evaluation round count (default: cfg.eval_rounds)")
    p.add_argument("--round-sweep", default="", help="Comma-separated round counts to sweep (e.g. 1,2,4,6)")
    p.add_argument("--skip-response-ablation", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    if args.suite:
        from shared.evaluation.runner import run

        if args.sandbox_image and args.sandbox_image.startswith("-"):
            p.error("Invalid image name")
        run(args)
        return

    if not args.data_dir or not args.synth_eval_dir or not args.tokenizer:
        p.error("Direct evaluation requires --data-dir, --synth-eval-dir and --tokenizer (or pass --suite)")

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    ckpt_path = Path(args.ckpt)
    model, ckpt = load_model_from_ckpt(ckpt_path, device)
    tokenizer = Tokenizer.from_file(args.tokenizer)
    synth_dir = Path(args.synth_eval_dir)
    n_rounds = model.cfg.eval_rounds if args.eval_rounds is None else args.eval_rounds

    mix = {"prose": 0.60, "code": 0.30, "synth": 0.10}
    val_loader = MultiDomainDataLoader(args.data_dir, seq_len=model.cfg.max_seq_len, micro_batch_size=2, weights=mix, split="val")
    val_batches = {d: val_loader.domain_val_batches(d, num_batches=args.val_batches, batch_size=2, device=device) for d in mix}

    fwd_kw = {"n_rounds": n_rounds}
    val_res = evaluate_val_losses(model, val_batches, mix, use_bf16=(device.type == "cuda"), device_type=device.type, forward_kwargs=fwd_kw)
    print(f"[VAL R={n_rounds}] {val_res}")

    id_res = eval_exact_match_file(model, tokenizer, synth_dir / "val_id.jsonl", device, max_examples=args.max_em, forward_kwargs=fwd_kw)
    ood_res = eval_exact_match_file(model, tokenizer, synth_dir / "val_ood.jsonl", device, max_examples=args.max_em, forward_kwargs=fwd_kw)
    grid_res = eval_exact_match_file(model, tokenizer, synth_dir / "pointer_grid.jsonl", device, max_examples=args.max_em, forward_kwargs=fwd_kw)
    print(f"[EM R={n_rounds}] ID={id_res['overall_em']*100:.1f}% OOD={ood_res['overall_em']*100:.1f}% GRID={grid_res['overall_em']*100:.1f}%")

    edit_path = synth_dir / "edit_sensitivity.jsonl"
    edit_res = None
    if edit_path.exists():
        edit_res = eval_edit_sensitivity_file(model, tokenizer, edit_path, device, max_triples=args.max_em, forward_kwargs=fwd_kw)
        print(
            f"[EDIT-SENS R={n_rounds}] base={edit_res['base_em']*100:.1f}% rel={edit_res['relevant_em']*100:.1f}% "
            f"irr={edit_res['irrelevant_em']*100:.1f}% triple_all={edit_res['triple_all_em']*100:.1f}% "
            f"flip_sel={edit_res['flip_selectivity']*100:.1f}%"
        )

    report: dict[str, Any] = {
        "ts": time.time(),
        "arch": "probeloop50",
        "mode": model.cfg.mode,
        "eval_rounds": n_rounds,
        "ckpt": str(ckpt_path),
        "step": ckpt.get("step", 0),
        "tokens_seen": ckpt.get("tokens_seen", 0),
        "cumulative_flops": ckpt.get("cumulative_flops", 0.0),
        "val": val_res,
        "em_id": id_res,
        "em_ood": ood_res,
        "pointer_grid": grid_res.get("grid", {}),
    }
    if edit_res is not None:
        report["edit_sensitivity"] = edit_res

    # Response-scrambling & zero-U falsification ablations (crucial ProbeLoop spec test)
    if model.cfg.mode in ("probe", "random_probe") and not args.skip_response_ablation:
        ablations: dict[str, Any] = {}
        configs: list[tuple[str, dict[str, Any] | None]] = [
            ("normal", None),
            ("scramble_s", {"mode": "scramble_s", "generator": torch.Generator(device=device).manual_seed(42)}),
            ("zero_u", {"mode": "zero_u"}),
        ]
        for name, override in configs:
            kw = {"n_rounds": n_rounds, "eval_override": override}
            v_ab = evaluate_val_losses(
                model,
                {d: bs[:4] for d, bs in val_batches.items()},
                mix,
                use_bf16=(device.type == "cuda"),
                device_type=device.type,
                forward_kwargs=kw,
            )
            em_id_a = eval_exact_match_file(model, tokenizer, synth_dir / "val_id.jsonl", device, max_examples=min(100, args.max_em or 100), forward_kwargs=kw)
            entry: dict[str, Any] = {"val_loss": v_ab["val_loss"], "id_em": em_id_a["overall_em"]}
            if edit_path.exists():
                ed_a = eval_edit_sensitivity_file(model, tokenizer, edit_path, device, max_triples=min(100, args.max_em or 100), forward_kwargs=kw)
                entry["edit_triple_all"] = ed_a["triple_all_em"]
                entry["edit_flip_selectivity"] = ed_a["flip_selectivity"]
            ablations[name] = entry
            print(f"[RESPONSE ABLATION] {name:12s}: {entry}")
        report["response_ablation"] = ablations

    # Optional round-count extrapolation sweep
    if args.round_sweep.strip():
        sweep: dict[str, Any] = {}
        for tok in args.round_sweep.split(","):
            r = int(tok.strip())
            v_r = evaluate_val_losses(
                model,
                {d: bs[:4] for d, bs in val_batches.items()},
                mix,
                use_bf16=(device.type == "cuda"),
                device_type=device.type,
                forward_kwargs={"n_rounds": r},
            )
            sweep[str(r)] = {"val_loss": v_r["val_loss"]}
            print(f"[ROUND SWEEP] R={r}: val_loss={v_r['val_loss']:.4f}")
        report["round_sweep"] = sweep

    evals_path = ckpt_path.parent / "evals.jsonl"
    with evals_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(report) + "\n")
    print(f"Appended evaluation report to {evals_path}")


if __name__ == "__main__":
    main()
