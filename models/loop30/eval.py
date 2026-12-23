"""Acceptance & scientific evaluation suite for Loop30."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

from models import load_model_from_ckpt
from models.loop30.model import Loop30Transformer
from shared.data import MultiDomainDataLoader
from shared.eval_harness import eval_exact_match_file as _shared_eval_em
from shared.eval_harness import greedy_generate as _shared_greedy_generate
from shared.eval_harness import stratified_sample as _stratified_sample
from shared.optim import evaluate_val_losses


@torch.no_grad()
def greedy_generate(
    model: Loop30Transformer,
    prompt_ids: list[int],
    max_new_tokens: int,
    eos_id: int,
    device: torch.device,
    gate_override: dict[str, Any] | None = None,
) -> list[int]:
    return _shared_greedy_generate(
        model,
        prompt_ids,
        max_new_tokens,
        eos_id,
        device,
        forward_kwargs={"gate_override": gate_override} if gate_override is not None else None,
    )


def eval_exact_match_file(
    model: Loop30Transformer,
    tokenizer: Tokenizer,
    jsonl_path: Path,
    device: torch.device,
    max_examples: int = 0,
    max_new_tokens: int = 24,
    gate_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return _shared_eval_em(
        model,
        tokenizer,
        jsonl_path,
        device,
        max_examples=max_examples,
        max_new_tokens=max_new_tokens,
        forward_kwargs={"gate_override": gate_override} if gate_override is not None else None,
    )


@torch.no_grad()
def calibrate_gate_means(
    model: Loop30Transformer,
    val_batches: dict[str, list[tuple[torch.Tensor, torch.Tensor]]],
    device: torch.device,
) -> dict[str, float]:
    """Compute dataset-calibrated mean scalar gate value for each of the 16 gates."""
    sums: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for batches in val_batches.values():
        for x, _ in batches[:4]:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _, _, diag = model(x, collect_diagnostics=True)
            assert diag is not None
            for k, v in diag["gates"].items():
                sums[k] += v["mean"]
                counts[k] += 1
    return {k: sums[k] / max(1, counts[k]) for k in sums}


def main() -> None:
    p = argparse.ArgumentParser(description="Loop30 Acceptance & Scientific Evaluation Suite")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--suite", choices=("quick", "mid"))
    p.add_argument("--manifest", type=Path, default=Path("data/eval/manifest.json"))
    p.add_argument("--sandbox-image", help="Explicit local Docker Python image for isolated execution")
    p.add_argument("--output", type=Path, help="Separate suite output root (defaults to checkpoint directory)")
    p.add_argument("--data-dir")
    p.add_argument("--synth-eval-dir", help="Directory with val_id.jsonl, val_ood.jsonl, pointer_grid.jsonl")
    p.add_argument("--tokenizer", help="Required for legacy eval. Optional additional identity check for suites.")
    p.add_argument("--val-batches", type=int)
    p.add_argument("--max-em", type=int, help="Legacy max examples per file (0 = all)")
    p.add_argument("--skip-gate-ablation", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.suite:
        from shared.evaluation.runner import run

        if (
            args.data_dir
            or args.synth_eval_dir
            or args.skip_gate_ablation
            or args.max_em is not None
            or args.val_batches is not None
        ):
            p.error("Suites use frozen data and fixed counts. Pass --manifest instead of legacy eval options.")
        if args.sandbox_image and args.sandbox_image.startswith("-"):
            p.error("Invalid image name")
        run(args)
        return
    if not args.data_dir or not args.synth_eval_dir or not args.tokenizer:
        p.error("Legacy evaluation requires --data-dir, --synth-eval-dir and --tokenizer")
    if args.max_em is None:
        args.max_em = 300
    if args.val_batches is None:
        args.val_batches = 16

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    ckpt_path = Path(args.ckpt)
    model, ckpt = load_model_from_ckpt(ckpt_path, device)
    tokenizer = Tokenizer.from_file(args.tokenizer)
    synth_dir = Path(args.synth_eval_dir)

    mix = {"prose": 0.60, "code": 0.30, "synth": 0.10}
    val_loader = MultiDomainDataLoader(args.data_dir, seq_len=model.cfg.max_seq_len, micro_batch_size=2, weights=mix, split="val")
    val_batches = {d: val_loader.domain_val_batches(d, num_batches=args.val_batches, batch_size=2, device=device) for d in mix}

    val_res = evaluate_val_losses(model, val_batches, mix, use_bf16=(device.type == "cuda"), device_type=device.type)
    print(f"[VAL] {val_res}")

    id_res = eval_exact_match_file(model, tokenizer, synth_dir / "val_id.jsonl", device, max_examples=args.max_em)
    ood_res = eval_exact_match_file(model, tokenizer, synth_dir / "val_ood.jsonl", device, max_examples=args.max_em)
    grid_res = eval_exact_match_file(model, tokenizer, synth_dir / "pointer_grid.jsonl", device, max_examples=args.max_em)
    print(f"[EM] ID={id_res['overall_em']*100:.1f}% OOD={ood_res['overall_em']*100:.1f}% GRID={grid_res['overall_em']*100:.1f}%")

    report: dict[str, Any] = {
        "ts": time.time(),
        "arch": "loop30",
        "ckpt": str(ckpt_path),
        "step": ckpt.get("step", 0),
        "tokens_seen": ckpt.get("tokens_seen", 0),
        "cumulative_flops": ckpt.get("cumulative_flops", 0.0),
        "val": val_res,
        "em_id": id_res,
        "em_ood": ood_res,
        "pointer_grid": grid_res.get("grid", {}),
    }

    if model.cfg.mode == "two_pass_gated":
        diag_x = val_batches["prose"][0][0][:1]
        report["local_attn_mass"] = model.measure_pass2_local_attention_mass(diag_x)

        if not args.skip_gate_ablation:
            cal_means = calibrate_gate_means(model, val_batches, device)
            ablations: dict[str, Any] = {}
            configs: list[tuple[str, dict[str, Any] | None]] = [
                ("normal_learned", None),
                ("pass2_disabled", {"mode": "disable_p2"}),
                ("calibrated_mean", {"mode": "constant", "values": cal_means}),
                ("token_shuffled", {"mode": "shuffle", "generator": torch.Generator(device=device).manual_seed(42)}),
            ]
            for name, override in configs:
                losses = []
                for dom, batches in val_batches.items():
                    dom_l = []
                    for x, y in batches[:4]:
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                            _, loss, _ = model(x, targets=y, gate_override=override)
                        assert loss is not None
                        dom_l.append(float(loss.item()))
                    losses.append(mix[dom] * (sum(dom_l) / max(1, len(dom_l))))
                em_id_a = eval_exact_match_file(model, tokenizer, synth_dir / "val_id.jsonl", device, max_examples=min(100, args.max_em or 100), gate_override=override)
                em_ood_a = eval_exact_match_file(model, tokenizer, synth_dir / "val_ood.jsonl", device, max_examples=min(100, args.max_em or 100), gate_override=override)
                ablations[name] = {
                    "val_loss": sum(losses),
                    "id_em": em_id_a["overall_em"],
                    "ood_em": em_ood_a["overall_em"],
                }
                print(f"[GATE ABLATION] {name:16s}: val={ablations[name]['val_loss']:.4f}, ID={ablations[name]['id_em']*100:.1f}%, OOD={ablations[name]['ood_em']*100:.1f}%")
            report["gate_ablation"] = ablations

    evals_path = ckpt_path.parent / "evals.jsonl"
    with evals_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(report) + "\n")
    print(f"Appended evaluation report to {evals_path}")


__all__ = [
    "_stratified_sample",
    "calibrate_gate_means",
    "eval_exact_match_file",
    "greedy_generate",
    "load_model_from_ckpt",
    "main",
]

if __name__ == "__main__":
    main()
