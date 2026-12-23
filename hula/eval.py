"""Acceptance & scientific evaluation suite for Loop30.

Includes:
  1. Held-out cross-entropy loss (overall + per-domain)
  2. Greedy exact-match accuracy on val_id & val_ood across all 5 synthetic tasks
  3. Flagship 2D Pointer-Chasing grid ({128,256,512,1024} tok x {2,4,6,8,10} hops)
  4. Astra's 4-way zero-training gate selectivity ablation (normal / disable_p2 / calibrated mean / shuffled)
  5. Pass-2 local attention mass vs. context position curve
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

from hula.config import KernelConfig, Loop30ModelConfig
from hula.data import MultiDomainDataLoader
from hula.model import Loop30KVCache, Loop30Transformer
from hula.train import evaluate_val_losses


def load_model_from_ckpt(ckpt_path: Path, device: torch.device) -> tuple[Loop30Transformer, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mcfg = Loop30ModelConfig(**ckpt["model_config"])
    model = Loop30Transformer(mcfg, KernelConfig(default="torch")).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model, ckpt


@torch.no_grad()
def greedy_generate(
    model: Loop30Transformer,
    prompt_ids: list[int],
    max_new_tokens: int,
    eos_id: int,
    device: torch.device,
    gate_override: dict[str, Any] | None = None,
) -> list[int]:
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    cache = Loop30KVCache(
        model.cfg,
        batch_size=1,
        max_seq_len=min(model.cfg.max_seq_len, len(prompt_ids) + max_new_tokens + 2),
        dtype=dtype,
        device=device,
    )
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        logits, _, _ = model(x, cache=cache, gate_override=gate_override)
    assert logits is not None
    next_id = int(logits[0, -1].argmax().item())
    generated = []
    for _ in range(max_new_tokens):
        if next_id == eos_id:
            break
        generated.append(next_id)
        if cache.seq_len >= cache.max_seq_len:
            break
        tok = torch.tensor([[next_id]], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, _, _ = model(tok, cache=cache, gate_override=gate_override)
        assert logits is not None
        next_id = int(logits[0, -1].argmax().item())
    return generated


def _stratified_sample(rows: list[dict[str, Any]], max_examples: int) -> list[dict[str, Any]]:
    """Sample evenly across task families (or (target_tokens, hops) cells for pointer_grid)."""
    if max_examples <= 0 or len(rows) <= max_examples:
        return rows
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        key = (r.get("task"), r.get("target_tokens"), r.get("hops"))
        groups[key].append(r)
    per_group = max(1, max_examples // max(1, len(groups)))
    out: list[dict[str, Any]] = []
    for k in sorted(groups.keys(), key=str):
        out.extend(groups[k][:per_group])
    return out


def eval_exact_match_file(
    model: Loop30Transformer,
    tokenizer: Tokenizer,
    jsonl_path: Path,
    device: torch.device,
    max_examples: int = 0,
    max_new_tokens: int = 24,
    gate_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    eos_id = tokenizer.token_to_id("<|eos|>")
    assert eos_id is not None
    rows = [json.loads(line) for line in jsonl_path.open() if line.strip()]
    rows = _stratified_sample(rows, max_examples)

    by_task: dict[str, list[int]] = defaultdict(list)
    grid: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))

    for rec in rows:
        # Use exact rec["prompt"] without trailing space so BPE boundary matches training (e.g. 'Ġ=' followed by 'Ġn')
        prompt = rec["prompt"]
        expected = rec["answer"].strip()
        prompt_ids = tokenizer.encode(prompt).ids
        if len(prompt_ids) >= model.cfg.max_seq_len - max_new_tokens:
            continue
        gen_ids = greedy_generate(model, prompt_ids, max_new_tokens, eos_id, device, gate_override=gate_override)
        pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        # Take first whitespace-delimited token as answer prediction
        pred_ans = pred.split()[0] if pred.split() else ""
        hit = int(pred_ans == expected)
        by_task[rec["task"]].append(hit)
        if rec.get("target_tokens") is not None and rec.get("hops") is not None:
            grid[str(rec["target_tokens"])][str(rec["hops"])].append(hit)

    all_hits = [h for v in by_task.values() for h in v]
    result: dict[str, Any] = {
        "overall_em": sum(all_hits) / max(1, len(all_hits)),
        "n_examples": len(all_hits),
        "by_task": {k: sum(v) / max(1, len(v)) for k, v in sorted(by_task.items())},
    }
    if grid:
        result["grid"] = {
            tlen: {hops: sum(v) / max(1, len(v)) for hops, v in sorted(hdict.items(), key=lambda kv: int(kv[0]))}
            for tlen, hdict in sorted(grid.items(), key=lambda kv: int(kv[0]))
        }
    return result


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
        from hula.evaluation.runner import run

        if (args.data_dir or args.synth_eval_dir or args.skip_gate_ablation
                or args.max_em is not None or args.val_batches is not None):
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
                # Evaluate val loss under gate override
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


if __name__ == "__main__":
    main()
