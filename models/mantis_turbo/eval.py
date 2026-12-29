"""Evaluation suite for Mantis-Turbo:
  - Multi-exit cycle sweep (`cycles in {0, 6, 9, 12, 15, 18}`)
  - Gear B signal-path interventions (`skip`, `skip_last`, `uniform`, `flip_diff`, `zero_diff`, `collapse_lanes`)
  - PrOntoQA complete-pair accuracy (reporting 4-hop, 5-hop, and combined 4+5-hop separately!)
  - `lua_exec` strict exact match (`val_id` D1-D3 & `test_ood` D4!)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

from models import load_model_from_ckpt
from models.mantis_turbo.model import GearMode, MantisTurboTransformer
from shared.data import MultiDomainDataLoader
from shared.evaluation.lua_exec import check_lua_exec
from shared.model_api import (
    ARCHERFISH_SMC_MODES,
    BOMBARDIER_GRAD_MODES,
    CUTTLEFISH_OP_MODES,
    FIREFLY_PHASE_MODES,
    MANTIS_ARCHES,
    NAUTILUS_STACK_MODES,
    PISTOLSHRIMP_PISTON_MODES,
    PORTIA_CANVAS_MODES,
    SCORPION_SKEPTIC_MODES,
    SIDEWINDER_DECODE_MODES,
    TERMITE_TORUS_MODES,
    asymmetric_gen_kwargs,
    causal_interventions,
)
from shared.optim import evaluate_val_losses


@torch.no_grad()
def eval_prontoqa_pairs(
    model: MantisTurboTransformer,
    tokenizer: Tokenizer,
    pairs_jsonl: Path,
    *,
    cycles: int,
    gear: GearMode = "compare",
    compare_options: Any = None,
    torus_mode: str | None = None,
    fsq_mode: str | None = None,
    stack_mode: str | None = None,
    phase_mode: str | None = None,
    op_mode: str | None = None,
    skeptic_mode: str | None = None,
    canvas_mode: str | None = None,
    decode_mode: str | None = None,
    piston_mode: str | None = None,
    smc_mode: str | None = None,
    grad_mode: str | None = None,
    max_pairs: int = 200,
    device: torch.device,
) -> dict[str, Any]:
    """Score complete-pair accuracy using asymmetric Mantis-family decoding (zero CoT)."""
    eos_id = tokenizer.token_to_id("<|eos|>")
    gen_kw = asymmetric_gen_kwargs(
        model,
        cycles=cycles,
        gear=gear,
        compare_options=compare_options,
        torus_mode=torus_mode,
        fsq_mode=fsq_mode,
        stack_mode=stack_mode,
        phase_mode=phase_mode,
        op_mode=op_mode,
        skeptic_mode=skeptic_mode,
        canvas_mode=canvas_mode,
        decode_mode=decode_mode,
        piston_mode=piston_mode,
        smc_mode=smc_mode,
        grad_mode=grad_mode,
    )
    rows = [json.loads(l) for l in pairs_jsonl.open("r", encoding="utf-8") if l.strip()][:max_pairs]
    n_pairs = 0
    both_ok = 0
    single_ok = 0
    by_hop: dict[int, list[int]] = {}

    for row in rows:
        n_pairs += 1
        hop = int(row.get("hops", 0))
        pair_hits = 0
        for side in ("a", "b"):
            prompt = row[side]["prompt"]
            expected = row[side]["answer"].strip()
            ids = tokenizer.encode(prompt, add_special_tokens=False).ids
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            gen = model.generate_asymmetric(
                inp,
                max_new_tokens=6,
                eos_id=eos_id,
                **gen_kw,
            )
            pred = tokenizer.decode(gen[0].tolist(), skip_special_tokens=True).strip().split()
            got = pred[0] if pred else ""
            if got == expected:
                single_ok += 1
                pair_hits += 1
        ok_pair = int(pair_hits == 2)
        both_ok += ok_pair
        by_hop.setdefault(hop, []).append(ok_pair)

    h45 = by_hop.get(4, []) + by_hop.get(5, [])
    return {
        "n_pairs": n_pairs,
        "paired_acc": both_ok / max(1, n_pairs),
        "single_acc": single_ok / max(1, 2 * n_pairs),
        "paired_acc_by_hop": {str(h): sum(v) / max(1, len(v)) for h, v in sorted(by_hop.items())},
        "paired_acc_4_and_5_hop": (sum(h45) / len(h45)) if h45 else None,
        "n_4_and_5_hop_pairs": len(h45),
    }


@torch.no_grad()
def eval_lua_exec(
    model: MantisTurboTransformer,
    tokenizer: Tokenizer,
    eval_jsonl: Path,
    *,
    cycles: int,
    gear: GearMode = "compare",
    compare_options: Any = None,
    torus_mode: str | None = None,
    fsq_mode: str | None = None,
    stack_mode: str | None = None,
    phase_mode: str | None = None,
    op_mode: str | None = None,
    skeptic_mode: str | None = None,
    canvas_mode: str | None = None,
    decode_mode: str | None = None,
    piston_mode: str | None = None,
    smc_mode: str | None = None,
    grad_mode: str | None = None,
    max_items: int = 200,
    device: torch.device,
) -> dict[str, Any]:
    """Score exact direct output match on procedural Lua 5.4 snippets (zero CoT), stratified by family."""
    eos_id = tokenizer.token_to_id("<|eos|>")
    if eos_id is None:
        raise ValueError("Lua execution scoring requires an EOS token")
    gen_kw = asymmetric_gen_kwargs(
        model,
        cycles=cycles,
        gear=gear,
        compare_options=compare_options,
        torus_mode=torus_mode,
        fsq_mode=fsq_mode,
        stack_mode=stack_mode,
        phase_mode=phase_mode,
        op_mode=op_mode,
        skeptic_mode=skeptic_mode,
        canvas_mode=canvas_mode,
        decode_mode=decode_mode,
        piston_mode=piston_mode,
        smc_mode=smc_mode,
        grad_mode=grad_mode,
    )
    all_rows = [json.loads(l) for l in eval_jsonl.open("r", encoding="utf-8") if l.strip()]
    if max_items > 0 and len(all_rows) > max_items:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in all_rows:
            grouped.setdefault(str(row.get("family", "all")), []).append(row)
        fam_keys = sorted(grouped.keys())
        rows: list[dict[str, Any]] = []
        idx = 0
        while len(rows) < max_items:
            added = False
            for k in fam_keys:
                bucket = grouped[k]
                if idx < len(bucket):
                    rows.append(bucket[idx])
                    added = True
                    if len(rows) >= max_items:
                        break
            if not added:
                break
            idx += 1
    else:
        rows = all_rows

    hits = 0
    first_line_hits = 0
    depth_hits: list[int] = []
    by_fam: dict[str, list[int]] = {}
    for row in rows:
        ids = tokenizer.encode(row["prompt"], add_special_tokens=False).ids
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        gen = model.generate_asymmetric(
            inp,
            max_new_tokens=12,
            eos_id=eos_id,
            **gen_kw,
        )
        tokens = gen[0].tolist()
        eos_hit = bool(tokens and tokens[-1] == eos_id)
        raw = tokenizer.decode(tokens[:-1] if eos_hit else tokens, skip_special_tokens=False)
        ok = int(check_lua_exec(row["answer"], raw, eos_hit) == "exact_match")
        hits += ok
        first_line_hits += int(raw.partition("\n")[0].strip() == row["answer"].strip())
        family = str(row.get("family", "all"))
        by_fam.setdefault(family, []).append(ok)
        if (
            row.get("bucket") == "D4"
            and 9 <= row.get("ops", 0) <= 14
            and (family != "lua_builtins" or row.get("depth_version") == 2)
        ):
            depth_hits.append(ok)
    return {
        "n_items": len(rows),
        "grading_version": "lua-exec-strict-v2",
        "first_line_accuracy": first_line_hits / max(1, len(rows)),
        "d4_depth_items": len(depth_hits),
        "d4_depth_exact_match": sum(depth_hits) / len(depth_hits) if depth_hits else None,
        "exact_match": hits / max(1, len(rows)),
        "by_family": {f: sum(v) / max(1, len(v)) for f, v in sorted(by_fam.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--prontoqa-pairs", type=Path, default=None)
    parser.add_argument("--lua-exec-id", type=Path, default=None)
    parser.add_argument("--lua-exec-ood", type=Path, default=None)
    parser.add_argument("--cycle-sweep", type=str, default=None)
    parser.add_argument("--torus-mode", choices=TERMITE_TORUS_MODES, default=None)
    parser.add_argument("--stack-mode", choices=NAUTILUS_STACK_MODES, default=None)
    parser.add_argument("--phase-mode", choices=FIREFLY_PHASE_MODES, default=None)
    parser.add_argument("--op-mode", choices=CUTTLEFISH_OP_MODES, default=None)
    parser.add_argument("--skeptic-mode", choices=SCORPION_SKEPTIC_MODES, default=None)
    parser.add_argument("--canvas-mode", choices=PORTIA_CANVAS_MODES, default=None)
    parser.add_argument("--decode-mode", choices=SIDEWINDER_DECODE_MODES, default=None)
    parser.add_argument("--piston-mode", choices=PISTOLSHRIMP_PISTON_MODES, default=None)
    parser.add_argument("--smc-mode", choices=ARCHERFISH_SMC_MODES, default=None)
    parser.add_argument("--grad-mode", choices=BOMBARDIER_GRAD_MODES, default=None)
    parser.add_argument("--max-em", type=int, default=200)
    parser.add_argument("--val-batches", type=int, default=12)
    parser.add_argument("--kernels", choices=["torch", "custom"], default="custom")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model_from_ckpt(args.ckpt, device, kernel_backend=args.kernels)
    assert isinstance(model, MantisTurboTransformer) or getattr(model, "ARCH", None) in MANTIS_ARCHES
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    if args.cycle_sweep is not None:
        sweep = [int(x) for x in args.cycle_sweep.split(",") if x.strip()]
    elif getattr(model, "ARCH", None) == "termite35":
        sweep = [0, *getattr(model.cfg, "depth_triple", (6, 8, 10)), 12]
    elif getattr(model, "ARCH", None) == "nautilus24":
        sweep = [0, *getattr(model.cfg, "depth_triple", (8, 12, 16)), 20]
    elif getattr(model, "ARCH", None) == "firefly27":
        sweep = [0, *getattr(model.cfg, "depth_triple", (6, 9, 12)), 18, 24]
    elif getattr(model, "ARCH", None) == "portia28":
        sweep = [0, *getattr(model.cfg, "depth_triple", (4, 6, 8)), 10]
    elif getattr(model, "ARCH", None) == "sidewinder36":
        sweep = [0, 1, 2, 3, 4]
    elif getattr(model, "ARCH", None) == "pistolshrimp26":
        sweep = [0, 4, *getattr(model.cfg, "depth_triple", (8, 12, 16))]
    elif getattr(model, "ARCH", None) == "archerfish33":
        sweep = [0, *getattr(model.cfg, "depth_triple", (4, 6, 8)), 10]
    elif getattr(model, "ARCH", None) == "bombardier30":
        sweep = [0, *getattr(model.cfg, "depth_triple", (4, 6, 8)), 12, 16]
    else:
        sweep = [0, 6, 9, 12, 15]

    report: dict[str, Any] = {
        "ckpt": str(args.ckpt),
        "arch": getattr(model, "ARCH", "unknown"),
        "step": ckpt.get("step"),
        "tokens_seen": ckpt.get("tokens_seen"),
        "torus_mode": args.torus_mode,
        "stack_mode": args.stack_mode,
        "phase_mode": args.phase_mode,
        "op_mode": args.op_mode,
        "skeptic_mode": args.skeptic_mode,
        "canvas_mode": args.canvas_mode,
        "decode_mode": args.decode_mode,
        "piston_mode": args.piston_mode,
        "smc_mode": args.smc_mode,
        "grad_mode": args.grad_mode,
        "cycle_sweep": {},
        "interventions": {},
    }

    if args.data_dir is not None:
        from models.trapdoor24.train import _resolve_val_weights

        tcfg = ckpt.get("train_config", {})
        weights = tcfg.get("domain_weights", {"prose": 0.5, "prontoqa": 0.5})
        present = _resolve_val_weights(args.data_dir, weights, seq_len=model.cfg.max_seq_len, prefer_binpack=True)
        val_loader = MultiDomainDataLoader(
            args.data_dir, seq_len=model.cfg.max_seq_len, micro_batch_size=2, global_batch_seqs=4,
            weights=present, split="val", prefer_binpack=True,
        )
        val_batches = {
            d: val_loader.domain_val_batches_masked(d, num_batches=args.val_batches, batch_size=2, device=device)
            for d in present
        }
        for c in sweep:
            fwd_kw: dict[str, Any] = {"cycles": c, "use_flex_mask": False}
            if args.torus_mode is not None:
                fwd_kw["torus_mode"] = args.torus_mode
            if args.stack_mode is not None:
                fwd_kw["stack_mode"] = args.stack_mode
            if args.phase_mode is not None:
                fwd_kw["phase_mode"] = args.phase_mode
            if args.op_mode is not None:
                fwd_kw["op_mode"] = args.op_mode
            if args.skeptic_mode is not None:
                fwd_kw["skeptic_mode"] = args.skeptic_mode
            if args.canvas_mode is not None:
                fwd_kw["canvas_mode"] = args.canvas_mode
            if args.decode_mode is not None:
                fwd_kw["decode_mode"] = args.decode_mode
            if args.piston_mode is not None:
                fwd_kw["piston_mode"] = args.piston_mode
            if args.smc_mode is not None:
                fwd_kw["smc_mode"] = args.smc_mode
            if args.grad_mode is not None:
                fwd_kw["grad_mode"] = args.grad_mode
            v = evaluate_val_losses(
                model, val_batches, present, device.type == "cuda", device.type, fwd_kw
            )
            report["cycle_sweep"].setdefault(str(c), {})["val"] = v

        c_p, modes = causal_interventions(model, cycles=model.cfg.default_eval_cycles, include_val_only=True)
        for name, kw in modes:
            report["interventions"][name] = evaluate_val_losses(
                model,
                val_batches,
                present,
                device.type == "cuda",
                device.type,
                {"cycles": c_p, "use_flex_mask": False, **kw},
            )

    for c in sweep:
        slot = report["cycle_sweep"].setdefault(str(c), {})
        if args.prontoqa_pairs and args.prontoqa_pairs.exists():
            slot["prontoqa_pairs"] = eval_prontoqa_pairs(
                model,
                tokenizer,
                args.prontoqa_pairs,
                cycles=c,
                torus_mode=args.torus_mode,
                stack_mode=args.stack_mode,
                phase_mode=args.phase_mode,
                op_mode=args.op_mode,
                skeptic_mode=args.skeptic_mode,
                canvas_mode=args.canvas_mode,
                decode_mode=args.decode_mode,
                piston_mode=args.piston_mode,
                smc_mode=args.smc_mode,
                grad_mode=args.grad_mode,
                max_pairs=args.max_em,
                device=device,
            )
        if args.lua_exec_id and args.lua_exec_id.exists():
            slot["lua_exec_id"] = eval_lua_exec(
                model,
                tokenizer,
                args.lua_exec_id,
                cycles=c,
                torus_mode=args.torus_mode,
                stack_mode=args.stack_mode,
                phase_mode=args.phase_mode,
                op_mode=args.op_mode,
                skeptic_mode=args.skeptic_mode,
                canvas_mode=args.canvas_mode,
                decode_mode=args.decode_mode,
                piston_mode=args.piston_mode,
                smc_mode=args.smc_mode,
                grad_mode=args.grad_mode,
                max_items=args.max_em,
                device=device,
            )
        if args.lua_exec_ood and args.lua_exec_ood.exists():
            slot["lua_exec_ood"] = eval_lua_exec(
                model,
                tokenizer,
                args.lua_exec_ood,
                cycles=c,
                torus_mode=args.torus_mode,
                stack_mode=args.stack_mode,
                phase_mode=args.phase_mode,
                op_mode=args.op_mode,
                skeptic_mode=args.skeptic_mode,
                canvas_mode=args.canvas_mode,
                decode_mode=args.decode_mode,
                piston_mode=args.piston_mode,
                smc_mode=args.smc_mode,
                grad_mode=args.grad_mode,
                max_items=args.max_em,
                device=device,
            )

    out_str = json.dumps(report, indent=2)
    print(out_str)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(out_str)


if __name__ == "__main__":
    main()
