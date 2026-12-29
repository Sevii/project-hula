"""Compare strict output accuracy on both programs in each held-out Lua pair."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch
from tokenizers import Tokenizer

from maze_loop_fuel import TOKENIZER_SHA
from models import load_model_from_ckpt
from shared.evaluation.lua_exec import check_lua_exec
from shared.evaluation.manifest import digest, fingerprint
from shared.evaluation.runner import check_tokenizer
from shared.model_api import (
    ARCHERFISH_SMC_MODES,
    BOMBARDIER_GRAD_MODES,
    CUTTLEFISH_OP_MODES,
    FIREFLY_PHASE_MODES,
    NAUTILUS_STACK_MODES,
    PISTOLSHRIMP_PISTON_MODES,
    PORTIA_CANVAS_MODES,
    SCORPION_SKEPTIC_MODES,
    SIDEWINDER_DECODE_MODES,
    TERMITE_TORUS_MODES,
    asymmetric_gen_kwargs,
)


def select_pairs(path, per_family):
    groups = defaultdict(list)
    seen = set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["pair_id"] in seen or row["a"]["answer"].strip() == row["b"]["answer"].strip():
            raise ValueError(f"Invalid pair {row['pair_id']}")
        seen.add(row["pair_id"])
        groups[row["family"]].append(row)
    if not groups or per_family < 1 or any(len(g) < per_family for g in groups.values()):
        raise ValueError("Expected enough pairs in every family")

    def order(row):
        return hashlib.sha256(("1729|" + row["pair_id"]).encode()).digest()

    return [row for key in sorted(groups) for row in sorted(groups[key], key=order)[:per_family]]


def build_compare_options(model, *, tie_writes: bool = False, disable_expert_offsets: bool = False):
    if not (tie_writes or disable_expert_offsets):
        return None
    if getattr(model, "ARCH", None) != "mantis_raptor_split":
        raise ValueError(
            f"--tie-writes / --disable-expert-offsets require mantis_raptor_split, got {getattr(model, 'ARCH', None)!r}"
        )
    from models.mantis_raptor_split import SplitRouting

    return SplitRouting(
        tie_writes=bool(tie_writes),
        disable_expert_offsets=bool(disable_expert_offsets),
    )


def score(
    model,
    tok,
    device,
    cycles,
    item,
    *,
    compare_options=None,
    torus_mode=None,
    stack_mode=None,
    phase_mode=None,
    op_mode=None,
    skeptic_mode=None,
    canvas_mode=None,
    decode_mode=None,
    piston_mode=None,
    smc_mode=None,
    grad_mode=None,
):
    ids = tok.encode(item["prompt"], add_special_tokens=False).ids
    eos = tok.token_to_id("<|eos|>")
    gen_kw = asymmetric_gen_kwargs(
        model,
        cycles=cycles,
        compare_options=compare_options,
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
    )
    tokens = model.generate_asymmetric(
        torch.tensor([ids], device=device),
        max_new_tokens=12,
        eos_id=eos,
        **gen_kw,
    )[0].tolist()
    ended = bool(tokens and tokens[-1] == eos)
    value = tok.decode(tokens[:-1] if ended else tokens, skip_special_tokens=False)
    return check_lua_exec(item["answer"], value, ended) == "exact_match"


def summarize(rows):
    return {
        "pairs": len(rows),
        "both": rows.count(2),
        "one": rows.count(1),
        "neither": rows.count(0),
        "paired_acc": rows.count(2) / len(rows),
        "single_acc": sum(rows) / (2 * len(rows)),
    }


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    p.add_argument("--pairs", type=Path, default=Path("data/loop_fuel/lua_eval_v1/eval/val_pairs.jsonl"))
    p.add_argument("--cycles", type=int, default=9)
    p.add_argument("--per-family", type=int, default=100)
    p.add_argument("--tie-writes", action="store_true", help="Raptor-Split intervention: force shared read/write lane vectors")
    p.add_argument(
        "--disable-expert-offsets",
        action="store_true",
        help="Raptor-Split intervention: zero per-expert write offsets",
    )
    p.add_argument(
        "--torus-mode",
        choices=TERMITE_TORUS_MODES,
        default=None,
        help="Termite-35M causal intervention (normal, sever_channels, mean_field_collapse, zero_dark_cells)",
    )
    p.add_argument(
        "--stack-mode",
        choices=NAUTILUS_STACK_MODES,
        default=None,
        help="Nautilus-24M causal intervention (normal, flat_register, fifo_corrupt, max_depth_2)",
    )
    p.add_argument(
        "--phase-mode",
        choices=FIREFLY_PHASE_MODES,
        default=None,
        help="Firefly-27M causal intervention (normal, zero_nope_phase, uncoupled, scramble_theta)",
    )
    p.add_argument(
        "--op-mode",
        choices=CUTTLEFISH_OP_MODES,
        default=None,
        help="Cuttlefish-31M causal intervention (normal, diagonal, freeze_c1, no_square)",
    )
    p.add_argument(
        "--skeptic-mode",
        choices=SCORPION_SKEPTIC_MODES,
        default=None,
        help="Scorpion-32M causal intervention (normal, off, echo_chamber, always_veto)",
    )
    p.add_argument(
        "--canvas-mode",
        choices=PORTIA_CANVAS_MODES,
        default=None,
        help="Portia-28M causal intervention (normal, causal, diagonal_isolated)",
    )
    p.add_argument(
        "--decode-mode",
        choices=SIDEWINDER_DECODE_MODES,
        default=None,
        help="Sidewinder-36M decode mode (wavefront_lossless, serial_stage4, stage1_only)",
    )
    p.add_argument(
        "--piston-mode",
        choices=PISTOLSHRIMP_PISTON_MODES,
        default=None,
        help="PistolShrimp-26M causal intervention (normal, zero_loops, mask_pistons)",
    )
    p.add_argument(
        "--smc-mode",
        choices=ARCHERFISH_SMC_MODES,
        default=None,
        help="Archerfish-33M causal intervention (normal, no_prune_uniform, single_particle)",
    )
    p.add_argument(
        "--grad-mode",
        choices=BOMBARDIER_GRAD_MODES,
        default=None,
        help="Bombardier-30M causal intervention (normal, flip_sign, random_direction)",
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = select_pairs(args.pairs, args.per_family)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kernels = "custom" if device.type == "cuda" else "torch"
    path = Path("data/lua_sft/tokenizer.json")
    if digest(path) != TOKENIZER_SHA:
        p.error("Wrong tokenizer")
    tok = Tokenizer.from_file(str(path))
    tok.no_truncation()
    tok.no_padding()
    result = {
        "cycles": args.cycles,
        "source": digest(args.pairs),
        "pair_ids_hash": fingerprint([r["pair_id"] for r in rows]),
        "tokenizer": TOKENIZER_SHA,
        "grading_version": "lua-exec-strict-v2",
        "split_intervention": {
            "tie_writes": bool(args.tie_writes),
            "disable_expert_offsets": bool(args.disable_expert_offsets),
        },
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
        "models": [],
    }
    for ckpt in args.checkpoints:
        model, state = load_model_from_ckpt(ckpt, device, kernel_backend=kernels)
        check_tokenizer(model.cfg, state, TOKENIZER_SHA, tok)
        del state
        compare_options = build_compare_options(
            model,
            tie_writes=args.tie_writes,
            disable_expert_offsets=args.disable_expert_offsets,
        )
        if args.torus_mode is not None and getattr(model, "ARCH", None) != "termite35":
            raise ValueError(f"--torus-mode requires termite35, got {getattr(model, 'ARCH', None)!r}")
        if args.stack_mode is not None and getattr(model, "ARCH", None) != "nautilus24":
            raise ValueError(f"--stack-mode requires nautilus24, got {getattr(model, 'ARCH', None)!r}")
        if args.phase_mode is not None and getattr(model, "ARCH", None) != "firefly27":
            raise ValueError(f"--phase-mode requires firefly27, got {getattr(model, 'ARCH', None)!r}")
        if args.op_mode is not None and getattr(model, "ARCH", None) != "cuttlefish31":
            raise ValueError(f"--op-mode requires cuttlefish31, got {getattr(model, 'ARCH', None)!r}")
        if args.skeptic_mode is not None and getattr(model, "ARCH", None) != "scorpion32":
            raise ValueError(f"--skeptic-mode requires scorpion32, got {getattr(model, 'ARCH', None)!r}")
        if args.canvas_mode is not None and getattr(model, "ARCH", None) != "portia28":
            raise ValueError(f"--canvas-mode requires portia28, got {getattr(model, 'ARCH', None)!r}")
        if args.decode_mode is not None and getattr(model, "ARCH", None) != "sidewinder36":
            raise ValueError(f"--decode-mode requires sidewinder36, got {getattr(model, 'ARCH', None)!r}")
        if args.piston_mode is not None and getattr(model, "ARCH", None) != "pistolshrimp26":
            raise ValueError(f"--piston-mode requires pistolshrimp26, got {getattr(model, 'ARCH', None)!r}")
        if args.smc_mode is not None and getattr(model, "ARCH", None) != "archerfish33":
            raise ValueError(f"--smc-mode requires archerfish33, got {getattr(model, 'ARCH', None)!r}")
        if args.grad_mode is not None and getattr(model, "ARCH", None) != "bombardier30":
            raise ValueError(f"--grad-mode requires bombardier30, got {getattr(model, 'ARCH', None)!r}")
        hits = defaultdict(list)
        for row in rows:
            hits[row["family"]].append(
                sum(
                    score(
                        model,
                        tok,
                        device,
                        args.cycles,
                        row[s],
                        compare_options=compare_options,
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
                    )
                    for s in ("a", "b")
                )
            )
        overall = summarize([n for group in hits.values() for n in group])
        print(model.ARCH, overall, flush=True)
        result["models"].append(
            {
                "arch": model.ARCH,
                "ckpt": str(ckpt),
                "checkpoint_hash": digest(ckpt),
                "overall": overall,
                "by_family": {k: summarize(v) for k, v in hits.items()},
            }
        )
        del model
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.out)


if __name__ == "__main__":
    main()
