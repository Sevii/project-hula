"""Compare base Mantis checkpoints with the same prompts, graders and cycle counts."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch
from tokenizers import Tokenizer

from maze_loop_fuel import TOKENIZER_SHA
from maze_loop_fuel.evaluate import fresh
from models import load_model_from_ckpt
from models.mantis_turbo.eval import eval_lua_exec, eval_prontoqa_pairs
from scripts.eval_maze_mantis_baseline import _fit_compass_shortcut
from shared.bench import profile_model
from shared.benchmarks import resolve_depth_kwargs
from shared.evaluation import maze
from shared.evaluation.manifest import digest
from shared.evaluation.maze.runner import model_policy
from shared.evaluation.runner import check_tokenizer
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
)


def validate_torus_mode(model, torus_mode: str | None) -> str | None:
    if torus_mode is None:
        return None
    if getattr(model, "ARCH", None) != "termite35":
        raise ValueError(f"--torus-mode requires termite35, got {getattr(model, 'ARCH', None)!r}")
    return torus_mode


def validate_stack_mode(model, stack_mode: str | None) -> str | None:
    if stack_mode is None:
        return None
    if getattr(model, "ARCH", None) != "nautilus24":
        raise ValueError(f"--stack-mode requires nautilus24, got {getattr(model, 'ARCH', None)!r}")
    return stack_mode


def validate_phase_mode(model, phase_mode: str | None) -> str | None:
    if phase_mode is None:
        return None
    if getattr(model, "ARCH", None) != "firefly27":
        raise ValueError(f"--phase-mode requires firefly27, got {getattr(model, 'ARCH', None)!r}")
    return phase_mode


def validate_op_mode(model, op_mode: str | None) -> str | None:
    if op_mode is None:
        return None
    if getattr(model, "ARCH", None) != "cuttlefish31":
        raise ValueError(f"--op-mode requires cuttlefish31, got {getattr(model, 'ARCH', None)!r}")
    return op_mode


def validate_skeptic_mode(model, skeptic_mode: str | None) -> str | None:
    if skeptic_mode is None:
        return None
    if getattr(model, "ARCH", None) != "scorpion32":
        raise ValueError(f"--skeptic-mode requires scorpion32, got {getattr(model, 'ARCH', None)!r}")
    return skeptic_mode


def validate_canvas_mode(model, canvas_mode: str | None) -> str | None:
    if canvas_mode is None:
        return None
    if getattr(model, "ARCH", None) != "portia28":
        raise ValueError(f"--canvas-mode requires portia28, got {getattr(model, 'ARCH', None)!r}")
    return canvas_mode


def validate_decode_mode(model, decode_mode: str | None) -> str | None:
    if decode_mode is None:
        return None
    if getattr(model, "ARCH", None) != "sidewinder36":
        raise ValueError(f"--decode-mode requires sidewinder36, got {getattr(model, 'ARCH', None)!r}")
    return decode_mode


def validate_piston_mode(model, piston_mode: str | None) -> str | None:
    if piston_mode is None:
        return None
    if getattr(model, "ARCH", None) != "pistolshrimp26":
        raise ValueError(f"--piston-mode requires pistolshrimp26, got {getattr(model, 'ARCH', None)!r}")
    return piston_mode


def validate_smc_mode(model, smc_mode: str | None) -> str | None:
    if smc_mode is None:
        return None
    if getattr(model, "ARCH", None) != "archerfish33":
        raise ValueError(f"--smc-mode requires archerfish33, got {getattr(model, 'ARCH', None)!r}")
    return smc_mode


def validate_grad_mode(model, grad_mode: str | None) -> str | None:
    if grad_mode is None:
        return None
    if getattr(model, "ARCH", None) != "bombardier30":
        raise ValueError(f"--grad-mode requires bombardier30, got {getattr(model, 'ARCH', None)!r}")
    return grad_mode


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


def navigation(
    model,
    tok,
    device,
    depth,
    boards,
    extra,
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
    settings = resolve_depth_kwargs(model, depth)
    if compare_options is not None:
        settings["compare_options"] = compare_options
    if torus_mode is not None:
        settings["torus_mode"] = torus_mode
    if stack_mode is not None:
        settings["stack_mode"] = stack_mode
    if phase_mode is not None:
        settings["phase_mode"] = phase_mode
    if op_mode is not None:
        settings["op_mode"] = op_mode
    if skeptic_mode is not None:
        settings["skeptic_mode"] = skeptic_mode
    if canvas_mode is not None:
        settings["canvas_mode"] = canvas_mode
    if decode_mode is not None:
        settings["decode_mode"] = decode_mode
    if piston_mode is not None:
        settings["piston_mode"] = piston_mode
    if smc_mode is not None:
        settings["smc_mode"] = smc_mode
    if grad_mode is not None:
        settings["grad_mode"] = grad_mode
    policy = model_policy(model, tok, device, settings=settings)
    decisions = []

    def record(goal, history, choices):
        move = policy(goal, history, choices)
        decisions.append((tuple(choices), move))
        return move

    four = [maze.play(b, record) for b in boards]
    actions = Counter(action for _, action in decisions)
    legal = [maze.play(b, record, legal_only=True) for b in boards]
    probes = [maze.recovery(b, record) for b in boards if b.size > 2]
    generated = maze.metrics([maze.play(b, policy) for b in extra])
    # The additional boards have no counterfactual twins.
    for key in ("pairs", "pairs_solved"):
        del generated[key]
    return {
        "four": maze.metrics(four),
        "four_actions": dict(actions),
        "legal": maze.metrics(legal),
        "recovery": maze.recovery_metrics(probes),
        "fixed_priority_tiny": _fit_compass_shortcut(decisions),
        "fresh": generated,
    }


def write_report(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cycles", type=int, nargs="+", default=[6, 9, 12])
    p.add_argument("--limit", type=int, default=200, help="Per split, measured in pairs or Lua programs")
    p.add_argument("--pairs", type=Path, default=Path.home() / "Projects/trainingdata/trapdoor24_icot")
    p.add_argument("--lua", type=Path, default=Path("data/loop_fuel/lua_eval_v1/eval"))
    p.add_argument("--tokenizer", type=Path, default=Path("data/lua_sft/tokenizer.json"))
    p.add_argument("--pilot", type=Path, default=Path("maze_loop_fuel/outputs/pilot"))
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
    args = p.parse_args()
    args.pilot = args.pilot.expanduser()
    if args.limit < 1 or min(args.cycles) < 0 or len(set(args.cycles)) != len(args.cycles):
        p.error("Expected a positive sample size and distinct nonnegative cycle counts")
    if digest(args.tokenizer) != TOKENIZER_SHA:
        p.error("Wrong tokenizer for the frozen suites")
    tok = Tokenizer.from_file(str(args.tokenizer))
    tok.no_padding()
    tok.no_truncation()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.type == "cuda"
    kernels = "custom" if cuda else "torch"
    pairs = {k: args.pairs / f"prontoqa_{k}_pairs.jsonl" for k in ("test_in_range", "test_depth")}
    lua = {k: args.lua / f"{k}.jsonl" for k in ("val_id", "test_ood")}
    inputs = [
        *pairs.values(),
        *lua.values(),
        args.pilot / "boards.jsonl",
        Path("docs/maze_simulator/boards.js"),
    ]
    boards = maze.suite()
    extra = fresh(args.pilot, 36)
    report = {
        "device": torch.cuda.get_device_name() if cuda else "cpu",
        "torch": str(torch.__version__),
        "precision": "bf16" if cuda else "fp32",
        "kernels": kernels,
        "tokenizer": TOKENIZER_SHA,
        "inputs": {f.name: digest(f) for f in inputs},
        "limit": args.limit,
        "maze": maze.VERSION,
        "maze_baselines": {k: v["overall"] for k, v in maze.baselines(boards).items()},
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
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ckpt in args.checkpoints:
        model, state = load_model_from_ckpt(ckpt, device, kernel_backend=kernels)
        if model.ARCH not in MANTIS_ARCHES:
            raise ValueError(f"Expected a Mantis checkpoint, got {model.ARCH}")
        check_tokenizer(model.cfg, state, TOKENIZER_SHA, tok)
        compare_options = build_compare_options(
            model,
            tie_writes=args.tie_writes,
            disable_expert_offsets=args.disable_expert_offsets,
        )
        torus_mode = validate_torus_mode(model, args.torus_mode)
        stack_mode = validate_stack_mode(model, args.stack_mode)
        phase_mode = validate_phase_mode(model, args.phase_mode)
        op_mode = validate_op_mode(model, args.op_mode)
        skeptic_mode = validate_skeptic_mode(model, args.skeptic_mode)
        canvas_mode = validate_canvas_mode(model, args.canvas_mode)
        decode_mode = validate_decode_mode(model, args.decode_mode)
        piston_mode = validate_piston_mode(model, args.piston_mode)
        smc_mode = validate_smc_mode(model, args.smc_mode)
        grad_mode = validate_grad_mode(model, args.grad_mode)
        row = {
            "arch": model.ARCH,
            "ckpt": str(ckpt),
            "checkpoint_hash": digest(ckpt),
            "params": sum(t.numel() for t in model.parameters()),
            "step": state["step"],
            "tokens_seen": state.get("tokens_seen"),
            "sweep": {},
        }
        del state
        report["models"].append(row)
        for c in args.cycles:
            start = time.perf_counter()
            print(f"{model.ARCH} C={c} evaluating", flush=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda):
                profile = profile_model(model, device, "quick", depth=c)
                nav = navigation(
                    model,
                    tok,
                    device,
                    c,
                    boards,
                    extra,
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
            reasoning = {
                k: eval_prontoqa_pairs(
                    model,
                    tok,
                    path,
                    cycles=c,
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
                    max_pairs=args.limit,
                    device=device,
                )
                for k, path in pairs.items()
            }
            execution = {
                k: eval_lua_exec(
                    model,
                    tok,
                    path,
                    cycles=c,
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
                    max_items=args.limit,
                    device=device,
                )
                for k, path in lua.items()
            }
            if any(v["n_pairs"] != args.limit for v in reasoning.values()) or any(
                v["n_items"] != args.limit for v in execution.values()
            ):
                raise ValueError("A split is smaller than the requested sample")
            row["sweep"][str(c)] = {
                "prontoqa": reasoning,
                "lua_exec": execution,
                "navigation": nav,
                "profile": profile,
                "elapsed_s": round(time.perf_counter() - start, 2),
            }
            write_report(args.out.with_suffix(".partial.json"), report)
            print(
                f"{model.ARCH} C={c} paired {reasoning['test_in_range']['paired_acc']:.1%} / "
                f"{reasoning['test_depth']['paired_acc']:.1%}, Lua {execution['val_id']['exact_match']:.1%} / "
                f"{execution['test_ood']['exact_match']:.1%}, mazes {nav['four']['solved']}/{len(boards)}, "
                f"fresh {nav['fresh']['solved']}/{len(extra)} ({time.perf_counter() - start:.1f}s)",
                flush=True,
            )
        del model
    args.out.with_suffix(".partial.json").replace(args.out)


if __name__ == "__main__":
    main()
