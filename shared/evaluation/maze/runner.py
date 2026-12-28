"""Run the tiny MazeEval diagnostic on a native Hula checkpoint."""

import json
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from models import load_model_from_ckpt
from shared.benchmarks import resolve_depth_kwargs
from shared.model_api import evaluation_kwargs, final_hidden
from shared.posttrain.format import render_prefix

from ..manifest import digest, fingerprint
from ..runner import check_tokenizer
from . import (
    DIRECTIONS,
    VERSION,
    baselines,
    play,
    recovery,
    recovery_metrics,
    suite,
    summarize,
)


def prompt(goal, history):
    lines = [
        (
            f"Reach ({goal[0]},{goal[1]}). Move one cell. N decreases y, E increases x, "
            "S increases y, W decreases x."
        ),
        "Numbers show open cells before a wall. 0 means blocked. Avoid loops.",
        "Reply with N, E, S or W.",
        "(x,y) N E S W move",
    ]
    for turn in history:
        x, y = turn["position"]
        distances = " ".join(str(turn["view"][d]) for d in DIRECTIONS)
        action = " " + turn["action"] if "action" in turn else ""
        lines.append(f"({x},{y}) {distances}{action}")
    return render_prefix([{"role": "user", "content": "\n".join(lines)}])


def model_policy(model, tokenizer, device, *, settings=None):
    """Score all four letters at the final exit, masking only in the assisted run."""
    tokenizer.no_padding()
    tokenizer.no_truncation()
    token_ids = {}
    for d in DIRECTIONS:
        ids = tokenizer.encode(d, add_special_tokens=False).ids
        if len(ids) != 1 or tokenizer.decode(ids) != d:
            raise ValueError(f"Direction {d} must be one ordinary token")
        token_ids[d] = ids[0]
    settings = evaluation_kwargs(model) if settings is None else dict(settings)
    if (
        getattr(model, "ARCH", None) == "mantis_raptor_memory"
        and "decode_token" not in settings
        and "events" not in settings
    ):
        vocab = tokenizer.get_vocab_size()
        pieces = [tokenizer.decode([i], skip_special_tokens=False) for i in range(vocab)]
        settings["decode_token"] = pieces.__getitem__

    def choose(goal, history, choices):
        text = prompt(goal, history)
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if tokenizer.decode(ids) != text:
            raise ValueError("Maze prompt failed tokenizer round-trip")
        if len(ids) + 1 > model.cfg.max_seq_len:
            raise ValueError("Maze history exceeds checkpoint context")
        hidden, _ = final_hidden(model, torch.tensor([ids], device=device), **settings)
        logits = F.linear(hidden[0, -1], model.tok_emb.weight)
        scores = logits[[token_ids[d] for d in choices]]
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite direction scores")
        return choices[int(scores.argmax().item())]

    return choose


@torch.inference_mode()
def run(args):
    started = time.perf_counter()
    mazes = suite()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    checksum = digest(args.tokenizer)
    if args.tokenizer_sha256 and args.tokenizer_sha256 != checksum:
        raise ValueError("Wrong tokenizer digest")
    kernels = getattr(args, "kernels", "torch")
    depth = getattr(args, "depth", None)
    model, state = load_model_from_ckpt(
        args.ckpt, device, kernel_backend=kernels if device.type == "cuda" else "torch"
    )
    settings = resolve_depth_kwargs(model, depth)
    verified = check_tokenizer(model.cfg, state, checksum, tokenizer)
    if not verified and not args.tokenizer_sha256:
        raise ValueError("Legacy checkpoint: specify the original --tokenizer-sha256")
    step = state.get("step", 0)
    del state
    out = (args.output or args.ckpt.parent) / "eval" / str(step) / VERSION / str(time.time_ns())
    summary = {
        "version": VERSION,
        "ckpt": str(args.ckpt),
        "checkpoint_hash": digest(args.ckpt),
        "step": step,
        "arch": getattr(model, "ARCH", "loop30"),
        "mode": model.cfg.mode,
        "inference": settings,
        "kernels": kernels,
        "device": str(device),
        "context_length": model.cfg.max_seq_len,
        "torch_version": torch.__version__,
        "tokenizer": checksum,
        "tokenizer_provenance": "checkpoint" if verified else "explicit",
        "maze_hash": fingerprint(
            [(m.start, m.goal, sorted((p, sorted(q)) for p, q in m.edges.items())) for m in mazes]
        ),
        "code_hash": fingerprint({p.name: digest(p) for p in Path(__file__).parent.glob("*.py")}),
        "baselines": baselines(mazes),
    }
    policy = model_policy(model, tokenizer, device, settings=settings)
    out.mkdir(parents=True, exist_ok=False)
    with (
        torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
        (out / "items.jsonl").open("x") as file,
    ):
        for name, legal_only in (("four", False), ("legal", True)):
            rows = []
            for maze in mazes:
                row = play(maze, policy, legal_only=legal_only)
                rows.append(row)
                print(json.dumps(dict(condition=name, **row), allow_nan=False), file=file)
            summary[name] = summarize(rows)
            summary[name]["actions"] = Counter(h["action"] for r in rows for h in r["history"])
            print(name, summary[name]["overall"], flush=True)
        probes = [recovery(m, policy) for m in mazes if m.size > 2]
        summary["recovery"] = recovery_metrics(probes)
        print("recovery", summary["recovery"])
        with (out / "recovery.jsonl").open("x") as probes_file:
            for probe in probes:
                print(json.dumps(probe, allow_nan=False), file=probes_file)
    summary["elapsed_s"] = time.perf_counter() - started
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(out)
    return summary
