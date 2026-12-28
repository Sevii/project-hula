"""Run the fifteen small demonstrations, optionally saving a browser replay."""

import argparse
import json
import random
from pathlib import Path

from . import ACTION_KEYS
from .games import GAMES, play


def checkpoint_policy(args):
    import torch
    import torch.nn.functional as F
    from tokenizers import Tokenizer

    from models import load_model_from_ckpt
    from shared.benchmarks import resolve_depth_kwargs
    from shared.evaluation.manifest import digest
    from shared.evaluation.runner import check_tokenizer
    from shared.model_api import final_hidden
    from shared.posttrain.format import render_prefix

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    checksum = digest(args.tokenizer)
    if args.tokenizer_sha256 and args.tokenizer_sha256 != checksum:
        raise ValueError("Wrong tokenizer digest")
    device = torch.device(args.device)
    model, state = load_model_from_ckpt(args.ckpt, device, kernel_backend="torch")
    model.eval()
    if (
        not check_tokenizer(model.cfg, state, checksum, tokenizer)
        and not args.tokenizer_sha256
    ):
        raise ValueError("Legacy checkpoint requires the original --tokenizer-sha256")
    settings = resolve_depth_kwargs(model, args.depth)
    tokens = {}
    for key in ACTION_KEYS:
        ids = tokenizer.encode(key, add_special_tokens=False).ids
        if len(ids) != 1 or tokenizer.decode(ids) != key:
            raise ValueError(f"{key} must be one ordinary token")
        tokens[key] = ids[0]

    @torch.inference_mode()
    def choose(prompt, choices):
        text = render_prefix([{"role": "user", "content": prompt}])
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if tokenizer.decode(ids) != text or len(ids) + 1 > model.cfg.max_seq_len:
            raise ValueError("Prompt failed round-trip or exceeds checkpoint context")
        hidden, _ = final_hidden(model, torch.tensor([ids], device=device), **settings)
        weights = model.tok_emb.weight[[tokens[c] for c in choices]]
        scores = F.linear(hidden[0, -1], weights)
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite action score")
        return choices[int(scores.argmax().item())]

    meta = {
        "checkpoint": digest(args.ckpt),
        "tokenizer": checksum,
        "settings": settings,
        "device": str(device),
        "step": state.get("step"),
    }
    return choose, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--ckpt", type=Path, help="Trusted native Hula checkpoint")
    mode.add_argument(
        "--first", action="store_true", help="Always pick the first action"
    )
    p.add_argument("--seed", default=1729, type=int, help="Uniform baseline seed")
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--tokenizer-sha256")
    p.add_argument("--depth", type=int)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, help="New replay JSON file for the browser")
    args = p.parse_args()
    if args.ckpt:
        if not args.tokenizer:
            p.error("--ckpt requires --tokenizer")
        policy, meta = checkpoint_policy(args)
    elif args.first:

        def policy(prompt, choices):
            return choices[0]

        meta = {"baseline": "first"}
    else:
        rng = random.Random(args.seed)

        def policy(prompt, choices):
            return rng.choice(choices)

        meta = {"baseline": "uniform", "seed": args.seed}
    rows = []
    pairs = 0
    for game, spec in GAMES.items():
        runs = [play(game, stage, policy) for stage in range(len(spec["rounds"]))]
        rows.extend(runs)
        pairs += all(r["result"] == "won" for r in runs[1:])
        print(
            f"{spec['name']:15}",
            "  ".join(f"{r['moves']} ({r['result']})" for r in runs),
        )
    print(
        f"Won {sum(r['result'] == 'won' for r in rows)}/{len(rows)}. Both twins {pairs}/{len(GAMES)}."
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as f:
            json.dump(
                {"version": "arcade-demo-1", "policy": meta, "episodes": rows},
                f,
                indent=2,
            )
            f.write("\n")


if __name__ == "__main__":
    main()
