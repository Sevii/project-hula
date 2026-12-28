"""CLI for the development roster and the matched three-model comparison."""

import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer

from .bundle import DEFAULT, TOKENIZER, build, digest, load, save
from .runner import render, tokens
from .runs import native, preflight, run, verify
from .sandbox import Runtime
from .worlds import INTERFACES, prompt

ARCHES = ("prime", "hive", "raptor")


def parser():
    p = argparse.ArgumentParser(prog="hula-bench context", description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    for action in ("build", "audit", "probe", "run", "trial", "verify"):
        sub = commands.add_parser(action)
        sub.add_argument("--bundle", type=Path, default=DEFAULT)
        sub.add_argument("--tokenizer", type=Path, default=TOKENIZER)
        if action == "build":
            sub.add_argument("--seed", type=int, default=1729)
            sub.add_argument(
                "--books", type=Path, help="Reviewed development packets in JSONL"
            )
        if action in ("run", "trial", "probe"):
            sub.add_argument(
                "--runtime", choices=("podman", "docker"), default="podman"
            )
        if action in ("run", "trial", "audit"):
            sub.add_argument("--context", type=int, default=2028)
        if action in ("run", "trial", "verify"):
            sub.add_argument("--out", type=Path, required=True)
        if action in ("run", "trial"):
            sub.add_argument("--depth", type=int, default=9)
            sub.add_argument("--device", default="cpu")
            sub.add_argument("--kernels", choices=("torch", "custom"), default="torch")
            sub.add_argument("--resume", action="store_true")
        if action == "run":
            sub.add_argument(
                "--ckpt", type=Path, required=True, help="Trusted Hula checkpoint"
            )
            sub.add_argument(
                "--suite", choices=["conversation", "reading", "sandbox", *INTERFACES]
            )
            sub.add_argument(
                "--fixed", action="store_true", help="Only for --suite conversation"
            )
            sub.add_argument("--limit", type=int)
        if action == "trial":
            sub.add_argument(
                "--expected-roster", help="Refuse a different roster digest"
            )
            for arch in ARCHES:
                sub.add_argument(
                    "--" + arch,
                    type=Path,
                    required=True,
                    help="Trusted final M5 EMA checkpoint",
                )
    return p


def audit(cases, tok, context):
    sizes = defaultdict(list)
    for c in cases:
        track = c["track"]
        if track == "conversation":
            for path in c["paths"]:
                history = []
                for q, a in path:
                    history.append(("User", q))
                    sizes[track].append(len(tokens(tok, render(history))) + 20)
                    history.append(("Assistant", a))
        else:
            sandbox = track in INTERFACES
            text = prompt(c) if sandbox else c["prompt"]
            sizes[track].append(
                len(tokens(tok, render([("User", text)])))
                + (128 + 96 if sandbox else 8)
            )
    peaks = {key: max(v) for key, v in sizes.items()}
    if max(peaks.values()) > context:
        raise ValueError(f"Roster does not fit {context} tokens: {peaks}")
    return peaks


def select(cases, args):
    if args.fixed and args.suite != "conversation":
        raise ValueError("Use --fixed with --suite conversation")
    if args.limit is not None and args.limit < 1:
        raise ValueError("Expected positive limit")
    tracks = {"reading": ("synthetic", "books"), "sandbox": INTERFACES}.get(
        args.suite, (args.suite,)
    )
    return [c for c in cases if not args.suite or c["track"] in tracks][: args.limit]


def dispatch(args):
    if args.action == "build":
        return build(args.bundle, args.seed, args.tokenizer, args.books)
    meta, cases = load(args.bundle, args.tokenizer)
    tok = Tokenizer.from_file(str(args.tokenizer))
    tok.no_padding()
    tok.no_truncation()
    if args.action == "verify":
        return verify(args.out, cases, tok, meta)
    if args.action == "probe":
        return Runtime(args.runtime).probe(cases)
    roster = cases
    if args.action == "run":
        cases = select(cases, args)
    if args.action == "trial":
        if args.expected_roster and meta["roster"] != args.expected_roster:
            raise ValueError("Trial roster does not match the pinned digest")
        paths = {arch: getattr(args, arch) for arch in ARCHES}
        hashes = preflight(paths, meta["tokenizer"], args.context)
    peaks = audit(cases, tok, args.context)
    if args.action == "audit":
        return dict(meta, reference_prefix_plus_cap=peaks)

    runtime = None
    if any(c["track"] in INTERFACES for c in cases):
        runtime = Runtime(args.runtime)
        runtime.probe(roster)
    settings = {
        "bundle": meta,
        "context": args.context,
        "depth": args.depth,
        "device": args.device,
        "kernels": args.kernels,
        "runtime": args.runtime if runtime else None,
        "images": runtime.images if runtime else {},
        "fixed": getattr(args, "fixed", False),
    }
    if args.action == "run":
        policy = native(args.ckpt, tok, meta, args)
        return run(
            args.out,
            cases,
            tok,
            dict(settings, checkpoint=digest(args.ckpt)),
            policy,
            runtime,
            args.resume,
        )

    results = {}
    for arch, path in paths.items():
        if digest(path) != hashes[arch]:
            raise ValueError("Checkpoint changed after preflight")
        policy = native(path, tok, meta, args, arch)
        identity = dict(settings, arch=arch, checkpoints=hashes)
        output = args.out / arch
        run(output, cases, tok, identity, policy, runtime, args.resume)
        del policy
        results[arch] = verify(output, cases, tok, meta)
    report = dict(settings, checkpoints=hashes, results=results)
    save(args.out / "comparison.json", report)
    return report


def main(argv=None):
    p = parser()
    try:
        result = dispatch(p.parse_args(argv))
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        p.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0
