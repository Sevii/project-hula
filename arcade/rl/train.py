"""Direct-action, on-policy Expedition training with a leave-one-out baseline."""

import json
from collections import defaultdict
from time import monotonic

import torch

from maze_loop_fuel import TOKENIZER_SHA
from maze_loop_fuel.rl.train import load, optimizer
from scripts.loop_fuel.schema import digest
from shared.optim import save_checkpoint
from shared.posttrain.rloo import compute_rloo_advantages

from . import manifest, replay
from .assessment import evaluate_split, paired
from .policy import DirectPolicy
from .probe import group_report, schedule


def reinforce(policy, opt, paths):
    """One optimizer step per world. Reject incomplete or mismatched trips."""
    if len(paths) < 2:
        raise ValueError("Expected a group of trajectories")
    starts = set()
    rewards = []
    for path in paths:
        record = path.record
        states = replay(record)
        if not states[-1].done or len(path.decisions) != len(states) - 1:
            raise ValueError("Incomplete trip")
        starts.add((states[0], record["seed"], record.get("world")))
        rewards.append(states[-1].score)
    if len(starts) != 1:
        raise ValueError("Group must share one scenario and world")

    advantages = compute_rloo_advantages(rewards)
    groups = defaultdict(list)
    for path, advantage in zip(paths, advantages, strict=True):
        if advantage:
            for d in path.decisions:
                # Forced choices have constant log probability zero.
                if len(d.choices) > 1:
                    groups[len(d.choices)].append((d, advantage))
    opt.zero_grad(set_to_none=True)
    norm = delta = loss_value = flops = 0.0
    tokens = 0
    for bucket in groups.values():
        bucket.sort(key=lambda row: len(row[0].prompt_ids))
        for start in range(0, len(bucket), policy.microbatch):
            ds, adv = zip(*bucket[start : start + policy.microbatch], strict=True)
            lengths = [len(d.prompt_ids) for d in ds]
            tokens += sum(lengths)
            width = max(lengths)
            flops += width * len(ds) * policy.model.cfg.training_flops_per_token(width)
            lp = policy.rescore(ds)
            before = lp.new_tensor([d.logp for d in ds])
            error = (lp.detach() - before).abs().max().item()
            if not error <= 0.005:
                raise RuntimeError(f"Sampling/replay probability mismatch: {error}")
            delta = max(delta, error)
            loss = -(lp * lp.new_tensor(adv)).sum() / len(paths)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite policy loss")
            loss.backward()
            loss_value += loss.item()
    if groups:
        norm = torch.nn.utils.clip_grad_norm_(
            policy.model.parameters(), 1.0, error_if_nonfinite=True
        ).item()
        if norm > 0:
            opt.step()
    return {
        "updated": norm > 0,
        "rewards": rewards,
        "advantages": advantages,
        "grad_norm": norm,
        "max_logp_delta": delta,
        "loss": loss_value,
        "train_inputs": tokens,
        "train_flops": flops,
    }


def run(args):
    checksum, entries = manifest.load(args.manifest)
    torch.set_num_threads(args.threads)
    model, tok, state = load(args.ckpt, "cpu", "torch")
    policy = DirectPolicy(model, tok, brief=args.brief)
    opt = optimizer(model, args.lr)
    cap = args.max_groups if args.max_groups is not None else 4 * args.updates
    recipe = {
        "version": "expedition-rloo-v1",
        "manifest": checksum,
        "tokenizer": TOKENIZER_SHA,
        "tiers": args.tiers,
        "samples": args.samples,
        "seed": args.seed,
        "brief": args.brief,
        "lr": args.lr,
        "updates": args.updates,
        "max_groups": cap,
        "every": args.every,
        "validation_limit": args.validation_limit,
        "settings": policy.kw,
        "device": "cpu",
        "threads": args.threads,
        "temperature": policy.temperature,
        "microbatch": policy.microbatch,
    }
    start = updates = inputs = 0
    flops = 0.0
    parent = digest(args.ckpt)
    if args.resume:
        if state.get("train_config") != recipe:
            raise ValueError("Resume requires the same manifest and recipe")
        start, updates = state["step"], state["posttrain_state"]["updates"]
        if start >= cap or updates >= args.updates:
            raise ValueError("Need an intermediate checkpoint to resume")
        opt.load_state_dict(state["optimizer_state_dict"])
        inputs, flops = state["tokens_seen"], state["cumulative_flops"]
        parent = state["posttrain_state"]["parent_sha256"]
    del state
    # Each group has an independent draw seed. Rebuilding the schedule reproduces
    # the remainder even if previous episodes ended at different times.
    streams = [schedule(entries, t, cap, args.seed) for t in args.tiers]
    starts = [next(streams[i % len(streams)]) for i in range(cap)]
    smoke = args.command == "smoke"
    config = dict(
        recipe, parent_sha256=parent, start_group=start, arch=model.ARCH, smoke=smoke
    )
    args.out.mkdir(parents=True)
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    began = monotonic()
    baseline = {}
    with (
        (args.out / "rollouts.jsonl").open("x") as log,
        (args.out / "validation.jsonl").open("x") as val,
    ):

        def check_progress():
            scores = evaluate_split(
                policy.greedy, entries, "val", args.tiers, args.validation_limit
            )
            for tier, report in scores.items():
                if tier in baseline:
                    report["change_from_run_start"] = paired(
                        baseline[tier], report["rows"]
                    )
                else:
                    baseline[tier] = report["rows"]
            print(
                json.dumps({"updates": updates, "tiers": scores}), file=val, flush=True
            )

        check_progress()
        for step, (entry, world, draw) in enumerate(starts[start:], start + 1):
            paths = policy.group(entry.island, world, args.samples, seed=draw)
            metrics = reinforce(policy, opt, paths)
            inputs += metrics["train_inputs"]
            flops += metrics["train_flops"]
            updates += int(metrics["updated"])
            row = dict(
                group_report(entry, draw, paths), step=step, updates=updates, **metrics
            )
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            complete = updates == args.updates
            if updates and (
                (metrics["updated"] and updates % args.every == 0)
                or complete
                or step == cap
            ):
                check_progress()
                if smoke:
                    break
                name = "ckpt_final.pt" if complete else f"step{step}.pt"
                save_checkpoint(
                    args.out / name,
                    model,
                    opt,
                    {"model": model.cfg.to_dict(), "train": recipe},
                    step,
                    inputs,
                    flops,
                    arch=model.ARCH,
                    posttrain_state={"updates": updates, "parent_sha256": parent},
                    extra_payload={"tokenizer_sha256": TOKENIZER_SHA},
                )
            if complete:
                break
    report = {
        "groups": step,
        "updates": updates,
        "target_met": complete,
        "train_inputs": inputs,
        "seconds_this_run": monotonic() - began,
    }
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    if not complete:
        raise RuntimeError(
            f"Stopped at group cap with {updates}/{args.updates} updates"
        )
    return report
