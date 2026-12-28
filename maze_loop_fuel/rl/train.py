"""On-policy REINFORCE with a leave-one-out baseline on common maze starts."""

import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

import torch
from tokenizers import Tokenizer

from models import load_model_from_ckpt
from scripts.loop_fuel.schema import check, digest, fingerprint
from shared.evaluation.runner import check_tokenizer
from shared.optim import save_checkpoint
from shared.posttrain.rloo import compute_rloo_advantages

from .. import PATH_A_SHA, TOKENIZER, TOKENIZER_SHA
from ..layouts import pack
from . import lua
from .boards import BOARDS_SHA, REWARDS_SHA, batch_id
from .environment import summarize
from .policy import Policy

VERSION = "maze_rl_v1"
MODES = ("direct", "guided", "lua")


@dataclass(frozen=True)
class Recipe:
    mode: str
    source: str = "mixed"
    steps: int = 30
    batch_size: int = 1
    group_size: int = 4
    microbatch: int = 2
    temperature: float = 1.0
    max_tokens: int = 640
    lr: float = 3e-6
    seed: int = 1729

    def __post_init__(self):
        check(self.mode in MODES, "Unknown policy mode")
        check(self.source in ("games", "pairs", "mixed"), "Unknown training source")
        check(self.steps > 0 and 0 < self.batch_size <= 600, "Invalid schedule")
        check(self.group_size >= 2 and self.microbatch >= 1, "Invalid RLOO group")
        check(
            0 < self.lr < 1 and 0 < self.temperature < math.inf,
            "Invalid lr or temperature",
        )
        check(self.max_tokens >= 1, "Invalid program limit")


def tokenizer():
    check(digest(TOKENIZER) == TOKENIZER_SHA, "Unexpected tokenizer")
    tok = Tokenizer.from_file(str(TOKENIZER))
    tok.no_padding()
    tok.no_truncation()
    return tok


def load(ckpt, device, kernels):
    tok = tokenizer()
    model, state = load_model_from_ckpt(ckpt, device, kernel_backend=kernels)
    check(
        check_tokenizer(model.cfg, state, TOKENIZER_SHA, tok)
        or digest(ckpt) == PATH_A_SHA,
        "Checkpoint lacks verified tokenizer provenance",
    )
    return model, tok, state


def optimizer(model, lr):
    return torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0
    )


def reinforce(policy, opt, rolls):
    """One update per group. Joint trajectory likelihood includes both twins.
    Ties cause no optimizer step, including no Adam momentum decay or weight drift.
    """
    rewards = [summarize(r.outcomes)["reward"] for r in rolls]
    check(len(rolls) >= 2 and all(math.isfinite(v) for v in rewards), "Invalid rewards")
    advantages = compute_rloo_advantages(rewards)
    # Different guided slots have different supports. Group by width before padding.
    groups = defaultdict(list)
    for roll, advantage in zip(rolls, advantages, strict=True):
        if advantage:
            for d in roll.decisions:
                groups[len(d.choices or ())].append((d, advantage))
    opt.zero_grad(set_to_none=True)
    loss_value = max_error = flops = 0.0
    inputs = 0
    for group in groups.values():
        group.sort(key=lambda item: len(item[0].prompt_ids))
        for i in range(0, len(group), policy.microbatch):
            chunk = group[i : i + policy.microbatch]
            ds, adv = zip(*chunk, strict=True)
            lengths = [len(d.prompt_ids) + len(d.gen_ids) - 1 for d in ds]
            inputs += sum(lengths)
            width = max(lengths)
            flops += width * len(ds) * policy.model.cfg.training_flops_per_token(width)
            logp = policy.rescore(ds)
            original = logp.new_tensor([d.logp for d in ds])
            err = (
                (logp.detach() - original).abs()
                / logp.new_tensor([len(d.gen_ids) for d in ds])
            ).max()
            # Cached BF16 and padded teacher forcing can differ slightly.
            check(
                err.item() <= (0.2 if policy.bf16 else 0.005),
                f"Policy changed during rescore (mean logp delta {err.item()})",
            )
            max_error = max(max_error, err.item())
            loss = -(logp * logp.new_tensor(adv)).sum() / len(rolls)
            check(torch.isfinite(loss).item(), "Nonfinite policy loss")
            loss.backward()
            loss_value += loss.item()
    norm = 0.0
    if groups:
        norm = torch.nn.utils.clip_grad_norm_(
            policy.model.parameters(), 1.0, error_if_nonfinite=True
        ).item()
        if norm > 0:
            opt.step()
    return {
        "rewards": rewards,
        "advantages": advantages,
        "updated": norm > 0,
        "loss": loss_value,
        "grad_norm": norm,
        "max_logp_delta": max_error,
        "train_inputs": inputs,
        "train_flops": flops,
    }


def write_json(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def train(
    roster,
    cfg,
    ckpt,
    out,
    *,
    device="cpu",
    kernels="torch",
    workers=2,
    save_every=10,
    resume=False,
    probe=False,
):
    check(
        save_every >= 1 and workers > 0, "Invalid checkpoint interval or worker count"
    )
    check(not (resume and probe), "Cannot resume a probe")
    if cfg.mode != "direct":
        lua.preflight()
    batches = roster.schedule(
        steps=cfg.steps, batch_size=cfg.batch_size, seed=cfg.seed, source=cfg.source
    )
    schedule = [batch_id(b) for b in batches]
    model, tok, state = load(ckpt, device, kernels)
    policy = Policy(
        model,
        tok,
        microbatch=cfg.microbatch,
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
    )
    opt = optimizer(model, cfg.lr)
    settings = {
        "version": VERSION,
        "recipe": asdict(cfg),
        "schedule": fingerprint(schedule),
        "holdouts": roster.holdouts.metadata(),
        "boards": BOARDS_SHA,
        "rewards": REWARDS_SHA,
        "tokenizer_sha256": TOKENIZER_SHA,
        "inference": policy.kw,
        "device": device,
        "kernels": kernels,
    }
    start = updates = inputs = 0
    flops = 0.0
    if resume:
        check(
            state["train_config"] == settings,
            "Resume requires the same recipe and roster",
        )
        opt.load_state_dict(state["optimizer_state_dict"])
        start, inputs, flops = (
            state["step"],
            state["tokens_seen"],
            state["cumulative_flops"],
        )
        updates = state["posttrain_state"]["updates"]
        check(0 < start < cfg.steps, "Expected an intermediate checkpoint")
    del state
    parent = digest(ckpt)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    check(not any(out.glob("*.pt")), "Run directory contains checkpoints")
    write_json(
        out / "config.json",
        dict(
            **settings,
            arch=model.ARCH,
            parent_sha256=parent,
            parent=str(ckpt),
            resume=resume,
            probe=probe,
            workers=workers,
            start=start,
        ),
    )
    started = time.monotonic()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    means = []
    stops = Counter()
    varied = 0
    with (out / "rollouts.jsonl").open("x") as log:
        for i in range(start, cfg.steps):
            # Index-based streams make resume independent of previous episode lengths.
            torch.manual_seed(cfg.seed + i)
            batch = batches[i]
            rolls = policy.rollout(cfg.mode, batch, cfg.group_size, workers=workers)
            reports = [r.report() for r in rolls]
            means.append(mean(r["reward"] for r in reports))
            varied += int(len({r["reward"] for r in reports}) > 1)
            for report in reports:
                stops.update(report["stops"])
            metrics = {} if probe else reinforce(policy, opt, rolls)
            inputs += metrics.get("train_inputs", 0)
            flops += metrics.get("train_flops", 0)
            updates += int(metrics.get("updated", False))
            step = i + 1
            row = dict(
                step=step,
                batch_id=schedule[i],
                starts=[pack(s.board, s.prefix) for s in batch],
                candidates=reports,
                seconds=time.monotonic() - started,
                **metrics,
            )
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(
                f"group {step}/{cfg.steps}  reward {means[-1]:.4f}  updates {updates}",
                flush=True,
            )
            if not probe and updates and (step % save_every == 0 or step == cfg.steps):
                name = "ckpt_final.pt" if step == cfg.steps else f"step{step}.pt"
                save_checkpoint(
                    out / name,
                    model,
                    opt,
                    {"model": model.cfg.to_dict(), "train": settings},
                    step,
                    inputs,
                    flops,
                    arch=model.ARCH,
                    posttrain_state={"updates": updates, "parent_sha256": parent},
                    extra_payload={"tokenizer_sha256": TOKENIZER_SHA},
                )
    summary = {
        "arch": model.ARCH,
        "mode": cfg.mode,
        "probe": probe,
        "groups_this_run": len(means),
        "mean_reward_this_run": mean(means),
        "groups_with_reward_variation": varied,
        "episode_stops_this_run": dict(stops),
        "cumulative_updates": updates,
        "train_inputs": inputs,
        "seconds": time.monotonic() - started,
        "peak_vram_bytes": torch.cuda.max_memory_allocated()
        if device == "cuda"
        else None,
    }
    write_json(out / "summary.json", summary)
    if not probe and updates == 0:
        raise RuntimeError(
            "No learning signal. Check rollouts.jsonl and try a stronger starting policy or guided mode."
        )
    return summary


def evaluate(
    roster,
    ckpt,
    out,
    mode,
    *,
    splits,
    limit=None,
    device="cpu",
    kernels="torch",
    microbatch=2,
    max_tokens=640,
    workers=2,
):
    """Greedy only. Generate one program before exposing it to any evaluation board."""
    if mode != "direct":
        lua.preflight()
    model, tok, state = load(ckpt, device, kernels)
    del state
    policy = Policy(model, tok, microbatch=microbatch, max_tokens=max_tokens)
    scores = {}
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    report = {
        "version": VERSION,
        "mode": mode,
        "arch": model.ARCH,
        "ckpt_sha256": digest(ckpt),
        "inference": policy.kw,
        "scores": scores,
        "limit": limit,
        "max_tokens": max_tokens,
    }
    with (out / "episodes.jsonl").open("x") as log:
        program = None
        for split in splits:
            starts = roster.evaluation(split, limit)
            if program is None:
                roll = policy.rollout(mode, starts, 1, greedy=True, workers=workers)[0]
                outcomes, program = roll.outcomes, roll.source
                if program is not None:
                    with (out / "candidate.lua").open("x") as f:
                        f.write(program)
                    report["eos"] = roll.eos
            else:
                outcomes = lua.evaluate_programs([program], starts, workers)[0]
            scores[split] = dict(**summarize(outcomes), batch_id=batch_id(starts))
            for start, result in zip(starts, outcomes, strict=True):
                print(
                    json.dumps(
                        dict(
                            split=split, start=pack(start.board, start.prefix), **result
                        )
                    ),
                    file=log,
                )
    write_json(out / "report.json", report)
    return report
