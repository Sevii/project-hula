"""Restore trusted training checkpoints and protect run directories against retries."""

import fcntl
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import MISSING, fields, is_dataclass
from pathlib import Path

import torch

from shared.optim import ModelEMA, restore_rng_state


@contextmanager
def locked_run(cfg):
    directory = Path(cfg.runs_dir) / cfg.run_name
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(directory.iterdir()):
            if (
                not cfg.resume_from
                or Path(cfg.resume_from).resolve().parent != directory.resolve()
            ):
                raise FileExistsError(
                    f"Nonempty run directory {directory}. Choose a fresh run name or resume explicitly."
                )
            if (directory / "summary.json").exists():
                raise FileExistsError(
                    "Completed run. Use a new --run-name to branch from a checkpoint."
                )
        yield directory
    finally:
        os.close(fd)


def load_checkpoint(path, *, arch="kestrel25"):
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    required = {
        "model_state_dict",
        "train_config",
        "optimizer_state_dict",
        "schedule_state",
        "loader_state",
        "rng_state",
        "tokens_seen",
        "cumulative_flops",
        "step",
    }
    if (
        state.get("arch") != arch
        or state.get("is_ema")
        or not required.issubset(state)
    ):
        name = "Kestrel" if arch == "kestrel25" else arch
        raise ValueError(f"Expected a resumable raw {name} training checkpoint")
    return state


def restore(cfg, state, manifest_sha, model, optimizer, loader, schedule, device):
    ignore = {"run_name", "runs_dir", "resume_from", "log_every", "ckpt_every"}
    current = cfg.to_dict()
    saved = state["train_config"]
    defaults = (
        {f.name: f.default for f in fields(cfg) if f.default is not MISSING}
        if is_dataclass(cfg)
        else {}
    )
    changed = [
        key
        for key in current
        if key not in ignore
        and (
            current[key] != saved[key]
            if key in saved
            else (key not in defaults or current[key] != defaults[key])
        )
    ]
    if changed or state.get("manifest_sha256") != manifest_sha:
        raise ValueError(f"Checkpoint settings or dataset changed: {changed}")
    step = state["step"]
    if not 0 <= step <= len(schedule) or state["schedule_state"] != {
        **schedule.state_dict(),
        "cursor": step,
    }:
        raise ValueError("Incompatible depth schedule or checkpoint step")
    tokens = 0
    for _ in range(step):
        tokens += cfg.current_batch_tokens(tokens)
    if tokens != state["tokens_seen"]:
        raise ValueError("Checkpoint step and token count disagree")
    if step:
        previous = tokens - state["loader_state"]["global_batch_seqs"] * cfg.seq_len
    else:
        previous = 0
    expected = {
        "full": previous >= cfg.easy_split_end_tokens,
        "ramped": previous >= cfg.batch_ramp_tokens,
        "cooldown": previous >= cfg.stable_end_tokens,
    }
    flags = state.get("curriculum_state", expected)
    if flags != expected:
        raise ValueError("Inconsistent checkpoint curriculum flags")
    expected_weights = (
        cfg.cooldown_domain_weights if flags["cooldown"] else cfg.domain_weights
    )
    if state["loader_state"]["weights"] != expected_weights:
        raise ValueError("Checkpoint has the wrong domain weights for its phase")
    if bool(state.get("ema_state")) != (flags["cooldown"] and cfg.use_ema):
        raise ValueError("Missing or unexpected EMA state")
    model.load_state_dict(state["model_state_dict"])
    optimizer.load_state_dict(state["optimizer_state_dict"])
    schedule.load_state_dict(state["schedule_state"])
    loader.load_state_dict(state["loader_state"])
    if loader.single_pass and loader.state_dict() != state["loader_state"]:
        raise ValueError("Incompatible saved stream state")
    if loader.global_batch_seqs * cfg.seq_len != cfg.current_batch_tokens(previous):
        raise ValueError("Incompatible checkpoint batch size")
    if loader.single_pass and (
        sum(loader.rows_used.values()) * cfg.seq_len != tokens
        or state["loader_state"]["queue"]
    ):
        raise ValueError("Invalid checkpoint row counters")
    ema = None
    if cfg.use_ema and flags["cooldown"]:
        ema = ModelEMA(model, decay=cfg.ema_decay)
        ema.load_state_dict(state["ema_state"], device=device)
    restore_rng_state(state["rng_state"])
    return flags, ema


def continue_logs(directory, step, final, *, arch="kestrel25"):
    """Back up interrupted logs before redoing any steps past the saved state."""
    if (directory / "ckpt_final.pt").exists() and not final:
        raise ValueError(
            "A later final checkpoint exists. Resume that file or branch into a new run."
        )
    stable = directory / "ckpt_stable.pt"
    if stable.exists() and load_checkpoint(stable, arch=arch)["step"] > step:
        raise ValueError(
            "A later stable checkpoint exists. Use a fresh --run-name to branch."
        )
    if any(
        int(path.stem.split("_")[-1]) > step
        for path in directory.glob("ckpt_step_*.pt")
    ):
        raise ValueError("A later checkpoint exists. Use a fresh --run-name to branch.")
    backup = Path(tempfile.mkdtemp(prefix=f"before-resume-{step}-", dir=directory))
    for filename in ("config.json", "metrics.jsonl", "evals.jsonl"):
        path = directory / filename
        if not path.exists():
            continue
        shutil.copy2(path, backup / filename)
        if filename == "config.json":
            continue
        tmp = path.with_suffix(".tmp")
        with path.open("rb") as source, tmp.open("wb") as dest:
            for line in source:
                if not line.endswith(b"\n"):
                    break
                if json.loads(line)["step"] <= step - int(final):
                    dest.write(line)
        tmp.replace(path)
