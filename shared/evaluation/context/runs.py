"""Run identity, native checkpoints and offline transcript verification."""

import json
from pathlib import Path
from time import monotonic

from .bundle import digest, fingerprint, save
from .runner import episode, summarize, tokens


def revision():
    root = Path(__file__).parent
    return fingerprint({p.name: digest(p) for p in root.glob("*.py")})


def check_m5(state, arch, checksum, budget):
    config = state.get("train_config", {})
    if (
        state.get("arch") != "mantis_" + arch
        or config.get("stage") != "m5_alignment_sft"
        or state.get("is_ema") is not True
        or state.get("step", 0) <= 0
        or state["step"] != config.get("steps")
        or config.get("tokenizer_sha256") != checksum
        or state["model_config"]["max_seq_len"] < budget
    ):
        raise ValueError(
            f"{arch}: expected final M5 alignment EMA, matching architecture, tokenizer and context"
        )


def preflight(paths, checksum, budget):
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise ValueError("Trial waiting for final checkpoints: " + ", ".join(missing))
    import torch

    hashes = {}
    for arch, path in paths.items():
        state = torch.load(path, map_location="meta", weights_only=False)
        check_m5(state, arch, checksum, budget)
        hashes[arch] = digest(path)
    return hashes


def native(path, tokenizer, meta, args, arch=None):
    import torch

    from models import load_model_from_ckpt
    from shared.benchmarks import resolve_depth_kwargs
    from shared.benchmarks.sampling import decode_batch
    from shared.evaluation.runner import check_tokenizer

    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(2)
    model, state = load_model_from_ckpt(path, device, kernel_backend=args.kernels)
    if arch:
        check_m5(state, arch, meta["tokenizer"], args.context)
    if not check_tokenizer(model.cfg, state, meta["tokenizer"], tokenizer):
        raise ValueError("Checkpoint has no verified tokenizer")
    if model.cfg.max_seq_len < args.context:
        raise ValueError("Requested window exceeds checkpoint capacity")
    settings = resolve_depth_kwargs(model, args.depth)
    model.eval()

    def policy(text, cap, code):
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            gen = decode_batch(
                model,
                tokenizer,
                tokens(tokenizer, text),
                "context",
                device,
                cap=cap,
                stops=[] if code else ["\n"],
                inference=settings,
            )[0]
        return {
            "text": gen["completion"],
            "new_tokens": gen["new_tokens"],
            "stop": gen["stop"],
        }

    return policy


def replay(case, item, tok, budget, fixed):
    turns = iter(item["turns"])
    current = None

    def policy(text, cap, code):
        nonlocal current
        current = next(turns, None)
        if current is None:
            raise ValueError("Incomplete episode transcript")
        return {key: current[key] for key in ("text", "new_tokens", "stop")}

    class Recorded:
        @staticmethod
        def observe(case, source):
            return current["observation"]

    expected = episode(case, policy, tok, budget, Recorded(), fixed)
    if expected != item:
        raise ValueError(f"Replay mismatch for {case['id']}")
    return expected


def verify(out, cases, tok, meta):
    run = json.loads((out / "run.json").read_text())
    if (
        run["bundle"] != meta
        or run["revision"] != revision()
        or len(set(run["ids"])) != len(run["ids"])
    ):
        raise ValueError("Different bundle or runner revision")
    indexed = {c["id"]: c for c in cases}
    items = []
    for key in run["ids"]:
        if key not in indexed:
            raise ValueError("Unknown case")
        item = json.loads((out / "items" / f"{key}.json").read_text())
        items.append(replay(indexed[key], item, tok, run["context"], run["fixed"]))
    summary = dict(summarize(items), transcript_hash=fingerprint(items))
    if summary != json.loads((out / "summary.json").read_text()):
        raise ValueError("Summary mismatch")
    return summary


def run(out, cases, tok, identity, policy, runtime, resume):
    config = dict(identity, revision=revision(), ids=[c["id"] for c in cases])
    manifest = out / "run.json"
    if out.exists():
        if not resume or json.loads(manifest.read_text()) != config:
            raise ValueError(
                f"{out} already exists. Resume requires identical settings."
            )
    else:
        out.mkdir(mode=0o700, parents=True)
        (out / "items").mkdir()
        save(manifest, config)
    items = []
    started = monotonic()
    for c in cases:
        path = out / "items" / (c["id"] + ".json")
        if path.exists():
            item = replay(
                c, json.loads(path.read_text()), tok, config["context"], config["fixed"]
            )
        else:
            item = episode(c, policy, tok, config["context"], runtime, config["fixed"])
            save(path, item)
        items.append(item)
        if len(items) % 25 == 0:
            print(
                f"{out}: {len(items)}/{len(cases)} after {monotonic() - started:.1f}s",
                flush=True,
            )
    summary = dict(summarize(items), transcript_hash=fingerprint(items))
    save(out / "summary.json", summary)
    return summary
