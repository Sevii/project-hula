"""Run a frozen Quick or Mid suite on any native Project Hula checkpoint."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from models import load_model_from_ckpt
from shared.bench import profile_model
from shared.model_api import evaluation_kwargs

from .manifest import context_length, digest, fingerprint, validate
from .report import summarize
from .sandbox import checked_image
from .scoring import evaluate_item


def check_checkpoint(cfg, state, manifest, tokenizer):
    required = context_length(manifest)
    if cfg.max_seq_len < required:
        raise ValueError(f"Manifest needs {required} positions, checkpoint supports {cfg.max_seq_len}")
    check_tokenizer(cfg, state, manifest["tokenizer"], tokenizer)


def check_tokenizer(cfg, state, expected_hash, tokenizer):
    """Validate every available checkpoint source of tokenizer identity."""
    if cfg.vocab_size != tokenizer.get_vocab_size():
        raise ValueError("Checkpoint vocabulary incompatible with manifest")
    training = state.get("train_config", {})
    prov = state.get("provenance") if isinstance(state.get("provenance"), dict) else {}
    for source in (state, training, prov):
        checksum = source.get("tokenizer_sha256")
        if checksum is not None and checksum != expected_hash:
            raise ValueError("Checkpoint tokenizer checksum mismatch")
    trained_tokenizer = training.get("tokenizer_path")
    if (
        trained_tokenizer
        and Path(trained_tokenizer).is_file()
        and digest(Path(trained_tokenizer)) != expected_hash
    ):
        raise ValueError("Checkpoint training tokenizer differs from evaluation tokenizer")
    return bool(
        state.get("tokenizer_sha256")
        or training.get("tokenizer_sha256")
        or prov.get("tokenizer_sha256")
        or (trained_tokenizer and Path(trained_tokenizer).is_file())
    )


@torch.inference_mode()
def run(args):
    started = time.perf_counter()
    ckpt = Path(args.ckpt)
    suite = args.suite
    manifest = json.loads(args.manifest.read_text())
    items = validate(manifest, suite)
    if args.tokenizer and digest(args.tokenizer) != manifest["tokenizer"]:
        raise ValueError("Tokenizer differs from the frozen manifest")
    tokenizer = Tokenizer.from_str(manifest["tokenizer_json"])
    device = torch.device(args.device)
    model, state = load_model_from_ckpt(ckpt, device)
    check_checkpoint(model.cfg, state, manifest, tokenizer)
    step = state.get("step", 0)
    output = (args.output or ckpt.parent) / "eval" / str(step) / suite / str(time.time_ns())
    output.mkdir(parents=True, exist_ok=False)
    meta = {key: state.get(key, 0) for key in ("tokens_seen", "cumulative_flops")}
    del state
    mid = suite == "mid"
    arch = getattr(model, "ARCH", "loop30")
    loop30_gated = arch == "loop30" and model.cfg.mode == "two_pass_gated"
    probeloop_active = arch == "probeloop50" and model.cfg.mode in ("probe", "random_probe")
    code = Path(__file__).resolve().parents[2]
    summary = dict(
        **meta,
        arch=arch,
        suite=suite,
        version=manifest["version"],
        context_length=context_length(manifest),
        inference=evaluation_kwargs(model),
        ts=time.time(),
        step=step,
        ckpt=str(ckpt),
        checkpoint_hash=digest(ckpt),
        manifest_hash=digest(args.manifest),
        tokenizer=manifest["tokenizer"],
        code_hash=fingerprint(
            {
                str(f.relative_to(code)): digest(f)
                for folder in ("shared", "models")
                if (code / folder).exists()
                for f in (code / folder).rglob("*.py")
            }
        ),
        model_mode=model.cfg.mode,
        n_items=len(items),
        overlap=manifest["overlap"],
        output=str(output),
        device=str(device),
        torch_version=torch.__version__,
        sandbox_image=args.sandbox_image,
    )
    rows = []
    phases = {"normal_learned": items}
    grid = [x for x in items if x["group"].startswith("grid/")]
    if loop30_gated:
        phases["disable_p2"] = grid
        if mid:
            phases.update(p2_mean=grid, p2_shuffle=grid)
    elif probeloop_active:
        phases["scramble_s"] = grid
        if mid:
            phases["zero_u"] = grid
    print(f"Starting {suite} ({arch}) on {device} → {output}", flush=True)
    scoring_start = time.perf_counter()
    image = checked_image(args.sandbox_image)
    means = None
    file = output / "items.jsonl"
    with (
        torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
        file.open("x") as fh,
    ):
        summary["profile"] = profile_model(model, device, suite)
        if loop30_gated:
            from models.loop30.eval import calibrate_gate_means

            calibration = {
                d: [(torch.tensor([ids], device=device), None)] for d, ids in manifest["calibration"].items()
            }
            if mid:
                means = calibrate_gate_means(model, calibration, device)
                summary["gate_means"] = means
            summary["local_attn_mass"] = model.measure_pass2_local_attention_mass(calibration["prose"][0][0])
        for condition, subset in phases.items():
            for idx, item in enumerate(subset):
                if idx % 250 == 0:
                    print(f"{condition} {idx}/{len(subset)}", flush=True)
                row = evaluate_item(model, tokenizer, item, device, image, condition, means, mid)
                if item["group"] == "prose":
                    row["prefix_text"] = tokenizer.decode(item["prefix"])
                print(json.dumps(row, allow_nan=False), file=fh)
                rows.append(row)
    summary.update(summarize(rows), items_hash=digest(file))
    summary["execution"] = "available" if "pass_at_1" in summary["metrics"]["python"] else "unavailable"
    summary["elapsed_s"] = time.perf_counter() - started
    summary["evaluation_s"] = time.perf_counter() - scoring_start
    summary["diagnostic_s"] = sum(r.get("diagnostic_s", 0) for r in rows)
    report = json.dumps(summary, allow_nan=False)
    (output / "summary.json").write_text(report + "\n")
    with ((args.output or ckpt.parent) / "evals.jsonl").open("a") as f:
        print(report, file=f)
    print(f"{suite} completed in {summary['elapsed_s']:.1f}s. Python execution {summary['execution']}.")
    for name in ("deep", "shallow", "synth/id", "synth/ood", "gym", "babi", "lambada", "code", "python"):
        print(name, summary["metrics"][name])
    print(output)
    return summary
