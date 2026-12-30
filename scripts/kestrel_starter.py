"""Build and check the matched 100M Kestrel pilots. Called by the single-H100 supervisor."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import torch
from tokenizers import Tokenizer

from models.kestrel25.bench import _kestrel_kernels
from models.kestrel25.config import KESTREL25_EXACT_PARAMS, Kestrel25TrainConfig
from models.kestrel25.data import verify_manifest
from models.kestrel25.model import Kestrel25Transformer
from models.kestrel25.train import run_training
from shared.evaluation.manifest import digest, fingerprint
from shared.spectral_graft.cohorts import build_cohorts
from shared.spectral_graft.comparison import read_curve
from shared.spectral_graft.initialization import rms
from shared.spectral_graft.pilot import (
    EMB,
    ROWS,
    STARTER_FORMAT,
    STARTER_RANKS,
    Pilot,
    inventory,
    make_patch,
    tensor_hash,
)

SEED = 1729
TOKENIZER = Path("data/lua_sft/tokenizer.json")
AUDIT = Path("docs/audits/kestrel25_spectral_v1_init.json")
SCREEN = Path("docs/audits/external_graft_screen_v1.json")
M5_SHA = "cb94d0f7f8a5ee369f7674692b377a6eb16ed878c028abfc0af96cd608b96a98"
STEPS = (
    0,
    92,
    611,
    916,
    1450,
    1466,
    1496,
    1527,
    1556,
    1557,
    1588,
    1618,
    1649,
    1679,
    1984,
)
COMPARISONS = (
    ("Q", "S"),
    ("Q", "Qs"),
    ("RE", "S"),
    ("RF", "RE"),
    ("RF", "S"),
    ("ME", "RE"),
    ("ME", "S"),
)


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def recipe(data):
    cfg = Kestrel25TrainConfig(seed=SEED, kernels=_kestrel_kernels("custom"))
    cfg.apply_data_mix("v3_1b")
    cfg.apply_pilot_scale(0.1)
    cfg.ckpt_every = 1000
    cfg.data_dir = str(data)
    if len(cfg.build_depth_schedule()) != 1984:
        raise ValueError("Unexpected Kestrel pilot length")
    return cfg


def aligned_table(base, ids, projection, n_fit, *, precise_scale=False):
    """Scale on the fit rows only. Preserve every unmatched row."""
    n, rank = projection.shape
    if (
        ids.shape != (n,)
        or ids.unique().numel() != n
        or ids.min() < 8
        or ids.max() >= len(base)
        or not 0 < n_fit < n
        or not 0 < rank <= base.shape[1]
        or not torch.isfinite(projection).all()
    ):
        raise ValueError("Invalid vocabulary mapping, projection or shuffle")
    target = base[:, :rank]
    student_fit, donor_fit = target[ids[:n_fit]], projection[:n_fit]
    if precise_scale:
        # Different CPU reduction kernels can disagree by an FP32 ulp. Round
        # only once after taking the RMS ratio in double precision.
        power = (
            student_fit.double().square().mean() / donor_fit.double().square().mean()
        )
        scale = power.sqrt().to(projection.dtype)
    else:
        # Keep the archived Qwen and shuffled control initializations exact.
        scale = rms(student_fit) / rms(donor_fit)
    rows = projection * scale
    if not torch.isfinite(rows).all() or rms(rows) == 0:
        raise ValueError("Degenerate projected rows")
    aligned = target.clone()
    aligned[ids] = rows
    return aligned


def qwen_pair(base, ids, projection, permutation, n_fit):
    """Change only the shared rows and keep the two arms' exact row multiset."""
    order = torch.arange(len(ids))
    if (
        not torch.equal(permutation.sort().values, order)
        or (permutation == order).any()
    ):
        raise ValueError("Invalid vocabulary mapping, projection or shuffle")
    aligned = aligned_table(base, ids, projection, n_fit)
    sham = aligned.clone()
    sham[ids] = aligned[ids[permutation]]
    return aligned, sham


def replacements(folder, base, audit):
    protocol = json.loads(SCREEN.read_text())["protocol"]
    q = torch.load(folder / "qwen.pt", map_location="cpu", weights_only=True)
    r = torch.load(folder / "raptor.pt", map_location="cpu", weights_only=True)
    ids = q["ids"]
    if (
        tensor_hash(ids) != protocol["usable_ids_sha256"]
        or q["fit"] != 5480
        or q["revision"] != protocol["donors"]["qwen"]["revision"]
        or q["qwen"].shape != (6850, 128)
        or q["perm"].shape != (6850,)
    ):
        raise ValueError("Wrong Qwen source or shared token support")
    tok = Tokenizer.from_file(str(TOKENIZER))
    lengths = torch.tensor([min(8, len(tok.id_to_token(i))) for i in ids.tolist()])
    if not torch.equal(lengths, lengths[q["perm"]]):
        raise ValueError("Shuffled pieces cross length groups")
    if (
        r["base_sha"] != audit["donors"]["raptor"]["sha256"]
        or r["m5_sha"] != M5_SHA
        or r["seed"] != SEED
        or r["roster_sha"] != audit["roster_sha256"]
        or r["manifest_sha"] != audit["manifest_sha256"]
        or r["base_hash"] != audit["arms"]["A"]["base_hash"]
        or set(r["RF"]) != set(ROWS)
        or torch.equal(r["RE"], r["ME"])
    ):
        raise ValueError("Wrong Raptor lineage or fit")
    aligned, sham = qwen_pair(base, ids, q["qwen"], q["perm"], q["fit"])
    changes = {
        "S": {},
        "Q": {EMB: aligned},
        "Qs": {EMB: sham},
        "RE": {EMB: r["RE"]},
        "RF": {EMB: r["RE"], **r["RF"]},
        "ME": {EMB: r["ME"]},
    }
    return changes, {
        "qwen_cpu_s": q["seconds"],
        "raptor_cpu_s": r["seconds"],
        "qwen_revision": q["revision"],
        "raptor_sha256": r["base_sha"],
        "m5_sha256": r["m5_sha"],
        "fit_precision": r["precision"],
        "held_mse": r["errors"],
    }


def load_cohort(cfg, audit):
    if (
        verify_manifest(cfg) != audit["manifest_sha256"]
        or digest(TOKENIZER) != audit["evaluation"]["tokenizer"]
    ):
        raise ValueError("Data or tokenizer differs from v1")
    packed, info = build_cohorts(cfg, Tokenizer.from_file(str(TOKENIZER)))
    roster_hash = hashlib.sha256(
        (json.dumps(info, indent=2, allow_nan=False) + "\n").encode()
    ).hexdigest()
    tokens, mask = packed["val"]
    actual = fingerprint([tensor_hash(tokens), tensor_hash(mask), info["bytes"]])
    if actual != audit["cohort_hash"] or roster_hash != audit["roster_sha256"]:
        raise ValueError("Unmatched BPB cohort or calibration roster")
    return {"tokens": tokens, "mask": mask, "bytes": info["bytes"]}


def check_gpu():
    from models.kestrel25.kernels.verify import verify_parity
    from models.trapdoor24.kernels.verify import verify_sinkhorn_extremes

    if (
        torch.cuda.device_count() != 1
        or "H100" not in torch.cuda.get_device_name()
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("Expected one BF16 H100")
    device = torch.device("cuda")
    verify_sinkhorn_extremes(device)
    verify_parity(device)


@torch.no_grad()
def prepare(root, folder, data, *, cpu_check=False):
    audit = json.loads(AUDIT.read_text())
    cfg = recipe(data)
    torch.manual_seed(SEED)
    base = Kestrel25Transformer(cfg.model, cfg.kernels).eval()
    if fingerprint(inventory(base)) != audit["arms"]["A"]["base_hash"]:
        raise ValueError(
            "Seeded weights differ from Linux v1. Check locked Torch and CPU architecture."
        )
    cohort = load_cohort(cfg, audit)
    changes, prep = replacements(folder, base.tok_emb.weight, audit)
    common = {
        "seed": SEED,
        "format": STARTER_FORMAT,
        "manifest_sha256": audit["manifest_sha256"],
        "cohort_hash": audit["cohort_hash"],
    }
    meta = {
        **common,
        "pilot_params": KESTREL25_EXACT_PARAMS,
        "arms": {},
        "preparation": prep,
        "torch": str(torch.__version__),
        "cpu_check": cpu_check,
        "recipe": cfg.to_dict(),
        "input_hashes": {p: digest(folder / p) for p in ("raptor.pt", "qwen.pt")},
    }
    init = root / "init"
    init.mkdir(parents=True, exist_ok=False)
    for arm, rank in STARTER_RANKS.items():
        model = copy.deepcopy(base)
        params = dict(model.named_parameters())
        for name, values in changes[arm].items():
            dest = params[name][:, :rank] if name == EMB else params[name][:rank]
            if values.shape != dest.shape or not torch.isfinite(values).all():
                raise ValueError(f"Invalid slice {arm}/{name}")
            dest.copy_(values)
        patch = make_patch(model, base, arm, rank)
        path = init / f"{arm}.pt"
        torch.save({**common, **patch, "cohort": cohort}, path)
        # Exercise the exact installer on an independent seed clone.
        check = copy.deepcopy(base)
        trial = copy.deepcopy(cfg)
        trial.spectral_init = str(path)
        trial.run_name = arm
        Pilot(trial, check, audit["manifest_sha256"])
        if not cpu_check:
            check = check.cuda()
        x = cohort["tokens"][:1, :64].to(check.tok_emb.weight.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not cpu_check):
            logits = check(x, r_burrow=12, use_flex_mask=False)[0]
        if not torch.isfinite(logits).all():
            raise ValueError(f"Nonfinite smoke logits for {arm}")
        meta["arms"][arm] = {
            "sha256": digest(path),
            "result_hash": patch["result_hash"],
            "slices": {k: tensor_hash(v) for k, v in patch["patch"].items()},
        }
        del model, check
        print("Prepared", arm, flush=True)
    if len({r["result_hash"] for r in meta["arms"].values()}) != len(STARTER_RANKS):
        raise ValueError("Duplicate arm weights")
    if meta["arms"]["RE"]["slices"][EMB] != meta["arms"]["RF"]["slices"][EMB]:
        raise ValueError("Raptor control table mismatch")
    write(init / "manifest.json", meta)


def compare(curves):
    reference = None
    for arm, result in curves.items():
        per_step = result["curve"]
        if tuple(sorted(per_step)) != STEPS:
            raise ValueError(f"Missing BPB measurement for {arm}")
        cursor = [
            (
                per_step[s]["tokens_seen"],
                per_step[s]["cursor_hash"],
                per_step[s]["last_depth"],
            )
            for s in STEPS
        ]
        if reference is None:
            reference = cursor
        if cursor != reference:
            raise ValueError("Loader or depth mismatch")
        values = [v["bits_per_byte"] for v in per_step.values()] + [
            result["ema"]["bits_per_byte"],
            *result["weighted_final"].values(),
        ]
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Nonfinite metric")
    deltas = {}
    for a, b in COMPARISONS:
        if a in curves and b in curves:
            deltas[f"{a}_minus_{b}"] = {
                s: curves[a]["curve"][s]["bits_per_byte"]
                - curves[b]["curve"][s]["bits_per_byte"]
                for s in (611, 1556, 1679, 1984)
            }
    return deltas


def train(root, data, arm):
    meta = json.loads((root / "init/manifest.json").read_text())
    cfg = recipe(data)
    if meta["cpu_check"] or cfg.to_dict() != meta["recipe"]:
        raise ValueError("Incompatible preflight")
    cfg.runs_dir = str(root)
    cfg.run_name = arm
    cfg.spectral_init = str(root / "init" / f"{arm}.pt")
    cfg.spectral_sha256 = meta["arms"][arm]["sha256"]
    run_training(cfg)
    curves = {
        key: read_curve(root / key, key, meta)
        for key in STARTER_RANKS
        if (root / key / "summary.json").is_file()
    }
    if arm not in curves or "S" not in curves:
        raise ValueError("Missing completed arm")
    report = {"curves": curves, "bpb_deltas": compare(curves), "seed": SEED}
    write(root / "comparison.json", report)
    print(
        "Raw BPB at 100M",
        {a: r["curve"][1984]["bits_per_byte"] for a, r in curves.items()},
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "cpu-check", *STARTER_RANKS])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, default=Path("/root/projections"))
    parser.add_argument("--data", type=Path, default=Path("/tmp/shards_8k_kestrel_v3"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.action in ("prepare", "cpu-check"):
        if args.action == "prepare":
            check_gpu()
        prepare(args.root, args.inputs, args.data, cpu_check=args.action == "cpu-check")
    else:
        train(args.root, args.data, args.action)
