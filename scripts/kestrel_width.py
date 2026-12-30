"""Kestrel-25M width comparisons with a re-scored 100M reference."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import kestrel_bc as bc
from scripts.kestrel_bc import DOMAINS, digest, read, tensor_hash, write
from shared.spectral_graft.pilot import GEMMA_FORMAT, WIDTH_FORMAT

ARMS = ("Q256", "Q512")
GEMMA_ARMS = ("G128", "G512")
DATA = Path("/tmp/shards_8k_kestrel_v3")
BC_AUDIT = Path("docs/audits/kestrel25_h100_bc_v1.json")


def prepare(root, cpu):
    if not cpu:
        bc.original.check_gpu()
    gemma = "gemma" in read(Path("stage.json"))
    if gemma:
        donor = torch.load("gemma512.pt", weights_only=True, map_location="cpu")
        meta = bc.prepare(root, DATA, cpu=cpu, gemma=donor)
        control, verify = "S", ("S",)
    else:
        wide = torch.load("qwen512.pt", weights_only=True, map_location="cpu")
        meta = bc.prepare(root, DATA, cpu=cpu, wide=wide)
        if tensor_hash(wide) != meta["stage"]["projection_sha256"]:
            raise ValueError("Wrong Qwen projection")
        control, verify = "Q", ("S", "Q64", "Q")
    history = read(BC_AUDIT)
    if (
        history["seed"] != meta["seed"]
        or history["data_sha256"] != meta["manifest_sha256"]
        or history["cohort_sha256"] != meta["cohort_hash"]
    ):
        raise ValueError("Donor or 100M screen mismatch")
    for a in verify:
        if history["init"][a]["result_hash"] != meta["arms"][a]["result_hash"]:
            raise ValueError(f"Archived initialization changed for {a}")
    audit = read(bc.BASELINE)
    src = Path("/starter") / audit["batch_id"]
    if digest(src / "comparison.json") != audit["source_sha256"]["comparison.json"]:
        raise ValueError("Archived curve changed")
    previous = read(src / "comparison.json")["curves"]
    bc.check_pair(previous["Q"], previous["S"])
    if (
        previous[control]["curve"]["1984"]["bits_per_byte"]
        != audit["arms"][control]["raw_bpb"][-1]
        or previous[control]["weighted_final"]
        != audit["arms"][control]["final_weighted_loss"]
        or len(previous[control]["curve"]) != 15
    ):
        raise ValueError("Inconsistent archived reference")
    write(root / "controls100.json", {a: previous[a] for a in ("S", "Q")})
    sets = torch.load(root / "init/cohorts.pt", map_location="cpu", weights_only=True)
    write(root / "bytes.json", {d: sets[d]["bytes"] for d in DOMAINS})
    if cpu:
        return
    prior = read(src / "init/manifest.json")["arms"][control]
    if prior["result_hash"] != meta["arms"][control]["result_hash"]:
        raise ValueError("Original reference initialization changed")
    metrics = bc.assess(
        root,
        src / control,
        meta,
        bc.recipe(DATA, 100),
        control,
        previous[control],
        prior["sha256"],
        reference=True,
    )
    write(root / "reference.json", metrics)
    print(
        "Re-scored",
        control,
        metrics["raw_bpb"],
        metrics["lua_correct_pairs"],
        flush=True,
    )


def gain(ref, trial):
    return 100 * (1 - trial / ref)


def paired_gain(ref, trial):
    """Resample documents within domain. Both arms score exactly the same bytes."""
    rng = np.random.default_rng(1729)
    sample = np.zeros((10000, 2))
    for d in DOMAINS:
        pairs = np.column_stack((ref["document_bits"][d], trial["document_bits"][d]))
        if not len(pairs) or not np.isfinite(pairs).all():
            raise ValueError("Missing document scores")
        for start in range(0, 10000, 500):
            ids = rng.integers(len(pairs), size=(500, len(pairs)))
            sample[start : start + 500] += pairs[ids].sum(axis=1)
    return {
        "gain_pct": gain(ref["raw_bpb"], trial["raw_bpb"]),
        "ci95_pct": np.percentile(
            gain(sample[:, 0], sample[:, 1]), [2.5, 97.5]
        ).tolist(),
    }


def contrast(ref, trial, lua):
    flags = []
    if trial["raw_bpb"] >= ref["raw_bpb"]:
        flags.append("raw_bpb")
    if trial["weighted_loss"] >= ref["weighted_loss"]:
        flags.append("weighted_loss")
    for d in DOMAINS:
        if trial["domain_bpb"][d] > 1.01 * ref["domain_bpb"][d]:
            flags.append(d)
    if lua["ci95_pp"][1] < 0:
        flags.append("lua")
    return {
        **paired_gain(ref, trial),
        "flags": flags,
        "weighted_gain_pct": gain(ref["weighted_loss"], trial["weighted_loss"]),
    }


def gemma_decision(ref, arms, paired_lua):
    results = {
        a: contrast(ref, arms[a], arms[a]["lua_vs_reference"]) for a in GEMMA_ARMS
    }
    direct = contrast(arms["G128"], arms["G512"], paired_lua)
    direct["lua"] = paired_lua
    # Require a positive paired interval versus the narrower reference.
    if direct["ci95_pct"][0] <= 0:
        direct["flags"].append("bpb_interval")
    if results["G128"]["ci95_pct"][0] <= 0:
        results["G128"]["flags"].append("bpb_interval")
    if not results["G512"]["flags"] and not direct["flags"]:
        choice = "G512"
    elif not results["G128"]["flags"]:
        choice = "G128"
    else:
        choice = "S"
    return {"vs_S": results, "G512_vs_G128": direct, "choice": choice}


def decision(ref, arms):
    results = {a: contrast(ref, arms[a], arms[a]["lua_vs_reference"]) for a in ARMS}
    direct = paired_gain(arms["Q256"], arms["Q512"])
    eligible = [a for a in ARMS if not results[a]["flags"]]
    if len(eligible) == 2:
        # Prefer the smaller projection if the two wider models are indistinguishable.
        choice = "Q512" if direct["ci95_pct"][0] > 0 else "Q256"
    else:
        choice = eligible[0] if eligible else "Q128"
    return {"vs_Q128": results, "Q512_vs_Q256": direct, "choice": choice}


def compare(root):
    meta = read(root / "init/manifest.json")
    if meta["format"] not in (WIDTH_FORMAT, GEMMA_FORMAT) or meta["cpu_check"]:
        raise ValueError("Wrong screen")
    gemma = meta["format"] == GEMMA_FORMAT
    keys = GEMMA_ARMS if gemma else ARMS
    control, label = ("S", "S") if gemma else ("Q", "Q128")
    ref = read(root / "reference.json")
    arms = {a: read(root / "100M" / a / "metrics.json") for a in keys}
    curves = {a: read(root / "100M" / a / "curve.json") for a in keys}
    controls = read(root / "controls100.json")
    for a in keys:
        bc.check_pair(curves[a], controls[control])
    counts = read(root / "bytes.json")
    for v in (ref, *arms.values()):
        if v["positions"] != 100_007_936 or any(
            abs(sum(v["document_bits"][d]) / counts[d] - v["domain_bpb"][d]) > 1e-7
            for d in DOMAINS
        ):
            raise ValueError("Document totals or budget mismatch")
        v["prose_code_bpb"] = sum(
            sum(v["document_bits"][d]) for d in DOMAINS[:2]
        ) / sum(counts[d] for d in DOMAINS[:2])
    if gemma:
        lua = {a: read(root / "100M" / a / "lua.json") for a in keys}
        direct = bc.paired_effect(lua["G512"], lua["G128"], meta["seed"])
        report = gemma_decision(ref, arms, direct)
    else:
        report = decision(ref, arms)
    write(
        root / "comparison.json",
        {
            "decision": report,
            "arms": {label: ref, **arms},
            "curves": {label: controls[control], **curves},
            "bytes": counts,
            "manifest": meta,
        },
    )
    print("Decision", report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "action", choices=("check", "prepare", *ARMS, *GEMMA_ARMS, "compare")
    )
    p.add_argument("root", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.action in ("check", "prepare"):
        prepare(args.root, args.action == "check")
    elif args.action == "compare":
        compare(args.root)
    else:
        bc.train(args.root, DATA, 100, args.action)
