"""Kestrel-25M width comparison. Reuse the 100M recipe and re-score the saved Q128."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import kestrel_bc as bc
from scripts.kestrel_bc import DOMAINS, digest, read, tensor_hash, write
from shared.spectral_graft.pilot import WIDTH_FORMAT

ARMS = ("Q256", "Q512")
DATA = Path("/tmp/shards_8k_kestrel_v3")
BC_AUDIT = Path("docs/audits/kestrel25_h100_bc_v1.json")


def prepare(root, cpu):
    if not cpu:
        bc.original.check_gpu()
    wide = torch.load("qwen512.pt", weights_only=True, map_location="cpu")
    meta = bc.prepare(root, DATA, cpu=cpu, wide=wide)
    history = read(BC_AUDIT)
    if (
        tensor_hash(wide) != meta["stage"]["projection_sha256"]
        or history["seed"] != meta["seed"]
        or history["data_sha256"] != meta["manifest_sha256"]
        or history["cohort_sha256"] != meta["cohort_hash"]
    ):
        raise ValueError("Donor or 100M screen mismatch")
    for a in ("S", "Q64", "Q"):
        if history["init"][a]["result_hash"] != meta["arms"][a]["result_hash"]:
            raise ValueError(f"Archived initialization changed for {a}")
    audit = read(bc.BASELINE)
    src = Path("/starter") / audit["batch_id"]
    if digest(src / "comparison.json") != audit["source_sha256"]["comparison.json"]:
        raise ValueError("Archived curve changed")
    previous = read(src / "comparison.json")["curves"]
    bc.check_pair(previous["Q"], previous["S"])
    if (
        previous["Q"]["curve"]["1984"]["bits_per_byte"]
        != audit["arms"]["Q"]["raw_bpb"][-1]
        or previous["Q"]["weighted_final"] != audit["arms"]["Q"]["final_weighted_loss"]
        or len(previous["Q"]["curve"]) != 15
    ):
        raise ValueError("Inconsistent archived 128-column reference")
    write(root / "controls100.json", {a: previous[a] for a in ("S", "Q")})
    sets = torch.load(root / "init/cohorts.pt", map_location="cpu", weights_only=True)
    write(root / "bytes.json", {d: sets[d]["bytes"] for d in DOMAINS})
    if cpu:
        return
    prior = read(src / "init/manifest.json")["arms"]["Q"]
    if prior["result_hash"] != meta["arms"]["Q"]["result_hash"]:
        raise ValueError("Original Q128 initialization changed")
    metrics = bc.assess(
        root,
        src / "Q",
        meta,
        bc.recipe(DATA, 100),
        "Q",
        previous["Q"],
        prior["sha256"],
        reference=True,
    )
    write(root / "reference.json", metrics)
    print(
        "Re-scored Q128", metrics["raw_bpb"], metrics["lua_correct_pairs"], flush=True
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


def decision(ref, arms):
    results = {}
    for a in ARMS:
        v = arms[a]
        flags = []
        if v["raw_bpb"] >= ref["raw_bpb"]:
            flags.append("raw_bpb")
        if v["weighted_loss"] >= ref["weighted_loss"]:
            flags.append("weighted_loss")
        for d in DOMAINS:
            if v["domain_bpb"][d] > 1.01 * ref["domain_bpb"][d]:
                flags.append(d)
        if v["lua_vs_reference"]["ci95_pp"][1] < 0:
            flags.append("lua")
        results[a] = {
            **paired_gain(ref, v),
            "flags": flags,
            "weighted_gain_pct": gain(ref["weighted_loss"], v["weighted_loss"]),
        }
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
    if meta["format"] != WIDTH_FORMAT or meta["cpu_check"]:
        raise ValueError("Wrong screen")
    ref = read(root / "reference.json")
    arms = {a: read(root / "100M" / a / "metrics.json") for a in ARMS}
    curves = {a: read(root / "100M" / a / "curve.json") for a in ARMS}
    controls = read(root / "controls100.json")
    for a in ARMS:
        bc.check_pair(curves[a], controls["Q"])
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
    report = decision(ref, arms)
    write(
        root / "comparison.json",
        {
            "decision": report,
            "arms": {"Q128": ref, **arms},
            "curves": {"Q128": controls["Q"], **curves},
            "bytes": counts,
            "manifest": meta,
        },
    )
    print("Decision", report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("check", "prepare", *ARMS, "compare"))
    p.add_argument("root", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.action in ("check", "prepare"):
        prepare(args.root, args.action == "check")
    elif args.action == "compare":
        compare(args.root)
    else:
        bc.train(args.root, DATA, 100, args.action)
