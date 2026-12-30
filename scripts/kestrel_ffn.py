"""Three 100M Gemma FFN runs with pinned scratch and G512 references."""

import argparse
from pathlib import Path

import torch

from scripts import kestrel_bc as bc
from scripts.kestrel_bc import DOMAINS, digest, read, write
from scripts.kestrel_width import DATA, contrast
from shared.spectral_graft.pilot import EMB, FFN_ARMS, FFN_FORMAT, FFN_WEIGHTS

HISTORY = Path("docs/audits/kestrel25_gemma_base_width_v1.json")
CONTROLS = ("S", "G512")


def controls(meta):
    history = read(HISTORY)
    prior = history["manifest"]
    stage = meta["stage"]
    if (
        meta["format"] != FFN_FORMAT
        or digest(HISTORY) != stage["ffn"]["history_sha256"]
        or stage["gemma"] != prior["stage"]["gemma"]
        or any(
            meta[k] != prior[k]
            for k in (
                "seed",
                "manifest_sha256",
                "cohort_hash",
                "pilot_params",
                "schedules",
            )
        )
        or any(
            meta["arms"][a]["result_hash"] != prior["arms"][a]["result_hash"]
            for a in CONTROLS
        )
        or history["modal"]["status"]["status"] != "complete"
    ):
        raise ValueError("Mismatch with historical Gemma 512 screen")
    lua = read(Path("ffn_lua.json"))
    for a in CONTROLS:
        if (
            len(lua[a]) != 600
            or sum(r["both"] for r in lua[a]) != history["arms"][a]["lua_correct_pairs"]
            or bc.fingerprint([r["pair_id"] for r in lua[a]])
            != read(bc.original.AUDIT)["evaluation"]["lua_sample"]
        ):
            raise ValueError("Wrong historical Lua results")
    return history, lua


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def prepare(root, cpu):
    if not cpu:
        bc.original.check_gpu()
    bc.prepare(root, DATA, cpu=cpu, gemma=load("gemma512.pt"), ffn=load("gemma_ffn.pt"))
    init = root / "init"
    history, lua = controls(read(init / "manifest.json"))
    sets = load(init / "cohorts.pt")
    if history["bytes"] != {d: sets[d]["bytes"] for d in DOMAINS}:
        raise ValueError("Validation byte counts changed")
    patches = {a: load(init / f"{a}.pt")["patch"] for a in ("G512", *FFN_ARMS)}
    if any(not torch.equal(patches[a][EMB], patches["G512"][EMB]) for a in FFN_ARMS):
        raise ValueError("Expected identical G512 embeddings")
    if any(
        not torch.equal(patches["GP"][n], patches["GPS"][n]) for n in FFN_WEIGHTS[:3]
    ):
        raise ValueError("Different Prelude matrices")
    write(root / "controls100.json", {k: history["curves"][k] for k in CONTROLS})
    write(root / "reference_lua.json", lua["G512"])
    print("Archived scratch and G512 controls verified", flush=True)


def compare(root):
    meta = read(root / "init/manifest.json")
    history, lua = controls(meta)
    if meta["cpu_check"]:
        raise ValueError("CPU run has no scores")
    arms = {k: history["arms"][k] for k in CONTROLS}
    curves = {k: history["curves"][k] for k in CONTROLS}
    counts = history["bytes"]
    for name in FFN_ARMS:
        folder = root / "100M" / name
        scores = read(folder / "metrics.json")
        curve = read(folder / "curve.json")
        bc.check_pair(curve, curves["G512"])
        docs = scores["document_bits"]
        if (
            scores["positions"] != 100_007_936
            or len(curve["curve"]) != 15
            or any(
                abs(sum(docs[d]) / counts[d] - scores["domain_bpb"][d]) > 1e-7
                for d in DOMAINS
            )
        ):
            raise ValueError("Domain totals or budget mismatch")
        scores["prose_code_bpb"] = sum(sum(docs[d]) for d in DOMAINS[:2]) / sum(
            counts[d] for d in DOMAINS[:2]
        )
        arms[name] = scores
        curves[name] = curve
        lua[name] = read(folder / "lua.json")

    def compare_pair(trial, ref):
        effect = bc.paired_effect(lua[trial], lua[ref], meta["seed"])
        return {**contrast(arms[ref], arms[trial], effect), "lua": effect}

    decision = {
        f"vs_{ref}": {a: compare_pair(a, ref) for a in FFN_ARMS} for ref in CONTROLS
    }
    decision["GPS_vs_GP"] = compare_pair("GPS", "GP")
    decision["GPS_vs_GPSs"] = compare_pair("GPS", "GPSs")
    eligible = [
        a
        for a in ("GP", "GPS")
        if not decision["vs_G512"][a]["flags"]
        and decision["vs_G512"][a]["ci95_pct"][0] > 0
    ]
    decision["choice"] = min(eligible, key=lambda a: arms[a]["raw_bpb"], default="G512")
    write(
        root / "comparison.json",
        {
            "manifest": meta,
            "bytes": counts,
            "decision": decision,
            "arms": arms,
            "curves": curves,
        },
    )
    print("FFN comparison complete", decision["choice"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "prepare", *FFN_ARMS, "compare"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.action in ("check", "prepare"):
        prepare(args.root, args.action == "check")
    elif args.action == "compare":
        compare(args.root)
    else:
        bc.train(args.root, DATA, 100, args.action)
