#!/usr/bin/env python3
"""Build a deterministic five-family corpus. Publish only after replay from disk."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.audit_loop_fuel import replay
from scripts.loop_fuel.overlap import QUICK, Exclusions, tokenizer
from scripts.loop_fuel.pilot import V1_FILES, generate_splits
from scripts.loop_fuel.schema import (
    BRIDGE,
    PILOT_PROFILE,
    PROFILE_PATHS,
    PRONTO,
    RELEASE,
    RELEASE_SMOKE,
    ROOT,
    check,
    digest,
    encode,
)


def build(
    out,
    binary,
    seed,
    quick,
    allow_missing_quick,
    repair_from=None,
    *,
    profile=PILOT_PROFILE,
):
    check(not out.exists(), f"refusing to overwrite {out}")
    check(not repair_from or profile == PILOT_PROFILE, "repair requires pilot_10k")
    tok = tokenizer()
    exclusions = Exclusions().load(tok, quick, allow_missing_quick)
    splits, rejected, edits = generate_splits(
        tok, exclusions, binary, seed, repair_from, profile=profile
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        root = Path(temp) / profile
        root.mkdir()
        for name, records in splits.items():
            with (root / f"{name}.jsonl").open("w") as stream:
                for item in records:
                    stream.write(encode(item) + "\n")
        del splits
        report = replay(root, tok, exclusions, profile=profile)
        versions = {
            PILOT_PROFILE: "loop_fuel_pilot_v2",
            BRIDGE: "loop_fuel_bridge_v1",
            RELEASE: "loop_fuel_release_v1",
            RELEASE_SMOKE: "loop_fuel_release_smoke_v1",
        }
        meta = {
            "version": versions[profile],
            "seed": seed,
            "files": report["files"],
            "source_train_sha256": digest(PRONTO / "train.jsonl"),
            "rejected": rejected,
        }
        if profile != PILOT_PROFILE:
            meta["profile"] = profile
        if repair_from:
            changes = root / "changes.jsonl"
            changes.write_text("".join(encode(e) + "\n" for e in edits))
            meta["parent_sha256"] = V1_FILES
            meta["changes_sha256"] = digest(changes)
        for name, obj in [("manifest", meta), ("audit", report)]:
            (root / f"{name}.json").write_text(
                json.dumps(obj, indent=2, sort_keys=True) + "\n"
            )
        root.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILE_PATHS, default=PILOT_PROFILE)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--hula-synth", type=Path, default=ROOT / "target/release/hula-synth"
    )
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument(
        "--repair-from",
        type=Path,
        help="Recheck the pinned v1 train and reserve. Preserve eligible groups in place.",
    )
    parser.add_argument("--quick", type=Path, default=QUICK)
    parser.add_argument(
        "--allow-missing-quick",
        action="store_true",
        help="Development only. No training clearance.",
    )
    args = parser.parse_args()
    report = build(
        args.out or PROFILE_PATHS[args.profile],
        args.hula_synth,
        args.seed,
        args.quick,
        args.allow_missing_quick,
        args.repair_from,
        profile=args.profile,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
