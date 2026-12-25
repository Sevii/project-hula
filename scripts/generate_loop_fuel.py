#!/usr/bin/env python3
"""Build a deterministic 10,000-row pilot. Publish only after replay from disk."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.audit_loop_fuel import replay
from scripts.loop_fuel.overlap import QUICK, Exclusions, tokenizer
from scripts.loop_fuel.pilot import V1_FILES, generate
from scripts.loop_fuel.schema import PILOT, PRONTO, ROOT, check, digest, encode


def build(out, binary, seed, quick, allow_missing_quick, repair_from=None):
    check(not out.exists(), f"refusing to overwrite {out}")
    tok = tokenizer()
    exclusions = Exclusions().load(tok, quick, allow_missing_quick)
    train, reserve, rejected, edits = generate(
        tok, exclusions, binary, seed, repair_from
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        root = Path(temp) / "pilot"
        root.mkdir()
        for name, records in [("train", train), ("reserve", reserve)]:
            with (root / f"{name}.jsonl").open("w") as stream:
                for item in records:
                    stream.write(encode(item) + "\n")
        report = replay(root, tok, exclusions)
        meta = {
            "version": "loop_fuel_pilot_v2",
            "seed": seed,
            "files": report["files"],
            "source_train_sha256": digest(PRONTO / "train.jsonl"),
            "rejected": rejected,
        }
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
    parser.add_argument("--out", type=Path, default=PILOT)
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
        args.out,
        args.hula_synth,
        args.seed,
        args.quick,
        args.allow_missing_quick,
        args.repair_from,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
