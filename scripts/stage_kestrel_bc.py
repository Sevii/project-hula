"""Prepare a self-contained launch directory from the exact previous H100 source."""

import hashlib
import io
import json
import shutil
import subprocess
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer

from shared.evaluation.manifest import digest, fingerprint

PREVIOUS = "86eba67eae74be4b5e53a653eab65ac2a0662224"
AUDIT = Path("docs/audits/kestrel25_h100_graft_starter_v1.json")
BUNDLE = Path("outputs/spectral_graft/h100_starter_v1")
OVERLAY = (
    "models/kestrel25/train.py",
    "shared/spectral_graft/cohorts.py",
    "shared/spectral_graft/comparison.py",
    "shared/spectral_graft/pilot.py",
    "scripts/kestrel_bc.py",
    "scripts/modal_kestrel_bc.py",
    "data/lua_sft/tokenizer.json",
    str(AUDIT),
)


def lua_inputs():
    """Keep only the pre-registered 600 pairs. Do not send the full evaluation set."""
    source = Path("data/loop_fuel/lua_eval_v1/eval/val_pairs.jsonl")
    tok = Path("data/lua_sft/tokenizer.json")
    pins = json.loads(Path("docs/audits/kestrel25_spectral_v1_init.json").read_text())[
        "evaluation"
    ]
    if digest(source) != pins["lua_source"] or digest(tok) != pins["tokenizer"]:
        raise ValueError("Lua source or tokenizer changed")
    tokenizer = Tokenizer.from_file(str(tok))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    groups = defaultdict(list)
    for line in source.read_text().splitlines():
        row = json.loads(line)
        groups[row["family"]].append(row)

    def order(row):
        return hashlib.sha256(("1729|" + row["pair_id"]).encode()).digest()

    selected = []
    for family in sorted(groups):
        for row in sorted(groups[family], key=order)[:100]:
            item = {"pair_id": row["pair_id"], "hops": family}
            for side in ("a", "b"):
                item[side] = [
                    tokenizer.encode(row[side]["prompt"], add_special_tokens=False).ids,
                    row[side]["answer"],
                ]
            selected.append(item)
    if (
        len(selected) != 600
        or fingerprint([r["pair_id"] for r in selected]) != pins["lua_sample"]
    ):
        raise ValueError("Unmatched Lua roster")
    return selected


def stage():
    audit = json.loads(AUDIT.read_text())
    if (
        audit["git_commit"] != PREVIOUS
        or digest(BUNDLE / "qwen.pt") != audit["donor_inputs_sha256"]["qwen.pt"]
    ):
        raise ValueError("Starter provenance mismatch")
    src = subprocess.check_output(
        [
            "git",
            "archive",
            PREVIOUS,
            "pyproject.toml",
            "README.md",
            "uv.lock",
            "shared",
            "models/__init__.py",
            "models/kestrel25",
            "models/trapdoor24",
            "models/mantis50",
            "models/mantis_turbo",
            "scripts/modal_mantis.py",
            "scripts/kestrel_starter.py",
            "docs/audits/kestrel25_spectral_v1_init.json",
            "docs/audits/external_graft_screen_v1.json",
        ]
    )
    parent = Path("outputs/spectral_graft/kestrel_bc")
    parent.mkdir(exist_ok=True, parents=True)
    directory = Path(tempfile.mkdtemp(dir=parent, prefix="stage-"))
    with tarfile.open(fileobj=io.BytesIO(src)) as archive:
        archive.extractall(directory, filter="data")
    for name in OVERLAY:
        dest = directory / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(name, dest)
    shutil.copyfile(BUNDLE / "qwen.pt", directory / "qwen.pt")
    (directory / "lua.json").write_text(json.dumps(lua_inputs()))
    pins = {
        name: digest(directory / name) for name in (*OVERLAY, "qwen.pt", "lua.json")
    }
    (directory / "stage.json").write_text(
        json.dumps({"base": PREVIOUS, "files": pins}, indent=2) + "\n"
    )
    return directory


if __name__ == "__main__":
    print(stage().resolve())
