"""Stage a wider Qwen PCA table alongside the exact 100M screening sources."""

import argparse
import json
import shutil
from pathlib import Path

import torch

from scripts.kestrel_starter import SCREEN, TOKENIZER
from scripts.probe_external_grafts import (
    SOURCES,
    donor_rows,
    features,
    tokenizer,
    verify,
)
from scripts.stage_kestrel_bc import stage as stage_bc
from shared.evaluation.manifest import digest
from shared.spectral_graft.pilot import tensor_hash

EXTRA = (
    "scripts/kestrel_starter.py",
    "scripts/kestrel_width.py",
    "docs/audits/kestrel25_h100_bc_v1.json",
)
LAUNCHER = "scripts/modal_kestrel_width.py"


@torch.no_grad()
def project(cache, original):
    src = SOURCES["qwen"]
    screen = json.loads(SCREEN.read_text())["protocol"]
    path = cache / "qwen" / f"{src.revision}.bf16"
    verify(path, screen["donors"]["qwen"]["bf16_sha256"])
    hula, _ = tokenizer(TOKENIZER, screen["hula_tokenizer"])
    _, vocab = tokenizer(path.parent / "tokenizer.json", src.tokenizer_sha256)
    # The archived shared mask already excludes the unusable donor rows.
    q = torch.load(original, map_location="cpu", weights_only=True)
    if (
        tensor_hash(q["ids"]) != screen["usable_ids_sha256"]
        or q["revision"] != src.revision
        or q["fit"] != screen["fit"]
    ):
        raise ValueError("Archived Qwen inputs changed")
    ids = torch.tensor([vocab[hula.id_to_token(int(i))] for i in q["ids"]])
    rows = donor_rows(path, src.shape, ids)
    wide = features(rows, q["fit"], rank=512).contiguous()
    if not torch.equal(wide[:, -128:], q["qwen"]):
        raise ValueError("Wider projection did not reproduce the archived 128 columns")
    return wide


def stage(cache, *, gemma_project=None):
    folder = stage_bc()
    stage_file = folder / "stage.json"
    pins = json.loads(stage_file.read_text())
    if gemma_project is None:
        source = "qwen512.pt"
        wide = project(cache, folder / "qwen.pt")
        pins["projection_sha256"] = tensor_hash(wide)
        torch.save(wide, folder / source)
    else:
        source = "gemma512.pt"
        projected, pins["gemma"] = gemma_project(cache)
        torch.save(projected, folder / source)
    for name in (*EXTRA, LAUNCHER):
        shutil.copyfile(name, folder / name)
    pins["files"].update({name: digest(folder / name) for name in (*EXTRA, source)})
    pins["launcher"] = digest(folder / LAUNCHER)
    stage_file.write_text(json.dumps(pins, indent=2) + "\n")
    return folder


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    torch.set_num_threads(4)
    print(stage(p.parse_args().cache))
