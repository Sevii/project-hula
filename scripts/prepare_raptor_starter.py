"""Prepare only Raptor slices on the v3 data host. CPU only, no student training.

Run from the pinned v1 snapshot with this file on stdin, or use python -m
scripts.prepare_raptor_starter in a checkout with the same data and checkpoints.
"""

import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from models.kestrel25.config import Kestrel25TrainConfig
from models.kestrel25.data import verify_manifest
from models.kestrel25.model import Kestrel25Transformer
from models.mantis_raptor import MantisRaptorModelConfig, MantisRaptorTransformer
from shared.spectral_graft.cohorts import build_cohorts
from shared.spectral_graft.initialization import (
    batches,
    capture,
    consensus,
    fit_blocks,
    pca,
    scaled_table,
)
from shared.spectral_graft.pilot import EMB, make_patch

BASE = "5306e9ee54197e49b86374f1c13c5d0ddd7e2fe861f490e97e05ac754d99ed87"
M5 = "cb94d0f7f8a5ee369f7674692b377a6eb16ed878c028abfc0af96cd608b96a98"
SHARDS = "2f623c4b590c17b8656b3f6cccf2d336e96b12e90d7a77c3a6449ac9d0a8832d"
ROSTER = "5238a2ebc5096121fe7a694ae4be4f4a7d053b7da7e40cdd3e403a08d814864c"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def donor(run, expected):
    path = Path("runs/mantis_raptor") / run / "ckpt_final.pt"
    if sha(path) != expected:
        raise ValueError(f"Unexpected checkpoint for {run}")
    with torch.serialization.safe_globals(
        [
            np._core.multiarray._reconstruct,
            np.ndarray,
            np.dtype,
            type(np.dtype(np.uint32)),
        ]
    ):
        ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    cfg = {k: v for k, v in ck["model_config"].items() if k != "arch"}
    m = MantisRaptorTransformer(MantisRaptorModelConfig(**cfg)).eval()
    m.load_state_dict(ck["model_state_dict"], strict=True)
    return m


@torch.no_grad()
def main():
    start = time.monotonic()
    torch.set_num_threads(6)
    cfg = Kestrel25TrainConfig(seed=1729)
    cfg.apply_data_mix("v3_1b")
    cfg.apply_pilot_scale(0.1)
    if verify_manifest(cfg) != SHARDS:
        raise ValueError("Expected the original v3 shards")
    tok = Tokenizer.from_file("data/lua_sft/tokenizer.json")
    packed, roster = build_cohorts(cfg, tok)
    if (
        hashlib.sha256(
            (json.dumps(roster, indent=2, allow_nan=False) + "\n").encode()
        ).hexdigest()
        != ROSTER
    ):
        raise ValueError("Original calibration roster changed")
    ids, mask = packed["fit"]
    fit_tokens = ids[mask]
    n = fit_tokens.numel()
    if n != 65536 or packed["check"][1].sum().item() != 8192:
        raise ValueError("Unexpected calibration size")
    stream = batches(packed)
    torch.manual_seed(cfg.seed)
    student = Kestrel25Transformer(cfg.model).eval()
    reference = student.tok_emb.weight.detach().clone()
    out = {
        "base_sha": BASE,
        "m5_sha": M5,
        "roster_sha": ROSTER,
        "seed": cfg.seed,
        "manifest_sha": SHARDS,
        "torch": str(torch.__version__),
        "precision": "CPU FP32, FP64 eigensolve and ridge",
    }
    for key, run, expected in (
        ("ME", "mantis_raptor_1b_m5_align_sft_v1", M5),
        ("RE", "mantis_raptor_continue_1b_l40s_v1", BASE),
    ):
        print("Capturing", key, flush=True)
        model = donor(run, expected)
        states = capture(model, stream)[0]
        projected = consensus([pca(states, model.tok_emb.weight, n)], n, rank=64)
        out[key] = scaled_table(projected, reference, fit_tokens).contiguous()
        del states, model
    student.tok_emb.weight[:, :64].copy_(out["RE"])
    print("Fitting front end", flush=True)
    out["errors"] = fit_blocks(student, stream, projected.states, n, ridge=0.01)
    torch.manual_seed(cfg.seed)
    initial = Kestrel25Transformer(cfg.model).eval()
    patch = make_patch(student, initial, "C", 64)
    out["RF"] = {k: v for k, v in patch["patch"].items() if k != EMB}
    out["base_hash"] = patch["base_hash"]
    out["seconds"] = time.monotonic() - start
    path = Path(tempfile.mkdtemp(prefix="kestrel-starter-")) / "raptor.pt"
    torch.save(out, path)
    print(path, sha(path), out["seconds"], flush=True)


if __name__ == "__main__":
    main()
