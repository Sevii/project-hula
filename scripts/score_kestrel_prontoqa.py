"""Rescore the archived Kestrel-25M raw checkpoints on the trainer's paired validation blocks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from models.kestrel25.config import Kestrel25TrainConfig
from models.kestrel25.model import Kestrel25Transformer
from shared.spectral_graft.prontoqa import (
    score_documents,
    summarize,
    validation_documents,
)

ROOT = Path("outputs/spectral_graft/prontoqa_check")
AUDITS = Path("docs/audits")
ARMS = ("Q128", "Q512", "GPS", "GPSs")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(path, sha):
    if digest(path) != sha:
        raise ValueError(f"Unexpected digest for {path}")
    return path


def fetch_archives():
    """Read the pinned Modal files only. Never create a volume or dispatch a job."""
    import modal

    def get(volume, remote, local):
        dest = ROOT / local
        if dest.exists():
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_suffix(".part")
        with temp.open("wb") as f:
            for chunk in volume.read_file(remote):
                f.write(chunk)
        temp.replace(dest)

    shards = modal.Volume.from_name("hula-kestrel-v3-2f623c4b")
    for key in (
        "MANIFEST.json",
        "prontoqa_2048/val/twin_a/tokens.bin",
        "prontoqa_2048/val/twin_b/tokens.bin",
    ):
        get(shards, key, key)

    for tag in (
        "h100_graft_starter",
        "h100_bc",
        "qwen_width",
        "gemma_base_width",
        "gemma_ffn",
    ):
        audit = json.loads((AUDITS / f"kestrel25_{tag}_v1.json").read_text())
        meta = audit.get("modal", audit)
        vol = modal.Volume.from_name(meta["volume"])
        batch = (
            meta["status"]["batch"]
            if "status" in meta
            else meta.get("batch", meta.get("batch_id"))
        )
        if tag == "h100_graft_starter":
            folders = {"S": "S", "Q128": "Q"}
        elif tag == "h100_bc":
            folders = {}
            for name in audit["arms"]:
                arm, budget = name.split("_")
                folders[name] = f"1729/{budget}/{arm}"
        else:
            if tag == "qwen_width":
                get(vol, f"{batch}/init/cohorts.pt", "cohorts.pt")
            folders = {
                a: f"100M/{a}"
                for a in audit["arms"]
                if a not in ("S", "Q128") and not (tag == "gemma_ffn" and a == "G512")
            }
        for name, folder in folders.items():
            get(vol, f"{batch}/{folder}/evals.jsonl", f"{name}.jsonl")
            if name in ARMS:
                get(vol, f"{batch}/{folder}/ckpt_final.pt", f"{name}.pt")


def paired_docs():
    meta = json.loads((AUDITS / "kestrel25_qwen_width_v1.json").read_text())["manifest"]
    init = json.loads((AUDITS / "kestrel25_spectral_v1_init.json").read_text())
    tokenizer = Tokenizer.from_file(
        str(
            checked(
                Path("data/lua_sft/tokenizer.json"), init["evaluation"]["tokenizer"]
            )
        )
    )
    bp = torch.load(
        checked(ROOT / "cohorts.pt", meta["cohorts_sha256"]),
        map_location="cpu",
        weights_only=True,
    )["prontoqa"]
    starts, ends = (
        np.flatnonzero(np.diff(np.r_[0, bp["mask"].numpy().ravel(), 0]))
        .reshape(-1, 2)
        .T
    )
    frozen = [
        bp["tokens"].flatten()[s - 1 : e].tolist()
        for s, e in zip(starts, ends, strict=True)
    ]

    docs = validation_documents(ROOT, tokenizer)
    if [d[0].tolist() for d in docs[:210:2]] != frozen:
        raise ValueError("Validation pairs no longer reproduce the frozen BPB roster")
    if sum(sum(d[2]) for d in docs[:210:2]) != bp["bytes"] or bp["bytes"] != 19224:
        raise ValueError("Frozen validation byte count changed")
    return docs, meta["manifest_sha256"]


def load_model(path, manifest):
    # Training RNG and loader state include NumPy arrays.
    types = [
        np._core.multiarray._reconstruct,
        np.ndarray,
        np.dtype,
        np.dtypes.UInt32DType,
        np.dtypes.Int64DType,
    ]
    with torch.serialization.safe_globals(types):
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    cfg = Kestrel25TrainConfig.from_checkpoint(state)
    if (cfg.seed, state["step"], state["tokens_seen"], state["manifest_sha256"]) != (
        1729,
        1984,
        100007936,
        manifest,
    ):
        raise ValueError(f"Wrong training recipe for {path}")
    model = Kestrel25Transformer(cfg.model)
    model.load_state_dict(state["model_state_dict"], strict=True)
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Download missing files from the archived runs (~1.3 GB)",
    )
    parser.add_argument(
        "--rescore", action="store_true", help="Recompute cached checkpoint scores"
    )
    args = parser.parse_args()
    if args.fetch:
        fetch_archives()
    torch.set_num_threads(4)
    docs, manifest = paired_docs()
    for arm in ARMS:
        path = ROOT / f"{arm}.pt"
        dest = ROOT / f"{arm}.scores.json"
        sha = digest(path)
        cached = (
            json.loads(dest.read_text()) if dest.exists() and not args.rescore else {}
        )
        if cached.get("checkpoint_sha256") == sha:
            rows = cached["rows"]
        else:
            print(arm, flush=True)
            rows = score_documents(
                load_model(path, manifest),
                docs,
                batch_size=4,
                forward_kwargs={"r_burrow": 12},
            )
        paired = summarize(docs, rows)
        print(
            arm,
            "paired accuracy",
            paired["accuracy_pct"],
            "both correct",
            paired["both_correct"],
            "both wrong",
            paired["both_wrong"],
        )
        if cached.get("checkpoint_sha256") == sha:
            continue
        result = {
            "checkpoint_sha256": sha,
            "torch": str(torch.__version__),
            "rows": rows,
            "paired": paired,
        }
        dest.write_text(json.dumps(result, allow_nan=False) + "\n")
        print(
            "Frozen BPB", sum(sum(r["bits"]) for r in rows[:210:2]) / 19224, flush=True
        )


if __name__ == "__main__":
    main()
