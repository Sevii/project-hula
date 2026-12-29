"""Score base Mantis checkpoints on identical fixed Mantis-50M validation blocks."""

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from models import load_model_from_ckpt
from models.kestrel25.data import validation_data
from models.mantis50.data import MANIFEST_SHA256, Mantis50DataConfig, check_manifest
from models.mantis50.training import validate
from shared.evaluation.manifest import digest
from shared.evaluation.runner import check_tokenizer
from shared.model_api import MANTIS_ARCHES


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = Mantis50DataConfig()
    check_manifest(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kernels = "custom" if device.type == "cuda" else "torch"
    validation = validation_data(cfg, device)
    tokenizer = Path("data/lua_sft/tokenizer.json")
    tok = Tokenizer.from_file(str(tokenizer))
    result = {
        "manifest_sha256": MANIFEST_SHA256,
        "recipe": cfg.recipe,
        "tokenizer": digest(tokenizer),
        "weights": validation[0],
        "rows": {k: sum(len(b[0]) for b in v) for k, v in validation[2].items()},
        "sequence_length": cfg.seq_len,
        "kernels": kernels,
        "models": [],
    }
    for ckpt in args.checkpoints:
        model, state = load_model_from_ckpt(ckpt, device, kernel_backend=kernels)
        if model.ARCH not in MANTIS_ARCHES:
            raise ValueError(f"Expected a Mantis checkpoint, got {model.ARCH}")
        check_tokenizer(model.cfg, state, result["tokenizer"], tok)
        del state
        depths = tuple(getattr(model.cfg, "depth_triple", (6, 9, 12)))
        scores = validate(model, validation, "full", device, depth_triple=depths)
        suffixes = tuple(f"_c{c}" for c in depths)
        losses = {k: v for k, v in scores.items() if k.endswith(suffixes)}
        result["models"].append(
            {
                "arch": model.ARCH,
                "ckpt": str(ckpt),
                "checkpoint_hash": digest(ckpt),
                "depth_triple": list(depths),
                "losses": losses,
            }
        )
        print(model.ARCH, [losses[f"val_loss_c{c}"] for c in depths], flush=True)
        del model
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.out)


if __name__ == "__main__":
    main()
