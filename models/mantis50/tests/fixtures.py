"""Two-domain CPU training stream exercising real quotas, twins and recovery."""

import json
from pathlib import Path

import numpy as np
import torch

from models.kestrel25.data import file_sha
from models.mantis50 import data, training


def tiny_recipe(tmp_path, monkeypatch, train_config, model):
    class SmallConfig(train_config):
        def __post_init__(self):
            object.__setattr__(self, "domain_weights", {"prose": 0.5, "prontoqa": 0.5})
            object.__setattr__(
                self, "cooldown_domain_weights", {"prose": 0.25, "prontoqa": 0.75}
            )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(train_config.horizons, "fixture", 640)
    monkeypatch.setattr(data, "EASY_DOMAINS", ("prontoqa",))
    tok = Path("data/lua_sft/tokenizer.json")
    tok.parent.mkdir(parents=True)
    tok.write_text("{}")
    root = tmp_path / "data_pools"
    rng = np.random.default_rng(1729)
    for domain in ("prose", "prontoqa"):
        paired = domain == "prontoqa"
        for split in ("train", "train_easy", "val") if paired else ("train", "val"):
            folder = root / domain / split
            for sub in ("twin_a", "twin_b") if paired else ("",):
                path = folder / sub
                path.mkdir(parents=True)
                rng.integers(3, 64, size=64 * 8 + 1, dtype=np.uint16).tofile(
                    path / "ids.bin"
                )
                (path / "manifest.json").write_text(
                    json.dumps({"shards": [{"file": "ids.bin", "tokens": 64 * 8 + 1}]})
                )
            if paired:
                (folder / "paired_manifest.json").write_text("{}")
    manifest = {
        "recipe": "kestrel_v3",
        "tokenizer_sha256": file_sha(tok),
        "sha256": {
            p.relative_to(root).as_posix(): file_sha(p)
            for p in root.rglob("*")
            if p.is_file()
        },
        "validation_blocks": {"prontoqa": [1, 7], "prose": [0, 6, 4, 8]},
    }
    path = root / "MANIFEST.json"
    path.write_text(json.dumps(manifest))
    for module in (data, training):
        monkeypatch.setattr(module, "MANIFEST_SHA256", file_sha(path))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield SmallConfig(
            stage="fixture",
            model=model,
            data_dir=str(root),
            runs_dir=str(tmp_path / "runs"),
            run_name="base",
            device="cpu",
            seq_len=8,
            initial_batch_tokens=32,
            batch_tokens=64,
            micro_batch_size=2,
            val_every=0,
            val_batches=1,
            log_every=1,
            ckpt_every=4,
        )
    finally:
        torch.set_num_threads(threads)
