"""Run a tiny CPU schedule through the batch ramp, cooldown, checkpoints and EMA evaluation."""

import json

import numpy as np
import torch

from models import load_model_from_ckpt
from models.kestrel25.config import Kestrel25TrainConfig
from models.kestrel25.tests.test_kestrel25 import _tiny_cfg
from models.kestrel25.train import run_training


def test_schedule_checkpoint_and_metrics(tmp_path):
    for split in ("train", "val"):
        folder = tmp_path / "prose" / split
        folder.mkdir(parents=True)
        tokens = np.arange(512, dtype=np.uint16) % 100 + 2
        tokens.tofile(folder / "data.bin")
        (folder / "manifest.json").write_text(
            json.dumps({"shards": [{"file": "data.bin", "tokens": len(tokens)}]})
        )
    cfg = Kestrel25TrainConfig(
        model=_tiny_cfg(),
        data_mix="v2_1b",
        runs_dir=str(tmp_path),
        data_dir=str(tmp_path),
        device="cpu",
        seq_len=8,
        micro_batch_size=1,
        initial_batch_tokens=8,
        batch_tokens=16,
        batch_ramp_tokens=16,
        warmup_tokens=8,
        growth_tokens=32,
        stable_end_tokens=48,
        total_tokens=80,
        easy_split_end_tokens=0,
        domain_weights={"prose": 1.0},
        cooldown_domain_weights={"prose": 1.0},
        log_every=4,
        val_every=3,
        ckpt_every=5,
        val_batches=1,
    )
    run = run_training(cfg)
    config = json.loads((run / "config.json").read_text())
    rows = [
        json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()
    ]
    assert config["total_steps"] == rows[-1]["step"] == 6
    assert rows[-1]["tokens_seen"] == cfg.total_tokens
    assert [row["step"] for row in rows if "val_loss" in row] == [3, 6]
    assert all(row["train_loss"] > 0 and row["tok_per_sec"] > 0 for row in rows)
    state = torch.load(run / "ckpt_step_5.pt", map_location="cpu", weights_only=False)
    assert state["schedule_state"]["cursor"] == 5
    assert state["ema_state"] and state["loader_state"] and state["rng_state"]
    model, final = load_model_from_ckpt(run / "ckpt_final_ema.pt", torch.device("cpu"))
    assert final["is_ema"] and model.ARCH == "kestrel25"
