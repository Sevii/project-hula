"""Round-trip the real trainer, validation, scheduler, optimizer and paired streams."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from models import load_model_from_ckpt
from models.kestrel25.data import file_sha
from models.mantis50 import data, training
from models.mantis_hive.config import MantisHiveTrainConfig
from models.mantis_hive.train import parse_args, run_training
from shared.benchmarks import resolve_depth_kwargs
from shared.model_api import evaluation_kwargs

from .test_model import tiny


@pytest.mark.parametrize(("stage", "updates"), [("pilot", 1984), ("full", 39674)])
def test_settings(stage, updates):
    cfg = parse_args(["--run-name", "test", "--stage", stage])
    assert cfg.model.arch == "mantis_hive"
    assert cfg.model.memory_mode == "hive"
    assert not cfg.model.grad_checkpoint_burrow
    assert cfg.model.intra_doc_mask
    assert cfg.learning_rates(cfg.warmup_tokens) == (4e-4, 0.003)
    assert len(cfg.build_depth_schedule()) == updates
    assert cfg.learning_rates(cfg.total_tokens) == pytest.approx((4e-6, 3e-5))
    assert cfg.balance_eta(cfg.total_tokens) == 0
    assert cfg.domain_weights == data.Mantis50DataConfig(stage).domain_weights


class SmallConfig(MantisHiveTrainConfig):
    def __post_init__(self):
        object.__setattr__(self, "domain_weights", {"prose": 0.5, "prontoqa": 0.5})
        object.__setattr__(
            self, "cooldown_domain_weights", {"prose": 0.25, "prontoqa": 0.75}
        )


@pytest.fixture
def recipe(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(data.HORIZONS, "fixture", 640)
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
            model=tiny(),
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


def test_exact_resume_and_model_registry(recipe):
    run = run_training(recipe)
    with pytest.raises(FileExistsError):
        run_training(recipe)
    ref = torch.load(run / "ckpt_final.pt", weights_only=False)
    assert ref["tokens_seen"] == 640 and ref["step"] == 13
    assert ref["curriculum_state"] == {"full": True, "ramped": True, "cooldown": True}
    assert ref["ema_state"]
    for name in ("ckpt_step_4", "ckpt_stable", "ckpt_step_12"):
        cfg = SmallConfig.resume(run / f"{name}.pt", name)
        branch = run_training(cfg)
        actual = torch.load(branch / "ckpt_final.pt", weights_only=False)
        for key in (
            "model_state_dict",
            "optimizer_state_dict",
            "ema_state",
        ):
            torch.testing.assert_close(ref[key], actual[key], rtol=0, atol=0)
        assert ref["loader_state"] == actual["loader_state"]
        assert ref["schedule_state"] == actual["schedule_state"]
        assert (
            json.loads((branch / "summary.json").read_text())["ema_final_val"]
            == json.loads((run / "summary.json").read_text())["ema_final_val"]
        )
    model, state = load_model_from_ckpt(run / "ckpt_final_ema.pt", "cpu")
    assert state["is_ema"] and state["tokenizer_sha256"]
    assert evaluation_kwargs(model) == {"cycles": 9, "intra_doc_mask": False}
    assert resolve_depth_kwargs(model, 12)["cycles"] == 12
    with pytest.raises(ValueError, match="resumable"):
        SmallConfig.resume(run / "ckpt_final_ema.pt", "bad")


@pytest.mark.parametrize(("stage", "size"), [("pilot", "100m"), ("full", "2b")])
def test_queue_matches_trainer(stage, size):
    from shared.queue.manifest import load_manifest

    root = Path(__file__).parents[3]
    manifest = load_manifest(root / "queues" / f"mantis_hive_{stage}_{size}.yaml")
    (job,) = manifest.jobs
    assert manifest.snapshot and job.group == "gpu"
    assert job.cmd[:3] == ["python", "-m", "models.mantis_hive.train"]
    cfg = parse_args(job.cmd[3:])
    assert cfg.stage == stage and cfg.run_name == job.name
    assert cfg.resume_from is None
    assert cfg.micro_batch_size == 4 and not cfg.model.grad_checkpoint_burrow
    assert job.run_dir == f"{cfg.runs_dir}/{cfg.run_name}"
    assert job.artifact == f"{job.run_dir}/summary.json"


def test_interrupted_final_evaluation(recipe, monkeypatch):
    original = training.validate

    def interrupt(*args, **kwargs):
        raise InterruptedError

    monkeypatch.setattr(training, "validate", interrupt)
    with pytest.raises(InterruptedError):
        run_training(recipe)
    run = Path(recipe.runs_dir) / recipe.run_name
    assert not (run / "summary.json").exists()
    monkeypatch.setattr(training, "validate", original)
    run_training(SmallConfig.resume(run / "ckpt_final.pt", recipe.run_name))
    records = [
        json.loads(row) for row in (run / "metrics.jsonl").read_text().splitlines()
    ]
    assert [r["step"] for r in records] == list(range(1, 14))
    assert records[-1]["val_loss_prose_c12"] > 0
    assert (run / "ckpt_final_ema.pt").exists()


def test_wrong_manifest_stops_before_training(recipe):
    root = Path(recipe.data_dir)
    (root / "MANIFEST.json").write_text((root / "MANIFEST.json").read_text() + "\n")
    with pytest.raises(ValueError, match="audited v3"):
        run_training(recipe)
    assert not list((Path(recipe.runs_dir) / recipe.run_name).iterdir())


def test_reject_modified_resume_settings(recipe):
    from dataclasses import replace

    run = run_training(recipe)
    cfg = SmallConfig.resume(run / "ckpt_step_4.pt", "changed")
    with pytest.raises(ValueError, match="dataset changed.*peak_lr"):
        run_training(replace(cfg, peak_lr=1e-8))
