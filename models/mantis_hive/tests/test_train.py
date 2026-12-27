"""Round-trip the real trainer, validation, scheduler, optimizer and paired streams."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from models import load_model_from_ckpt
from models.mantis50 import data, training
from models.mantis50.tests.fixtures import tiny_recipe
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


@pytest.fixture
def recipe(tmp_path, monkeypatch):
    yield from tiny_recipe(tmp_path, monkeypatch, MantisHiveTrainConfig, tiny())


def test_continue_to_1b_and_resume(recipe, monkeypatch):
    cls = type(recipe)
    monkeypatch.setitem(cls.horizons, "pilot", 630)
    monkeypatch.setitem(cls.horizons, "continue_1b", 1000)
    pilot = run_training(replace(recipe, stage="pilot"))
    with pytest.raises(ValueError, match="resumable"):
        cls.continue_from_pilot(pilot / "ckpt_final_ema.pt", "ema")
    with pytest.raises(ValueError, match="completed pilot"):
        run_training(cls.continue_from_pilot(pilot / "ckpt_stable.pt", "early"))
    cfg = cls.continue_from_pilot(pilot / "ckpt_final.pt", "long")
    run = run_training(replace(cfg, ckpt_every=2))
    assert json.loads((pilot / "summary.json").read_text())["tokens_seen"] == 640
    summary = json.loads((run / "summary.json").read_text())
    assert (summary["resumed_at"], summary["tokens_seen"]) == (13, 1024)
    first = torch.load(run / "ckpt_step_14.pt", weights_only=False)
    assert first["loader_state"]["weights"] == cfg.domain_weights
    assert first["tokens_seen"] == 704 and "ema_state" not in first
    expected = torch.load(run / "ckpt_final.pt", weights_only=False)
    for step in (14, 18):
        branch = run_training(
            cls.resume(run / f"ckpt_step_{step}.pt", f"resume_{step}")
        )
        actual = torch.load(branch / "ckpt_final.pt", weights_only=False)
        for key in ("model_state_dict", "optimizer_state_dict", "ema_state"):
            torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
        assert actual["loader_state"] == expected["loader_state"]
        assert actual["schedule_state"] == expected["schedule_state"]


def test_1b_schedule_preserves_pilot(monkeypatch):
    pilot = parse_args(["--run-name", "pilot", "--stage", "pilot"])
    monkeypatch.setattr(
        training,
        "load_checkpoint",
        lambda path, arch: {"train_config": pilot.to_dict()},
    )
    cfg = parse_args(["--run-name", "long", "--continue-from-pilot", "ckpt_final.pt"])
    prefix = pilot.build_depth_schedule()
    schedule = cfg.build_depth_schedule()
    assert schedule.depths[:1984] == prefix.depths
    assert cfg.learning_rates(100_007_936) == pilot.learning_rates(100_007_936 - 65536)
    assert cfg.learning_rates(cfg.warmup_tokens) == (cfg.peak_lr, cfg.muon_lr)
    assert cfg.domain_weights_at(90_000_000) == pilot.cooldown_domain_weights
    assert cfg.domain_weights_at(100_007_936) == pilot.domain_weights
    assert len(schedule) == 15717 and cfg.ckpt_every == 1000
    seen = 0
    for step in range(len(schedule)):
        assert (step >= schedule.growth_step) == (seen >= 650_000_000)
        assert (step >= schedule.cooldown_step) == (seen >= 800_000_000)
        seen += cfg.current_batch_tokens(seen)
    assert seen == 1_000_013_824


def test_exact_resume_and_model_registry(recipe):
    run = run_training(recipe)
    with pytest.raises(FileExistsError):
        run_training(recipe)
    ref = torch.load(run / "ckpt_final.pt", weights_only=False)
    assert ref["tokens_seen"] == 640 and ref["step"] == 13
    assert ref["curriculum_state"] == {"full": True, "ramped": True, "cooldown": True}
    assert ref["ema_state"]
    for name in ("ckpt_step_4", "ckpt_stable", "ckpt_step_12"):
        cfg = type(recipe).resume(run / f"{name}.pt", name)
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
        type(recipe).resume(run / "ckpt_final_ema.pt", "bad")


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
    run_training(type(recipe).resume(run / "ckpt_final.pt", recipe.run_name))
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
    run = run_training(recipe)
    cfg = type(recipe).resume(run / "ckpt_step_4.pt", "changed")
    with pytest.raises(ValueError, match="dataset changed.*peak_lr"):
        run_training(replace(cfg, peak_lr=1e-8))
