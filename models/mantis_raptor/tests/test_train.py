"""Raptor launcher, model registry, two-bank persistence and exact training recovery."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from models import load_model_from_ckpt
from models.mantis50.tests.fixtures import tiny_recipe
from models.mantis_raptor import MantisRaptorTrainConfig
from models.mantis_raptor.train import parse_args, run_training
from models.trapdoor24.icot import _depth_kw
from shared.benchmarks import resolve_depth_kwargs
from shared.model_api import evaluation_kwargs
from shared.posttrain.sft import measure_expert_usage_unpadded
from shared.queue.manifest import load_manifest

from .test_model import tiny


@pytest.fixture
def recipe(tmp_path, monkeypatch):
    yield from tiny_recipe(tmp_path, monkeypatch, MantisRaptorTrainConfig, tiny())


@pytest.mark.parametrize(
    ("stage", "size", "updates"), [("pilot", "100m", 1984), ("full", "2b", 39674)]
)
def test_launch(stage, size, updates):
    path = Path(__file__).parents[3] / "queues" / f"mantis_raptor_{stage}_{size}.yaml"
    manifest = load_manifest(path)
    (job,) = manifest.jobs
    assert manifest.snapshot and job.group == "gpu"
    assert job.cmd[:3] == ["python", "-m", "models.mantis_raptor.train"]
    cfg = parse_args(job.cmd[3:])
    assert cfg.stage == stage and cfg.run_name == job.name
    assert cfg.recipe == "mantis50_v1" and cfg.seed == 1729
    assert cfg.micro_batch_size == 4 and not cfg.model.grad_checkpoint_burrow
    assert cfg.kernels.backend_for("mantis_compare_decode") == "torch"
    assert cfg.kernels.backend_for("mantis_compare_prep") == "custom"
    assert cfg.resume_from is None and len(cfg.build_depth_schedule()) == updates
    assert job.run_dir == f"{cfg.runs_dir}/{cfg.run_name}"
    assert job.artifact == f"{job.run_dir}/summary.json"


def test_continue_pilot_and_recover_both_banks(recipe, monkeypatch):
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
    summary = json.loads((run / "summary.json").read_text())
    assert (summary["resumed_at"], summary["tokens_seen"]) == (13, 1024)
    first = torch.load(run / "ckpt_step_14.pt", weights_only=False)
    assert first["tokens_seen"] == 704 and "ema_state" not in first
    assert first["loader_state"]["weights"] == cfg.domain_weights
    branch = run_training(cls.resume(run / "ckpt_step_14.pt", "recovered"))
    expected = torch.load(run / "ckpt_final.pt", weights_only=False)
    actual = torch.load(branch / "ckpt_final.pt", weights_only=False)
    for key in ("model_state_dict", "optimizer_state_dict", "ema_state"):
        torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)
    assert expected["loader_state"] == actual["loader_state"]
    assert expected["schedule_state"] == actual["schedule_state"]


def test_exact_resume_across_cooldown_and_both_biases(recipe):
    run = run_training(recipe)
    ref = torch.load(run / "ckpt_final.pt", weights_only=False)
    assert ref["step"] == 13 and ref["tokens_seen"] == 640
    for key in ("base.burrow_core.moe", "compare.moe"):
        assert ref["model_state_dict"][f"{key}.load_balance_bias"].abs().sum() > 0
        assert f"{key}._load_counts" not in ref["model_state_dict"]
    for checkpoint in ("ckpt_step_4", "ckpt_stable", "ckpt_step_12"):
        cfg = type(recipe).resume(run / f"{checkpoint}.pt", checkpoint)
        resumed = run_training(cfg)
        actual = torch.load(resumed / "ckpt_final.pt", weights_only=False)
        for key in ("model_state_dict", "optimizer_state_dict", "ema_state"):
            torch.testing.assert_close(ref[key], actual[key], rtol=0, atol=0)
        assert ref["loader_state"] == actual["loader_state"]
        assert ref["schedule_state"] == actual["schedule_state"]
    final = json.loads((run / "summary.json").read_text())["ema_final_val"]
    assert len(final["routing"]["compare_by_cycle"]) == 9
    assert len(final["routing"]["b_switch_rates"]) == 8
    log = json.loads((run / "metrics.jsonl").read_text().splitlines()[0])
    assert log["a_load_entropy"] > 0 and log["b_load_entropy"] > 0
    model, state = load_model_from_ckpt(run / "ckpt_final_ema.pt", "cpu")
    assert model.ARCH == "mantis_raptor" and state["is_ema"]
    assert evaluation_kwargs(model) == {"cycles": 9, "intra_doc_mask": False}
    assert resolve_depth_kwargs(model, 12)["cycles"] == 12
    assert _depth_kw(model, 6) == {"cycles": 6}
    usage = measure_expert_usage_unpadded(
        model, [SimpleNamespace(prompt_ids=[5, 3, 2])], torch.device("cpu"), False
    )
    assert usage["probe_a_load_entropy"] > 0 and usage["probe_b_load_entropy"] > 0
    with pytest.raises(ValueError, match="resumable"):
        MantisRaptorTrainConfig.resume(run / "ckpt_final_ema.pt", "invalid")
