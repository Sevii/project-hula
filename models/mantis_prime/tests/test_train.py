"""Prime launcher, model registry, control settings and exact training recovery."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from models import load_model_from_ckpt
from models.mantis50.tests.fixtures import tiny_recipe
from models.mantis_prime import MantisPrimeTrainConfig
from models.mantis_prime.train import parse_args, run_training
from models.mantis_prime.warmup_check import check_warmup
from models.trapdoor24.icot import _depth_kw
from shared.benchmarks import resolve_depth_kwargs
from shared.model_api import evaluation_kwargs
from shared.posttrain.sft import measure_expert_usage_unpadded
from shared.queue.manifest import load_manifest

from .test_model import tiny


@pytest.fixture
def recipe(tmp_path, monkeypatch):
    yield from tiny_recipe(tmp_path, monkeypatch, MantisPrimeTrainConfig, tiny())


@pytest.mark.parametrize(
    ("stage", "size", "updates"), [("pilot", "100m", 1984), ("full", "2b", 39674)]
)
def test_launch(stage, size, updates):
    path = Path(__file__).parents[3] / "queues" / f"mantis_prime_{stage}_{size}.yaml"
    manifest = load_manifest(path)
    (job,) = manifest.jobs
    assert manifest.snapshot and job.group == "gpu"
    assert job.cmd[:3] == ["python", "-m", "models.mantis_prime.train"]
    cfg = parse_args(job.cmd[3:])
    assert cfg.model.top_k == 2 and cfg.model.sync_blocks == 4
    assert cfg.stage == stage and cfg.run_name == job.name
    assert cfg.recipe == "mantis50_v1" and cfg.seed == 1729
    assert cfg.micro_batch_size == 4 and not cfg.model.grad_checkpoint_burrow
    assert cfg.kernels.backend_for("mantis_compare_decode") == "custom"
    assert cfg.kernels.backend_for("mantis_compare_prep") == "custom"
    assert cfg.resume_from is None and len(cfg.build_depth_schedule()) == updates
    assert job.run_dir == f"{cfg.runs_dir}/{cfg.run_name}"
    assert job.artifact == f"{job.run_dir}/summary.json"


def test_cli_controls():
    (job,) = load_manifest(
        Path(__file__).parents[3] / "queues/mantis_prime_top4_pilot_100m.yaml"
    ).jobs
    cfg = parse_args(job.cmd[3:])
    assert cfg.model.top_k == 4 and cfg.run_name == job.name
    assert job.run_dir == f"{cfg.runs_dir}/{cfg.run_name}"
    control = parse_args(
        [
            "--stage",
            "pilot",
            "--run-name",
            "small",
            "--tie-sync",
            "--n-routed-experts",
            "32",
        ]
    )
    assert control.model.expected_param_count() == 28_012_272
    with pytest.raises(SystemExit):
        parse_args(
            ["--run-name", "branch", "--resume-from", "unused.pt", "--top-k", "4"]
        )


def test_exact_resume_across_growth_and_cooldown(recipe):
    run = run_training(recipe)
    ref = torch.load(run / "ckpt_final.pt", weights_only=False)
    assert ref["step"] == 13 and ref["tokens_seen"] == 640
    assert (
        ref["model_state_dict"]["base.burrow_core.moe.load_balance_bias"].abs().sum()
        > 0
    )
    assert "base.burrow_core.moe._load_counts" not in ref["model_state_dict"]
    for checkpoint in ("ckpt_step_4", "ckpt_stable", "ckpt_step_12"):
        cfg = type(recipe).resume(run / f"{checkpoint}.pt", checkpoint)
        resumed = run_training(cfg)
        actual = torch.load(resumed / "ckpt_final.pt", weights_only=False)
        for key in ("model_state_dict", "optimizer_state_dict", "ema_state"):
            torch.testing.assert_close(ref[key], actual[key], rtol=0, atol=0)
        assert ref["loader_state"] == actual["loader_state"]
        assert ref["schedule_state"] == actual["schedule_state"]
    final = json.loads((run / "summary.json").read_text())["ema_final_val"]
    assert len(final["routing"]["by_cycle"]) == 12
    assert final["routing"]["valid_positions"] > 0
    log = json.loads((run / "metrics.jsonl").read_text().splitlines()[0])
    assert log["load_entropy"] > 0 and log["inactive_experts"] >= 0
    model, state = load_model_from_ckpt(run / "ckpt_final_ema.pt", "cpu")
    assert model.ARCH == "mantis_prime" and state["is_ema"]
    assert evaluation_kwargs(model) == {"cycles": 9, "intra_doc_mask": False}
    assert resolve_depth_kwargs(model, 12)["cycles"] == 12
    assert _depth_kw(model, 6) == {"cycles": 6}
    usage = measure_expert_usage_unpadded(
        model, [SimpleNamespace(prompt_ids=[5, 3, 2])], torch.device("cpu"), False
    )
    assert usage["probe_expert_entropy_norm"] > 0
    with pytest.raises(ValueError, match="resumable"):
        MantisPrimeTrainConfig.resume(run / "ckpt_final_ema.pt", "invalid")


def test_warmup_stops_at_first_peak_without_writing_weights(recipe):
    steps = check_warmup(recipe)
    assert len(steps) == 2
    assert steps[0]["lr"] < steps[1]["lr"] == recipe.peak_lr
    assert (
        steps[0]["start_position"] < recipe.warmup_tokens <= steps[1]["start_position"]
    )
    assert not Path(recipe.runs_dir).exists()


def test_saved_control_config(recipe):
    control = replace(recipe, model=tiny(top_k=4, tie_sync=True))
    path = run_training(control) / "ckpt_step_4.pt"
    cfg = type(control).resume(path, "branch")
    assert cfg.model == control.model
    model, _ = load_model_from_ckpt(path, "cpu")
    assert model.cfg == control.model
    assert len(model.base.sync_core) == 1 and model.base.burrow_core.moe.top_k == 4
