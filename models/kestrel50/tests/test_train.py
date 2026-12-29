"""Kestrel-50M launcher, queue manifests, model registry, two-bank persistence and exact recovery."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from models import load_model_from_ckpt
from models.kestrel50 import Kestrel50TrainConfig
from models.kestrel50.train import parse_args, run_training
from models.mantis50.tests.fixtures import tiny_recipe
from models.trapdoor24.icot import _depth_kw
from shared.benchmarks import resolve_depth_kwargs
from shared.model_api import evaluation_kwargs
from shared.posttrain.sft import measure_expert_usage_unpadded
from shared.queue.manifest import load_manifest

from .test_model import tiny


@pytest.fixture
def recipe(tmp_path, monkeypatch):
    yield from tiny_recipe(tmp_path, monkeypatch, Kestrel50TrainConfig, tiny())


def test_preflight_and_pilot_queue_manifests():
    queues_dir = Path(__file__).parents[3] / "queues"

    preflight = load_manifest(queues_dir / "kestrel50_preflight.yaml")
    (pjob,) = preflight.jobs
    assert preflight.snapshot and pjob.group == "gpu"
    assert pjob.cmd[:3] == ["python", "-m", "models.kestrel50.preflight"]

    pilot = load_manifest(queues_dir / "kestrel50_pilot_100m.yaml")
    (job,) = pilot.jobs
    assert pilot.snapshot and job.group == "gpu"
    assert job.cmd[:3] == ["python", "-m", "models.kestrel50.train"]
    cfg = parse_args(job.cmd[3:])
    assert cfg.stage == "pilot" and cfg.run_name == job.name
    assert cfg.recipe == "mantis50_v1" and cfg.seed == 1729
    assert cfg.micro_batch_size == 4 and not cfg.model.grad_checkpoint_burrow
    assert cfg.zero_center_balance_bias and cfg.ckpt_c12_only and cfg.horizon_scaled_ema
    assert cfg.kernels.backend_for("kestrel_film_swiglu") == "custom"
    assert cfg.kernels.backend_for("mantis_compare_prep") == "custom"
    assert cfg.kernels.backend_for("mantis_compare_writeback") == "custom"
    assert cfg.kernels.backend_for("trapdoor_sinkhorn") == "custom"
    assert cfg.resume_from is None and len(cfg.build_depth_schedule()) == 1984
    assert job.run_dir == f"{cfg.runs_dir}/{cfg.run_name}"
    assert job.artifact == f"{job.run_dir}/summary.json"

    compare = load_manifest(queues_dir / "kestrel50_pilot_100m_compare.yaml")
    assert len(compare.jobs) == 2
    base_cfg = parse_args(compare.jobs[0].cmd[3:])
    ref_cfg = parse_args(compare.jobs[1].cmd[3:])
    assert not base_cfg.model.mid_refresh and ref_cfg.model.mid_refresh


def test_continue_pilot_and_recover_both_film_banks(recipe, monkeypatch):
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


def test_continue_from_1b_stable_to_2b_and_exact_resume(recipe, monkeypatch):
    cls = type(recipe)
    monkeypatch.setitem(cls.horizons, "pilot", 630)
    monkeypatch.setitem(cls.horizons, "1b", 630)
    monkeypatch.setitem(cls.horizons, "continue_2b", 1000)

    # Fresh 1B run saves ckpt_stable.pt right before cooldown and finishes 1B
    run_1b = run_training(replace(recipe, stage="1b", depth_schedule_mode="progressive"))
    stable_path = run_1b / "ckpt_stable.pt"
    assert stable_path.is_file()
    stable_state = torch.load(stable_path, weights_only=False)
    assert stable_state["step"] == 11  # cooldown_step for 630-token fixture

    # Reject non-stable step (e.g. ckpt_final.pt) and non-1b stage (e.g. pilot)
    with pytest.raises(ValueError, match="800M ckpt_stable.pt"):
        run_training(cls.continue_from_1b_stable(run_1b / "ckpt_final.pt", "bad_final"))
    pilot = run_training(replace(recipe, stage="pilot", run_name="pilot_not_1b"))
    with pytest.raises(ValueError, match="stage='1b'"):
        cls.continue_from_1b_stable(pilot / "ckpt_stable.pt", "bad_pilot")

    # Branch from 800M ckpt_stable.pt to 2B with zero LR dip and exact mid-run resume
    cfg_2b = cls.continue_from_1b_stable(stable_path, "ext_2b")
    assert cfg_2b.stage == "continue_2b"
    assert cfg_2b.learning_rates(stable_state["tokens_seen"]) == (cfg_2b.peak_lr, cfg_2b.muon_lr)
    run_2b = run_training(replace(cfg_2b, ckpt_every=2))
    summary = json.loads((run_2b / "summary.json").read_text())
    assert (summary["resumed_at"], summary["tokens_seen"]) == (11, 1024)
    assert summary["provenance"]["parent"]["stage"] == "1b"

    mid = run_2b / "ckpt_step_12.pt"
    branch = run_training(cls.resume(mid, "ext_2b_resumed"))
    expected = torch.load(run_2b / "ckpt_final.pt", weights_only=False)
    actual = torch.load(branch / "ckpt_final.pt", weights_only=False)
    for key in ("model_state_dict", "optimizer_state_dict", "ema_state"):
        torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)
    assert expected["loader_state"] == actual["loader_state"]
    assert expected["schedule_state"] == actual["schedule_state"]


def test_real_scale_1b_to_2b_schedule_and_lr_continuity(monkeypatch):
    from models.kestrel50.config import Kestrel50TrainConfig

    base = parse_args(["--stage", "1b", "--run-name", "k50_1b", "--pretrain-v2", "--kernels", "custom"])
    assert base.total_tokens == 1_000_000_000
    assert base.easy_split_end_tokens == 200_000_000
    assert base.stable_end_tokens == 800_000_000
    monkeypatch.setattr(
        "models.mantis50.training.load_checkpoint",
        lambda path, arch: {"train_config": base.to_dict()},
    )
    ext = parse_args(["--continue-from-1b-stable", "runs/kestrel50/k50_1b/ckpt_stable.pt", "--run-name", "k50_2b"])
    assert isinstance(ext, Kestrel50TrainConfig)
    assert ext.stage == "continue_2b" and ext.total_tokens == 2_000_000_000
    assert ext.easy_split_end_tokens == 200_000_000
    assert ext.batch_ramp_tokens == base.batch_ramp_tokens
    assert ext.warmup_tokens == base.warmup_tokens
    assert ext.stable_end_tokens == 1_600_000_000
    # Smooth peak LR right across the 800M branch point
    assert ext.learning_rates(800_000_000) == (ext.peak_lr, ext.muon_lr)
    assert ext.learning_rates(1_599_000_000) == (ext.peak_lr, ext.muon_lr)
    assert ext.learning_rates(1_900_000_000)[0] < ext.peak_lr
    sched = ext.build_depth_schedule()
    base_sched = base.build_depth_schedule()
    assert sched.depths[: base_sched.cooldown_step] == base_sched.depths[: base_sched.cooldown_step]


def test_exact_resume_registry_and_sft_probe(recipe):
    run = run_training(recipe)
    ref = torch.load(run / "ckpt_final.pt", weights_only=False)
    assert ref["step"] == 13 and ref["tokens_seen"] == 640
    for key in ("gear_a_film", "compare.film"):
        assert ref["model_state_dict"][f"{key}.balance_bias"].abs().sum() > 0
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
    assert len(final["routing"]["compare_by_cycle"]) == 4
    log = json.loads((run / "metrics.jsonl").read_text().splitlines()[0])
    assert log["a_load_entropy"] > 0 and log["b_load_entropy"] > 0

    model, state = load_model_from_ckpt(run / "ckpt_final_ema.pt", "cpu")
    assert model.ARCH == "kestrel50" and state["is_ema"]
    assert evaluation_kwargs(model) == {"cycles": 4, "intra_doc_mask": False}
    assert resolve_depth_kwargs(model, 12)["cycles"] == 12
    assert _depth_kw(model, 6) == {"cycles": 6}
    usage = measure_expert_usage_unpadded(
        model, [SimpleNamespace(prompt_ids=[5, 3, 2])], torch.device("cpu"), False
    )
    assert usage["probe_a_load_entropy"] > 0 and usage["probe_b_load_entropy"] > 0
    with pytest.raises(ValueError, match="resumable"):
        Kestrel50TrainConfig.resume(run / "ckpt_final_ema.pt", "invalid")
