"""Chameleon-38M launcher, queue manifests, model registry, auxiliary ortho loss, and exact recovery."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from models import load_model_from_ckpt
from models.chameleon38 import Chameleon38TrainConfig
from models.chameleon38.preflight import (
    PILOT_TRAIN_ARGS,
    PREFLIGHT_MAX_DEPTH_CYCLES,
    PREFLIGHT_MAX_DEPTH_UPDATES,
    PREFLIGHT_MAX_RESERVED_GIB,
)
from models.chameleon38.train import parse_args, run_training
from models.mantis50.tests.fixtures import tiny_recipe
from models.trapdoor24.icot import _depth_kw
from shared.benchmarks import resolve_depth_kwargs
from shared.model_api import evaluation_kwargs
from shared.posttrain.sft import measure_expert_usage_unpadded
from shared.queue.manifest import load_manifest

from .test_model import tiny


@pytest.fixture
def recipe(tmp_path, monkeypatch):
    yield from tiny_recipe(tmp_path, monkeypatch, Chameleon38TrainConfig, tiny())


def test_preflight_and_pilot_queue_manifests():
    queues_dir = Path(__file__).parents[3] / "queues"

    preflight = load_manifest(queues_dir / "chameleon38_preflight.yaml")
    (pjob,) = preflight.jobs
    assert preflight.snapshot and pjob.group == "gpu"
    assert pjob.cmd[:3] == ["python", "-m", "models.chameleon38.preflight"]

    pilot = load_manifest(queues_dir / "chameleon38_pilot_100m.yaml")
    (job,) = pilot.jobs
    assert pilot.snapshot and job.group == "gpu"
    assert job.cmd[:3] == ["python", "-m", "models.chameleon38.train"]
    cfg = parse_args(job.cmd[3:])
    assert cfg.stage == "pilot" and cfg.run_name == job.name
    assert cfg.recipe == "mantis50_v1" and cfg.seed == 1729
    assert cfg.micro_batch_size == 4 and not cfg.model.grad_checkpoint_burrow
    assert cfg.ckpt_c12_only and cfg.horizon_scaled_ema and cfg.save_pre_growth_ckpt
    assert cfg.kernels.backend_for("chameleon_cheb_synth") == "custom"
    assert cfg.kernels.backend_for("chameleon_mhc_prep") == "custom"
    assert cfg.kernels.backend_for("chameleon_lane_combine_rmsnorm") == "custom"
    assert cfg.kernels.backend_for("chameleon_qnorm_partial_rope") == "custom"
    assert cfg.kernels.backend_for("chameleon_swiglu") == "custom"
    assert cfg.kernels.backend_for("chameleon_ode_lerp") == "custom"
    assert cfg.kernels.backend_for("chameleon_ortho_loss") == "custom"
    assert cfg.kernels.backend_for("trapdoor_sinkhorn") == "custom"
    assert cfg.kernels.backend_for("mantis_compare_prep") == "custom"
    assert cfg.kernels.backend_for("mantis_compare_decode") == "custom"
    assert cfg.resume_from is None and len(cfg.build_depth_schedule()) == 1984
    assert job.run_dir == f"{cfg.runs_dir}/{cfg.run_name}"
    assert job.artifact == f"{job.run_dir}/summary.json"

    # Preflight training flags must match the queued pilot exactly (aside from run_name)
    preflight_cfg = parse_args(["--stage", "pilot", "--run-name", job.name, *PILOT_TRAIN_ARGS])
    assert preflight_cfg == cfg
    assert PREFLIGHT_MAX_DEPTH_UPDATES == 20
    assert PREFLIGHT_MAX_DEPTH_CYCLES == 12
    assert PREFLIGHT_MAX_RESERVED_GIB == pytest.approx(12.0)


def test_continue_pilot_and_exact_resume(recipe, monkeypatch):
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

    run_1b = run_training(replace(recipe, stage="1b", depth_schedule_mode="progressive"))
    stable_path = run_1b / "ckpt_stable.pt"
    assert stable_path.is_file()
    stable_state = torch.load(stable_path, weights_only=False)
    assert stable_state["step"] == 11

    with pytest.raises(ValueError, match="800M ckpt_stable.pt"):
        run_training(cls.continue_from_1b_stable(run_1b / "ckpt_final.pt", "bad_final"))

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


def test_registry_model_api_and_posttrain_probe(recipe, monkeypatch):
    cls = type(recipe)
    monkeypatch.setitem(cls.horizons, "pilot", 630)
    run = run_training(replace(recipe, stage="pilot"))

    model, ckpt = load_model_from_ckpt(run / "ckpt_final_ema.pt", device="cpu")
    assert ckpt["arch"] == "chameleon38"
    assert model.ARCH == "chameleon38"
    assert evaluation_kwargs(model) == {"cycles": model.cfg.default_eval_cycles, "intra_doc_mask": False}
    assert resolve_depth_kwargs(model, None) == {"cycles": model.cfg.default_eval_cycles, "intra_doc_mask": False}
    assert _depth_kw(model, 6) == {"cycles": 6}

    # Verify SFT unpadded probe works cleanly on dense-basis (MoE-free) Chameleon-38M
    probes = [SimpleNamespace(prompt_ids=[2, 3, 4, 5, 6, 7])]
    stats = measure_expert_usage_unpadded(model, probes, device=torch.device("cpu"), use_bf16=False)
    assert "probe_lane_mean_offdiag_cos" in stats
    assert "probe_burrow_last_rel_delta" in stats
    assert "probe_expert_entropy_norm" not in stats

    # Verify loading and evaluating via load_model_from_ckpt inside torch.inference_mode()
    # (exact pattern used by shared/evaluation/runner.py)
    ids = torch.randint(2, model.cfg.vocab_size, (1, 10))
    with torch.no_grad():
        ref_logits = model(ids, cycles=model.cfg.default_eval_cycles, intra_doc_mask=False)[0]
    with torch.inference_mode():
        inf_model, _ = load_model_from_ckpt(run / "ckpt_final_ema.pt", device="cpu")
        kv = inf_model.make_cache(batch_size=1, max_seq_len=32, dtype=torch.float32, device="cpu")
        inf_model(ids[:, :-1], cycles=0, cache=kv, prefix_only=True)
        last = inf_model(ids[:, -1:], cycles=inf_model.cfg.default_eval_cycles, cache=kv)[0]
        torch.testing.assert_close(last, ref_logits[:, -1:], atol=1e-5, rtol=1e-5)
