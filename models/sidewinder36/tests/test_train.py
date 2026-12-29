"""Sidewinder-36M launcher, queue manifests, preflight gate, causal evals, continuation & recovery."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from models import load_model_from_ckpt
from models.mantis50.tests.fixtures import tiny_recipe
from models.mantis50.training import build_optimizer, train_step, validate
from models.mantis_turbo.eval import eval_lua_exec, eval_prontoqa_pairs
from models.sidewinder36 import Sidewinder36TrainConfig, Sidewinder36Transformer
from models.sidewinder36 import preflight as sw_preflight
from models.sidewinder36.train import parse_args, run_training
from models.trapdoor24.icot import _depth_kw
from scripts.eval_mantis_lua_pairs import score as score_lua_pair_item
from scripts.eval_maze_cycle_sweep import make_policy as make_maze_policy
from shared.benchmarks import resolve_depth_kwargs
from shared.model_api import causal_interventions, evaluation_kwargs
from shared.queue.manifest import load_manifest

from .test_model import tiny


@pytest.fixture
def recipe(tmp_path, monkeypatch):
    yield from tiny_recipe(tmp_path, monkeypatch, Sidewinder36TrainConfig, tiny())


def test_preflight_and_pilot_queue_manifests():
    queues_dir = Path(__file__).parents[3] / "queues"

    preflight = load_manifest(queues_dir / "sidewinder36_preflight.yaml")
    (pjob,) = preflight.jobs
    assert preflight.snapshot and pjob.group == "gpu"
    assert pjob.cmd[:3] == ["python", "-m", "models.sidewinder36.preflight"]

    pilot = load_manifest(queues_dir / "sidewinder36_pilot_100m.yaml")
    (job,) = pilot.jobs
    assert pilot.snapshot and job.group == "gpu"
    assert job.cmd[:3] == ["python", "-m", "models.sidewinder36.train"]
    cfg = parse_args(job.cmd[3:])
    assert cfg.stage == "pilot" and cfg.run_name == job.name
    assert cfg.recipe == "mantis50_v1" and cfg.seed == 1729
    assert cfg.micro_batch_size == 4 and not cfg.model.grad_checkpoint_burrow
    assert cfg.zero_center_balance_bias and cfg.horizon_scaled_ema
    assert cfg.resume_from is None and len(cfg.build_depth_schedule()) == 1984
    assert cfg.depth_triple == (4, 4, 4)
    assert job.run_dir == f"{cfg.runs_dir}/{cfg.run_name}"
    assert job.artifact == f"{job.run_dir}/summary.json"

    pilot_flags = tuple(job.cmd[3:])
    expected_preflight_args = tuple(
        a
        for i, a in enumerate(pilot_flags)
        if a not in ("--stage", "pilot", "--run-name", job.name)
        and (i == 0 or pilot_flags[i - 1] not in ("--stage", "--run-name"))
    )
    assert sw_preflight.PILOT_TRAIN_ARGS == expected_preflight_args
    assert sw_preflight.PREFLIGHT_MAX_DEPTH_UPDATES == 20
    assert sw_preflight.PREFLIGHT_MAX_DEPTH_CYCLES == 4
    assert sw_preflight.PREFLIGHT_MAX_RESERVED_GIB == 12.0

    # Fixed S=4 stage depth schedule across all 1,984 pilot updates
    sched = cfg.build_depth_schedule()
    counts = Counter(sched.depths)
    assert counts == {4: 1984}


def test_fixed_s4_validation_dual_loss_train_step_and_check_gradients(recipe):
    model = Sidewinder36Transformer(tiny())
    assert model.cfg.depth_triple == (4, 4, 4)
    x = torch.randint(2, 64, (1, 10))
    val_batches = {"prose_dclm": [(x, x, x > 0)]}

    full = validate(model, ({"prose_dclm": 1.0}, None, val_batches), "full", torch.device("cpu"))
    assert "val_loss_c4" in full and "val_loss_c9" not in full
    assert full["val_loss"] == pytest.approx(full["val_loss_c4"])
    assert "routing" in full and "stage1_stage4_agree" in full["routing"]

    quick = validate(model, ({"prose_dclm": 1.0}, None, val_batches), "quick", torch.device("cpu"))
    assert set(quick.keys()) == {"quick_loss_c4"}

    # train_step exercises dual-loss microbatch hook (`primary_ce_weight=0.75` + Stage-1 CE + KL)
    opt = build_optimizer(recipe, model)
    from models.kestrel25.data import training_loader
    from models.mantis50.data import next_batch
    from models.mantis_turbo.train import _build_role_weights

    loader = training_loader(recipe, _build_role_weights(recipe))
    metrics = train_step(recipe, model, opt, next_batch(recipe, loader, 0, "cpu"), 0, 4)
    assert metrics["cycles"] == 4 and metrics["grad_norm"] > 0.0
    sw_preflight.check_gradients(model)

    # Zeroing draft_adapter grad is caught immediately by preflight check_gradients
    model.draft_adapter.w_d1.weight.grad.zero_()
    with pytest.raises(RuntimeError, match="draft_adapter.w_d1.weight"):
        sw_preflight.check_gradients(model)


def test_shared_evaluators_and_sidewinder_interventions(tmp_path):
    class TinyTokenizer:
        vocab = {"<|eos|>": 1, "N": 2, "E": 3, "S": 4, "W": 5, "True": 6, "False": 7, "42": 8}

        def no_padding(self):
            return None

        def no_truncation(self):
            return None

        def token_to_id(self, tok: str):
            return self.vocab.get(tok)

        def encode(self, text: str, add_special_tokens: bool = False):
            del add_special_tokens
            if text in self.vocab:
                return SimpleNamespace(ids=[self.vocab[text]])
            return SimpleNamespace(ids=[2 + (ord(ch) % 50) for ch in text[:12]] or [2])

        def decode(self, ids, skip_special_tokens: bool = False):
            del skip_special_tokens
            rev = {v: k for k, v in self.vocab.items()}
            return "".join(rev.get(i, "x") for i in ids)

    torch.manual_seed(19)
    model = Sidewinder36Transformer(tiny()).eval()
    tok = TinyTokenizer()
    device = torch.device("cpu")

    c_causal, interventions = causal_interventions(model)
    assert c_causal == 4
    assert [label for label, _ in interventions] == ["stage1_only"]

    prontoqa_file = tmp_path / "prontoqa.jsonl"
    prontoqa_file.write_text(
        json.dumps({"hops": 4, "a": {"prompt": "rule a", "answer": "True"}, "b": {"prompt": "rule b", "answer": "False"}})
        + "\n"
    )
    lua_file = tmp_path / "lua.jsonl"
    lua_file.write_text(json.dumps({"family": "arith", "prompt": "x=42", "answer": "42"}) + "\n")

    for mode in (None, "wavefront_lossless", "serial_stage4", "stage1_only"):
        pq = eval_prontoqa_pairs(model, tok, prontoqa_file, cycles=4, decode_mode=mode, max_pairs=1, device=device)
        assert pq["n_pairs"] == 1
        lu = eval_lua_exec(model, tok, lua_file, cycles=4, decode_mode=mode, max_items=1, device=device)
        assert lu["n_items"] == 1
        assert isinstance(
            score_lua_pair_item(model, tok, device, 4, {"prompt": "x=42", "answer": "42"}, decode_mode=mode),
            bool,
        )

    with pytest.raises(ValueError, match="does not support gear"):
        eval_lua_exec(model, tok, lua_file, cycles=4, gear="skip", max_items=1, device=device)

    history = [{"position": (0, 0), "view": {"N": 0, "E": 1, "S": 1, "W": 0}}]
    for mode in (None, "serial_stage4", "stage1_only"):
        pol = make_maze_policy(model, tok, device, cycles=4, decode_mode=mode)
        assert pol((1, 1), history, ["N", "E", "S", "W"]) in ("N", "E", "S", "W")

    assert evaluation_kwargs(model) == {"cycles": 4, "intra_doc_mask": False}
    assert resolve_depth_kwargs(model, 4) == {"cycles": 4, "intra_doc_mask": False}
    assert _depth_kw(model, 4) == {"cycles": 4}


def test_pilot_resume_and_continue_1b(recipe, monkeypatch):
    cls = type(recipe)
    monkeypatch.setitem(cls.horizons, "pilot", 630)
    monkeypatch.setitem(cls.horizons, "continue_1b", 1000)

    pilot = run_training(replace(recipe, stage="pilot"))
    with pytest.raises(ValueError, match="resumable"):
        cls.continue_from_pilot(pilot / "ckpt_final_ema.pt", "ema")
    with pytest.raises(ValueError, match="completed pilot"):
        run_training(cls.continue_from_pilot(pilot / "ckpt_stable.pt", "early"))

    cfg = cls.continue_from_pilot(pilot / "ckpt_final.pt", "long")
    assert cfg.stage == "continue_1b" and cfg.depth_triple == (4, 4, 4)
    run = run_training(replace(cfg, ckpt_every=2))
    summary = json.loads((run / "summary.json").read_text())
    assert summary["arch"] == "sidewinder36"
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

    # Verify load_model_from_ckpt on both final and EMA checkpoints
    m_final, st = load_model_from_ckpt(run / "ckpt_final.pt", torch.device("cpu"))
    m_ema, _ = load_model_from_ckpt(run / "ckpt_final_ema.pt", torch.device("cpu"))
    assert isinstance(m_final, Sidewinder36Transformer) and isinstance(m_ema, Sidewinder36Transformer)
    assert st["arch"] == "sidewinder36"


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
