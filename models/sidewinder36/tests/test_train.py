"""Sidewinder-36M launcher, queue manifests, preflight gate, causal evals, continuation & recovery."""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from models import load_model_from_ckpt
from models.mantis50.tests.fixtures import tiny_recipe
from models.mantis50.training import _gradients, build_optimizer, train_step, validate
from models.mantis_turbo.eval import eval_lua_exec, eval_prontoqa_pairs
from models.sidewinder36 import Sidewinder36TrainConfig, Sidewinder36Transformer
from models.sidewinder36 import model as sw_mod
from models.sidewinder36 import preflight as sw_preflight
from models.sidewinder36.train import parse_args, run_training
from models.trapdoor24.icot import _depth_kw
from scripts.eval_mantis_lua_pairs import score as score_lua_pair_item
from scripts.eval_maze_cycle_sweep import make_policy as make_maze_policy
from shared.benchmarks import resolve_depth_kwargs
from shared.data import Microbatch, StepBatch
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
    assert cfg.micro_batch_size == 4 and not cfg.model.grad_checkpoint_burrow and not cfg.ckpt_c12_only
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


def test_preflight_queue_reaches_manifest_and_pilot_disables_checkpointing(monkeypatch):
    queues_dir = Path(__file__).parents[3] / "queues"

    class ReachedManifest(Exception):
        pass

    def capture_manifest(cfg):
        assert cfg.data_recipe == "mantis50_v1"
        assert not cfg.model.grad_checkpoint_burrow and not cfg.ckpt_c12_only
        raise ReachedManifest

    (pjob,) = load_manifest(queues_dir / "sidewinder36_preflight.yaml").jobs
    monkeypatch.setattr(sys, "argv", list(pjob.cmd[2:]))
    monkeypatch.setattr(sw_preflight, "check_manifest", capture_manifest)
    with pytest.raises(ReachedManifest):
        sw_preflight.main()

    # Pilot flags must not activate gradient checkpointing during S4 train_step
    (job,) = load_manifest(queues_dir / "sidewinder36_pilot_100m.yaml").jobs
    cfg = replace(parse_args(job.cmd[3:]), device="cpu")
    model = Sidewinder36Transformer(tiny()).train()
    opt = build_optimizer(cfg, model)
    x = torch.randint(2, 64, (4, 8))
    y = torch.randint(2, 64, (4, 8))
    tw = torch.ones_like(x, dtype=torch.float32)
    batch = StepBatch([Microbatch(x, y, tw, None, ["test"] * 4, tw > 0)], float(tw.sum().item()), x.numel(), {})
    with patch.object(sw_mod, "checkpoint", wraps=sw_mod.checkpoint) as chk:
        train_step(cfg, model, opt, batch, 0, 4)
        assert chk.call_count == 0


def test_dual_aux_loss_gradient_invariant_to_microbatch_split():
    torch.manual_seed(42)
    queues_dir = Path(__file__).parents[3] / "queues"
    (job,) = load_manifest(queues_dir / "sidewinder36_pilot_100m.yaml").jobs
    cfg = replace(parse_args(job.cmd[3:]), device="cpu", grad_clip=1e5)
    model = Sidewinder36Transformer(tiny()).train()
    opt = build_optimizer(cfg, model)

    torch.manual_seed(1)
    x = torch.randint(2, 64, (4, 8))
    y = torch.randint(2, 64, (4, 8))
    tw = torch.tensor([[0.25], [0.25], [1.0], [1.0]]).expand_as(x)

    def grad_for_split(mb_size: int) -> torch.Tensor:
        slices = [slice(i, i + mb_size) for i in range(0, 4, mb_size)]
        mbs = [Microbatch(x[s], y[s], tw[s], None, ["test"] * mb_size, tw[s] > 0) for s in slices]
        batch = StepBatch(mbs, float(tw.sum().item()), x.numel(), {})
        _gradients(cfg, model, opt, batch, 4)
        return model.draft_adapter.w_d2.weight.grad.clone()

    g_1x4 = grad_for_split(4)
    g_2x2 = grad_for_split(2)
    rel_err = float((g_1x4 - g_2x2).norm() / g_1x4.norm().clamp_min(1e-8))
    assert rel_err < 1e-4, f"Microbatch split gradient drift: {rel_err}"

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


def test_preflight_queue_reaches_manifest_and_pilot_disables_checkpointing(monkeypatch):
    queues_dir = Path(__file__).parents[3] / "queues"

    class ReachedManifest(Exception):
        pass

    def capture_manifest(cfg):
        assert cfg.data_recipe == "mantis50_v1"
        assert not cfg.model.grad_checkpoint_burrow and not cfg.ckpt_c12_only
        raise ReachedManifest

    (pjob,) = load_manifest(queues_dir / "sidewinder36_preflight.yaml").jobs
    monkeypatch.setattr(sys, "argv", list(pjob.cmd[2:]))
    monkeypatch.setattr(sw_preflight, "check_manifest", capture_manifest)
    with pytest.raises(ReachedManifest):
        sw_preflight.main()

    # Pilot flags must not activate gradient checkpointing during S4 train_step
    (job,) = load_manifest(queues_dir / "sidewinder36_pilot_100m.yaml").jobs
    cfg = replace(parse_args(job.cmd[3:]), device="cpu")
    model = Sidewinder36Transformer(tiny()).train()
    opt = build_optimizer(cfg, model)
    x = torch.randint(2, 64, (4, 8))
    y = torch.randint(2, 64, (4, 8))
    tw = torch.ones_like(x, dtype=torch.float32)
    batch = StepBatch([Microbatch(x, y, tw, None, ["test"] * 4, tw > 0)], float(tw.sum().item()), x.numel(), {})
    with patch.object(sw_mod, "checkpoint", wraps=sw_mod.checkpoint) as chk:
        train_step(cfg, model, opt, batch, 0, 4)
        assert chk.call_count == 0


def test_dual_aux_loss_gradient_invariant_to_microbatch_split():
    torch.manual_seed(42)
    queues_dir = Path(__file__).parents[3] / "queues"
    (job,) = load_manifest(queues_dir / "sidewinder36_pilot_100m.yaml").jobs
    cfg = replace(parse_args(job.cmd[3:]), device="cpu", grad_clip=1e5)
    model = Sidewinder36Transformer(tiny()).train()
    opt = build_optimizer(cfg, model)

    torch.manual_seed(1)
    x = torch.randint(2, 64, (4, 8))
    y = torch.randint(2, 64, (4, 8))
    tw = torch.tensor([[0.25], [0.25], [1.0], [1.0]]).expand_as(x)

    def grad_for_split(mb_size: int) -> torch.Tensor:
        slices = [slice(i, i + mb_size) for i in range(0, 4, mb_size)]
        mbs = [Microbatch(x[s], y[s], tw[s], None, ["test"] * mb_size, tw[s] > 0) for s in slices]
        batch = StepBatch(mbs, float(tw.sum().item()), x.numel(), {})
        _gradients(cfg, model, opt, batch, 4)
        return model.draft_adapter.w_d2.weight.grad.clone()

    g_1x4 = grad_for_split(4)
    g_2x2 = grad_for_split(2)
    rel_err = float((g_1x4 - g_2x2).norm() / g_1x4.norm().clamp_min(1e-8))
    assert rel_err < 1e-4, f"Microbatch split gradient drift: {rel_err}"


def test_custom_kernel_config_and_cpu_parity():
    from models.sidewinder36.train import sidewinder36_custom_kernels

    kc = sidewinder36_custom_kernels()
    expected_ops = (
        "trapdoor_moe_decode",
        "sidewinder_rmsnorm",
        "sidewinder_swiglu",
        "sidewinder_swiglu_interleaved",
        "sidewinder_qk_norm_rope",
        "sidewinder_stage_rms_pair_cat",
        "sidewinder_sigmoid_blend",
        "sidewinder_mlp_norm_delta_cat",
        "sidewinder_moe_permute",
        "sidewinder_moe_unpermute_add",
        "sidewinder_dual_ce_kl_loss",
        "sidewinder_wavefront_sync_anchor_decode",
        "sidewinder_wavefront_attn_decode",
        "sidewinder_wavefront_moe_decode",
        "sidewinder_lm_head_argmax_decode",
        "sidewinder_dense_swiglu_decode",
    )
    for op in expected_ops:
        assert kc.backend_for(op) == "custom", f"Expected {op} to use custom backend"

    torch.manual_seed(101)
    cfg = tiny(max_seq_len=32)
    m_torch = Sidewinder36Transformer(cfg).train()
    m_cus = Sidewinder36Transformer(cfg, kc).train()
    m_cus.load_state_dict(m_torch.state_dict())

    ids = torch.randint(2, cfg.vocab_size, (2, 16))
    targets = torch.randint(2, cfg.vocab_size, (2, 16))

    for mode in ("serial_stage4", "stage1_only"):
        out_t, loss_t, _ = m_torch(ids, targets=targets, cycles=4, decode_mode=mode)
        out_c, loss_c, _ = m_cus(ids, targets=targets, cycles=4, decode_mode=mode)
        torch.testing.assert_close(out_c, out_t, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(loss_c, loss_t, rtol=1e-5, atol=1e-5)

    m_torch.zero_grad()
    m_cus.zero_grad()
    _, lt, _ = m_torch(ids, targets=targets, cycles=4)
    _, lc, _ = m_cus(ids, targets=targets, cycles=4)
    lt.backward()
    lc.backward()
    for (n, pt), (_, pc) in zip(m_torch.named_parameters(), m_cus.named_parameters(), strict=True):
        if pt.grad is None:
            assert pc.grad is None, f"Unexpected grad on {n}"
        else:
            torch.testing.assert_close(pc.grad, pt.grad, rtol=1e-5, atol=1e-5)
