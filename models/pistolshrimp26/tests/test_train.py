"""PistolShrimp-26M launcher, queue manifests, depth schedule, preflight gate, causal evals & recovery."""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from models import load_model_from_ckpt
from models.mantis50.tests.fixtures import tiny_recipe
from models.mantis50.training import build_optimizer, train_step, validate
from models.mantis_turbo.eval import eval_lua_exec, eval_prontoqa_pairs
from models.pistolshrimp26 import PistolShrimp26TrainConfig, PistolShrimp26Transformer
from models.pistolshrimp26 import preflight as ps_preflight
from models.pistolshrimp26.train import parse_args, run_training
from models.trapdoor24.icot import _depth_kw
from scripts.eval_mantis_lua_pairs import score as score_lua_pair_item
from scripts.eval_maze_cycle_sweep import make_policy as make_maze_policy
from shared.benchmarks import resolve_depth_kwargs
from shared.data import MultiDomainDataLoader, ROLE_ANSWER, ROLE_EOS, ROLE_PROMPT
from shared.model_api import causal_interventions, evaluation_kwargs
from shared.queue.manifest import load_manifest

from .test_model import tiny


@pytest.fixture
def recipe(tmp_path, monkeypatch):
    yield from tiny_recipe(tmp_path, monkeypatch, PistolShrimp26TrainConfig, tiny())


def test_preflight_and_pilot_queue_manifests():
    queues_dir = Path(__file__).parents[3] / "queues"

    preflight = load_manifest(queues_dir / "pistolshrimp26_preflight.yaml")
    (pjob,) = preflight.jobs
    assert preflight.snapshot and pjob.group == "gpu"
    assert pjob.cmd[:3] == ["python", "-m", "models.pistolshrimp26.preflight"]

    pilot = load_manifest(queues_dir / "pistolshrimp26_pilot_100m.yaml")
    (job,) = pilot.jobs
    assert pilot.snapshot and job.group == "gpu"
    assert job.cmd[:3] == ["python", "-m", "models.pistolshrimp26.train"]
    cfg = parse_args(job.cmd[3:])
    assert cfg.stage == "pilot" and cfg.run_name == job.name
    assert cfg.recipe == "mantis50_v1" and cfg.seed == 1729
    assert cfg.micro_batch_size == 4 and not cfg.model.grad_checkpoint_burrow
    assert cfg.zero_center_balance_bias and cfg.ckpt_c12_only and cfg.horizon_scaled_ema
    assert cfg.resume_from is None and len(cfg.build_depth_schedule()) == 1984
    assert cfg.depth_triple == (8, 12, 16)
    assert job.run_dir == f"{cfg.runs_dir}/{cfg.run_name}"
    assert job.artifact == f"{job.run_dir}/summary.json"

    pilot_flags = tuple(job.cmd[3:])
    expected_preflight_args = tuple(
        a
        for i, a in enumerate(pilot_flags)
        if a not in ("--stage", "pilot", "--run-name", job.name)
        and (i == 0 or pilot_flags[i - 1] not in ("--stage", "--run-name"))
    )
    assert ps_preflight.PILOT_TRAIN_ARGS == expected_preflight_args
    assert ps_preflight.PREFLIGHT_MAX_DEPTH_UPDATES == 20
    assert ps_preflight.PREFLIGHT_MAX_DEPTH_CYCLES == 16
    assert ps_preflight.PREFLIGHT_MAX_RESERVED_GIB == 12.0

    # Native R_piston = (8, 12, 16) progressive depth schedule
    sched = cfg.build_depth_schedule()
    counts = Counter(sched.depths)
    assert set(counts.keys()) == {8, 12, 16}
    assert counts[8] == 1408 and counts[12] == 415 and counts[16] == 161


def test_native_depth_validation_ckpt_and_check_gradients(recipe, monkeypatch):
    model = PistolShrimp26Transformer(tiny())
    assert model.cfg.depth_triple == (2, 4, 6)
    x = torch.randint(2, 64, (1, 16))
    val_batches = {"prose_dclm": [(x, x, x > 0)]}

    full = validate(model, ({"prose_dclm": 1.0}, None, val_batches), "full", torch.device("cpu"))
    assert "val_loss_c2" in full and "val_loss_c4" in full and "val_loss_c6" in full
    assert full["val_loss"] == pytest.approx(full["val_loss_c4"])
    assert "routing" in full and "piston_rms" in full["routing"]

    quick = validate(model, ({"prose_dclm": 1.0}, None, val_batches), "quick", torch.device("cpu"))
    assert set(quick.keys()) == {"quick_loss_c4"}

    # ckpt_c12_only activates piston-loop checkpointing at PistolShrimp's deep depth (6 in tiny, 16 in full)
    cfg = replace(recipe, ckpt_c12_only=True)
    opt = build_optimizer(cfg, model)
    from models.kestrel25.data import training_loader
    from models.mantis50.data import next_batch
    from models.mantis_turbo.train import _build_role_weights

    loader = training_loader(cfg, _build_role_weights(cfg))
    seen_ckpt: list[bool] = []
    orig_fwd = model.forward

    def spy_fwd(*a, **kw):
        seen_ckpt.append(model.cfg.grad_checkpoint_burrow)
        return orig_fwd(*a, **kw)

    monkeypatch.setattr(model, "forward", spy_fwd)
    train_step(cfg, model, opt, next_batch(cfg, loader, 0, "cpu"), 0, 4)
    assert seen_ckpt[-1] is False and model.cfg.grad_checkpoint_burrow is False
    train_step(cfg, model, opt, next_batch(cfg, loader, 32, "cpu"), 32, 6)
    assert seen_ckpt[-1] is True and model.cfg.grad_checkpoint_burrow is False

    # check_gradients passes after a real train_step and catches a dead parameter
    ps_preflight.check_gradients(model)
    model.p_seed.grad.zero_()
    with pytest.raises(RuntimeError, match="p_seed"):
        ps_preflight.check_gradients(model)


def test_shared_evaluators_and_pistolshrimp_interventions(tmp_path):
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
    model = PistolShrimp26Transformer(tiny()).eval()
    tok = TinyTokenizer()
    device = torch.device("cpu")

    c_causal, interventions = causal_interventions(model)
    assert c_causal == model.cfg.default_eval_cycles
    assert [label for label, _ in interventions] == ["zero_loops", "mask_pistons"]

    prontoqa_file = tmp_path / "prontoqa.jsonl"
    prontoqa_file.write_text(
        json.dumps({"hops": 4, "a": {"prompt": "rule a", "answer": "True"}, "b": {"prompt": "rule b", "answer": "False"}})
        + "\n"
    )
    lua_file = tmp_path / "lua.jsonl"
    lua_file.write_text(json.dumps({"family": "arith", "prompt": "x=42", "answer": "42"}) + "\n")

    for mode in (None, "zero_loops", "mask_pistons"):
        pq = eval_prontoqa_pairs(model, tok, prontoqa_file, cycles=4, piston_mode=mode, max_pairs=1, device=device)
        assert pq["n_pairs"] == 1
        lu = eval_lua_exec(model, tok, lua_file, cycles=4, piston_mode=mode, max_items=1, device=device)
        assert lu["n_items"] == 1
        assert isinstance(
            score_lua_pair_item(model, tok, device, 4, {"prompt": "x=42", "answer": "42"}, piston_mode=mode),
            bool,
        )

    with pytest.raises(ValueError, match="does not support gear"):
        eval_lua_exec(model, tok, lua_file, cycles=4, gear="skip", max_items=1, device=device)

    history = [{"position": (0, 0), "view": {"N": 0, "E": 1, "S": 1, "W": 0}}]
    for mode in (None, "zero_loops", "mask_pistons"):
        pol = make_maze_policy(model, tok, device, cycles=4, piston_mode=mode)
        assert pol((1, 1), history, ["N", "E", "S", "W"]) in ("N", "E", "S", "W")

    assert evaluation_kwargs(model) == {"cycles": 4, "intra_doc_mask": False}
    assert resolve_depth_kwargs(model, 4) == {"cycles": 4, "intra_doc_mask": False}
    assert _depth_kw(model, 4) == {"cycles": 4}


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
    assert cfg.stage == "continue_1b" and cfg.depth_triple == (2, 4, 6)
    run = run_training(replace(cfg, ckpt_every=2))
    summary = json.loads((run / "summary.json").read_text())
    assert summary["arch"] == "pistolshrimp26"
    assert (summary["resumed_at"], summary["tokens_seen"]) == (13, 1024)

    branch = run_training(cls.resume(run / "ckpt_step_14.pt", "recovered"))
    expected = torch.load(run / "ckpt_final.pt", weights_only=False)
    actual = torch.load(branch / "ckpt_final.pt", weights_only=False)
    for key in ("model_state_dict", "optimizer_state_dict", "ema_state"):
        torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)
    assert expected["loader_state"] == actual["loader_state"]
    assert expected["schedule_state"] == actual["schedule_state"]


def test_preflight_queue_reaches_manifest_and_isolation_keeps_eos(monkeypatch):
    queues_dir = Path(__file__).parents[3] / "queues"

    # 1. Queued preflight command parses cleanly with pilot's mantis50_v1 recipe and reaches check_manifest
    class ReachedManifest(Exception):
        pass

    def capture_manifest(cfg):
        assert cfg.data_recipe == "mantis50_v1"
        raise ReachedManifest

    (pjob,) = load_manifest(queues_dir / "pistolshrimp26_preflight.yaml").jobs
    monkeypatch.setattr(sys, "argv", list(pjob.cmd[2:]))
    monkeypatch.setattr(ps_preflight, "check_manifest", capture_manifest)
    with pytest.raises(ReachedManifest):
        ps_preflight.main()

    # 2. Preflight isolation fixture puts EOS in both row 0 and row 1 at identical positions
    model = PistolShrimp26Transformer(tiny()).eval()
    orig_randint = torch.randint

    def cpu_randint(*args, **kwargs):
        kwargs["device"] = torch.device("cpu")
        kwargs["generator"] = torch.Generator().manual_seed(1729)
        return orig_randint(*args, **kwargs)

    class CapturedIds(Exception):
        pass

    def capture_fwd(ids, **_kw):
        cuts = ids.eq(model.cfg.eos_id)
        assert cuts[0].any() and torch.equal(cuts[0], cuts[1])
        raise CapturedIds

    monkeypatch.setattr(torch, "randint", cpu_randint)
    monkeypatch.setattr(model, "forward", capture_fwd)
    with pytest.raises(CapturedIds):
        ps_preflight.check_isolation(model)


@torch.inference_mode()
def test_packed_validation_preserves_role_trigger(tmp_path):
    torch.manual_seed(1729)
    model = PistolShrimp26Transformer(tiny(chunk_size=64, max_seq_len=96)).eval()
    folder = tmp_path / "lua_exec" / "val"
    folder.mkdir(parents=True)
    ids = torch.randint(2, model.cfg.vocab_size, (40,)).tolist() + [model.cfg.eos_id]
    roles = [ROLE_PROMPT] * 25 + [ROLE_ANSWER] * 15 + [ROLE_EOS]
    np.asarray(ids, dtype=np.uint16).tofile(folder / "ids.bin")
    np.asarray(roles, dtype=np.uint8).tofile(folder / "ids.role.bin")
    (folder / "manifest.json").write_text(
        json.dumps(
            {
                "has_roles": True,
                "pack_mode": "binpack",
                "shards": [{"file": "ids.bin", "role_file": "ids.role.bin", "tokens": 41}],
            }
        )
    )
    cpu = torch.device("cpu")
    weights = {"lua_exec": 1.0}
    loader = MultiDomainDataLoader(tmp_path, 40, 1, 1, weights=weights, split="val")
    rows = loader.domain_val_batches_masked("lua_exec", 1, 1, device=cpu, block_ids=[0])
    report = validate(model, (weights, loader, {"lua_exec": rows}), "full", cpu)
    x, y, role = loader.streams["lua_exec"]._read_block_by_id(0)
    logits = model(torch.tensor(x)[None], aux_roles=torch.tensor(role)[None])[0]
    expected = F.cross_entropy(logits[0], torch.tensor(y)).item()
    assert report["val_loss"] == pytest.approx(expected, abs=1e-5)
    assert report["routing"]["n_active_segments"] == 1

    m_final, st = load_model_from_ckpt(run / "ckpt_final.pt", torch.device("cpu"))
    m_ema, _ = load_model_from_ckpt(run / "ckpt_final_ema.pt", torch.device("cpu"))
    assert isinstance(m_final, PistolShrimp26Transformer) and isinstance(m_ema, PistolShrimp26Transformer)
    assert st["arch"] == "pistolshrimp26"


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


def test_preflight_queue_reaches_manifest_and_isolation_keeps_eos(monkeypatch):
    queues_dir = Path(__file__).parents[3] / "queues"

    # 1. Queued preflight command parses cleanly with pilot's mantis50_v1 recipe and reaches check_manifest
    class ReachedManifest(Exception):
        pass

    def capture_manifest(cfg):
        assert cfg.data_recipe == "mantis50_v1"
        raise ReachedManifest

    (pjob,) = load_manifest(queues_dir / "pistolshrimp26_preflight.yaml").jobs
    monkeypatch.setattr(sys, "argv", list(pjob.cmd[2:]))
    monkeypatch.setattr(ps_preflight, "check_manifest", capture_manifest)
    with pytest.raises(ReachedManifest):
        ps_preflight.main()

    # 2. Preflight isolation fixture puts EOS in both row 0 and row 1 at identical positions
    model = PistolShrimp26Transformer(tiny()).eval()
    orig_randint = torch.randint

    def cpu_randint(*args, **kwargs):
        kwargs["device"] = torch.device("cpu")
        kwargs["generator"] = torch.Generator().manual_seed(1729)
        return orig_randint(*args, **kwargs)

    class CapturedIds(Exception):
        pass

    def capture_fwd(ids, **_kw):
        cuts = ids.eq(model.cfg.eos_id)
        assert cuts[0].any() and torch.equal(cuts[0], cuts[1])
        raise CapturedIds

    monkeypatch.setattr(torch, "randint", cpu_randint)
    monkeypatch.setattr(model, "forward", capture_fwd)
    with pytest.raises(CapturedIds):
        ps_preflight.check_isolation(model)


@torch.inference_mode()
def test_packed_validation_preserves_role_trigger(tmp_path):
    torch.manual_seed(1729)
    model = PistolShrimp26Transformer(tiny(chunk_size=64, max_seq_len=96)).eval()
    folder = tmp_path / "lua_exec" / "val"
    folder.mkdir(parents=True)
    ids = torch.randint(2, model.cfg.vocab_size, (40,)).tolist() + [model.cfg.eos_id]
    roles = [ROLE_PROMPT] * 25 + [ROLE_ANSWER] * 15 + [ROLE_EOS]
    np.asarray(ids, dtype=np.uint16).tofile(folder / "ids.bin")
    np.asarray(roles, dtype=np.uint8).tofile(folder / "ids.role.bin")
    (folder / "manifest.json").write_text(
        json.dumps(
            {
                "has_roles": True,
                "pack_mode": "binpack",
                "shards": [{"file": "ids.bin", "role_file": "ids.role.bin", "tokens": 41}],
            }
        )
    )
    cpu = torch.device("cpu")
    weights = {"lua_exec": 1.0}
    loader = MultiDomainDataLoader(tmp_path, 40, 1, 1, weights=weights, split="val")
    rows = loader.domain_val_batches_masked("lua_exec", 1, 1, device=cpu, block_ids=[0])
    report = validate(model, (weights, loader, {"lua_exec": rows}), "full", cpu)
    x, y, role = loader.streams["lua_exec"]._read_block_by_id(0)
    logits = model(torch.tensor(x)[None], aux_roles=torch.tensor(role)[None])[0]
    expected = F.cross_entropy(logits[0], torch.tensor(y)).item()
    assert report["val_loss"] == pytest.approx(expected, abs=1e-5)
    assert report["routing"]["n_active_segments"] == 1


def test_custom_kernel_config_and_cpu_parity():
    from models.pistolshrimp26.train import pistolshrimp26_custom_kernels

    kc = pistolshrimp26_custom_kernels()
    expected_ops = (
        "trapdoor_moe_decode",
        "pistol_rms_pair_cat",
        "pistol_sigmoid_blend",
        "pistol_piston_self_attn",
        "pistol_q_norm_xattn",
        "pistol_world_cross_attn",
        "pistol_swiglu",
        "pistol_small_moe",
    )
    for op in expected_ops:
        assert kc.backend_for(op) == "custom", f"Expected {op} to use custom backend"

    torch.manual_seed(101)
    cfg = tiny(chunk_size=8, max_seq_len=32)
    m_torch = PistolShrimp26Transformer(cfg).train()
    m_cus = PistolShrimp26Transformer(cfg, kc).train()
    m_cus.load_state_dict(m_torch.state_dict())

    ids = torch.randint(2, cfg.vocab_size, (2, 24))
    targets = torch.randint(2, cfg.vocab_size, (2, 24))

    for mode in ("normal", "zero_loops", "mask_pistons"):
        out_t, loss_t, _ = m_torch(ids, targets=targets, cycles=4, piston_mode=mode)
        out_c, loss_c, _ = m_cus(ids, targets=targets, cycles=4, piston_mode=mode)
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
