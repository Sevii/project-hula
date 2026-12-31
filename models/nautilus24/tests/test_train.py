"""Nautilus-24M launcher, queue manifests, depth schedule, preflight gate, causal evals, continuation & recovery."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from models import load_model_from_ckpt
from models.mantis50 import preflight as m50_preflight
from models.mantis50.tests.fixtures import tiny_recipe
from models.mantis50.training import build_optimizer, train_step, validate
from models.mantis_turbo.eval import eval_lua_exec, eval_prontoqa_pairs
from models.nautilus24 import Nautilus24TrainConfig, Nautilus24Transformer
from models.nautilus24 import preflight as n24_preflight
from models.nautilus24.train import parse_args, run_training
from models.trapdoor24.icot import _depth_kw
from scripts.eval_mantis_lua_pairs import score as score_lua_pair_item
from scripts.eval_maze_cycle_sweep import make_policy as make_maze_policy
from shared.benchmarks import resolve_depth_kwargs
from shared.model_api import causal_interventions, evaluation_kwargs
from shared.posttrain.sft import measure_expert_usage_unpadded
from shared.queue.manifest import load_manifest

from .test_model import tiny


@pytest.fixture
def recipe(tmp_path, monkeypatch):
    yield from tiny_recipe(tmp_path, monkeypatch, Nautilus24TrainConfig, tiny())


def test_preflight_and_pilot_queue_manifests():
    queues_dir = Path(__file__).parents[3] / "queues"

    preflight = load_manifest(queues_dir / "nautilus24_preflight.yaml")
    (pjob,) = preflight.jobs
    assert preflight.snapshot and pjob.group == "gpu"
    assert pjob.cmd[:3] == ["python", "-m", "models.nautilus24.preflight"]

    pilot = load_manifest(queues_dir / "nautilus24_pilot_100m.yaml")
    (job,) = pilot.jobs
    assert pilot.snapshot and job.group == "gpu"
    assert job.cmd[:3] == ["python", "-m", "models.nautilus24.train"]
    cfg = parse_args(job.cmd[3:])
    assert cfg.stage == "pilot" and cfg.run_name == job.name
    assert cfg.recipe == "mantis50_v1" and cfg.seed == 1729
    assert cfg.micro_batch_size == 2 and not cfg.model.grad_checkpoint_burrow
    assert cfg.zero_center_balance_bias and cfg.ckpt_c12_only and cfg.horizon_scaled_ema
    assert cfg.resume_from is None and len(cfg.build_depth_schedule()) == 1984
    assert cfg.depth_triple == (8, 12, 16)
    assert cfg.model.cooldown_ste_ops is False
    assert job.run_dir == f"{cfg.runs_dir}/{cfg.run_name}"
    assert job.artifact == f"{job.run_dir}/summary.json"

    # Preflight MUST test the exact pilot arguments + 20x sustained R16 <= 12 GiB gate
    pilot_flags = tuple(job.cmd[3:])
    expected_preflight_args = tuple(
        a
        for i, a in enumerate(pilot_flags)
        if a not in ("--stage", "pilot", "--run-name", job.name)
        and (i == 0 or pilot_flags[i - 1] not in ("--stage", "--run-name"))
    )
    assert n24_preflight.PILOT_TRAIN_ARGS == expected_preflight_args
    assert n24_preflight.PREFLIGHT_MAX_DEPTH_UPDATES == 20
    assert n24_preflight.PREFLIGHT_MAX_DEPTH_CYCLES == 16
    assert n24_preflight.PREFLIGHT_MAX_RESERVED_GIB == 12.0

    # Native (8, 12, 16) progressive depth schedule targets R=12 heavily and includes R=16 updates (no R=6/R=9)
    sched = cfg.build_depth_schedule()
    counts = Counter(sched.depths)
    assert set(counts.keys()) == {8, 12, 16}
    assert counts[8] == 1408 and counts[12] == 415 and counts[16] == 161
    assert 6 not in counts and 9 not in counts


def test_native_depth_validation_ckpt_and_preflight_gate(recipe, monkeypatch):
    # 1. validate() evaluates Nautilus's native depth triple and reports mid depth as primary val_loss
    model = Nautilus24Transformer(tiny())
    assert model.cfg.depth_triple == (2, 4, 6)
    x = torch.randint(2, 64, (1, 10))
    val_batches = {"prose_dclm": [(x, x, x > 0)]}
    full = validate(model, ({"prose_dclm": 1.0}, None, val_batches), "full", torch.device("cpu"))
    assert "val_loss_c2" in full and "val_loss_c4" in full and "val_loss_c6" in full
    assert "val_loss_c9" not in full and "val_loss_c12" not in full
    assert full["val_loss"] == pytest.approx(full["val_loss_c4"])

    quick = validate(model, ({"prose_dclm": 1.0}, None, val_batches), "quick", torch.device("cpu"))
    assert set(quick.keys()) == {"quick_loss_c4"}
    growth = validate(model, ({"prose_dclm": 1.0}, None, val_batches), "growth", torch.device("cpu"))
    assert set(growth.keys()) == {"quick_loss_c2", "quick_loss_c6"}

    # 2. ckpt_c12_only activates burrow checkpointing at Nautilus's deep depth (6 in tiny, 16 in full)
    cfg = replace(recipe, ckpt_c12_only=True)
    opt = build_optimizer(cfg, model)
    from models.kestrel25.data import training_loader
    from models.mantis50.data import next_batch
    from models.mantis_turbo.train import _build_role_weights

    loader = training_loader(cfg, _build_role_weights(cfg))
    seen_ckpt_flags: list[bool] = []
    orig_fwd = model.forward

    def spy_fwd(*a, **kw):
        seen_ckpt_flags.append(model.cfg.grad_checkpoint_burrow)
        return orig_fwd(*a, **kw)

    monkeypatch.setattr(model, "forward", spy_fwd)
    train_step(cfg, model, opt, next_batch(cfg, loader, 0, "cpu"), 0, 4)
    assert seen_ckpt_flags[-1] is False and model.cfg.grad_checkpoint_burrow is False
    train_step(cfg, model, opt, next_batch(cfg, loader, 32, "cpu"), 32, 6)
    assert seen_ckpt_flags[-1] is True and model.cfg.grad_checkpoint_burrow is False

    # 3. Preflight exercise runs Nautilus's (8, 8, 12, 16) + 20x R16 sustained gate and validates at R12
    pilot_cfg = parse_args(["--stage", "pilot", "--run-name", "pf", *n24_preflight.PILOT_TRAIN_ARGS])
    seen_cycles: list[int] = []
    val_cycles: list[int] = []

    class DummyModel:
        def __init__(self, *a):
            pass

        def cuda(self):
            return self

        def count_parameters(self):
            return 123

        def eval(self):
            return self

    monkeypatch.setattr(m50_preflight, "training_loader", lambda *a: object())
    monkeypatch.setattr(m50_preflight, "_build_role_weights", lambda *a: {})
    monkeypatch.setattr(m50_preflight, "build_optimizer", lambda *a: object())
    monkeypatch.setattr(m50_preflight, "ModelEMA", lambda *a, **kw: object())
    monkeypatch.setattr(m50_preflight, "validation_data", lambda *a: ({}, None, {"d": [None]}))
    monkeypatch.setattr(
        m50_preflight,
        "evaluate_val_losses",
        lambda *a, **kw: (val_cycles.append(kw["forward_kwargs"]["cycles"]) or {"loss": 1.0}),
    )
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 6 * 2**30)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 9 * 2**30)
    times = iter(float(i) for i in range(1000))
    monkeypatch.setattr(m50_preflight, "timestamp", lambda: next(times))
    monkeypatch.setattr(m50_preflight, "next_batch", lambda *a: object())
    monkeypatch.setattr(
        m50_preflight,
        "train_step",
        lambda c, m, o, b, s, cyc, e: (
            seen_cycles.append(cyc) or {"train_loss": 1.0, "grad_norm": 0.5, "cycles": cyc}
        ),
    )
    rep = m50_preflight.exercise(
        pilot_cfg,
        False,
        DummyModel,
        123,
        lambda m: None,
        None,
        max_depth_updates=n24_preflight.PREFLIGHT_MAX_DEPTH_UPDATES,
        max_depth_cycles=n24_preflight.PREFLIGHT_MAX_DEPTH_CYCLES,
        max_reserved_gib=n24_preflight.PREFLIGHT_MAX_RESERVED_GIB,
    )
    assert seen_cycles == [8, 8, 12, 16] + [16] * 20
    assert val_cycles == [12]
    assert rep["steps"][2]["effective_checkpoint"] is False
    assert rep["steps"][3]["effective_checkpoint"] is True
    assert rep["max_depth_gate"]["cycles"] == 16 and rep["max_depth_gate"]["updates"] == 20


def test_shared_evaluators_and_nautilus_interventions(tmp_path):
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
    model = Nautilus24Transformer(tiny()).eval()
    tok = TinyTokenizer()
    device = torch.device("cpu")

    # 1. Causal interventions dispatch returns Nautilus's 3 stack_mode interventions at default_eval_cycles
    c_causal, interventions = causal_interventions(model)
    assert c_causal == model.cfg.default_eval_cycles
    assert [label for label, _ in interventions] == [
        "flat_register",
        "fifo_corrupt",
        "max_depth_2",
    ]

    # 2. PrOntoQA pairs & Lua exec evaluators work cleanly (normal + all 3 stack interventions)
    prontoqa_file = tmp_path / "prontoqa.jsonl"
    prontoqa_file.write_text(
        json.dumps({"hops": 4, "a": {"prompt": "rule a", "answer": "True"}, "b": {"prompt": "rule b", "answer": "False"}})
        + "\n"
    )
    lua_file = tmp_path / "lua.jsonl"
    lua_file.write_text(json.dumps({"family": "arith", "prompt": "x=42", "answer": "42"}) + "\n")

    for mode in (None, "flat_register", "fifo_corrupt", "max_depth_2"):
        pq = eval_prontoqa_pairs(model, tok, prontoqa_file, cycles=4, stack_mode=mode, max_pairs=1, device=device)
        assert pq["n_pairs"] == 1
        lu = eval_lua_exec(model, tok, lua_file, cycles=4, stack_mode=mode, max_items=1, device=device)
        assert lu["n_items"] == 1
        assert isinstance(
            score_lua_pair_item(model, tok, device, 4, {"prompt": "x=42", "answer": "42"}, stack_mode=mode),
            bool,
        )

    # Non-default Mantis Gear-B override fails cleanly on Nautilus
    with pytest.raises(ValueError, match="does not support gear"):
        eval_lua_exec(model, tok, lua_file, cycles=4, gear="skip", max_items=1, device=device)

    # 3. Maze cycle sweep policy + causal interventions work cleanly on Nautilus
    history = [{"position": (0, 0), "view": {"N": 0, "E": 1, "S": 1, "W": 0}}]
    for mode in (None, "flat_register", "fifo_corrupt", "max_depth_2"):
        pol = make_maze_policy(model, tok, device, cycles=4, stack_mode=mode)
        choice = pol((1, 1), history, ["N", "E", "S", "W"])
        assert choice in ("N", "E", "S", "W")
    with pytest.raises(ValueError, match="does not support gear"):
        make_maze_policy(model, tok, device, cycles=4, gear="skip")


def test_continue_pilot_and_exact_resume(recipe, monkeypatch):
    cls = type(recipe)
    monkeypatch.setitem(cls.horizons, "pilot", 630)
    monkeypatch.setitem(cls.horizons, "continue_1b", 1000)

    pilot = run_training(replace(recipe, stage="pilot"))
    # Verify op_tau annealed down to op_tau_end while soft ops remain active by default (cooldown_ste_ops=False)
    stable_model, _ = load_model_from_ckpt(pilot / "ckpt_stable.pt", device="cpu")
    assert stable_model.stacks.ste_ops is False
    final_model, _ = load_model_from_ckpt(pilot / "ckpt_final.pt", device="cpu")
    assert final_model.stacks.op_tau.item() == pytest.approx(final_model.cfg.op_tau_end, rel=1e-5)
    assert final_model.stacks.ste_ops is False and bool(final_model.stacks.ste_ops_active.item()) is False
    ema_model, _ = load_model_from_ckpt(pilot / "ckpt_final_ema.pt", device="cpu")
    assert ema_model.stacks.ste_ops is False and bool(ema_model.stacks.ste_ops_active.item()) is False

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
    # During extended stable phase (704 < 800), cooldown STE resets to False until continue_1b cooldown
    assert bool(first["model_state_dict"]["stacks.ste_ops_active"].item()) is False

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
    assert bool(stable_state["model_state_dict"]["stacks.ste_ops_active"].item()) is False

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


def test_branch_cooldown_no_ste_from_legacy_stable_checkpoint(recipe, monkeypatch):
    cls = type(recipe)
    monkeypatch.setitem(cls.horizons, "pilot", 630)

    # Legacy run trained with cooldown_ste_ops=True saves ckpt_stable.pt right before STE activates.
    legacy_cfg = replace(
        recipe,
        stage="pilot",
        run_name="legacy_ste",
        model=replace(recipe.model, cooldown_ste_ops=True),
    )
    legacy_dir = run_training(legacy_cfg)
    legacy_final, _ = load_model_from_ckpt(legacy_dir / "ckpt_final.pt", device="cpu")
    assert legacy_final.stacks.ste_ops is True

    # Branching from ckpt_stable.pt with cooldown_ste_ops=False into a fresh run keeps soft ops through cooldown.
    branch_cfg = cls.resume(
        legacy_dir / "ckpt_stable.pt",
        "branched_noste",
        cooldown_ste_ops=False,
    )
    assert branch_cfg.model.cooldown_ste_ops is False
    branch_dir = run_training(branch_cfg)
    b_final, _ = load_model_from_ckpt(branch_dir / "ckpt_final.pt", device="cpu")
    b_ema, _ = load_model_from_ckpt(branch_dir / "ckpt_final_ema.pt", device="cpu")
    assert b_final.stacks.op_tau.item() == pytest.approx(b_final.cfg.op_tau_end, rel=1e-5)
    assert b_final.stacks.ste_ops is False and bool(b_final.stacks.ste_ops_active.item()) is False
    assert b_ema.stacks.ste_ops is False and bool(b_ema.stacks.ste_ops_active.item()) is False

    # Verify parse_args accepts --no-cooldown-ste-ops alongside --resume-from.
    import models.nautilus24.train as n24_train

    monkeypatch.setattr(n24_train, "Nautilus24TrainConfig", cls)
    parsed = parse_args(
        [
            "--resume-from",
            str(legacy_dir / "ckpt_stable.pt"),
            "--run-name",
            "parsed_noste",
            "--no-cooldown-ste-ops",
        ]
    )
    assert parsed.model.cooldown_ste_ops is False and parsed.run_name == "parsed_noste"

    # Reject overriding cooldown_ste_ops on a checkpoint that already entered cooldown/STE.
    with pytest.raises(ValueError, match="already entered cooldown"):
        run_training(
            cls.resume(legacy_dir / "ckpt_final.pt", "bad_late_branch", cooldown_ste_ops=False)
        )

    # Reject overriding cooldown_ste_ops in-place inside an unfinished run directory.
    (legacy_dir / "summary.json").unlink()
    with pytest.raises(ValueError, match="fresh --run-name"):
        run_training(
            cls.resume(legacy_dir / "ckpt_stable.pt", "legacy_ste", cooldown_ste_ops=False)
        )


def test_registry_model_api_and_posttrain_probe(recipe, monkeypatch):
    cls = type(recipe)
    monkeypatch.setitem(cls.horizons, "pilot", 630)
    run = run_training(replace(recipe, stage="pilot"))

    model, ckpt = load_model_from_ckpt(run / "ckpt_final_ema.pt", device="cpu")
    assert ckpt["arch"] == "nautilus24"
    assert model.ARCH == "nautilus24"
    assert evaluation_kwargs(model) == {"cycles": model.cfg.default_eval_cycles, "intra_doc_mask": False}
    assert resolve_depth_kwargs(model, None) == {"cycles": model.cfg.default_eval_cycles, "intra_doc_mask": False}
    assert _depth_kw(model, 12) == {"cycles": 12}

    probes = [SimpleNamespace(prompt_ids=[2, 3, 4, 5, 6, 7])]
    stats = measure_expert_usage_unpadded(model, probes, device=torch.device("cpu"), use_bf16=False)
    assert "probe_expert_entropy_norm" in stats
    assert "probe_lane_mean_offdiag_cos" in stats
    assert "probe_burrow_last_rel_delta" in stats


def test_custom_kernel_config_and_cpu_parity():
    from models.nautilus24.train import nautilus24_custom_kernels
    from shared.kernels.registry import KernelConfig

    kcfg = nautilus24_custom_kernels()
    expected_ops = {
        "nautilus_stack_read_top",
        "nautilus_stack_update",
        "nautilus_moe_decode",
        "nautilus_qnorm_partial_rope_pack",
        "nautilus_dual_rms_cat",
        "nautilus_convex_anchor_blend",
        "nautilus_rms_free",
    }
    assert set(kcfg.overrides.keys()) == expected_ops
    assert all(v == "custom" for v in kcfg.overrides.values())

    torch.manual_seed(17)
    cfg = tiny()
    m_ref = Nautilus24Transformer(cfg, KernelConfig())
    m_cus = Nautilus24Transformer(cfg, kcfg)
    m_cus.load_state_dict(m_ref.state_dict())
    ids = torch.randint(2, cfg.vocab_size, (2, 12))
    for mode in ("normal", "flat_register", "fifo_corrupt", "max_depth_2"):
        for ste in (False, True):
            yr = m_ref(ids, cycles=4, stack_mode=mode, ste_ops=ste)[0]
            yc = m_cus(ids, cycles=4, stack_mode=mode, ste_ops=ste)[0]
            torch.testing.assert_close(yc, yr, rtol=1e-5, atol=1e-5)
    m_ref.zero_grad(set_to_none=True)
    m_cus.zero_grad(set_to_none=True)
    m_ref(ids, cycles=4)[0].sum().backward()
    m_cus(ids, cycles=4)[0].sum().backward()
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_cus.named_parameters()):
        assert n1 == n2
        torch.testing.assert_close(p2.grad, p1.grad, rtol=1e-4, atol=1e-4)
