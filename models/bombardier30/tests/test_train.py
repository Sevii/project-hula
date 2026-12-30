"""Bombardier-30M launcher, queue manifests, depth schedule, preflight gate, causal evals & recovery."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from models import load_model_from_ckpt
from models.bombardier30 import Bombardier30TrainConfig, Bombardier30Transformer
from models.bombardier30 import preflight as b30_preflight
from models.bombardier30.train import parse_args, run_training
from models.mantis50.tests.fixtures import tiny_recipe
from models.mantis50.training import _gradients, build_optimizer, train_step, validate
from models.mantis_turbo.eval import eval_lua_exec, eval_prontoqa_pairs
from models.trapdoor24.icot import _depth_kw
from scripts.eval_mantis_lua_pairs import score as score_lua_pair_item
from scripts.eval_maze_cycle_sweep import make_policy as make_maze_policy
from shared.benchmarks import resolve_depth_kwargs
from shared.data import ROLE_ANSWER, ROLE_EOS, ROLE_PAD, ROLE_PROMPT, Microbatch, StepBatch
from shared.model_api import causal_interventions, evaluation_kwargs
from shared.queue.manifest import load_manifest

from .test_model import tiny


@pytest.fixture
def recipe(tmp_path, monkeypatch):
    yield from tiny_recipe(tmp_path, monkeypatch, Bombardier30TrainConfig, tiny())


def test_preflight_and_pilot_queue_manifests():
    queues_dir = Path(__file__).parents[3] / "queues"

    preflight = load_manifest(queues_dir / "bombardier30_preflight.yaml")
    (pjob,) = preflight.jobs
    assert preflight.snapshot and pjob.group == "gpu"
    assert pjob.cmd[:3] == ["python", "-m", "models.bombardier30.preflight"]

    pilot = load_manifest(queues_dir / "bombardier30_pilot_100m.yaml")
    (job,) = pilot.jobs
    assert pilot.snapshot and job.group == "gpu"
    assert job.cmd[:3] == ["python", "-m", "models.bombardier30.train"]
    cfg = parse_args(job.cmd[3:])
    assert cfg.stage == "pilot" and cfg.run_name == job.name
    assert cfg.recipe == "mantis50_v1" and cfg.seed == 1729
    assert cfg.micro_batch_size == 2 and not cfg.model.grad_checkpoint_burrow
    assert Bombardier30Transformer.max_forward_batch_size == 1
    assert cfg.zero_center_balance_bias and cfg.horizon_scaled_ema
    assert cfg.resume_from is None and len(cfg.build_depth_schedule()) == 1984
    assert cfg.depth_triple == (4, 6, 8)
    assert job.run_dir == f"{cfg.runs_dir}/{cfg.run_name}"
    assert job.artifact == f"{job.run_dir}/summary.json"

    pilot_flags = tuple(job.cmd[3:])
    expected_preflight_args = tuple(
        a
        for i, a in enumerate(pilot_flags)
        if a not in ("--stage", "pilot", "--run-name", job.name)
        and (i == 0 or pilot_flags[i - 1] not in ("--stage", "--run-name"))
    )
    assert b30_preflight.PILOT_TRAIN_ARGS == expected_preflight_args
    assert b30_preflight.PREFLIGHT_MAX_DEPTH_UPDATES == 20
    assert b30_preflight.PREFLIGHT_MAX_DEPTH_CYCLES == 8
    assert b30_preflight.PREFLIGHT_MAX_RESERVED_GIB == 12.0

    # Native R_grad = (4, 6, 8) progressive depth schedule
    sched = cfg.build_depth_schedule()
    counts = Counter(sched.depths)
    assert set(counts.keys()) == {4, 6, 8}
    assert counts[4] == 1408 and counts[6] == 415 and counts[8] == 161


def test_native_depth_validation_and_check_gradients(recipe):
    model = Bombardier30Transformer(tiny())
    assert model.cfg.depth_triple == (4, 6, 8)
    x = torch.randint(2, 64, (1, 10))
    val_batches = {"prose_dclm": [(x, x, x > 0)]}

    full = validate(model, ({"prose_dclm": 1.0}, None, val_batches), "full", torch.device("cpu"))
    assert "val_loss_c4" in full and "val_loss_c6" in full and "val_loss_c8" in full
    assert full["val_loss"] == pytest.approx(full["val_loss_c6"])
    assert "routing" in full and "energy_drop_frac" in full["routing"]

    quick = validate(model, ({"prose_dclm": 1.0}, None, val_batches), "quick", torch.device("cpu"))
    assert set(quick.keys()) == {"quick_loss_c6"}

    opt = build_optimizer(recipe, model)
    from models.kestrel25.data import training_loader
    from models.mantis50.data import next_batch
    from models.mantis_turbo.train import _build_role_weights

    loader = training_loader(recipe, _build_role_weights(recipe))
    train_step(recipe, model, opt, next_batch(recipe, loader, 0, "cpu"), 0, 6)
    b30_preflight.check_gradients(model)

    model.critic.w_energy.weight.grad.zero_()
    with pytest.raises(RuntimeError, match="critic.w_energy.weight"):
        b30_preflight.check_gradients(model)


def test_shared_evaluators_and_bombardier_interventions(tmp_path):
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
    model = Bombardier30Transformer(tiny()).eval()
    tok = TinyTokenizer()
    device = torch.device("cpu")

    c_causal, interventions = causal_interventions(model)
    assert c_causal == model.cfg.default_eval_cycles
    assert [label for label, _ in interventions] == ["flip_sign", "random_direction"]

    prontoqa_file = tmp_path / "prontoqa.jsonl"
    prontoqa_file.write_text(
        json.dumps({"hops": 4, "a": {"prompt": "rule a", "answer": "True"}, "b": {"prompt": "rule b", "answer": "False"}})
        + "\n"
    )
    lua_file = tmp_path / "lua.jsonl"
    lua_file.write_text(json.dumps({"family": "arith", "prompt": "x=42", "answer": "42"}) + "\n")

    for mode in (None, "flip_sign", "random_direction"):
        pq = eval_prontoqa_pairs(model, tok, prontoqa_file, cycles=6, grad_mode=mode, max_pairs=1, device=device)
        assert pq["n_pairs"] == 1
        lu = eval_lua_exec(model, tok, lua_file, cycles=6, grad_mode=mode, max_items=1, device=device)
        assert lu["n_items"] == 1
        assert isinstance(
            score_lua_pair_item(model, tok, device, 6, {"prompt": "x=42", "answer": "42"}, grad_mode=mode),
            bool,
        )

    with pytest.raises(ValueError, match="does not support gear"):
        eval_lua_exec(model, tok, lua_file, cycles=6, gear="skip", max_items=1, device=device)

    history = [{"position": (0, 0), "view": {"N": 0, "E": 1, "S": 1, "W": 0}}]
    for mode in (None, "flip_sign", "random_direction"):
        pol = make_maze_policy(model, tok, device, cycles=6, grad_mode=mode)
        assert pol((1, 1), history, ["N", "E", "S", "W"]) in ("N", "E", "S", "W")

    assert evaluation_kwargs(model) == {"cycles": 6, "intra_doc_mask": False}
    assert resolve_depth_kwargs(model, 6) == {"cycles": 6, "intra_doc_mask": False}
    assert _depth_kw(model, 6) == {"cycles": 6}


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
    assert cfg.stage == "continue_1b" and cfg.depth_triple == (4, 6, 8)
    run = run_training(replace(cfg, ckpt_every=2))
    summary = json.loads((run / "summary.json").read_text())
    assert summary["arch"] == "bombardier30"
    assert (summary["resumed_at"], summary["tokens_seen"]) == (13, 1024)

    branch = run_training(cls.resume(run / "ckpt_step_14.pt", "recovered"))
    expected = torch.load(run / "ckpt_final.pt", weights_only=False)
    actual = torch.load(branch / "ckpt_final.pt", weights_only=False)
    for key in ("model_state_dict", "optimizer_state_dict", "ema_state"):
        torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)
    assert expected["loader_state"] == actual["loader_state"]
    assert expected["schedule_state"] == actual["schedule_state"]

    m_final, st = load_model_from_ckpt(run / "ckpt_final.pt", torch.device("cpu"))
    m_ema, _ = load_model_from_ckpt(run / "ckpt_final_ema.pt", torch.device("cpu"))
    assert isinstance(m_final, Bombardier30Transformer) and isinstance(m_ema, Bombardier30Transformer)
    assert st["arch"] == "bombardier30"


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


def test_counterfactual_twin_negatives_across_single_row_splits(recipe, monkeypatch):
    """Critic must receive aligned opposite-twin answer embeddings even when max_forward_batch_size=1 splits pairs."""
    torch.manual_seed(83)
    model = Bombardier30Transformer(tiny(n_sup_train=16, neg_noise_std=0.0)).train()
    opt = build_optimizer(recipe, model)

    # Unequal-length packed twin pair: Twin A gold answer=32 at pos 4; Twin B gold answer=47 at pos 5 (shifted!)
    x = torch.tensor(
        [
            [10, 11, 12, 13, 14, 32, 1, 0, 0, 0],
            [10, 11, 15, 12, 13, 14, 47, 1, 0, 0],
        ],
        dtype=torch.long,
    )
    y = torch.tensor(
        [
            [11, 12, 13, 14, 32, 1, 0, 0, 0, 0],
            [11, 15, 12, 13, 14, 47, 1, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    roles = torch.tensor(
        [
            [ROLE_PROMPT, ROLE_PROMPT, ROLE_PROMPT, ROLE_PROMPT, ROLE_ANSWER, ROLE_EOS, ROLE_PAD, ROLE_PAD, ROLE_PAD, ROLE_PAD],
            [ROLE_PROMPT, ROLE_PROMPT, ROLE_PROMPT, ROLE_PROMPT, ROLE_PROMPT, ROLE_ANSWER, ROLE_EOS, ROLE_PAD, ROLE_PAD, ROLE_PAD],
        ],
        dtype=torch.uint8,
    )
    vm = roles != ROLE_PAD
    tw = torch.where(roles == ROLE_ANSWER, 6.0, torch.where(vm, 0.25, 0.0))

    mb = Microbatch(
        input_ids=x,
        targets=y,
        token_weights=tw,
        roles=roles,
        domains=["prontoqa", "prontoqa"],
        valid_mask=vm,
    )
    sb = StepBatch([mb], float(tw.sum().item()), int(vm.sum().item()), {})

    seen_neg_ids: list[torch.Tensor] = []
    seen_h_neg3: list[torch.Tensor] = []
    orig_fwd = model.forward
    orig_energy = model.critic.energy
    energy_calls: list[torch.Tensor] = []

    def spy_fwd(*a, **kw):
        if "aux_neg_ids" in kw and kw["aux_neg_ids"] is not None:
            seen_neg_ids.append(kw["aux_neg_ids"].detach().clone())
        energy_calls.clear()
        out = orig_fwd(*a, **kw)
        # In contrastive block, e_pos, e_n1, e_n2, e_n3 are the 4 energy calls right after descent
        seen_h_neg3.append(energy_calls[7 + 3].detach().clone())  # r_grad=6 => 7 descent calls, then pos, n1, n2, n3
        return out

    def spy_energy(h, *a, **kw):
        energy_calls.append(h.detach().clone())
        return orig_energy(h, *a, **kw)

    monkeypatch.setattr(model, "forward", spy_fwd)
    monkeypatch.setattr(model.critic, "energy", spy_energy)

    _gradients(replace(recipe, grad_clip=1e6), model, opt, sb, cycles=6)
    assert len(seen_neg_ids) == 2
    # Row 0 (Twin A, answer=32 at pos 4) MUST get negative token 47 at pos 4!
    assert int(seen_neg_ids[0][0, 4].item()) == 47
    # Row 1 (Twin B, answer=47 at pos 5) MUST get negative token 32 at pos 5!
    assert int(seen_neg_ids[1][0, 5].item()) == 32

    from models.trapdoor24.model import parameter_free_rms

    exp_neg_a = parameter_free_rms(model.base.tok_emb.weight[47].detach().float(), model.cfg.rmsnorm_eps)
    exp_neg_b = parameter_free_rms(model.base.tok_emb.weight[32].detach().float(), model.cfg.rmsnorm_eps)
    torch.testing.assert_close(seen_h_neg3[0][0, 4], exp_neg_a, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(seen_h_neg3[1][0, 5], exp_neg_b, atol=1e-6, rtol=1e-6)


def test_custom_kernel_config_and_parity():
    from models.bombardier30.train import bombardier30_custom_kernels

    kcfg = bombardier30_custom_kernels()
    assert len(kcfg.overrides) == 14
    for op in (
        "bombardier_critic_block_sigmas",
        "bombardier_critic_q_norm_rope",
        "bombardier_critic_cross_attn",
        "bombardier_critic_swiglu_scaled",
        "bombardier_precond_gate",
        "bombardier_tangent_sphere_step",
        "bombardier_lane_pool",
        "bombardier_anchor_exit_norm",
        "bombardier_critic_energy_grad_decode",
        "bombardier_riemannian_step_decode",
    ):
        assert kcfg.backend_for(op) == "custom"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(97)
    cfg = tiny(neg_noise_std=0.0)
    ref = Bombardier30Transformer(cfg).to(device).train()
    cur = Bombardier30Transformer(cfg, kcfg).to(device).train()
    cur.load_state_dict(ref.state_dict())

    x = torch.randint(2, 64, (1, 16), device=device)
    y = torch.randint(2, 64, (1, 16), device=device)
    _, lr, _ = ref(x, targets=y, cycles=6, intra_doc_mask=True)
    _, lc, _ = cur(x, targets=y, cycles=6, intra_doc_mask=True)
    assert lr is not None and lc is not None
    torch.testing.assert_close(lc, lr, atol=2e-4, rtol=2e-4)
    lr.backward()
    lc.backward()
    for (n1, p1), (n2, p2) in zip(ref.named_parameters(), cur.named_parameters(), strict=True):
        assert n1 == n2 and p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p2.grad, p1.grad, atol=5e-4, rtol=5e-4)

    ref.eval()
    cur.eval()
    with torch.inference_mode():
        lr_e = ref(x, cycles=6, intra_doc_mask=True)[0]
        lc_e = cur(x, cycles=6, intra_doc_mask=True)[0]
        torch.testing.assert_close(lc_e, lr_e, atol=2e-4, rtol=2e-4)
        torch.manual_seed(101)
        br, er = ref.predict_best_of_k(x, k_restarts=4, cycles=6)
        torch.manual_seed(101)
        bc, ec = cur.predict_best_of_k(x, k_restarts=4, cycles=6)
        torch.testing.assert_close(bc, br, atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(ec, er, atol=2e-4, rtol=2e-4)
