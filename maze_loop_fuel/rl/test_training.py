"""Small native Hive checkpoints exercise the same optimizer and cache as the pilot."""

import json
from pathlib import Path

import pytest
import torch

from models.mantis_hive.config import MantisHiveModelConfig
from models.mantis_hive.model import MantisHiveTransformer
from shared.evaluation import maze

from .. import TOKENIZER, TOKENIZER_SHA
from ..lua_policy.generate import PREFIX
from ..reuse import PARENT
from . import Start
from .boards import Roster
from .policy import Decision, Policy, Rollout
from .train import Recipe, evaluate, load, optimizer, reinforce, tokenizer, train


def small_model():
    cfg = MantisHiveModelConfig(
        d_model=32,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ff_prelude=64,
        d_ff_sync=64,
        d_ff_coda=80,
        n_routed_experts=4,
        d_expert=16,
        mhc_sig_dim=4,
        mhc_delta_dim=8,
        mhc_hidden_dim=8,
        anchor_bottleneck=8,
        compare_rank=8,
        sinkhorn_iters=3,
        default_eval_cycles=4,
    )
    return MantisHiveTransformer(cfg)


@pytest.fixture
def model():
    if not TOKENIZER.exists():
        pytest.skip("Local Hula tokenizer required")
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1729)
        yield small_model()
    torch.set_num_threads(threads)


def initial(model, path):
    torch.save(
        {
            "model_config": model.cfg.to_dict(),
            "arch": model.ARCH,
            "model_state_dict": model.state_dict(),
            "tokenizer_sha256": TOKENIZER_SHA,
        },
        path,
    )


def test_trajectory_and_noop(model):
    policy = Policy(model, tokenizer(), temperature=0.85)
    opt = optimizer(model, 1e-5)
    board = maze.generate(4, 184013563249304, 0)
    starts = [Start(board)]
    rolls = policy.rollout("direct", starts, 6)
    for r in rolls:
        assert len(r.decisions) == r.outcomes[0]["steps"]
        assert all(len(d.choices) == 4 for d in r.decisions)
        assert (
            "".join(policy.tok.decode(d.gen_ids) for d in r.decisions)
            == r.outcomes[0]["moves"]
        )
    report = reinforce(policy, opt, rolls)
    assert report["updated"] and report["max_logp_delta"] < 1e-4
    assert sum(report["advantages"]) == pytest.approx(0)
    before = model.tok_emb.weight.detach().clone()
    assert not reinforce(policy, opt, [rolls[0], rolls[0]])["updated"]
    assert torch.equal(before, model.tok_emb.weight)


def test_unrestricted_sampling_matches_teacher_forcing(model):
    policy = Policy(model, tokenizer(), max_tokens=5, temperature=0.76)
    rolls = [Rollout(), Rollout()]
    with torch.no_grad():
        policy.generate(rolls, False)
    ds = [roll.decisions[0] for roll in rolls]
    replay = policy.rescore(ds)
    torch.testing.assert_close(
        replay, torch.tensor([d.logp for d in ds]), atol=0.0001, rtol=1e-5
    )
    replay.sum().backward()
    assert model.tok_emb.weight.grad.norm() > 0


def test_unrestricted_program_credit(model):
    from .lua import play

    policy = Policy(model, tokenizer())
    starts = [Start(maze.generate(4, 184013563249304, 0))]
    rolls = []
    for body in ('  return h[#h].S > 0 and "S" or "E"\nend', '  return "N"\nend'):
        d = Decision(policy.encode(PREFIX), policy.encode(body) + [policy.eos], 0)
        with torch.no_grad():
            d.logp = policy.rescore([d]).item()
        rolls.append(
            Rollout([d], [play(PREFIX + body, starts[0])], PREFIX + body, True)
        )
    assert rolls[0].outcomes[0]["stop"] == "goal"
    assert rolls[1].outcomes[0]["stop"] == "loop"
    report = reinforce(policy, optimizer(model, 3e-6), rolls)
    assert report["updated"] and report["advantages"][0] > 0
    assert report["max_logp_delta"] < 1e-4


def test_guided_candidates(model):
    policy = Policy(model, tokenizer())
    starts = [Start(maze.generate(2, 7, 0)), Start(maze.generate(2, 7, 1))]
    rolls = policy.rollout("guided", starts, 2)
    for r in rolls:
        assert len(r.decisions) == 5
        assert len(r.outcomes) == 2 and r.source.startswith(PREFIX)
        assert all(o["stop"] in ("goal", "loop", "budget") for o in r.outcomes)
        assert [len(d.choices) for d in r.decisions] == [2, 2, 4, 3, 2]


@pytest.mark.skipif(
    not (PARENT / "boards.jsonl").exists(), reason="Build the maze pilot"
)
def test_checkpoint_resume_and_eval(model, tmp_path: Path):
    roster = Roster()
    parent = tmp_path / "init.pt"
    initial(model, parent)
    cfg = Recipe("direct", steps=2, group_size=4)
    whole = tmp_path / "training"
    train(roster, cfg, parent, whole, save_every=1)
    resumed = tmp_path / "resumed"
    train(roster, cfg, whole / "step1.pt", resumed, resume=True)
    a, _, first = load(whole / "ckpt_final.pt", "cpu", "torch")
    b, _, second = load(resumed / "ckpt_final.pt", "cpu", "torch")
    for x, y in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.equal(x, y)
    assert first["step"] == second["step"] == 2
    assert first["tokens_seen"] == second["tokens_seen"] > 0
    with pytest.raises(ValueError, match="same recipe"):
        train(
            roster,
            Recipe("guided", steps=2),
            whole / "step1.pt",
            tmp_path / "new",
            resume=True,
        )
    out = tmp_path / "evaluation"
    result = evaluate(
        roster,
        resumed / "ckpt_final.pt",
        out,
        "direct",
        splits=["tiny", "long"],
        limit=1,
    )
    assert result["scores"]["tiny"]["episodes"] == 1
    assert result["scores"]["long"]["pairs"] == 1
    assert len((out / "episodes.jsonl").read_text().splitlines()) == 3
    probe = tmp_path / "probe"
    train(roster, Recipe("lua", steps=1, max_tokens=5), parent, probe, probe=True)
    assert not list(probe.glob("*.pt"))
    assert json.loads((probe / "summary.json").read_text())["cumulative_updates"] == 0
    dead = tmp_path / "no_update"
    with pytest.raises(RuntimeError, match="No learning signal"):
        train(roster, Recipe("lua", steps=1, max_tokens=1), parent, dead)
    assert not list(dead.glob("*.pt"))
    assert json.loads((dead / "summary.json").read_text())[
        "episode_stops_this_run"
    ] == {"syntax": 4}


def test_batch_preserves_start_order(model):
    policy = Policy(model, tokenizer())
    starts = [Start(maze.generate(3, seed, seed % 4)) for seed in range(5)]
    batched = policy.rollout("direct", starts, 1, greedy=True)[0]
    individual = [
        policy.rollout("direct", [s], 1, greedy=True)[0].outcomes[0] for s in starts
    ]
    assert batched.outcomes == individual and not batched.decisions
