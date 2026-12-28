"""Tiny CPU-only Hive runs exercise the same scoring path as local checkpoints."""

import json
from types import SimpleNamespace

import pytest
import torch

from maze_loop_fuel import TOKENIZER
from maze_loop_fuel.rl.test_training import initial, small_model
from maze_loop_fuel.rl.train import load, optimizer, tokenizer

from . import manifest, probe, replay, train
from .compare import compare
from .policy import DirectPolicy


@pytest.fixture
def model():
    if not TOKENIZER.exists():
        pytest.skip("Local Hula tokenizer required")
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1729)
            yield small_model()
    finally:
        torch.set_num_threads(threads)


def test_group_and_reinforce(model):
    policy = DirectPolicy(
        model, tokenizer(), microbatch=3, temperature=0.85, brief=True
    )
    paths = policy.group("tiny", 1, 10, seed=7)
    repeated = policy.group("tiny", 1, 10, seed=7)
    assert paths == repeated
    widths = set()
    assert len({p.record["moves"] for p in paths}) > 1
    assert len({p.record["score"] for p in paths}) > 1
    for path in paths:
        assert path.record["seed"] == 1
        states = replay(path.record)
        for state, d, a in zip(
            states[:-1], path.decisions, path.record["moves"], strict=True
        ):
            widths.add(len(d.choices))
            assert d.choices == [policy.tokens[c] for c in state.actions]
            assert policy._prompt(state.brief()) == d.prompt_ids
            assert policy.tok.decode(d.gen_ids) == a
    assert widths.issuperset({1, 2, 3})
    opt = optimizer(model, 3e-6)
    before = model.tok_emb.weight.detach().clone()
    report = train.reinforce(policy, opt, paths)
    assert report["updated"] and report["grad_norm"] > 0
    assert report["max_logp_delta"] < 1e-4
    assert sum(report["advantages"]) == pytest.approx(0)
    after = model.tok_emb.weight.detach().clone()
    assert not torch.equal(before, after)
    steps = [v["step"].item() for v in opt.state.values()]
    assert not train.reinforce(policy, opt, [paths[0], paths[0]])["updated"]
    assert [v["step"].item() for v in opt.state.values()] == steps
    assert torch.equal(after, model.tok_emb.weight)
    with pytest.raises(ValueError, match="share"):
        train.reinforce(policy, opt, [paths[0], policy.group("tiny", 0, 2, seed=8)[0]])
    paths[0].decisions.pop()
    with pytest.raises(ValueError, match="Incomplete"):
        train.reinforce(policy, opt, paths)


def test_unified_checkpoint_actions(model):
    from maze_loop_fuel.rl import MazeEnv
    from shared.evaluation.maze.runner import prompt
    from shared.posttrain.format import render_prefix

    from .environment import ArcadeEnv

    policy = DirectPolicy(model, tokenizer())
    maze = ArcadeEnv("maze", difficulty=2)
    original = MazeEnv(size=3)
    obs, _ = maze.reset(seed=17)
    raw, _ = original.reset(seed=17)
    for action in "NE":
        assert render_prefix([{"role": "user", "content": obs.text}]) == prompt(
            raw["goal"], raw["history"]
        )
        obs = maze.step(action)[0]
        raw = original.step(action)[0]
    for game in ("crate", "rail", "code", "shell", "forge", "maze", "expedition"):
        obs, _ = ArcadeEnv(game).reset()
        assert policy.act(obs.text, obs.actions) in obs.actions


def test_probe_and_resume(model, tmp_path):
    counts = {"train": (3, 0, 0, 0, 0), "val": (1, 0, 0, 0, 0), "test": (1, 0, 0, 0, 0)}
    data, _ = manifest.build(123, counts)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(data))
    ckpt = tmp_path / "init.pt"
    initial(model, ckpt)
    args = SimpleNamespace(
        command="train",
        manifest=path,
        ckpt=ckpt,
        out=tmp_path / "probe",
        seed=91,
        tiers=[1],
        groups=4,
        samples=4,
        threads=2,
        brief=True,
        updates=2,
        max_groups=12,
        every=1,
        lr=3e-6,
        validation_limit=1,
        resume=False,
    )
    report = probe.run(args)
    assert report[1]["families"] == 3 and report[1]["episodes"] == 16
    assert not list(args.out.glob("*.pt"))
    scores = compare(path, args.out, ckpt=ckpt)[1]
    assert scores["sampled"] == report[1]["mean_score"]
    assert scores["adjacent"] >= 1
    assert 0 <= scores["uniform_variation_rate"] <= 1
    for line in (args.out / "rollouts.jsonl").read_text().splitlines():
        row = json.loads(line)
        assert row["family"] in {
            r["family"] for r in data["entries"] if r["split"] == "train"
        }
        assert len({r["seed"] for r in row["episodes"]}) == 1
        assert all(replay(r)[-1].done for r in row["episodes"])
    args.out = tmp_path / "whole"
    result = train.run(args)
    assert result["updates"] == 2
    a, _, sa = load(args.out / "ckpt_final.pt", "cpu", "torch")
    args.ckpt = next(args.out.glob("step*.pt"))
    args.resume = True
    args.out = tmp_path / "resumed"
    assert train.run(args)["groups"] == result["groups"]
    b, _, sb = load(args.out / "ckpt_final.pt", "cpu", "torch")
    assert sa["tokens_seen"] == sb["tokens_seen"] > 0
    assert sa["posttrain_state"] == sb["posttrain_state"]
    for x, y in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.equal(x, y)
    args.seed += 1
    with pytest.raises(ValueError, match="same manifest"):
        train.run(args)


def test_chance_group_and_reinforce(model):
    from ..chance import NAMES, scenario

    policy = DirectPolicy(model, tokenizer())
    for game in NAMES:
        for tier in range(1, 6):
            state = scenario(game, tier)
            assert policy.act(state.prompt(), state.actions) in state.actions
    paths = policy.chance_group("scout", 1, 0, 42, 12, seed=7)
    assert paths == policy.chance_group("scout", 1, 0, 42, 12, seed=7)
    for path in paths:
        assert path.record["world"] == 42
        states = replay(path.record)
        for state, decision in zip(states[:-1], path.decisions, strict=True):
            assert policy._prompt(state.prompt()) == decision.prompt_ids
    opt = optimizer(model, 3e-6)
    assert train.reinforce(policy, opt, paths)["updated"]
    other = policy.chance_group("scout", 1, 0, 43, 2, seed=7)
    with pytest.raises(ValueError, match="share"):
        train.reinforce(policy, opt, [paths[0], other[0]])
