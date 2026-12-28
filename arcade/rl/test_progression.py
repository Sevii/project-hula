"""Isolate topology leakage, value estimation, paired change and legacy contracts."""

import json
from random import Random

import pytest

from maze_loop_fuel.rl import MazeEnv

from .. import observe
from ..expedition import Expedition, Scenario, optimal, world_count
from ..test_arcade import EXAMPLES
from . import ArcadeEnv, generate_route, manifest, replay
from .assessment import assess, evaluate_split, paired
from .compare import adjacent_return, diagnose
from .islands import check_route


@pytest.fixture(scope="module")
def manifests():
    counts = {"train": (0, 5, 4, 0, 0), "val": (0, 3, 2, 0, 0)}
    prior, _ = manifest.build(1729, counts)
    newer, _ = manifest.build(2026, counts, routes_from=prior)
    return prior, newer


def test_practice_route():
    with pytest.raises(ValueError, match="Easy"):
        generate_route(1, 7)
    for tier in range(2, 6):
        island = generate_route(tier, 7)
        check_route(island)
        assert island == generate_route(tier, 7)
        obs, _ = ArcadeEnv(scenario=island).reset(seed=5)
        assert obs.state.map == island.rows


def test_long_routes(manifests, tmp_path):
    prior, newer = manifests
    old = tmp_path / "old.json"
    new = tmp_path / "routes.json"
    old.write_text(json.dumps(prior))
    new.write_text(json.dumps(newer))
    _, entries = manifest.load(new, against=old)
    assert not {e.family for e in entries} & {e.family for e in manifest.audit(prior)}
    other = dict(prior)
    del other["sha256"]
    other["seed"] += 1
    old.write_text(json.dumps(dict(other, sha256=manifest.digest(other))))
    with pytest.raises(ValueError, match="prior"):
        manifest.load(new, against=old)
    for e in entries:
        for island in (e.island, e.twin):
            if not island:
                continue
            check_route(island)
            for world in range(world_count(island)):
                game = Expedition(island, world)
                while not game.state.done:
                    game.step(adjacent_return(game.state))
                assert game.state.score == 0 and len(game.moves) == 2
    with pytest.raises(ValueError, match="length"):
        check_route(Scenario(("H~?.", "2...", "....", "...."), 6))
    with pytest.raises(ValueError, match="dry"):
        check_route(Scenario(("H~?.", "~...", "2...", "...."), 6))


def test_metrics_and_matched_families(manifests):
    entries = manifest.audit(manifests[1])
    solver = evaluate_split(optimal, entries, "val")
    baseline = evaluate_split(adjacent_return, entries, "val")
    assert set(solver) == {2, 3}
    for tier, report in solver.items():
        assert report["optimal_action_rate"] == 1
        assert report["decision_regret"] == report["mean_regret"] == 0
        assert report["adjacent_score"] == 0
        assert report["flip"]["both_optimal"] == report["flip"]["pairs"]
        other = baseline[tier]
        assert other["mean_score"] == 0
        assert other["home_rate"] == other["empty_rate"] == 1
        a, b = report["rows"], other["rows"]
        pair = paired(b, a[::-1])
        assert pair == paired(b, a)
        assert pair["improved"] == len(a)
        assert pair["ci95"][0] > 0 and pair["delta"] == report["mean_score"]
        assert paired(a, a)["ci95"] == [0, 0]
        with pytest.raises(ValueError, match="unique"):
            paired(a, b[:1])
        with pytest.raises(ValueError, match="World counts"):
            paired(a, [b[0] | {"worlds": 99}, *b[1:]])
    with pytest.raises(ValueError, match="Available tiers"):
        evaluate_split(optimal, entries, "val", [5])
    assert len(list(manifest.verify_solutions(entries))) == 2


def test_exact_decisions_and_ties():
    from ..expedition.game import layout

    ticks, rows = layout("tiny")
    entry = manifest.Entry("val", 1, "tiny", Scenario(rows, ticks))
    result = assess(entry, optimal)
    assert result["mean_score"] == 6.5
    assert result["opening"] == "F" and result["forecast_delta"] == 0.5
    assert result["mean_regret"] == 0 and result["forced"] > 0
    assert assess(entry, adjacent_return)["mean_regret"] == 4.5


@pytest.mark.parametrize(
    ("moves", "seed", "category"),
    [
        ("EE", 1, "late_already_lost_at_pickup"),
        ("SSNS", 0, "late_still_possible_at_pickup"),
        ("SN", 1, "banked"),
        ("EW", 0, "home_zero"),
        ("EEWE", 1, "late_no_pickup"),
    ],
)
def test_probe_failure_categories(moves, seed, category):
    game = Expedition("easy" if moves == "EEWE" else "tiny", seed)
    for action in moves:
        game.step(action)
    assert game.state.done
    assert diagnose(replay(game.replay())) == category


@pytest.mark.parametrize("game", list(EXAMPLES))
def test_public_rounds(game):
    for stage, moves in enumerate(EXAMPLES[game]):
        env = ArcadeEnv(game, difficulty=stage + 1)
        obs, _ = env.reset()
        states = [obs.state]
        for i, a in enumerate(moves):
            original = observe(game, stage, moves[:i])
            assert obs.actions == original.choices and obs.text == original.prompt
            obs, reward, done, cut, info = env.step(a)
            states.append(obs.state)
            assert done == (i == len(moves) - 1)
            assert not cut and reward == float(done)
        assert info["stop"] == "won" and not obs.actions
        assert replay(json.loads(json.dumps(env.replay()))) == tuple(states)
        with pytest.raises(RuntimeError):
            env.step("N")
        with pytest.raises(ValueError, match="mismatch"):
            replay(env.replay() | {"score": 0})


def test_charged_and_invalid_moves():
    env = ArcadeEnv("forge", max_steps=1)
    obs, _ = env.reset()
    with pytest.raises(ValueError):
        env.step("AA")
    assert env.observe() == obs
    _, _, done, cut, info = env.step("A")
    assert not done and cut and info["stop"] == "cutoff"
    assert replay(env.replay())[-1] == env.observe().state
    env = ArcadeEnv("crate")
    env.reset()
    assert env.step("W")[4] == {}
    assert env.replay()["moves"] == "W"
    with pytest.raises(ValueError):
        ArcadeEnv("code", difficulty=4)


def test_maze_native_rewards_and_replay():
    stops = set()
    # Seed 236 follows SWSNWESE and reaches the native budget before a fourth visit.
    for seed in (*range(50), 236):
        env = ArcadeEnv("maze", difficulty=1)
        native = MazeEnv(size=2)
        obs, _ = env.reset(seed=seed)
        native.reset(seed=seed)
        states = [obs.state]
        rng = Random(seed)
        while True:
            a = rng.choice("NESW")
            assert obs.actions == "NESW"
            obs, r, done, cut, info = env.step(a)
            _, expected, t, c, reference = native.step(a)
            assert (r, done, cut) == (expected, t, c)
            states.append(obs.state)
            if done or cut:
                assert info["stop"] == reference["stop"]
                stops.add(info["stop"])
                assert not obs.actions
                break
        assert replay(env.replay()) == tuple(states)
    assert stops == {"goal", "loop", "budget"}


def test_teacher_is_train_only_and_preserves_ties(manifests):
    from .teacher import examples

    entries = manifest.audit(manifests[1])
    train = [e for e in entries if e.split == "train"]
    rows = list(examples(entries))
    assert rows == list(examples(train))
    assert not list(examples([e for e in entries if e.split != "train"]))
    assert all(set(r) == {"text", "actions", "optimal_actions"} for _, r in rows)
    assert any(len(r["optimal_actions"]) > 1 for _, r in rows)
    assert all(set(r["optimal_actions"]) < set(r["actions"]) for _, r in rows)
    for e in train:
        initial = Expedition(e.island, 0).start
        label = next(r for _, r in rows if r["text"] == initial.prompt())
        assert optimal(initial) in label["optimal_actions"]
