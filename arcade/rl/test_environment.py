"""Regression tests for private chance, step semantics and cross-player replays."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ..expedition import (
    ISLANDS,
    Expedition,
    Scenario,
    action_values,
    evaluate,
    opening_values,
    optimal,
    world_count,
)
from . import ArcadeEnv, replay
from .islands import generate
from .manifest import RESERVED, audit, build, digest, family, symmetries

HERE = Path(__file__).resolve().parents[1] / "expedition"


@pytest.mark.parametrize("choose", [optimal, lambda s: s.actions[0]])
def test_all_original_worlds(choose):
    trips = 0
    for name in ISLANDS:
        env = ArcadeEnv(scenario=name)
        for world in range(world_count(name)):
            reference = Expedition(name, world)
            obs, info = env.reset(world=world)
            states = [obs.state]
            assert not info and obs.text == reference.start.prompt()
            while not reference.state.done:
                assert obs.actions == reference.state.actions
                a = choose(reference.state)
                expected = reference.step(a)
                obs, reward, done, cutoff, info = env.step(a)
                assert (obs.text, obs.state, reward) == (
                    expected.prompt(),
                    expected,
                    expected.score,
                )
                assert done == expected.done and not cutoff
                assert bool(info) == done
                states.append(obs.state)
            assert info["stop"] == reference.state.status
            assert env.replay() == reference.replay()
            assert replay(env.replay()) == tuple(states)
            trips += 1
    assert trips == 64


def test_visibility_and_lifecycle():
    env = ArcadeEnv(scenario="tiny", brief=True)
    for f in (env.observe, env.replay, lambda: env.step("F")):
        with pytest.raises(RuntimeError):
            f()
    obs, _ = env.reset(world=1)
    assert obs.text == obs.state.brief()
    for action in ("", "SE", "N", "z", None):
        with pytest.raises(ValueError):
            env.step(action)
        assert env.observe() == obs and env.replay()["moves"] == ""
    env.step("F")
    with pytest.raises(ValueError):
        env.step("F")
    for action in "SSN":
        assert env.step(action)[1:4] == (0, False, False)
    end, reward, done, cutoff, _ = env.step("N")
    assert (end.state.t, reward, done, cutoff) == (0, 9, True, False)
    with pytest.raises(RuntimeError):
        env.step("N")
    for world in range(4):
        assert env.reset(world=world)[0] == obs
    # Sky bit stays invisible after land movement. Site bit stays invisible after sky.
    for prefix, worlds in [
        ("S", range(4)),
        ("FE", (1, 3)),
        ("E", (0, 2)),
        ("SS", (2, 3)),
    ]:
        histories = []
        for world in worlds:
            history = [env.reset(world=world)]
            history.extend(env.step(a) for a in prefix)
            histories.append(history)
        assert all(h == histories[0] for h in histories)


def test_external_cutoff_and_deadline():
    env = ArcadeEnv(scenario="tiny", max_steps=2)
    env.reset(world=1)
    env.step("S")
    assert env.step("S")[1:] == (
        0,
        False,
        True,
        {"stop": "cutoff", "steps": 2, "score": 0},
    )
    assert env.replay()["truncated"] and replay(env.replay())[-1].t == 2
    with pytest.raises(RuntimeError):
        env.step("N")
    env.reset(world=1)
    env.step("E")
    obs, reward, done, cutoff, info = env.step("E")
    assert (obs.state.loot, reward, done, cutoff, info["stop"]) == (
        9,
        0,
        True,
        False,
        "late",
    )
    assert "truncated" not in env.replay()
    env.reset(world=0)
    env.step("S")
    assert env.step("N")[1:4] == (2, True, False)


def test_generation_and_reset():
    for d in range(1, 6):
        env = ArcadeEnv(difficulty=d)
        obs, _ = env.reset(seed=332)
        start = env.replay()
        assert obs.state.map == generate(d, 332).rows
        assert obs.actions.endswith("F") and len(obs.actions) == 3
        env.step(obs.actions[0])
        assert env.reset(seed=332)[0] == obs and env.replay() == start
        for world in range(world_count(generate(d, 332))):
            assert env.reset(seed=332, world=world)[0] == obs
        with pytest.raises(ValueError):
            env.reset(seed=332, world=world + 1)
        assert env.reset(seed=333)[0] != obs
    s = Expedition().start
    assert opening_values(s)[0] == action_values(s)
    with pytest.raises(OverflowError):
        opening_values(s, limit=1)
    with pytest.raises(ValueError):
        Scenario(("H?#", "###", "..."), 5)


def test_split_integrity_and_oracle():
    counts = {"train": (3, 4, 3, 0, 0), "val": (1, 2, 1, 0, 0), "test": (2, 2, 1, 0, 0)}
    data, analysis = build(1234, counts)
    assert (data, analysis) == build(1234, counts)
    entries = audit(json.loads(json.dumps(data)))
    assert len(entries) == 19
    assert any(e.twin is not None for e in entries)
    for e, label in zip(entries, analysis["labels"], strict=True):
        assert e.family not in RESERVED
        assert all(family(rows) == e.family for rows in symmetries(e.island.rows))
        assert evaluate(optimal, e.island)["regret"] == 0
        assert label["q"] == action_values(Expedition(e.island, 0).start)
        if e.twin:
            assert (label["kind"] == "flip") == (label["best"] != label["twin"]["best"])
            assert label["twin"]["q"] == action_values(Expedition(e.twin, 0).start)
    data["entries"][1] = data["entries"][0]
    with pytest.raises(ValueError, match="checksum"):
        audit(data)
    del data["sha256"]
    with pytest.raises(ValueError, match="Duplicate"):
        audit(dict(data, sha256=digest(data)))


def test_generated_shell_and_bad_records(tmp_path):
    path = tmp_path / "run.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "arcade.expedition",
            "--level",
            "easy",
            "--island-seed",
            "27",
            "--seed",
            "1",
            "--json",
            "--oracle",
            "--out",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    record = json.loads(path.read_text())
    assert record["map"] == list(generate(2, 27).rows)
    assert [s.view() for s in replay(record)] == list(
        map(json.loads, result.stdout.splitlines())
    )
    for bad in (
        {"version": "fake"},
        {"score": -1},
        {"ticks": 0},
        {"moves": "FFF"},
        {"seed": -1},
        {"level": "tiny"},
    ):
        with pytest.raises(ValueError):
            replay(record | bad)


@pytest.mark.skipif(not shutil.which("node"), reason="Browser parity requires Node")
def test_generated_browser_replays():
    cases, expected = [], []
    for tier in range(1, 6):
        scenario = generate(tier, 400)
        for world in range(world_count(scenario)):
            env = ArcadeEnv(scenario=scenario)
            obs, _ = env.reset(world=world)
            while True:
                cases.append(env.replay())
                expected.append([obs.state.view(), obs.text])
                if obs.state.done:
                    break
                obs = env.step(obs.actions[-1])[0]
    code = "\n".join((HERE / f).read_text() for f in ("islands.js", "rules.js"))
    code += """
    const runs=JSON.parse(require("node:fs").readFileSync(0,"utf8"));
    console.log(JSON.stringify(runs.map(r => {
      verify(r);
      const s=trip(r.map,budget(r),r.seed,r.moves);
      return [s,observation(s)];
    })));
    """
    proc = subprocess.run(
        ["node", "-e", code],
        input=json.dumps(cases),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout) == expected
