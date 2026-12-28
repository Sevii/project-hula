"""Probability examples, public observations, actions and independent replay checks."""

import json
import shutil
import subprocess
import sys
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path

import pytest

from ..rl import ArcadeEnv, replay
from . import NAMES, Chance, action_values, optimal, outcomes, scenario
from .assessment import evaluate_twins, grade
from .catalog import COUNTS, family, generate
from .harvest import Lantern
from .information import Scout
from .web import javascript

HERE = Path(__file__).parent
PAIRS = {
    "orchard": ["FU"] * 5,
    "lantern": ["DB", "BD", "BD", "ED", "DE"],
    "ferry": ["FB"] * 5,
    "beacon": ["WE", "LW", "LW", "WE", "LW"],
    "scout": ["SR", "RS", "SR", "SR", "SR"],
    "towers": ["PR"] * 5,
}


@pytest.mark.parametrize("game", NAMES)
def test_twins(game):
    for level, pair in enumerate(PAIRS[game], start=1):
        for seed, expected in enumerate(pair):
            q = action_values(scenario(game, level, seed))
            assert [a for a in q if q[a] == max(q.values())] == [expected]
        report = evaluate_twins(optimal, game, level)
        assert report["both_openings_optimal"] == report["optimal_action_rate"] == 1
        assert report["mean_decision_regret"] == 0


def test_worked_examples():
    def q(game, level=1, seed=0):
        return action_values(scenario(game, level, seed))

    assert q("orchard") == {"F": 5, "U": Q(9, 2)}
    assert q("orchard", 1, 1) == {"F": 10, "U": Q(23, 2)}
    assert q("orchard", 3) == {"F": 21, "U": Q(331, 16)}
    assert q("orchard", 3, 1) == {"F": 28, "U": Q(225, 8)}
    assert q("lantern") == {"B": 6, "D": Q(27, 4)}
    assert q("lantern", 2)["D"] == 5
    assert q("lantern", 2, 1)["D"] == 7
    assert q("ferry") == {"B": 0, "F": Q(3, 4)}
    assert q("ferry", 2) == {"B": Q(3, 4), "F": Q(7, 8)}
    assert q("ferry", 2, 1)["B"] == 1
    assert q("beacon")["E"] == q("beacon", 4)["E"] == Q(2, 5)
    assert q("beacon", 1, 1)["E"] == q("beacon", 4, 1)["E"] == Q(4, 7)
    assert q("scout") == {"R": 6, "B": 4, "S": 7}
    assert q("scout", 2)["R"] == Q(60, 7)
    assert q("scout", 2, 1)["B"] == Q(80, 11)
    assert q("towers")["P"] == Q(24, 25)
    assert q("towers", 1, 1)["P"] == Q(4, 5)
    assert q("towers", 2)["P"] == Q(9, 10)
    assert q("towers", 2, 1)["P"] == Q(81, 190)
    assert action_values(Lantern(1, 6, ((2, 1, 0, 3),))) == {"D": 6, "B": 6}
    assert action_values(Scout(Q(3, 5), 10, 4)) == {"B": 4, "R": 6, "S": 6}


def test_replan_and_persistence():
    fast, slow = outcomes(scenario("ferry", 2), "F")
    assert optimal(fast[1]) == "B"
    assert optimal(slow[1]) == "F"
    for world in range(25):
        early = Chance("orchard", 4, 0, world)
        late = Chance("orchard", 4, 0, world)
        early.step("U")
        late.step("F")
        late.step("U")
        assert early.state.hits == late.state.hits
        game = Chance("orchard", 1, 1, world)
        game.step("U")
        fruit = game.state.fruit
        game.step("U")
        assert game.score == fruit * 2
        reported = Chance("scout", world=world)
        blind = Chance("scout", world=world)
        reported.step("S")
        blind.step("R")
        assert (reported.state.known == "R") == (blind.score == 10)
        reported.step("R" if reported.state.known == "B" else "B")
        assert reported.score == -3


def test_costs_and_posterior_updates():
    def child(s, action, i=0):
        return outcomes(s, action)[i][1]

    orchard = scenario("orchard", 5)
    switched = child(child(orchard, "F"), "U")
    assert switched.days == orchard.days - 3
    lantern = child(scenario("lantern", 5), "D", 1)
    assert not lantern.shield and lantern.haul == 10 and lantern.bags[0][1] == 1
    assert child(lantern, "D", 1).score == 0
    assert child(child(scenario("lantern", 2, 1), "D", 2), "V").score == 14
    sunny = child(scenario("ferry", 5), "F")
    assert outcomes(sunny, "F")[0][0] == Q(5, 8)
    assert "X" not in child(sunny, "X").actions
    boat = scenario("beacon", 5)
    assert boat.predict(boat.belief()) == Q(21, 50)
    heard = child(boat, "L")
    assert heard.belief() == Q(42, 71)
    assert child(heard, "W").score == -1
    scout = child(child(scenario("scout", 3), "S"), "I")
    assert scout.known == "R" and scout.actions == "RB" and scout.earnings == -4
    budget = child(child(scenario("scout", 5, 1), "S"), "R")
    assert budget.remaining == 2 and budget.budget == 1 and budget.actions == "RB"
    station = child(scenario("towers", 5), "P", 1)
    assert station.power(0) == Q(9, 19)
    assert station.power(1) == Q(3, 5)
    assert "P sent 0 lost 1" in station.prompt()
    assert "P sent 0 lost 0" in station.prompt()


def test_regret_precedes_outcome():
    for w in range(100):
        game = Chance("lantern", world=w)
        game.step("D")
        if game.score == 0:
            break
    assert game.score == 0
    assert grade(game.replay())["decisions"][0]["regret"] == 0
    bank = Chance("lantern", world=w)
    bank.step("B")
    assert bank.score == 6
    assert grade(bank.replay())["decisions"][0]["regret"] == Q(3, 4)


@pytest.mark.parametrize("game", NAMES)
def test_environment(game):
    for d in range(1, 6):
        env = ArcadeEnv(game, d)
        for seed in (0, 1, 2, 1729):
            obs, info = env.reset(seed=seed, world=8)
            assert env.reset(seed=seed, world=9) == (obs, info)
            assert info == {}
            with pytest.raises(ValueError):
                env.step("")
            with pytest.raises(ValueError):
                env.step("Z")
            states = [obs.state]
            while not obs.state.done:
                s = obs.state
                assert not {"seed", "world", "best", "difficulty"}.intersection(
                    s.view()
                )
                assert s.view()["text"] == obs.text
                action = optimal(s)
                branches = outcomes(s, action)
                assert sum(p for p, _ in branches) == 1
                obs, reward, done, cutoff, info = env.step(action)
                assert not cutoff
                assert obs.state in [child for p, child in branches if p > 0]
                assert (reward, info) == (
                    (
                        obs.state.score,
                        {
                            "stop": "finished",
                            "steps": len(states),
                            "score": obs.state.score,
                        },
                    )
                    if done
                    else (0, {})
                )
                states.append(obs.state)
            assert obs.actions == ""
            with pytest.raises(RuntimeError):
                env.step(action)
            record = env.replay()
            assert replay(json.loads(json.dumps(record))) == tuple(states)
            with pytest.raises(ValueError):
                replay(record | {"score": record["score"] + 1})
            with pytest.raises(ValueError):
                replay(record | {"moves": record["moves"] + "B"})


def test_limits_and_seeds():
    with pytest.raises(ValueError):
        ArcadeEnv("beacon", 6)
    env = ArcadeEnv("scout", max_steps=1)
    for args in ({"seed": -1}, {"world": True}, {"world": -1}):
        with pytest.raises(ValueError):
            env.reset(**args)
    env.reset()
    obs, reward, done, cutoff, info = env.step("S")
    assert not done and cutoff and reward == 0 and info["stop"] == "cutoff"
    assert replay(env.replay())[-1] == obs.state
    assert grade(env.replay())["score"] is None
    with pytest.raises(RuntimeError):
        env.step("B")


@pytest.mark.parametrize("game", NAMES)
def test_catalog(game):
    assert sum(COUNTS) == 2500
    seen = {family(scenario(game, d, i)) for d in range(1, 6) for i in range(2)}
    counts = Counter()
    for row, best in generate(game, [10] * 5):
        seed, d = row["seed"], row["difficulty"]
        state = scenario(game, d, seed)
        assert seed >= 2 and family(state) not in seen
        seen.add(family(state))
        q = action_values(state)
        assert all(q[best] > v for k, v in q.items() if k != best)
        counts[row["split"]] += 1
    assert counts == {"train": 40, "val": 5, "test": 5}


def test_offline_deck():
    assert (HERE / "deck.js").read_text(encoding="utf-8") == javascript()


def test_shell_json(tmp_path):
    path = tmp_path / "episode.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "arcade.chance",
            "orchard",
            "--json",
            "--world",
            "9",
            "--out",
            str(path),
        ],
        text=True,
        input="f\n",
        capture_output=True,
        check=True,
    )
    assert [json.loads(s) for s in result.stdout.splitlines()] == [
        s.view() for s in replay(json.loads(path.read_text()))
    ]


@pytest.mark.skipif(
    not shutil.which("node")
    or not (HERE.parents[1] / "data/lua_sft/lua.wasm").exists(),
    reason="Needs Node and Lua WASM",
)
def test_lua():
    from ..expedition import lua_policy

    choose = lua_policy((HERE / "scout.lua").read_text())
    assert evaluate_twins(choose, "scout", worlds=[0, 3])["optimal_action_rate"] == 1
    first = lua_policy("local function decide(s) return s.actions:sub(1,1) end")
    for game in NAMES:
        s = scenario(game, 5)
        assert first(s) == s.actions[0]


def test_catalog_audit(tmp_path):
    from .catalog import VERSION, load

    entries = [row for game in NAMES for row, _ in generate(game, [10])]
    path = tmp_path / "catalog.json"

    def check():
        path.write_text(json.dumps({"version": VERSION, "entries": entries}))
        return load(path, [10])

    assert check() == entries
    original = entries[0].copy()
    entries[0]["seed"] = entries[1]["seed"]
    with pytest.raises(ValueError, match="Duplicate"):
        check()
    entries[0] = original | {"seed": 0}
    with pytest.raises(ValueError, match="reserved"):
        check()
    entries[0] = original | {"split": "other"}
    with pytest.raises(ValueError, match="split"):
        check()
