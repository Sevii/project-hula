"""Behavior, public-information boundaries, exact scores and interface parity."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from arcade.expedition import (
    ISLANDS,
    Expedition,
    action_values,
    evaluate,
    lua_policy,
    optimal,
    outcomes,
    play,
    world_count,
)

HERE = Path(__file__).parent
NODE = shutil.which("node")
HAS_LUA = NODE and (HERE.parents[1] / "data/lua_sft/lua.wasm").is_file()


def follow(moves, seed=0, level="tiny"):
    g = Expedition(level, seed)
    for d in moves:
        g.step(d)
    return g


def test_return_and_timeout():
    assert follow("EEWW").state.score == 9
    assert follow("FEEWW").state.score == 8
    assert follow("FEEWW").state.t == 0
    assert follow("S").state.score == 0
    assert follow("SN").state.score == 2
    late = follow("EE", 1).state
    assert late.status == "late" and late.loot == 9 and late.score == 0
    assert follow("FSSNN", 1).state.score == 9
    assert follow("FSSN", 3).state.score == 1
    assert follow("FSN", 0).state.score == 1
    exhausted = follow("EEE", 1, "easy").state
    assert exhausted.t == 1
    late = follow("EEE", 1, "easy").step("W")
    assert late.status == "late" and late.t == 0 and late.sky == "storm" and late.x == 4


def test_hidden_events_and_single_collection():
    start = Expedition(seed=0).state
    for seed in range(4):
        other = Expedition(seed=seed).state
        assert other.view() == start.view() and other.prompt() == start.prompt()
        assert "seed" not in other.view()
        after = follow("F", seed).state
        assert after.sky == follow("E", seed).state.sky
        assert after.t == start.t and after.fee == 1 and "F" not in after.actions
        assert follow("FSS", seed).state.map == follow("SS", seed).state.map
    assert follow("S", 0).state == follow("S", 3).state
    assert follow("SS", 0).state.loot == 10
    blocked = follow("SS", 2).state
    assert blocked.y == 2 and blocked.t == 2 and blocked.map[-1] == "###"
    assert follow("SSNS", 0).state.loot == 10
    assert start.map[1][0] == "2" and start.map[2][0] == "?"
    assert follow("SSEW", 3, "medium").state.loot == 2


def test_action_lifecycle():
    g = Expedition(seed=1)
    for d in ("", "N", "ES", "f", None):
        with pytest.raises(ValueError):
            g.step(d)
    assert g.moves == ""
    g.step("F")
    with pytest.raises(ValueError):
        g.step("F")
    g.step("S")
    g.step("N")
    assert not g.state.actions and not action_values(g.state)
    with pytest.raises(RuntimeError):
        g.step("E")
    assert g.moves == "FSN"


def test_oracle_and_forecast():
    g = Expedition()
    assert action_values(g.state) == {"E": 4.5, "S": 6, "F": 6.5}
    sun, storm = outcomes(g.state, "F")
    assert optimal(sun) == "E" and optimal(storm) == "S"
    assert optimal(Expedition("easy").state) == "S"
    assert evaluate(lambda s: "S" if s.y == 1 else "N")["regret"] == 4.5


@pytest.mark.parametrize("level", ISLANDS)
def test_all_worlds(level):
    for variant in (0, 11):
        ref = evaluate(optimal, level, variant)
        assert ref["regret"] == 0 and ref["mean_score"] > 0
        assert ref["worlds"] == world_count(level)
        for seed in range(world_count(level)):
            g = Expedition(level, seed, variant)
            while not g.state.done:
                s = g.state
                assert 1 <= len(s.actions) <= 4
                assert s.view()["actions"] == s.actions
                action = optimal(s)
                assert g.step(action) in outcomes(s, action)
            assert len(g.moves) <= g.start.t + 1


def test_text_and_shell():
    seq = iter("FSSNN")

    def choose(prompt, choices):
        assert prompt.endswith("Pick " + " ".join(choices))
        return next(seq)

    result = play(choose, seed=1)
    assert result == follow("FSSNN", 1).replay()
    proc = subprocess.run(
        [sys.executable, "-m", "arcade.expedition", "--json", "--seed", "1"],
        input="BAD\nf\ns\ns\nn\nn\n",
        text=True,
        capture_output=True,
        check=True,
    )
    rows = list(map(json.loads, proc.stdout.splitlines()))
    assert rows[0] == rows[1] == Expedition(seed=1).state.view()
    assert rows[2]["sky"] == "storm" and rows[-1]["score"] == 9
    assert "Choose one" in proc.stderr and len(rows) == 7


@pytest.mark.skipif(not HAS_LUA, reason="Needs the pinned WASM binary and Node")
def test_lua():
    choose = lua_policy((HERE / "tiny.lua").read_text())
    assert evaluate(choose) == {
        "regret": 0,
        "worlds": 4,
        "mean_score": 6.5,
        "optimal_mean": 6.5,
        "returned": 4,
    }
    source = """
    local function decide(s)
        assert(s.seed==nil and s.rocks==nil and s.sky=="?" and s.map[1]=="H~9")
        assert(s.E=="~" and s.S=="2" and s.x==1 and s.t==4)
        assert(io==nil and os==nil and require==nil)
        print("W")
        return "F"
    end
    """
    state = Expedition().state
    assert lua_policy(source)(state) == "F"
    for bad in ('return "NN"', 'return "W"', 'print("F")', 'error("fail")'):
        with pytest.raises(ValueError, match="Lua"):
            lua_policy("local function decide(s) " + bad + " end")(state)


@pytest.mark.skipif(not HAS_LUA, reason="Needs the pinned WASM binary and Node")
def test_coast_returns_on_every_island():
    choose = lua_policy((HERE / "coast.lua").read_text())
    for level in ISLANDS:
        game = Expedition(level, seed=3, variant=11)
        while not game.state.done:
            game.step(choose(game.state))
        assert game.state.status == "home"


@pytest.mark.skipif(not NODE, reason="Offline player checks use Node")
def test_browser_parity():
    cases = []
    expected = []

    def collect(g):
        cases.append(g.replay())
        expected.append([g.state.view(), g.state.brief(), g.state.prompt()])

    for level in ISLANDS:
        for variant in (0, 11):
            for seed in range(world_count(level)):
                g = Expedition(level, seed, variant)
                collect(g)
                while not g.state.done:
                    g.step(optimal(g.state))
                    collect(g)
    for seed in range(4):
        for path in ("", "E", "S", "F", "SS", "FE", "EE"):
            collect(follow(path, seed))
    collect(follow("EEEW", 1, "easy"))
    code = "\n".join(
        (HERE / f).read_text() for f in ("islands.js", "rules.js", "recordings.js")
    )
    code += """
    Object.values(recordings).forEach(verify);
    const runs = JSON.parse(require("node:fs").readFileSync(0,"utf8"));
    console.log(JSON.stringify(runs.map(r => {
        verify(r);
        const s=trip(r.map,islands[r.level][0],r.seed,r.moves);
        return [s, observation(s,true),observation(s)];
    })));
    """
    proc = subprocess.run(
        [NODE, "-e", code],
        input=json.dumps(cases),
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(proc.stdout) == expected
