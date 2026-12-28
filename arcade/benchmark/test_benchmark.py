"""Public-policy contract, exact grading, frozen roster and CLI regression tests."""

import json
import shutil
import subprocess
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest

from .. import chance, expedition
from ..games import feedback
from . import puzzles
from .__main__ import lua_policy
from .audit import audit
from .compare import paired
from .runner import evaluate, expected, run_case, summarize, verify
from .suite import TITLES, cases


def first(text, actions):
    return actions[0]


def test_frozen_roster():
    counts = audit()["counts"]
    assert len(TITLES) == 13
    assert sum(counts["dev"].values()) == 130
    assert sum(counts["test"].values()) == 516
    assert len(cases("smoke")) == 13
    assert cases("test", "expedition")[0]["tier"] == 1
    assert len(cases("test", "expedition")) == 36
    for split in ("dev", "test"):
        for game in TITLES:
            assert {r["tier"] for r in cases(split, game)} == set(range(1, 6))
    for game in ("crate", "rail", "shell", "forge"):
        for row in cases("dev", game):
            solution = iter(puzzles.shortest(game, row["params"]))
            assert (
                run_case(row, lambda _, __, moves=solution: next(moves))["score"] == 100
            )


def test_exact_reward_and_normalization():
    start = chance.scenario("lantern")
    draw = expected(start, lambda *_: "D")
    assert draw["points"] == 6.75 and draw["score"] == 100
    assert draw["regret"] == 0 and draw["optimal_rate"] == 1
    bank = expected(start, first)
    assert bank["points"] == 6 and bank["score"] == 0
    assert bank["regret"] == 0.75

    # Never pick a color until it is revealed. Then deliberately pick the other one.
    def wrong(text, actions):
        if "S" in actions:
            return "S"
        return "B" if "Revealed R" in text else "R"

    scout = expected(chance.scenario("scout"), wrong)
    assert scout["score"] == 0 and scout["floor"] == -3 and scout["ceiling"] == 7
    orchard = chance.scenario("orchard", 1, 1)

    def explore(text, actions):
        return "F" if "misses 1" in text else "U"

    best = expected(orchard, explore)
    assert best["points"] == 11.5 and best["score"] == 100 and best["steps"] == 2


def test_exact_expedition_matches_worlds():
    def choose(text, actions):
        return "F" if "F" in actions else actions[-1]

    for level in ("tiny", "easy"):
        scores = []
        for world in range(expedition.world_count(level)):
            game = expedition.Expedition(level, world)
            while not game.state.done:
                game.step(choose(game.state.prompt(), game.state.actions))
            scores.append(game.state.score)
        metrics = expected(game.start, choose)
        assert metrics["points"] == sum(scores) / len(scores)
        assert metrics["ceiling"] - metrics["points"] == metrics["regret"]


def test_code_branches_and_no_secret_in_prompt():
    row = cases("dev", "code")[-1]
    level = row["params"]
    assert "secret" not in level
    possible = puzzles.secrets(level)
    assert len(possible) == 5
    guess = puzzles.probe(possible)

    def solve(text, actions):
        assert "secret" not in text and "seed" not in text
        target = guess
        if "Guesses left 1" in text:
            target = next(
                s for s in possible if f"{guess} %d %d" % feedback(guess, s) in text
            )
        return target[5 - len(actions)]

    assert run_case(row, solve)["win_rate"] == 1

    def fixed(text, actions):
        return possible[0][5 - len(actions)]

    assert run_case(row, fixed)["win_rate"] == 1 / 5


def test_cache_and_integrity():
    visited = set()

    def callback(text, actions):
        assert (text, actions) not in visited
        visited.add((text, actions))
        assert "dev/" not in text and "world=" not in text
        return first(text, actions)

    report = evaluate(callback, split="smoke")
    assert report["summary"]["cases"] == 13
    assert len(report["decisions"]) == len(visited)
    assert verify(json.loads(json.dumps(report))) == report
    for field in ("results", "decisions", "summary", "suite"):
        bad = deepcopy(report)
        if field == "results":
            bad[field].pop()
        elif field == "summary":
            bad[field]["score"] = 100
        elif field == "suite":
            bad[field] = "other"
        else:
            bad[field].popitem()
        with pytest.raises(ValueError):
            verify(bad)
    for invalid in (None, "", "Z", "NE", 1):
        with pytest.raises(ValueError, match="Expected one of"):
            evaluate(lambda *_, value=invalid: value, split="smoke")


def test_equal_tier_weight_and_paired_change():
    rows = [{"game": "a", "tier": 1, "score": 100}] * 5 + [
        {"game": "a", "tier": 2, "score": 0},
        {"game": "b", "tier": 1, "score": 0},
    ]
    assert summarize(rows)["score"] == 25
    before = evaluate(first, game="shell")
    after = evaluate(lambda text, actions: actions[-1], game="shell")
    comparison = paired(before, after)
    assert comparison["delta_points"] == -10
    assert comparison["paired_ci95"][0] <= -10 <= comparison["paired_ci95"][1]
    assert paired(before, before)["paired_ci95"] == [0, 0]
    with pytest.raises(ValueError, match="Different"):
        paired(before, evaluate(first, split="smoke", game="shell"))
    assert Counter(r["score"] for r in before["results"]) == {0: 7, 100: 3}


def test_cli_stdio(tmp_path):
    path = tmp_path / "result.json"
    args = [
        sys.executable,
        "-m",
        "arcade.benchmark",
        "run",
        "--split",
        "smoke",
        "--game",
        "shell",
        "--stdio",
        "--out",
        str(path),
    ]
    result = subprocess.run(
        args, input="A\n", capture_output=True, text=True, check=True
    )
    request = json.loads(result.stdout)
    assert set(request) == {"text", "actions"} and request["actions"] == "ABCD"
    assert "Game score" in result.stderr
    assert verify(json.loads(path.read_text()))["summary"]["cases"] == 1
    assert subprocess.run(args, capture_output=True, check=False).returncode != 0


@pytest.mark.skipif(
    not shutil.which("node")
    or not (Path(__file__).resolve().parents[2] / "data/lua_sft/lua.wasm").exists(),
    reason="Needs Lua WASM and Node",
)
def test_lua_five_symbols():
    for index, symbol in enumerate("12345", 1):
        source = f"local function decide(s) return s.actions:sub({index},{index}) end"
        assert lua_policy(source)("Choose one", "12345") == symbol
    with pytest.raises(ValueError):
        lua_policy('local function decide(s) return "Z" end')("Choose", "NESW")
