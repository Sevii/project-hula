from pathlib import Path
from random import Random

import pytest

from scripts.loop_fuel.schema import fingerprint
from shared.evaluation import maze

from ..holdouts import opening
from ..layouts import layout_id, pack
from ..lua_policy.__main__ import REFERENCE
from ..reuse import PARENT
from . import MazeEnv, Start, lua
from .boards import Roster, batch_id
from .environment import summarize


def test_episode_parity_and_observation_isolation():
    rng = Random(111)
    for board in maze.suite() + [maze.generate(5, s, s % 4) for s in range(8)]:
        for policy in (maze.explore, lambda goal, h, choices: rng.choice(choices)):
            expected = maze.play(board, policy)
            env = MazeEnv(Start(board))
            obs, info = env.reset()
            assert not info and set(obs) == {"goal", "history"}
            original = obs
            for turn in expected["history"]:
                assert obs["history"][-1] == {
                    k: v for k, v in turn.items() if k != "action"
                }
                obs["history"][-1]["view"].clear()
                obs, reward, done, truncated, info = env.step(turn["action"])
                if not (done or truncated):
                    assert not info and reward == 0
            assert "action" not in original["history"][0]
            assert obs["history"][:-1] == expected["history"]
            assert done != truncated
            assert 0 <= reward <= 1
            for key in ("steps", "stop", "wall_hits"):
                assert info[key] == expected[key]
            assert info["efficiency"] == (expected["efficiency"] or 0)
            assert info["progress"] == expected["best_progress"]
            with pytest.raises(RuntimeError):
                env.step("N")


def test_step_limits_and_prefix():
    env = MazeEnv(size=2)
    with pytest.raises(RuntimeError):
        env.step("W")
    obs, _ = env.reset(seed=7)
    with pytest.raises(ValueError):
        env.step("?")
    for action in "SWSNWESE":
        _, _, done, truncated, outcome = env.step(action)
    assert not done and truncated and outcome["stop"] == "budget"
    assert env.reset(seed=7)[0] == obs
    for _ in range(3):
        _, _, done, truncated, outcome = env.step("N")
    assert done and not truncated and outcome["wall_hits"] == 3
    assert outcome["stop"] == "loop"
    resumed = MazeEnv(Start(maze.generate(2, 7, 0), "S"))
    assert len(resumed.reset()[0]["history"]) == 2
    for action in "WSNWESE":
        *_, outcome = resumed.step(action)
    assert outcome["stop"] == "budget" and outcome["steps"] == 7


@pytest.mark.parametrize(
    ("source", "status"),
    [
        ('local function decide() print("N") return "S" end', "ok"),
        ('local function decide() print("E") return 3 end', "invalid_action"),
        ('local function decide() return "NZ" end', "invalid_action"),
        ("local function decide() return os.time() end", "error"),
        ("local function decide() while true do end end", "timeout"),
        ("local function decide(", "syntax"),
        ("x" * 16385, "invalid_source"),
    ],
)
def test_sandbox(source, status):
    obs, _ = MazeEnv().reset()
    result, d = lua.decide(source, obs)
    assert result == status
    if status == "ok":
        assert d == "S"
    else:
        assert lua.play(source, Start(maze.generate(4, 1, 0)))["reward"] == 0


@pytest.fixture(scope="module")
def roster():
    if not (PARENT / "boards.jsonl").exists():
        pytest.skip("Build the audited maze pilot first")
    return Roster()


def test_roster_isolation_and_reproduction(roster, tmp_path):
    assert len(roster.excluded) == 12089
    assert set(roster.holdouts.arcade.values()) <= roster.excluded
    assert len(roster.training_pairs()) == 600
    args = {"steps": 12, "source": "mixed", "seed": 42, "batch_size": 2}
    batches = roster.schedule(**args)
    assert list(map(batch_id, batches)) == list(map(batch_id, roster.schedule(**args)))
    games = [s for b in batches[::2] for s in b]
    assert {s.board.size for s in games} == {4, 5, 6}
    ids = {layout_id(pack(s.board, "")[0]) for s in games}
    assert len(ids) == len(games) and ids.isdisjoint(roster.excluded)
    assert roster.holdouts.openings.isdisjoint(opening(s.board) for s in games)
    assert all(len(b) == 4 and all(s.paired for s in b) for b in batches[1::2])
    assert [
        len(roster.evaluation(s)) for s in ("tiny", "fresh", "val", "long", "control")
    ] == [20, 36, 600, 300, 100]
    with pytest.raises(ValueError):
        roster.schedule(**(args | {"source": "val"}))
    with pytest.raises(ValueError):
        roster.evaluation("train")
    with pytest.raises(ValueError):
        Roster(pilot=_corrupt_pilot(tmp_path))


def test_clean_comparison_schedule(roster):
    batches = roster.schedule(steps=30, source="mixed", seed=1729, batch_size=2)
    assert (
        fingerprint(list(map(batch_id, batches))) == "a9c2a1e385cb658ec5ef83f20f6895c4"
    )
    for batch in batches:
        for start in batch:
            assert (
                layout_id(pack(start.board, "")[0])
                not in roster.holdouts.arcade.values()
            )
            if not start.paired:
                assert opening(start.board) not in roster.holdouts.openings


def _corrupt_pilot(path: Path):
    (path / "boards.jsonl").write_text("{}\n")
    return path


def test_pair_reward_matches_reuse_v1(roster):
    from ..layouts import unpack

    items = roster.training_pairs()[10]
    starts = [Start(*unpack(data), paired=True) for data in items]
    outcomes = lua.evaluate_programs([REFERENCE.read_text()], starts, 2)[0]
    report = summarize(outcomes)
    assert report["both"] == 1 and report["solved"] == 2
    assert report["reward"] == pytest.approx(0.9246323529411764)
    with pytest.raises(ValueError):
        summarize(outcomes[:1])
    broken = lua.play("local function decide() return nil end", starts[0])
    assert not broken["first_correct"] and summarize([broken, broken])["reward"] == 0
