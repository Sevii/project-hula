"""Unit tests for leakage-free full-episode DFS rollout corpus and observable policy."""

import json

from shared.evaluation import maze

from .corpus import build
from .evaluate import fresh
from .layouts import layout_id, pack, reserved
from .rollout import (
    build_hard_fork_corpus,
    build_rollout_corpus,
    collect_excluded_layouts,
    dfs_goal_policy,
)


def test_dfs_goal_policy_solves_all_tiny_and_fresh_mazes(tmp_path):
    # Must solve 100% of Tiny MazeEval (20/20) and 100% of recovery probes (16/16)
    mazes = maze.suite()
    pol = lambda goal, history, choices: dfs_goal_policy(goal, history, choices)[0]
    for m in mazes:
        res = maze.play(m, pol, legal_only=False)
        assert res["stop"] == "goal" and res["wall_hits"] == 0
    probes = [maze.recovery(m, pol) for m in mazes if m.size > 2]
    rm = maze.recovery_metrics(probes)
    assert rm["correct"] == rm["questions"] == 16 and rm["both_correct"] == 8

    # Also verify wall-hit recovery tolerance: if history has a stationary wall hit, still solves
    smoke = tmp_path / "smoke"
    build(smoke, smoke=True)
    for b in fresh(smoke, 12):
        res = maze.play(b, pol, legal_only=False)
        assert res["stop"] == "goal" and res["wall_hits"] == 0


def test_rollout_corpus_zero_leakage(tmp_path):
    smoke = tmp_path / "smoke"
    build(smoke, smoke=True)
    out = tmp_path / "rollouts"
    manifest = build_rollout_corpus(
        smoke, out, target_rows=200, seed=1234, fresh_holdout=36
    )
    assert manifest["rows"] == 200
    assert manifest["overlaps_with_excluded"] == 0
    assert manifest["distinct_boards"] > 0

    excluded = collect_excluded_layouts(smoke, fresh_holdout=36)
    assert reserved()[0] <= excluded
    for b in fresh(smoke, 36):
        assert layout_id(pack(b, "")[0]) in excluded

    rows = [
        json.loads(l) for l in (out / "train_rollouts.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 200
    assert all(r["board_key"] not in excluded for r in rows)
    assert all(r["answer"] in ("N", "E", "S", "W") for r in rows)


def test_hard_fork_corpus_balances_and_has_zero_leakage(tmp_path):
    smoke = tmp_path / "smoke"
    build(smoke, smoke=True)
    out = tmp_path / "hard"
    manifest = build_hard_fork_corpus(
        smoke, out, target_rows=100, seed=5678, fresh_holdout=36
    )
    assert manifest["rows"] == 100
    assert manifest["overlaps_with_excluded"] == 0
    assert manifest["kinds"]["hard_exhausted_fork"] == 40
    assert manifest["kinds"]["hard_remaining_branch"] == 30
    assert manifest["kinds"]["general_episode"] == 30
    excluded = collect_excluded_layouts(smoke, fresh_holdout=36)
    rows = [
        json.loads(l) for l in (out / "train_rollouts.jsonl").read_text().splitlines()
    ]
    assert all(r["board_key"] not in excluded for r in rows)


def test_arcade_holdouts_match_live_environment():
    from arcade.benchmark.suite import cases
    from arcade.rl import ArcadeEnv

    from .holdouts import arcade_boards, board_key, opening

    boards = arcade_boards()
    assert len(boards) == 50
    for split in ("dev", "test"):
        for case in cases(split, "maze"):
            env = ArcadeEnv("maze", difficulty=case["tier"] + 1)
            obs, _ = env.reset(**case["params"])
            board = boards[case["id"]]
            assert obs.state.goal == board.goal
            assert obs.state.history == (
                f"({board.start[0]},{board.start[1]}) "
                + " ".join(map(str, opening(board)[2])),
            )
            assert board_key(board) == board_key(
                maze.generate(board.size, board.seed, 2)
            )


def test_rollout_audit_catches_rehashed_corruption_and_legacy_data(tmp_path):
    import pytest

    from scripts.loop_fuel.schema import digest

    from .holdouts import arcade_boards, board_key
    from .rollout import audit_rollouts, decision_summary

    smoke = tmp_path / "smoke"
    build(smoke, smoke=True)
    out = tmp_path / "rollouts"
    m = build_rollout_corpus(smoke, out, target_rows=200)
    assert m["arcade_layouts"] == 50
    rows = audit_rollouts(smoke, out)
    assert len(rows) == 200
    report = decision_summary(rows)
    assert sum(report["answers"]["all"].values()) == 200
    assert report["answers"]["opening_with_multiple_exits"]["W"] == 0
    with pytest.raises(ValueError, match="overwrite"):
        build_rollout_corpus(smoke, out, target_rows=200)
    meta = out / "manifest.json"
    path = out / "train_rollouts.jsonl"
    meta.write_text("{}")
    with pytest.raises(ValueError, match="legacy"):
        audit_rollouts(smoke, out)
    meta.write_text(json.dumps(m))
    path.write_text("{}")
    with pytest.raises(ValueError, match="changed rollout rows"):
        audit_rollouts(smoke, out)

    def reject(row, message):
        path.write_text("".join(json.dumps(r) + "\n" for r in [row, *rows[1:]]))
        meta.write_text(json.dumps(dict(m, train_rollouts_sha256=digest(path))))
        with pytest.raises(ValueError, match=message):
            audit_rollouts(smoke, out)

    reject(dict(rows[0], answer="?"), "wrong rollout answer")
    reject(dict(rows[0], board_key="0" * 32), "incorrect rollout layout ID")
    val_prompt = json.loads((smoke / "val.jsonl").read_text().splitlines()[0])["a"][
        "prompt"
    ]
    reject(dict(rows[0], prompt=val_prompt), "held-out maze prompt")
    for identity in ("dev/maze/1/0", "test/maze/2/0"):
        board = arcade_boards()[identity]
        reject(
            dict(
                rows[0],
                board_key=board_key(board),
                board_seed=board.seed,
                size=board.size,
                rotation=3,
            ),
            "reserved rollout layout",
        )


def test_hard_fork_excludes_routes_and_pins_input(tmp_path):
    import pytest

    from .rollout import audit_rollouts

    smoke, out, hard = (tmp_path / name for name in ("smoke", "routes", "hard"))
    build(smoke, smoke=True)
    build_rollout_corpus(smoke, out, target_rows=200)
    extra = out / "train_rollouts.jsonl"
    build_hard_fork_corpus(smoke, hard, target_rows=50, extra_exclude_jsonl=extra)
    with pytest.raises(ValueError, match="wrong extra exclusions"):
        audit_rollouts(smoke, hard)
    assert {r["board_key"] for r in audit_rollouts(smoke, out)}.isdisjoint(
        r["board_key"] for r in audit_rollouts(smoke, hard, extra)
    )
    with pytest.raises(FileNotFoundError):
        build_hard_fork_corpus(
            smoke, tmp_path / "bad", extra_exclude_jsonl=tmp_path / "missing"
        )


def test_train_rejects_unpinned_inputs_before_cuda(tmp_path):
    import pytest

    from scripts.loop_fuel.schema import digest

    from .rollout import train_rollout

    pilot, routes, hard = (tmp_path / name for name in ("pilot", "routes", "hard"))
    build(pilot, smoke=True)
    build_rollout_corpus(pilot, routes, target_rows=200)
    parent = tmp_path / "parent.pt"
    parent.write_bytes(b"unexpected")
    inputs = (parent, tmp_path, tmp_path, tmp_path / "run")
    with pytest.raises(ValueError, match="wrong rollout manifest"):
        train_rollout(pilot, routes, *inputs, manifest_sha256="0" * 64)
    with pytest.raises(ValueError, match="wrong parent checkpoint"):
        train_rollout(
            pilot,
            routes,
            *inputs,
            manifest_sha256=digest(routes / "manifest.json"),
            parent_sha256="0" * 64,
        )
    build_hard_fork_corpus(pilot, hard, target_rows=50)
    with pytest.raises(ValueError, match="requires route exclusions"):
        train_rollout(pilot, hard, *inputs)
    assert not (tmp_path / "run").exists()
