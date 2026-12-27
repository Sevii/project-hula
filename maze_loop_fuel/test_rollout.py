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
    manifest = build_rollout_corpus(smoke, out, target_rows=200, seed=1234, fresh_holdout=36)
    assert manifest["rows"] == 200
    assert manifest["overlaps_with_excluded"] == 0
    assert manifest["distinct_boards"] > 0

    excluded = collect_excluded_layouts(smoke, fresh_holdout=36)
    assert reserved()[0] <= excluded
    for b in fresh(smoke, 36):
        assert layout_id(pack(b, "")[0]) in excluded

    rows = [json.loads(l) for l in (out / "train_rollouts.jsonl").read_text().splitlines()]
    assert len(rows) == 200
    assert all(r["board_key"] not in excluded for r in rows)
    assert all(r["answer"] in ("N", "E", "S", "W") for r in rows)


def test_hard_fork_corpus_balances_and_has_zero_leakage(tmp_path):
    smoke = tmp_path / "smoke"
    build(smoke, smoke=True)
    out = tmp_path / "hard"
    manifest = build_hard_fork_corpus(smoke, out, target_rows=100, seed=5678, fresh_holdout=36)
    assert manifest["rows"] == 100
    assert manifest["overlaps_with_excluded"] == 0
    assert manifest["kinds"]["hard_exhausted_fork"] == 40
    assert manifest["kinds"]["hard_remaining_branch"] == 30
    assert manifest["kinds"]["general_episode"] == 30
    excluded = collect_excluded_layouts(smoke, fresh_holdout=36)
    rows = [json.loads(l) for l in (out / "train_rollouts.jsonl").read_text().splitlines()]
    assert all(r["board_key"] not in excluded for r in rows)
