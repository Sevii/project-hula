"""Tests for the Project Hula benchmark chart generator."""

from __future__ import annotations

from pathlib import Path

from scripts.make_benchmark_charts import (
    build_mantis50_comparison,
    build_math_lua_leaderboard,
    build_maze_navigation,
    build_speed_efficiency,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_build_all_benchmark_charts(tmp_path: Path) -> None:
    builders = [
        build_math_lua_leaderboard,
        build_mantis50_comparison,
        build_maze_navigation,
        build_speed_efficiency,
    ]
    for fn in builders:
        png_path, svg_path = fn(REPO_ROOT, tmp_path)
        assert png_path.exists() and png_path.stat().st_size > 10_000
        assert svg_path.exists() and svg_path.stat().st_size > 2_000
