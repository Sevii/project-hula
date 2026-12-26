"""Local Lua sandbox integration tests, with no model checkpoint required."""

import shutil

import pytest

from shared.evaluation import maze

from .. import ROOT
from ..layouts import reserved, unpack
from ..observations import replay
from .__main__ import REFERENCE, InvalidPolicy, run

pytestmark = pytest.mark.skipif(
    not (shutil.which("node") and (ROOT / "data/lua_sft/lua.wasm").is_file()),
    reason="needs Node and the project's pinned Wasmoon binary",
)


def test_reference_changes_choice_on_identical_junction():
    source = REFERENCE.read_text()
    _, demo = reserved()
    decisions = []
    for data in demo[:2]:
        board, moves = unpack(data)
        decisions.append(run(source, board.goal, replay(board, moves)))
    assert decisions == ["E", "W"]


def test_reference_plays_closed_loop():
    source = REFERENCE.read_text()
    result = maze.play(maze.suite()[12], lambda goal, h, _: run(source, goal, h))
    assert result["stop"] == "goal" and result["wall_hits"] == 0


def test_failures_are_not_replaced_with_legal_moves():
    board = maze.suite()[0]
    for body, detail in [
        ('return "NE"', "invalid action"),
        ("return gx[1]", "error"),
        ("###", "syntax"),
    ]:
        with pytest.raises(InvalidPolicy, match=detail):
            run(
                f"local function decide(h,gx,gy) {body} end",
                board.goal,
                replay(board, ""),
            )
