"""Replay the Python benchmark in Burrow's browser-independent rules engine."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from shared.evaluation import maze

GAME = Path(__file__).resolve().parents[1] / "docs" / "maze_simulator"
pytestmark = pytest.mark.skipif(
    not shutil.which("node"), reason="Browser rule checks require Node.js"
)


def simulate(script, data=None):
    rules = "\n".join((GAME / name).read_text() for name in ("boards.js", "rules.js"))
    result = subprocess.run(
        ["node", "-e", rules + "\n" + script],
        input=json.dumps(data),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_benchmark_boards():
    boards = simulate("console.log(JSON.stringify(boards))")
    assert len(boards) == 44
    for m, (tiles, start, goal, prefix) in zip(maze.suite(), boards[:20], strict=True):
        cells = [(x, y) for y in range(m.size) for x in range(m.size)]
        assert (cells[start], cells[goal], prefix) == (m.start, m.goal, "")
        for p, digit in zip(cells, tiles, strict=True):
            assert {
                maze.move(p, d)
                for i, d in enumerate(maze.DIRECTIONS)
                if int(digit, 16) & (1 << i)
            } == m.edges[p]


def test_replay_against_evaluator():
    cases, expected = [], []
    for i, board in enumerate(maze.suite()):
        policies = [maze.explore, lambda *_: "N"]
        if i == 4:  # Timeout and success on the last allowed step.
            policies.extend(
                lambda _, h, __, s=s: s[len(h) - 1]
                for s in ("NNENSEWWSSSNENENNS", "NNENSEWWSSSNENENSS")
            )
        for policy in policies:
            r = maze.play(board, policy)
            cases.append([i, "".join(t["action"] for t in r["history"])])
            views = [list(t["view"].values()) for t in r["history"]]
            expected.append(
                [
                    r["stop"],
                    r["steps"],
                    list(r["final"]),
                    r["wall_hits"],
                    r["revisits"],
                    r["optimal"],
                    views,
                ]
            )
    assert (
        simulate(
            """
        const cases = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
        console.log(JSON.stringify(cases.map(([i, actions]) => {
          const g = new Run(boards[i]);
          for (const a of actions + "E") g.move(compass.indexOf(a)); // extra input after stop
          return [g.stop, g.log.length, g.xy(g.pos), g.hits, g.revisits,
                  g.solution().length - 1, g.log.map(t => t.view)];
        })));
        """,
            cases,
        )
        == expected
    )


def test_playable_loop_fuel_pairs_and_random_mazes():
    simulate("""
        const assert = require("node:assert/strict");
        function solve(g) {
          const route = g.solution();
          assert.equal(route[0], g.pos);
          for (const p of route.slice(1)) {
            g.move(g.delta.indexOf(p - g.pos));
            assert.equal(g.pos, p);
          }
          assert.equal(g.stop, "goal");
          assert.deepEqual(g.solution(), route);
        }
        for (let i = 20; i < boards.length; i += 2) {
          const a = new Run(boards[i]), b = new Run(boards[i + 1]);
          assert.deepEqual([a.pos, a.goal, a.view], [b.pos, b.goal, b.view]);
          assert.notEqual(a.solution()[1], b.solution()[1]);
          for (const g of [a, b]) {
            assert.equal(g.visits[g.pos], 3);
            assert.equal(g.visits[g.solution()[1]], 0);
            assert.equal(g.log.length, g.prefix.length);
            assert.equal(g.hits, 0);
            solve(g);
          }
        }
        let seed = 1729;
        const rng = () => (seed = seed * 16807 % 2147483647) / 2147483647;
        for (const n of [5, 7, 9, 12]) {
          for (let i = 0; i < 20; i++) solve(new Run(randomBoard(n, rng)));
        }
        console.log(true);
    """)
