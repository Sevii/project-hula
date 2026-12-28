"""Training exclusions. Never change the seed stream of a frozen evaluation."""

import json
from pathlib import Path

from arcade.benchmark.suite import CHECKSUM, VERSION, cases
from scripts.loop_fuel.schema import check, fingerprint
from shared.evaluation.maze import DIRECTIONS, generate, suite

from .layouts import layout_id, pack, reserved


def board_key(board):
    return layout_id(pack(board, "")[0])


def opening(board):
    # All full-history prompts include this observation, even after a wall hit.
    view = board.view(board.start)
    return board.goal, board.start, tuple(view[d] for d in DIRECTIONS)


def arcade_boards():
    # Same size mapping as ArcadeEnv("maze", difficulty=tier + 1).
    boards = {
        row["id"]: generate(row["tier"] + 2, row["params"]["seed"], 0)
        for split in ("dev", "test")
        for row in cases(split, "maze")
    }
    check(
        len({board_key(b) for b in boards.values()}) == 50, "invalid Arcade maze roster"
    )
    return boards


class Holdouts:
    """Shared protection for generated trajectories and live procedural starts."""

    def __init__(self, pilot: Path, fresh_holdout=128):
        from .evaluate import fresh

        check(fresh_holdout >= 0, "negative fresh holdout")
        boards = arcade_boards()
        self.arcade = {k: board_key(b) for k, b in boards.items()}
        self.layouts = reserved()[0]
        with (pilot / "boards.jsonl").open() as stream:
            for line in stream:
                self.layouts.update(layout_id(b[0]) for b in json.loads(line)["boards"])
        check(
            self.layouts.isdisjoint(self.arcade.values()),
            "pilot or demo overlaps Arcade",
        )
        self.fresh = fresh(pilot, fresh_holdout)
        self.layouts.update(board_key(b) for b in self.fresh)
        self.layouts.update(self.arcade.values())
        self.openings = {opening(b) for b in [*suite(), *self.fresh, *boards.values()]}

    def metadata(self):
        return {
            "arcade_version": VERSION,
            "arcade_checksum": CHECKSUM,
            "arcade_layouts": len(self.arcade),
            "excluded_layouts": len(self.layouts),
            "excluded_openings": len(self.openings),
            "exclusion_digest": fingerprint(
                [sorted(self.layouts), sorted(self.openings)]
            ),
        }
