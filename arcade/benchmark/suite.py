"""The frozen v1 roster. No generated training data is needed to run it."""

import json
from collections import Counter
from pathlib import Path

from .. import GAMES
from ..chance import NAMES, SKILLS
from ..rl.manifest import digest

VERSION = "arcade-benchmark-v1"
ROSTER = Path(__file__).with_name("v1.json")
CHECKSUM = "173de41700ad16788bfe0db44e1ad20255c72df4d49a0c76d20fb849214fcaac"
TITLES = {g: spec["name"] for g, spec in GAMES.items()} | {
    "maze": "Maze",
    **NAMES,
    "expedition": "Expedition",
}
SKILL = {
    "crate": "Spatial planning",
    "rail": "Scheduling",
    "code": "Deduction",
    "shell": "Tracking",
    "forge": "Arithmetic planning",
    "maze": "Navigation",
    **SKILLS,
    "expedition": "Resource planning",
}


def size(split, game, tier):
    if split == "dev":
        return 2
    return 4 if game == "expedition" and tier == 1 else 8


def cases(split="dev", game=None):
    """A smoke check uses the first development example of tier 1 per game."""
    if split not in ("smoke", "dev", "test") or (game and game not in TITLES):
        raise ValueError("Unknown split or game")
    roster = json.loads(ROSTER.read_text())
    if digest(roster) != CHECKSUM or roster["version"] != VERSION:
        raise ValueError("Arcade benchmark roster changed")
    rows = roster["cases"]
    counts = Counter((r["split"], r["game"], r["tier"]) for r in rows)
    if counts != {
        (s, g, t): size(s, g, t)
        for s in ("dev", "test")
        for g in TITLES
        for t in range(1, 6)
    } or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Incomplete or duplicate benchmark cases")
    return [
        r
        for r in rows
        if (game is None or r["game"] == game)
        and (
            (split == "smoke" and r["id"] == f"dev/{r['game']}/1/0")
            or r["split"] == split
        )
    ]
