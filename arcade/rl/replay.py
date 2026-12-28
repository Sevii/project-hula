"""Reconstruct a private trip without exposing its world to a controller."""

from ..chance import NAMES
from ..expedition import ISLANDS, Expedition, Scenario, world_count
from .adapters import LEVELS
from .environment import ArcadeEnv


def _round(record):
    games = NAMES if record["version"] == "arcade-chance-v1" else LEVELS
    if record.get("game") not in games or not isinstance(record.get("moves"), str):
        raise ValueError("Invalid arcade round")
    env = ArcadeEnv(
        record["game"], record.get("difficulty"), max_steps=record.get("max_steps")
    )
    states = [env.reset(seed=record.get("seed"), world=record.get("world"))[0].state]
    for action in record["moves"]:
        try:
            states.append(env.step(action)[0].state)
        except RuntimeError as exc:
            raise ValueError("Extra move after round ended") from exc
    if env.replay() != record:
        raise ValueError("Replay result mismatch")
    return tuple(states)


def replay(record: dict) -> tuple:
    """Return all public states, including reset. Reject inconsistent records."""
    if isinstance(record, dict) and record.get("version") in (
        "arcade-rl-v1",
        "arcade-chance-v1",
    ):
        return _round(record)
    if not isinstance(record, dict) or not isinstance(record.get("map"), list):
        raise TypeError("Expected a replay dictionary with a map list")
    version, level = record.get("version"), record.get("level")
    if not isinstance(level, str) or level not in ISLANDS:
        raise ValueError("Invalid level")
    if version == "expedition-v1":
        ticks = ISLANDS[level][0]
    elif version == "expedition-v2":
        ticks = record.get("ticks")
    else:
        raise ValueError("Invalid replay version")
    island = Scenario(tuple(record["map"]), ticks)
    moves, seed = record.get("moves"), record.get("seed")
    if (
        island.level != level
        or type(seed) is not int
        or not 0 <= seed < world_count(island)
        or not isinstance(moves, str)
        or len(moves) > ticks + 1
    ):
        raise ValueError("Invalid replay inputs")
    game = Expedition(island, seed)
    states = [game.start]
    for action in moves:
        if action not in game.state.actions:
            raise ValueError("Invalid replay move")
        states.append(game.step(action))
    if (
        game.state.status != record.get("status")
        or game.state.score != record.get("score")
        or (record.get("truncated") and game.state.done)
    ):
        raise ValueError("Replay result mismatch")
    return tuple(states)
