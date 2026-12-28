"""Hula Arcade. Run from the repository root with python -m arcade."""

from .games import GAMES, Observation, observe, play

ACTION_KEYS = "NESWABFGCD12345URPVXLI"

__all__ = ["ACTION_KEYS", "GAMES", "Observation", "observe", "play"]
