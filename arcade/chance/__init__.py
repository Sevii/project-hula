"""Six seeded one-letter games. Only State crosses the policy boundary."""

from .core import State, World, action_values, optimal, outcomes, value
from .levels import NAMES, SKILLS, scenario


class Chance:
    def __init__(self, game, difficulty=1, seed=0, world=0):
        if type(world) is not int or world < 0:
            raise ValueError("World must be a nonnegative integer")
        self.game, self.difficulty, self.seed = game, difficulty, seed
        self._world = World(world)
        self.start = self.state = scenario(game, difficulty, seed)
        self.moves = ""

    def observation(self):
        return self.state.prompt(), self.state.actions, self.state

    @property
    def score(self):
        return self.state.score

    @property
    def stop(self):
        return "finished" if self.state.done else "playing"

    def step(self, action):
        options = outcomes(self.state, action)
        i = self.state.resolve(action, self._world, options)
        probability, self.state = options[i]
        if probability <= 0:
            raise RuntimeError("Sampled an impossible transition")
        self.moves += action
        return self.state.done, False

    def replay(self, max_steps=None):
        return {
            "version": "arcade-chance-v1",
            "game": self.game,
            "difficulty": self.difficulty,
            "seed": self.seed,
            "world": self._world.seed,
            "moves": self.moves,
            "max_steps": max_steps,
            "status": self.stop,
            "score": self.score,
        }


__all__ = [
    "NAMES",
    "SKILLS",
    "Chance",
    "State",
    "action_values",
    "optimal",
    "outcomes",
    "scenario",
    "value",
]
