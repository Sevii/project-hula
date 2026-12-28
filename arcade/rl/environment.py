"""A Gymnasium-style interface. Only the immutable observation goes to the policy."""

from dataclasses import dataclass
from random import Random

from ..chance import NAMES, Chance
from ..chance import State as ChanceView
from ..expedition import ISLANDS, Expedition, Scenario, State, world_count
from ..games import Observation as PuzzleView
from .adapters import LEVELS, MazeView, Round
from .islands import generate


@dataclass(frozen=True, slots=True)
class Observation:
    text: str
    actions: str
    state: State | MazeView | PuzzleView | ChanceView


class ArcadeEnv:
    """Play Expedition, a seeded maze, a chance game or a public puzzle round."""

    def __init__(
        self,
        game="expedition",
        difficulty=1,
        *,
        scenario: str | Scenario | None = None,
        brief=False,
        max_steps=None,
    ):
        self.game = game
        if game != "expedition" and game not in LEVELS and game not in NAMES:
            raise ValueError("Unknown arcade game")
        if game != "expedition" and (scenario is not None or brief):
            raise ValueError("Only Expedition supports scenario and brief")
        limit = LEVELS.get(game, 5)
        if type(difficulty) is not int or not 1 <= difficulty <= limit:
            raise ValueError(f"Expected a difficulty from 1 through {limit}")
        if (
            scenario is not None
            and not isinstance(scenario, Scenario)
            and scenario not in ISLANDS
        ):
            raise ValueError("Unknown island")
        if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
            raise ValueError("Expected a positive external step limit")
        self.difficulty = difficulty
        self.scenario = scenario
        self.brief = brief
        self.max_steps = max_steps
        self._game = None
        self._truncated = False

    def reset(self, *, seed=0, world=None):
        if type(seed) is not int:
            raise ValueError("Expected an integer reset seed")
        if self.game in NAMES:
            if world is None:
                world = Random(f"chance:{seed}").getrandbits(48)
            self._game = Chance(self.game, self.difficulty, seed, world)
            self._truncated = False
            return self.observe(), {}
        if self.game != "expedition":
            if world is not None:
                raise ValueError(
                    "Only Expedition and chance games support a hidden world"
                )
            self._game = Round(self.game, self.difficulty, seed)
            self._truncated = False
            return self.observe(), {}
        scenario = self.scenario
        if scenario is None:
            scenario = generate(self.difficulty, seed)
        count = world_count(scenario)
        if world is None:
            world = Random(f"world:{seed}").randrange(count)
        if type(world) is not int or not 0 <= world < count:
            raise ValueError("Invalid world for this island")
        self._game = Expedition(scenario, world)
        self._truncated = False
        return self.observe(), {}

    def observe(self):
        if self._game is None:
            raise RuntimeError("Call reset first")
        if isinstance(self._game, (Round, Chance)):
            return Observation(*self._game.observation())
        s = self._game.state
        return Observation(s.brief() if self.brief else s.prompt(), s.actions, s)

    def step(self, action):
        if self._game is None or self._truncated:
            raise RuntimeError("Call reset before stepping a new episode")
        if isinstance(self._game, (Round, Chance)):
            done, truncated = self._game.step(action)
            score, stop = self._game.score, self._game.stop
        else:
            s = self._game.step(action)
            done, truncated, score, stop = s.done, False, s.score, s.status
        steps = len(self._game.moves)
        self._truncated = truncated or (not done and self.max_steps == steps)
        info = {}
        if done or self._truncated:
            info = {
                "stop": "cutoff" if self._truncated and not truncated else stop,
                "steps": steps,
                "score": score,
            }
        return self.observe(), float(score), done, self._truncated, info

    def replay(self):
        """Private run data, including the world. A cutoff leaves a playable prefix."""
        if self._game is None:
            raise RuntimeError("Call reset first")
        if isinstance(self._game, (Round, Chance)):
            record = self._game.replay(self.max_steps)
        else:
            record = self._game.replay()
        if self._truncated:
            record["truncated"] = True
        return record
