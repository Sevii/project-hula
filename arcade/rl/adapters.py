"""Single-episode adapters for the fifteen public puzzle rounds and native MazeEnv."""

from dataclasses import dataclass

from ..games import GAMES, observe


@dataclass(frozen=True, slots=True)
class MazeView:
    goal: tuple[int, int]
    history: tuple[str, ...]

    def prompt(self):
        # Match the unformatted user content of MazeEval. Importing its model
        # runner here would require torch even for a plain text game.
        x, y = self.goal
        return "\n".join(
            [
                f"Reach ({x},{y}). Move one cell. N decreases y, E increases x, S increases y, W decreases x.",
                "Numbers show open cells before a wall. 0 means blocked. Avoid loops.",
                "Reply with N, E, S or W.",
                "(x,y) N E S W move",
                *self.history,
            ]
        )


def _maze_view(obs):
    lines = []
    for turn in obs["history"]:
        x, y = turn["position"]
        distances = " ".join(str(turn["view"][d]) for d in "NESW")
        suffix = " " + turn["action"] if "action" in turn else ""
        lines.append(f"({x},{y}) {distances}{suffix}")
    return MazeView(obs["goal"], tuple(lines))


class Round:
    """Maze uses its original four actions, reward and budget. Puzzles pay for wins."""

    def __init__(self, game, difficulty, seed):
        self.game, self.difficulty, self.seed = game, difficulty, seed
        self.moves = ""
        self.stop = None
        self.score = 0.0
        if game == "maze":
            from maze_loop_fuel.rl import MazeEnv

            self.maze = MazeEnv(size=difficulty + 1)
            self.state = _maze_view(self.maze.reset(seed=seed)[0])
        else:
            self.state = observe(game, difficulty - 1)

    def observation(self):
        if self.game == "maze":
            return self.state.prompt(), "" if self.stop else "NESW", self.state
        return self.state.prompt, self.state.choices, self.state

    def step(self, action):
        if self.stop:
            raise RuntimeError("Episode is over")
        if (
            not isinstance(action, str)
            or len(action) != 1
            or action not in self.observation()[1]
        ):
            raise ValueError("Unavailable action")
        if self.game == "maze":
            obs, self.score, terminated, truncated, info = self.maze.step(action)
            self.state = _maze_view(obs)
            self.stop = info.get("stop")
        else:
            self.state = observe(self.game, self.difficulty - 1, self.moves + action)
            self.stop = self.state.result or None
            terminated, truncated = bool(self.stop), False
            self.score = float(self.stop == "won")
        self.moves += action
        return terminated, truncated

    def replay(self, max_steps):
        return {
            "version": "arcade-rl-v1",
            "game": self.game,
            "difficulty": self.difficulty,
            "seed": self.seed,
            "moves": self.moves,
            "max_steps": max_steps,
            "status": self.stop or "playing",
            "score": self.score,
        }


LEVELS = {game: len(spec["rounds"]) for game, spec in GAMES.items()} | {"maze": 8}
