"""Batched Hula actions on live arcade episodes, with exact replay support."""

from collections import defaultdict
from dataclasses import dataclass, field
from math import isfinite

import torch

from maze_loop_fuel.rl.policy import Decision, Policy
from shared.posttrain.format import render_prefix

from .. import ACTION_KEYS
from ..chance import NAMES
from .environment import ArcadeEnv


@dataclass
class Trajectory:
    decisions: list[Decision] = field(default_factory=list)
    entropy: list[float] = field(default_factory=list)
    record: dict = field(default_factory=dict)


class DirectPolicy(Policy):
    """Reuse Hula's restricted vocabulary head and differentiable rescorer."""

    def __init__(self, model, tokenizer, *, microbatch=4, temperature=1.0, brief=False):
        if microbatch < 1 or not isfinite(temperature) or temperature <= 0:
            raise ValueError("Invalid microbatch or temperature")
        super().__init__(
            model, tokenizer, microbatch=microbatch, temperature=temperature
        )
        self.brief = brief
        for key in ACTION_KEYS:
            ids = self.encode(key)
            if len(ids) != 1 or tokenizer.decode(ids) != key:
                raise ValueError(f"Expected one token for {key}")
            self.tokens[key] = ids[0]

    def _prompt(self, text):
        prompt = render_prefix([{"role": "user", "content": text}])
        ids = self.encode(prompt)
        if len(ids) + 1 > self.context or self.tok.decode(ids) != prompt:
            raise ValueError("Prompt round-trip or context check failed")
        return ids

    @torch.no_grad()
    def act(self, text, actions):
        """Greedy choice from a public prompt, for any arcade adapter."""
        if not actions:
            raise ValueError("No action available")
        if len(actions) == 1:
            return actions
        prompt = self._prompt(text)
        choices = [self.tokens[a] for a in actions]
        scores = self.choice_logits([prompt], [choices])[0]
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite action score")
        return actions[int(scores.argmax())]

    def greedy(self, state):
        """Public-state callback for Expedition and the chance games."""
        render = getattr(state, "brief", state.prompt) if self.brief else state.prompt
        return self.act(render(), state.actions)

    def _sample(self, observations, trajectories, rng):
        # Identical public observations share logits within this step. Their
        # categorical draws are independent, including at the initial state.
        groups = defaultdict(dict)
        for index, obs in observations.items():
            groups[len(obs.actions)].setdefault((obs.text, obs.actions), []).append(
                index
            )
        chosen = {}
        for width, rows in groups.items():
            requests = list(rows)
            for start in range(0, len(requests), self.microbatch):
                chunk = requests[start : start + self.microbatch]
                prompts = [self._prompt(text) for text, _ in chunk]
                choices = [[self.tokens[c] for c in actions] for _, actions in chunk]
                if width == 1:
                    logp = torch.zeros((len(chunk), 1))
                else:
                    logits = self.choice_logits(prompts, choices)
                    if not torch.isfinite(logits).all():
                        raise ValueError("Nonfinite action score")
                    logp = (logits / self.temperature).log_softmax(-1).cpu()
                for i, request in enumerate(chunk):
                    options = request[1]
                    slots = rows[request]
                    lp = logp[i]
                    probs = lp.exp()
                    entropy = -(probs * lp).sum().item()
                    draws = torch.multinomial(
                        probs, len(slots), replacement=True, generator=rng
                    ).tolist()
                    for index, j in zip(slots, draws, strict=True):
                        chosen[index] = options[j]
                        trajectories[index].decisions.append(
                            Decision(
                                prompts[i], [choices[i][j]], lp[j].item(), choices[i]
                            )
                        )
                        trajectories[index].entropy.append(entropy)
        return chosen

    def group(self, island, world, samples, *, seed):
        return self._episodes(
            0, world, samples, seed, scenario=island, brief=self.brief
        )

    def chance_group(self, game, difficulty, scenario_seed, world, samples, *, seed):
        """Independent policy draws on one scenario with shared hidden outcomes."""
        if game not in NAMES:
            raise ValueError("Expected a chance game")
        return self._episodes(
            scenario_seed, world, samples, seed, game=game, difficulty=difficulty
        )

    @torch.no_grad()
    def _episodes(self, scenario_seed, world, samples, seed, **settings):
        if samples < 2:
            raise ValueError("Expected two or more samples")
        rng = torch.Generator().manual_seed(seed)
        envs = [ArcadeEnv(**settings) for _ in range(samples)]
        trajectories = [Trajectory() for _ in envs]
        live = {
            i: env.reset(seed=scenario_seed, world=world)[0]
            for i, env in enumerate(envs)
        }
        while live:
            for index, action in self._sample(live, trajectories, rng).items():
                obs, _, done, cutoff, _ = envs[index].step(action)
                if cutoff:
                    raise RuntimeError("Incomplete rollout group")
                if done:
                    trajectories[index].record = envs[index].replay()
                    del live[index]
                else:
                    live[index] = obs
        return trajectories
