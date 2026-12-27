"""Sample native Hula actions or programs and replay exactly the sampled decisions."""

from dataclasses import dataclass, field

import torch
from torch.nn import functional as F

from scripts.loop_fuel.schema import check
from shared.evaluation.maze.runner import prompt
from shared.model_api import evaluation_kwargs, final_hidden
from shared.posttrain.rloo import (
    RLOOPrompt,
    _sample_next_token,
    _score_rollout_batch,
    sample_group_batched,
)

from ..lua_policy.generate import PREFIX
from ..observations import COMPASS
from .environment import MazeEnv, summarize
from .lua import evaluate_programs


@dataclass
class Decision:
    prompt_ids: list[int]
    gen_ids: list[int]
    logp: float
    choices: list[int] | None = None


@dataclass
class Rollout:
    decisions: list[Decision] = field(default_factory=list)
    outcomes: list[dict] = field(default_factory=list)
    source: str | None = None
    eos: bool | None = None

    def report(self):
        return dict(
            **summarize(self.outcomes),
            outcomes=self.outcomes,
            program=self.source,
            eos=self.eos,
            sampled_tokens=sum(len(d.gen_ids) for d in self.decisions),
        )


# Optional warm start. Only five sampled slots enter the gradient. The fourth
# direction is forced. The separate "lua" arm generates the entire function body.
GUIDED_BODY = """
  local p, fallback, found = h[#h], nil, false
  for d in order:gmatch(".") do
    if p[d] > 0 then
      local dx = (d=="E" and 1) or (d=="W" and -1) or 0
      local dy = (d=="S" and 1) or (d=="N" and -1) or 0
      if visible then
        for k=1,p[d] do
          if p.x+k*dx==gx and p.y+k*dy==gy then return d end
        end
      end
      local seen = false
      for _,r in ipairs(h) do
        if p.x+dx==r.x and p.y+dy==r.y then seen=true end
      end
      if not fallback or (fresh and not seen and not found) then
        fallback = d
        found = not seen
      end
    end
  end
  return fallback
end"""


class Policy:
    def __init__(
        self, model, tokenizer, *, microbatch=2, temperature=1.0, max_tokens=640
    ):
        self.model = model.eval()
        self.tok = tokenizer
        self.device = model.tok_emb.weight.device
        self.bf16 = self.device.type == "cuda"
        self.kw = evaluation_kwargs(model)
        self.microbatch = microbatch
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.context = model.cfg.max_seq_len
        self.pad = tokenizer.token_to_id("<|pad|>")
        self.eos = tokenizer.token_to_id("<|eos|>")
        self.tokens = {}
        for word in (*COMPASS, "true", "false"):
            ids = self.encode(word)
            check(
                len(ids) == 1 and tokenizer.decode(ids) == word,
                "Invalid action tokenizer",
            )
            self.tokens[word] = ids[0]

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def choice_logits(self, prompts, choices):
        lengths = [len(p) for p in prompts]
        check(max(lengths) <= self.context, "Context overflow")
        ids = torch.tensor(
            [p + [self.pad] * (max(lengths) - len(p)) for p in prompts],
            device=self.device,
        )
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
            h, _ = final_hidden(self.model, ids, **self.kw)
        last = h[
            torch.arange(len(prompts), device=self.device),
            torch.tensor(lengths, device=self.device) - 1,
        ].float()
        head = F.embedding(
            torch.tensor(choices, device=self.device), self.model.tok_emb.weight
        )
        return (head.float() * last[:, None, :]).sum(-1)

    def choose(self, requests, greedy):
        # requests contain different histories but a common action-space width.
        answers = []
        for i in range(0, len(requests), self.microbatch):
            chunk = requests[i : i + self.microbatch]
            prompts = [p for p, _, _ in chunk]
            choices = [[self.tokens[w] for w in opts] for _, opts, _ in chunk]
            logits = self.choice_logits(prompts, choices)
            check(torch.isfinite(logits).all().item(), "Nonfinite policy logits")
            picks, lp = _sample_next_token(
                logits, temperature=0 if greedy else self.temperature, top_p=1.0
            )
            for (p, options, r), ids, j, val in zip(
                chunk, choices, picks.tolist(), lp.tolist(), strict=True
            ):
                if not greedy:
                    r.decisions.append(Decision(p, [ids[j]], val, ids))
                answers.append(options[j])
        return answers

    def navigate(self, starts, rolls, greedy):
        # Batch independent live episodes. Preserve the original board order even
        # when one twin terminates much earlier than the other.
        active = []
        for roll in rolls:
            roll.outcomes = [None] * len(starts)
            for i, start in enumerate(starts):
                env = MazeEnv(start)
                obs, _ = env.reset()
                active.append((env, obs, roll, i))
        while active:
            requests, pending = [], []
            for env, obs, roll, i in active:
                ids = self.encode(prompt(obs["goal"], obs["history"]))
                if len(ids) > self.context:
                    roll.outcomes[i] = env.result("context")
                    continue
                requests.append((ids, COMPASS, roll))
                pending.append((env, roll, i))
            active = []
            for (env, roll, i), action in zip(
                pending, self.choose(requests, greedy), strict=True
            ):
                obs, _, done, truncated, info = env.step(action)
                if done or truncated:
                    roll.outcomes[i] = info
                else:
                    active.append((env, obs, roll, i))

    def guided(self, rolls, greedy):
        programs = [PREFIX for _ in rolls]
        orders = ["" for _ in rolls]
        for slot, fragment in enumerate(
            ("  local visible = ", "\n  local fresh = ", '\n  local order = "', "", "")
        ):
            programs = [p + fragment for p in programs]
            boolean = slot < 2
            options = [
                ("true", "false")
                if boolean
                else tuple(d for d in COMPASS if d not in order)
                for order in orders
            ]
            picks = self.choose(
                [
                    (self.encode(p), opts, r)
                    for p, opts, r in zip(programs, options, rolls, strict=True)
                ],
                greedy,
            )
            programs = [p + d for p, d in zip(programs, picks, strict=True)]
            if not boolean:
                orders = [o + d for o, d in zip(orders, picks, strict=True)]
        for r, p, order in zip(rolls, programs, orders, strict=True):
            last = next(d for d in COMPASS if d not in order)
            r.source = p + last + '"' + GUIDED_BODY

    def generate(self, rolls, greedy):
        ids = self.encode(PREFIX)
        check(
            len(ids) + self.max_tokens <= self.context, "Lua generation exceeds context"
        )
        request = RLOOPrompt("maze", "lua_code", "decide", ids, self.max_tokens, {})
        samples = sample_group_batched(
            self.model,
            self.tok,
            request,
            group_size=len(rolls),
            temperature=0.0 if greedy else self.temperature,
            top_p=1.0,
            eos_id=self.eos,
            device=self.device,
            use_bf16=self.bf16,
        )
        for r, (tokens, hit, text, lp) in zip(rolls, samples, strict=True):
            r.source, r.eos = PREFIX + text, hit
            if not greedy:
                r.decisions.append(Decision(ids, tokens, lp))

    @torch.no_grad()
    def rollout(self, mode, starts, count, *, greedy=False, workers=2):
        rolls = [Rollout() for _ in range(count)]
        if mode == "direct":
            self.navigate(starts, rolls, greedy)
        else:
            if mode == "guided":
                self.guided(rolls, greedy)
            elif mode == "lua":
                self.generate(rolls, greedy)
            else:
                raise ValueError(mode)
            outcomes = evaluate_programs([r.source for r in rolls], starts, workers)
            for r, results in zip(rolls, outcomes, strict=True):
                r.outcomes = results
        return rolls

    def rescore(self, decisions):
        """Differentiable summed log probability with the sampling support and temperature."""
        if decisions[0].choices is None:
            lp, _ = _score_rollout_batch(
                self.model,
                decisions,
                pad_id=self.pad,
                device=self.device,
                use_bf16=self.bf16,
                fwd_kwargs=self.kw,
                temperature=self.temperature,
            )
            return lp.sum(-1)
        logits = self.choice_logits(
            [d.prompt_ids for d in decisions], [d.choices for d in decisions]
        )
        labels = torch.tensor(
            [d.choices.index(d.gen_ids[0]) for d in decisions], device=self.device
        )
        return (
            F.log_softmax(logits / self.temperature, dim=-1)
            .gather(1, labels[:, None])
            .squeeze(1)
        )
