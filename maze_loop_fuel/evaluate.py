"""Score fixed decisions, interventions and unassisted episodes separately."""

import json
import math
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import torch
from tokenizers import Tokenizer

from models import load_model_from_ckpt
from scripts.loop_fuel.schema import check, digest, sides
from scripts.prepare_icot_data import render_icot_target
from shared.evaluation import maze
from shared.evaluation.maze.runner import prompt
from shared.evaluation.runner import check_tokenizer
from shared.model_api import final_hidden

from . import PATH_A_SHA, TOKENIZER, TOKENIZER_SHA
from .corpus import load
from .layouts import layout_id, pack, reserved
from .observations import COMPASS, parse


def wilson(success, n):
    """95% Wilson interval on complete independent layout pairs."""
    z = 1.96
    p, scale = success / n, 1 + z * z / n
    middle = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [max(0, (middle - margin) / scale), min(1, (middle + margin) / scale)]


class Policy:
    def __init__(self, ckpt, depths, device):
        self.depths = depths
        self.device = torch.device(device)
        self.tokenizer = tok = Tokenizer.from_file(str(TOKENIZER))
        self.checksum = digest(ckpt)
        self.model, state = load_model_from_ckpt(Path(ckpt), self.device)
        check(
            self.model.ARCH == "trapdoor24" and self.model.cfg.mode == "trapdoor24",
            "requires Trapdoor24",
        )
        check(digest(TOKENIZER) == TOKENIZER_SHA, "wrong tokenizer")
        verified = check_tokenizer(self.model.cfg, state, TOKENIZER_SHA, tok)
        check(verified or self.checksum == PATH_A_SHA, "unidentified legacy tokenizer")
        self.model.eval()
        self.score = lru_cache(maxsize=2048)(self._score)
        self.letters = [tok.token_to_id(d) for d in COMPASS]
        check(
            all(
                tok.encode(d, add_special_tokens=False).ids == [i]
                for d, i in zip(COMPASS, self.letters, strict=True)
            ),
            "direction tokens",
        )

    @torch.inference_mode()
    def _score(self, text, depths):
        # Native asymmetric decoding: only the last prompt token needs the
        # Burrow. Reuse prefill KV, replacing its last position for each depth.
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        check(len(ids) + 1 <= self.model.cfg.max_seq_len, "context exceeded")
        x = torch.tensor([ids], device=self.device)
        cuda = self.device.type == "cuda"
        cache = self.model.make_cache(
            max_seq_len=len(ids),
            device=self.device,
            dtype=torch.bfloat16 if cuda else torch.float32,
        )
        result = {}
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=cuda):
            final_hidden(
                self.model, x[:, :-1], r_burrow=0, cache=cache, intra_doc_mask=False
            )
            for r in depths:
                cache.seq_len = len(ids) - 1
                h, _ = final_hidden(
                    self.model, x[:, -1:], r_burrow=r, cache=cache, intra_doc_mask=False
                )
                logits = torch.nn.functional.linear(h[0, -1], self.model.tok_emb.weight)
                check(torch.isfinite(logits).all().item(), "nonfinite logits")
                result[r] = (
                    logits[self.letters].float().tolist(),
                    int(logits.argmax()) in self.letters,
                )
        return result

    def parity(self, text):
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        x = torch.tensor([ids], device=self.device)
        for r, (scores, _) in self.score(text, self.depths).items():
            with torch.autocast(
                self.device.type,
                dtype=torch.bfloat16,
                enabled=self.device.type == "cuda",
            ):
                h, _ = final_hidden(self.model, x, r_burrow=r, intra_doc_mask=False)
                logits = torch.nn.functional.linear(h[0, -1], self.model.tok_emb.weight)
            check(
                int(logits[self.letters].argmax()) == scores.index(max(scores)),
                "cached/full choice mismatch",
            )

    def __call__(self, goal, history, choices):
        scores, _ = self.score(prompt(goal, history), (12,))[12]
        return choose(scores, choices)

    def trace(self, row):
        # A greedy completion is exactly the reference iff every next-token
        # argmax along the reference matches, including the final EOS.
        tok = self.tokenizer
        trace, answer = render_icot_target(row["trace"], row["answer"], 0)
        ids = tok.encode(row["prompt"], add_special_tokens=False).ids
        target = tok.encode(trace, add_special_tokens=False).ids + [
            tok.token_to_id(answer),
            tok.token_to_id("<|eos|>"),
        ]
        x = torch.tensor([ids + target[:-1]], device=self.device)
        with torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            h, _ = final_hidden(self.model, x, r_burrow=12, intra_doc_mask=False)
            logits = torch.nn.functional.linear(
                h[0, len(ids) - 1 :], self.model.tok_emb.weight
            )
        check(torch.isfinite(logits).all().item(), "nonfinite trace scores")
        matches = logits.argmax(-1) == torch.tensor(target, device=self.device)
        return {
            "rows": 1,
            "trace_exact": int(matches[:-2].all()),
            "answer_given_trace": int(matches[-2]),
            "complete_with_eos": int(matches.all()),
        }


def choose(scores, choices=COMPASS):
    return max(choices, key=lambda d: scores[COMPASS.index(d)])


def one_move(goal, history, choices):
    t = history[-1]
    legal = [d for d in choices if t["view"][d]]
    if len(history) > 1:
        previous = history[-2]["position"]
        forward = [d for d in legal if maze.move(t["position"], d) != previous]
        if forward:
            return forward[0]
    return legal[0]


def fresh(folder, n):
    used = reserved()[0]
    with (folder / "boards.jsonl").open() as f:
        for line in f:
            used.update(layout_id(row[0]) for row in json.loads(line)["boards"])
    result = []
    seed = 41729
    while len(result) < n:
        b = maze.generate(4 + len(result) % 3, seed, len(result) % 4)
        seed += 1
        key = layout_id(pack(b, "")[0])
        if key not in used:
            used.add(key)
            result.append(b)
    return result


def summarize(c):
    return {**c, "both_95": wilson(c["both"], c["pairs"])}


@torch.inference_mode()
def evaluate(folder, ckpt, device, depths, episodes, trace_pairs=0):
    check(
        episodes >= 0
        and trace_pairs >= 0
        and all(0 <= d <= 32 for d in depths)
        and len(set(depths)) == len(depths),
        "invalid eval settings",
    )
    start = time.monotonic()
    items = {split: load(folder, split) for split in ("val", "long", "control")}
    policy = Policy(ckpt, depths, device)
    policy.parity(items["val"][0]["a"]["prompt"])
    out = folder / "scores" / str(time.time_ns())
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "checkpoint": str(ckpt),
        "sha256": policy.checksum,
        "tokenizer": TOKENIZER_SHA,
        "manifest": digest(folder / "manifest.json"),
        "depths": depths,
        "device": device,
        "torch": torch.__version__,
        "decisions": {},
    }
    with (out / "decisions.jsonl").open("x") as file:
        for split, groups in items.items():
            stats = defaultdict(Counter)
            for item in groups:
                rows = sides(item)
                kind = rows[0]["template_id"]
                gold = [r["answer"] for r in rows]
                inputs = {"full": [r["prompt"] for r in rows]}
                if kind in ("memory", "control", "chain", "nested"):
                    goal, h = parse(inputs["full"][0])
                    k = item["depth"] if kind in ("memory", "control") else 0
                    inputs["suffix"] = [prompt(goal, h[-(k + 1) :])] * 2
                for condition, texts in inputs.items():
                    results = [policy.score(t, depths) for t in texts]
                    for depth in depths:
                        scores = [s[depth][0] for s in results]
                        picks = [choose(s) for s in scores]
                        valid = sum(s[depth][1] for s in results)
                        # This secondary diagnostic gives the two candidate directions,
                        # always in compass order. It never changes the four-way result.
                        pair_choices = [d for d in COMPASS if d in gold]
                        assisted = (
                            [choose(s, pair_choices) for s in scores]
                            if kind in ("memory", "chain", "nested")
                            else None
                        )
                        print(
                            json.dumps(
                                {
                                    "pair_id": item["pair_id"],
                                    "split": split,
                                    "kind": kind,
                                    "depth": item["depth"],
                                    "condition": condition,
                                    "r": depth,
                                    "gold": gold,
                                    "picks": picks,
                                    "scores_nesw": scores,
                                    "two": assisted,
                                    "valid_argmax": valid,
                                }
                            ),
                            file=file,
                        )
                        for label in (kind, f"{kind}_{item['depth']}"):
                            c = stats[f"{label}/{condition}/r{depth}"]
                            c.update(
                                pairs=1,
                                correct=sum(
                                    x == y for x, y in zip(picks, gold, strict=True)
                                ),
                                both=int(picks == gold),
                                changed=int(picks[0] != picks[1]),
                                valid_argmax=valid,
                            )
                            if assisted:
                                c.update(
                                    two_both=int(assisted == gold),
                                    two_correct=sum(
                                        x == y
                                        for x, y in zip(assisted, gold, strict=True)
                                    ),
                                )
            report["decisions"][split] = {
                k: summarize(v) for k, v in sorted(stats.items())
            }
            print(split, len(groups), "pairs", flush=True)
            file.flush()
    if episodes:
        boards = fresh(folder, episodes)
        report["episodes_r12"] = {}
        with (out / "episodes.jsonl").open("x") as file:
            for label, fn in (
                ("one_move", one_move),
                ("dfs", maze.explore),
                ("model", policy),
            ):
                runs = [maze.play(m, fn) for m in boards]
                for run in runs:
                    print(json.dumps({"policy": label, **run}), file=file)
                stats = maze.metrics(runs)
                # These are independent layouts, not the fixed suite's twins.
                del stats["pairs"], stats["pairs_solved"]
                stats["solve_95"] = wilson(stats["solved"], len(runs))
                report["episodes_r12"][label] = stats
    if trace_pairs:
        traces = defaultdict(Counter)
        for item in items["val"]:
            kind = item["a"]["template_id"]
            if traces[kind]["rows"] < 2 * trace_pairs:
                for row in sides(item):
                    traces[kind].update(policy.trace(row))
        report["traces_r12"] = dict(traces)
    report["seconds"] = time.monotonic() - start
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return {"scores": str(out), "seconds": report["seconds"]}
