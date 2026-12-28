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
from shared.model_api import MANTIS_ARCHES, RAPTOR_ARCHES, final_hidden

from . import PATH_A_SHA, TOKENIZER, TOKENIZER_SHA
from .corpus import load
from .layouts import layout_id, pack, reserved
from .observations import COMPASS, parse

CAUSAL_INTERVENTIONS = (
    ("baseline", {"gear": "compare", "collapse_lanes": False, "freeze_burrow1_routing": False}),
    ("skip_gear_b", {"gear": "skip", "collapse_lanes": False, "freeze_burrow1_routing": False}),
    ("flip_diff", {"gear": "flip_diff", "collapse_lanes": False, "freeze_burrow1_routing": False}),
    ("zero_diff", {"gear": "zero_diff", "collapse_lanes": False, "freeze_burrow1_routing": False}),
    ("uniform_peers", {"gear": "uniform", "collapse_lanes": False, "freeze_burrow1_routing": False}),
    ("collapse_lanes", {"gear": "compare", "collapse_lanes": True, "freeze_burrow1_routing": False}),
    ("freeze_burrow1_routing", {"gear": "compare", "collapse_lanes": False, "freeze_burrow1_routing": True}),
)


def _interventions(model):
    arch = getattr(model, "ARCH", None)
    if arch not in RAPTOR_ARCHES:
        yield from CAUSAL_INTERVENTIONS
        return

    from models.mantis_raptor import RaptorRouting

    # The baseline populates this prompt's trace before the fixed-route flip runs.
    trace = []
    yield "baseline", {"compare_options": RaptorRouting(capture=trace)}
    yield from CAUSAL_INTERVENTIONS[1:]
    yield "disable_routed_b", {"compare_options": RaptorRouting(disable_routed=True)}
    yield "freeze_first_b", {"compare_options": RaptorRouting(freeze_first=True)}
    yield "flip_diff_fixed_b", {"gear": "flip_diff", "compare_options": RaptorRouting(replay=tuple(trace))}
    if arch == "mantis_raptor_split":
        from models.mantis_raptor_split import SplitRouting

        yield "tie_writes", {"compare_options": SplitRouting(tie_writes=True)}
        yield (
            "disable_expert_offsets",
            {"compare_options": SplitRouting(disable_expert_offsets=True)},
        )
    if arch == "mantis_raptor_memory":
        from models.mantis_raptor_memory import MemoryIntervention

        yield (
            "close_memory_gates",
            {"memory_intervention": MemoryIntervention(close_gates=True)},
        )


def wilson(success, n):
    """95% Wilson interval on complete independent layout pairs."""
    if n <= 0:
        return [0.0, 0.0]
    z = 1.96
    p, scale = success / n, 1 + z * z / n
    middle = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [max(0, (middle - margin) / scale), min(1, (middle + margin) / scale)]


class Policy:
    _decode_token = None

    def __init__(self, ckpt, depths=None, device="cpu", *, kernels="torch", eval_depth=None):
        self.device = torch.device(device)
        self.kernels = kernels
        self.tokenizer = tok = Tokenizer.from_file(str(TOKENIZER))
        self.checksum = digest(ckpt)
        self.model, state = load_model_from_ckpt(
            Path(ckpt), self.device, kernel_backend=kernels
        )
        arch = getattr(self.model, "ARCH", "")
        self.arch = arch
        self.is_mantis = arch in MANTIS_ARCHES
        self.prefix_cycles = getattr(self.model, "prefix_cycles", 0)
        self._decode_token = (
            [tok.decode([i], skip_special_tokens=False) for i in range(tok.get_vocab_size())].__getitem__
            if arch == "mantis_raptor_memory"
            else None
        )
        check(
            (arch == "trapdoor24" and self.model.cfg.mode == "trapdoor24")
            or (arch in MANTIS_ARCHES and arch != "mantis_turbo")
            or (
                arch == "mantis_turbo"
                and self.model.cfg.mode in ("mantis_turbo", "mantis_turbo_context_only")
            ),
            f"requires Trapdoor24 or Mantis, got {arch!r}/{self.model.cfg.mode!r}",
        )
        check(digest(TOKENIZER) == TOKENIZER_SHA, "wrong tokenizer")
        verified = check_tokenizer(self.model.cfg, state, TOKENIZER_SHA, tok)
        check(verified or self.checksum == PATH_A_SHA, "unidentified legacy tokenizer")
        self.model.eval()
        if depths is None:
            depths = (0, 3, 6, 9, 12, 15) if self.is_mantis else (0, 4, 8, 12, 16)
        self.depths = tuple(depths)
        self.eval_depth = (
            int(eval_depth)
            if eval_depth is not None
            else (9 if self.is_mantis else 12)
        )
        self.score = lru_cache(maxsize=2048)(self._score)
        self.letters = [tok.token_to_id(d) for d in COMPASS]
        check(
            all(
                tok.encode(d, add_special_tokens=False).ids == [i]
                for d, i in zip(COMPASS, self.letters, strict=True)
            ),
            "direction tokens",
        )

    def _prefill_cache(self, x, **kwargs):
        cuda = self.device.type == "cuda"
        cache_kw = (
            {"decode_token": self._decode_token}
            if self._decode_token is not None
            else {}
        )
        cache = self.model.make_cache(
            max_seq_len=x.shape[1],
            device=self.device,
            dtype=torch.bfloat16 if cuda else torch.float32,
            **cache_kw,
        )
        if x.shape[1] > 1:
            if self.is_mantis:
                self.model.forward_hidden(
                    x[:, :-1],
                    cycles=self.prefix_cycles,
                    **kwargs,
                    cache=cache,
                    prefix_only=True,
                    intra_doc_mask=False,
                )
            else:
                final_hidden(
                    self.model, x[:, :-1], r_burrow=0, cache=cache, intra_doc_mask=False
                )
        return cache

    @torch.inference_mode()
    def _score(self, text, depths):
        # Reuse the committed prefix at all depths that populate every bank.
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        check(len(ids) + 1 <= self.model.cfg.max_seq_len, "context exceeded")
        x = torch.tensor([ids], device=self.device)
        cuda = self.device.type == "cuda"
        result = {}
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=cuda):
            prefix = self._prefill_cache(x) if any(r >= self.prefix_cycles for r in depths) else None
            snap = prefix.snapshot() if prefix is not None and hasattr(prefix, "snapshot") else None
            for r in depths:
                cache = prefix if r >= self.prefix_cycles else None
                if cache is not None:
                    if snap is not None:
                        cache.restore(snap)
                    else:
                        cache.seq_len = len(ids) - 1
                depth_kw = {"cycles": r} if self.is_mantis else {"r_burrow": r}
                mem_kw = (
                    {"decode_token": self._decode_token}
                    if cache is None and self._decode_token is not None
                    else {}
                )
                h, _ = final_hidden(
                    self.model,
                    x[:, -1:] if cache else x,
                    cache=cache,
                    intra_doc_mask=False,
                    **depth_kw,
                    **mem_kw,
                )
                logits = torch.nn.functional.linear(h[0, -1], self.model.tok_emb.weight)
                check(torch.isfinite(logits).all().item(), "nonfinite logits")
                result[r] = (
                    logits[self.letters].float().tolist(),
                    int(logits.argmax()) in self.letters,
                )
        return result

    @torch.inference_mode()
    def score_interventions(self, text, depth=None):
        """Rebuild a Hive prefix when the intervention changes its snapshots."""
        check(self.is_mantis, "Gear B causal probe requires Mantis")
        c = self.eval_depth if depth is None else int(depth)
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        check(len(ids) + 1 <= self.model.cfg.max_seq_len, "context exceeded")
        x = torch.tensor([ids], device=self.device)
        cuda = self.device.type == "cuda"
        result = {}
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=cuda):
            cache = None if self.prefix_cycles else self._prefill_cache(x)
            snap = cache.snapshot() if cache is not None and hasattr(cache, "snapshot") else None
            for name, kwargs in _interventions(self.model):
                if self.prefix_cycles and c >= self.prefix_cycles:
                    cache = self._prefill_cache(x, **kwargs)
                    snap = None
                if cache is not None:
                    if snap is not None:
                        cache.restore(snap)
                    else:
                        cache.seq_len = len(ids) - 1
                mem_kw = (
                    {"decode_token": self._decode_token}
                    if cache is None and self._decode_token is not None
                    else {}
                )
                h, _ = final_hidden(
                    self.model,
                    x[:, -1:] if cache else x,
                    cycles=c,
                    cache=cache,
                    intra_doc_mask=False,
                    **mem_kw,
                    **kwargs,
                )
                logits = torch.nn.functional.linear(h[0, -1], self.model.tok_emb.weight)
                check(torch.isfinite(logits).all().item(), "nonfinite intervention logits")
                result[name] = (
                    logits[self.letters].float().tolist(),
                    int(logits.argmax()) in self.letters,
                )
        return result

    def parity(self, text):
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        x = torch.tensor([ids], device=self.device)
        mem_kw = {"decode_token": self._decode_token} if self._decode_token is not None else {}
        for r, (scores, _) in self.score(text, self.depths).items():
            depth_kw = {"cycles": r} if self.is_mantis else {"r_burrow": r}
            with torch.autocast(
                self.device.type,
                dtype=torch.bfloat16,
                enabled=self.device.type == "cuda",
            ):
                h, _ = final_hidden(self.model, x, intra_doc_mask=False, **depth_kw, **mem_kw)
                logits = torch.nn.functional.linear(h[0, -1], self.model.tok_emb.weight)
            check(
                int(logits[self.letters].argmax()) == scores.index(max(scores)),
                "cached/full choice mismatch",
            )

    def __call__(self, goal, history, choices):
        d = self.eval_depth
        scores, _ = self.score(prompt(goal, history), (d,))[d]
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
        depth_kw = (
            {"cycles": self.eval_depth}
            if self.is_mantis
            else {"r_burrow": self.eval_depth}
        )
        mem_kw = {"decode_token": self._decode_token} if self._decode_token is not None else {}
        with torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            h, _ = final_hidden(self.model, x, intra_doc_mask=False, **depth_kw, **mem_kw)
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


def _run_causal_probe(policy, items, out, log_mode):
    probe_report = {"depth": policy.eval_depth, "splits": {}}
    with (out / "causal_probe.jsonl").open(log_mode) as file:
        for split in ("val", "long"):
            groups = items[split]
            stats = defaultdict(Counter)
            for item in groups:
                rows = sides(item)
                kind = rows[0]["template_id"]
                gold = [r["answer"] for r in rows]
                pair_choices = [d for d in COMPASS if d in gold]
                res_sides = [
                    policy.score_interventions(r["prompt"], policy.eval_depth)
                    for r in rows
                ]
                base_scores = [s["baseline"][0] for s in res_sides]
                base_both = int([choose(s) for s in base_scores] == gold)
                for name in res_sides[0]:
                    scores = [s[name][0] for s in res_sides]
                    picks = [choose(s) for s in scores]
                    valid = sum(s[name][1] for s in res_sides)
                    both = int(picks == gold)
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
                                "intervention": name,
                                "r": policy.eval_depth,
                                "gold": gold,
                                "picks": picks,
                                "scores_nesw": scores,
                                "two": assisted,
                                "valid_argmax": valid,
                            }
                        ),
                        file=file,
                    )
                    for label in ("all", kind, f"{kind}_{item['depth']}"):
                        c = stats[f"{name}/{label}"]
                        c.update(
                            pairs=1,
                            correct=sum(
                                x == y for x, y in zip(picks, gold, strict=True)
                            ),
                            both=both,
                            changed=int(picks[0] != picks[1]),
                            valid_argmax=valid,
                            delta_both=both - base_both,
                            wins_vs_base=int(both > base_both),
                            losses_vs_base=int(both < base_both),
                        )
                        if assisted:
                            c.update(
                                two_both=int(assisted == gold),
                                two_correct=sum(
                                    x == y for x, y in zip(assisted, gold, strict=True)
                                ),
                            )
            probe_report["splits"][split] = {
                k: summarize(v) for k, v in sorted(stats.items())
            }
            print("causal_probe", split, len(groups), "pairs", flush=True)
            file.flush()
    return probe_report


@torch.inference_mode()
def evaluate(
    folder,
    ckpt,
    device,
    depths=None,
    episodes=36,
    trace_pairs=10,
    *,
    kernels="torch",
    eval_depth=None,
    out_dir=None,
    causal_probe=False,
):
    start = time.monotonic()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(torch.device("cuda"))
    items = {split: load(folder, split) for split in ("val", "long", "control")}
    policy = Policy(ckpt, depths, device, kernels=kernels, eval_depth=eval_depth)
    depths = policy.depths
    check(
        episodes >= 0
        and trace_pairs >= 0
        and all(0 <= d <= 32 for d in depths)
        and len(set(depths)) == len(depths),
        "invalid eval settings",
    )
    policy.parity(items["val"][0]["a"]["prompt"])
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        log_mode = "w"
    else:
        out = folder / "scores" / str(time.time_ns())
        out.mkdir(parents=True, exist_ok=False)
        log_mode = "x"
    report = {
        "checkpoint": str(ckpt),
        "arch": policy.model.ARCH,
        "kernels": kernels,
        "sha256": policy.checksum,
        "tokenizer": TOKENIZER_SHA,
        "manifest": digest(folder / "manifest.json"),
        "depths": list(depths),
        "eval_depth": policy.eval_depth,
        "device": device,
        "torch": torch.__version__,
        "decisions": {},
    }
    with (out / "decisions.jsonl").open(log_mode) as file:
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
    if causal_probe and policy.is_mantis:
        report["causal_probe"] = _run_causal_probe(policy, items, out, log_mode)
    if episodes:
        boards = fresh(folder, episodes)
        ep_key = f"episodes_r{policy.eval_depth}"
        report[ep_key] = {}
        with (out / "episodes.jsonl").open(log_mode) as file:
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
                report[ep_key][label] = stats
    if trace_pairs:
        traces = defaultdict(Counter)
        for item in items["val"]:
            kind = item["a"]["template_id"]
            if traces[kind]["rows"] < 2 * trace_pairs:
                for row in sides(item):
                    traces[kind].update(policy.trace(row))
        report[f"traces_r{policy.eval_depth}"] = dict(traces)
    if device == "cuda" and torch.cuda.is_available():
        report["peak_vram_bytes"] = int(torch.cuda.max_memory_allocated(torch.device("cuda")))
    report["seconds"] = time.monotonic() - start
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return {"scores": str(out), "report": str(out / "report.json"), "seconds": report["seconds"]}
