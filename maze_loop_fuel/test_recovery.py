"""Check demonstration families, matched consumption and live probe thresholds."""

import json
from collections import Counter
from random import Random
from types import SimpleNamespace

import pytest
import torch

from . import ROOT, TOKENIZER
from .layouts import Retry, candidate
from .observations import parse
from .recovery import first_open, make_pair, units, visible_pair
from .rl import readiness
from .rl.policy import Policy
from .rl.readiness import ProbePolicy, summarize_groups
from .rl.test_training import small_model
from .rl.train import tokenizer
from .rollout import recovery_batches


def test_matched_recovery_arms_and_pair_boundaries():
    base = list(range(16000))
    pairs = list(range(20000, 32000))
    new = list(range(40000, 43000))
    control = list(recovery_batches(base, pairs, new, "control"))
    targeted = list(recovery_batches(base, pairs, new, "targeted"))
    assert len(control) == len(targeted) == 300
    for i, ((a, ai), (b, bi)) in enumerate(zip(control, targeted, strict=True)):
        assert len(a) == len(b) == 20
        assert a[:10] == b[:10] and ai[:10] == bi
        assert b[10:] == new[i * 10 : i * 10 + 10]
        if i % 2:
            assert all(
                x % 2 == 0 and y == x + 1 for x, y in zip(a[::2], a[1::2], strict=True)
            )
    assert len({x for a, _ in targeted for x in a}) == 6000
    with pytest.raises(ValueError):
        list(recovery_batches(base, pairs, new[:-1], "targeted"))


@pytest.mark.parametrize(
    ("kind", "depth"),
    [("visible", 1), ("memory", 6), ("memory", 8), ("control", 8), ("memory", 12)],
)
def test_goal_and_memory_twins(kind, depth):
    rng = Random(1042)
    for _ in range(1000):
        try:
            pair = (
                visible_pair(rng) if kind == "visible" else candidate(rng, kind, depth)
            )
        except Retry:
            continue
        a, b = make_pair(pair, kind, depth, "train")
        assert (a["answer"] == b["answer"]) == (kind == "control")
        x, y = parse(a["prompt"]), parse(b["prompt"])
        if kind == "visible":
            assert x[1] == y[1] and len(x[1]) >= 5 and x[0] != y[0]
            assert first_open(a["prompt"]) in (a["answer"], b["answer"])
        else:
            assert x[0] == y[0] and x[1][-depth - 1 :] == y[1][-depth - 1 :]
        return
    pytest.fail("could not sample a family")


def test_release_layouts_and_label_balance():
    root = ROOT / "data/loop_fuel/maze_recovery_v1"
    if not (root / "manifest.json").is_file():
        pytest.skip("recovery release absent")
    seen = set()
    for split in ("train", "dev", "transfer"):
        groups = [json.loads(s) for s in (root / f"{split}.jsonl").open()]
        for g in groups:
            assert seen.isdisjoint(g["layouts"])
            seen.update(g["layouts"])
        if split == "train":
            assert len(units(groups)) == 3000
            for kind in ("visible", "hard_remaining_branch", "hard_exhausted_fork"):
                labels = Counter(
                    r["answer"] for g in groups if g["kind"] == kind for r in g["rows"]
                )
                assert labels == dict.fromkeys("NESW", 125)
        if split == "transfer":
            assert {g["delay"] for g in groups} == {10, 12}


def test_probe_needs_real_terminal_success_on_distinct_starts():
    def sample(reward, solved=0):
        return {
            "reward": reward,
            "episodes": 1,
            "solved": solved,
            "stops": {"goal" if solved else "loop": 1},
        }

    groups = [[sample(0)] * 4 for _ in range(64)]
    for group in groups[:16]:
        group[0] = sample(0.1)
    assert not summarize_groups(groups)["eligible"]
    for group in groups[:7]:
        group[0] = sample(1, 1)
    assert not summarize_groups(groups)["eligible"]
    groups[7][0] = sample(1, 1)
    assert summarize_groups(groups)["eligible"]
    groups[15] = [sample(1, 1)] * 4
    assert not summarize_groups(groups)["eligible"]


@torch.inference_mode()
def test_probe_shared_prefix_matches_full_logits():
    if not TOKENIZER.is_file():
        pytest.skip("tokenizer absent")
    with torch.random.fork_rng(devices=[]):
        engine = ProbePolicy(small_model(), tokenizer())
        texts = [[1, 2, 3], [1, 2, 3], [1, 4, 6]]
        options = [[1, 2, 3, 4]] * 3
        torch.testing.assert_close(
            engine.choice_logits(texts, options),
            Policy.choice_logits(engine, texts, options),
            atol=1e-5,
            rtol=1e-5,
        )


def test_saved_probe_requires_recomputed_scores(tmp_path, monkeypatch):
    from shared.evaluation.maze import generate

    from .rl.environment import MazeEnv, Start, summarize

    start = Start(generate(4, 232, 0))
    batch = [start]
    env = MazeEnv(start)
    env.reset()
    while not env.stop:
        env.step("E")
    outcomes = [env.result()]
    report = dict(**summarize(outcomes), outcomes=outcomes)
    reports = [report] * 4
    key = readiness.batch_id(batch)
    line = {
        "tier": "4",
        "batch_id": key,
        "starts": [readiness.pack(start.board, "")],
        "seed": readiness.SEED,
        "candidates": reports,
    }
    monkeypatch.setattr(readiness, "GROUPS", 1)
    roster = SimpleNamespace(holdouts=SimpleNamespace(metadata=dict))
    monkeypatch.setattr(readiness, "Roster", lambda *args: roster)
    monkeypatch.setattr(readiness, "probe_starts", lambda *_: {"4": [batch]})
    summary = {
        "version": "maze_probe_v1",
        "sha256": "parent",
        "pools": readiness.POOLS,
        "holdouts": {},
        "inference": {"cycles": 9},
        "seed": readiness.SEED,
        "samples": 4,
        "temperature": 1,
        "updates": 0,
        "tiers": {
            "4": dict(
                **summarize_groups([reports]), schedule=readiness.fingerprint([key])
            )
        },
        "all_eligible": False,
    }
    args = SimpleNamespace(
        out=tmp_path, pilot=None, root=None, reuse=None, parent_sha256="parent"
    )

    def save():
        path = tmp_path / "groups.jsonl"
        path.write_text(json.dumps(line) + "\n")
        summary["groups_sha256"] = readiness.digest(path)
        (tmp_path / "summary.json").write_text(json.dumps(summary))

    save()
    assert readiness.verify(args)["4"]["episodes"] == 4
    report["reward"] = 42.0
    save()
    with pytest.raises(ValueError, match="candidate score"):
        readiness.verify(args)
