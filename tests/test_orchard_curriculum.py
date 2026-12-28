from collections import Counter
from dataclasses import replace

import pytest
import torch

from arcade.chance import catalog, scenario
from arcade.rl.policy import DirectPolicy
from maze_loop_fuel.rl.test_training import small_model
from maze_loop_fuel.rl.train import tokenizer
from scripts.loop_fuel.schema import TOKENIZER
from scripts.orchard_curriculum import CATALOG, action_loss, blocked, make
from scripts.score_orchard_curriculum import grade


@pytest.fixture(scope="module")
def groups():
    if not CATALOG.is_file():
        pytest.skip("pinned chance catalog unavailable")
    return make()[0]


def test_catalog_and_matched_yield_edits(groups):
    used = blocked()
    for split, families in groups.items():
        counts = Counter()
        for g in families:
            a, b = (scenario("orchard", 2, seed) for seed in g["scenario_seeds"])
            assert a.safe != b.safe and replace(a, safe=b.safe) == b
            for s in (a, b):
                assert catalog.family(s) not in used
                used.add(catalog.family(s))
            x, y = g["sides"]
            assert x[0]["label"] != y[0]["label"]
            for rows in (x, y):
                assert [r["branch"] for r in rows] == [
                    "open",
                    "familiar",
                    "hit",
                    "miss",
                ]
                counts.update(r["label"] for r in rows)
        assert counts["F"] == counts["U"] == (800 if split == "train" else 400)


def test_exact_return_and_constant_controls(groups):
    dev = groups["dev"]
    oracle = {r["text"]: r["label"] for g in dev for rows in g["sides"] for r in rows}
    result = grade(dev, oracle)
    assert result["means"]["regret"] == 0
    assert result["counts"]["opening_both"] == len(dev)
    assert result["counts"]["switch_both"] == 125
    assert result["counts"]["stay_both"] == 75
    for key in "FU":
        fixed = grade(dev, dict.fromkeys(oracle, key))
        assert fixed["counts"]["correct"] == 400
        assert fixed["counts"]["opening_both"] == 0
        assert fixed["counts"]["switch_both"] == 0
        assert fixed["means"]["regret"] > 0


@pytest.mark.skipif(not TOKENIZER.exists(), reason="requires Hula tokenizer")
def test_only_public_action_logits_contribute_to_loss(groups):
    rows = groups["train"][0]["sides"][0]
    with torch.random.fork_rng(devices=[]):
        policy = DirectPolicy(small_model(), tokenizer())
        loss = action_loss(policy, rows)
        loss.backward()
        grad = policy.model.tok_emb.weight.grad
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
        with torch.no_grad():
            extra = [dict(r, private="ignored") for r in rows]
            torch.testing.assert_close(action_loss(policy, extra), loss)
        with pytest.raises(ValueError, match="invalid orchard batch"):
            action_loss(policy, [dict(rows[0], actions="F")])
