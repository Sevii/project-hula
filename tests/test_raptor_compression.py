import json
from pathlib import Path

import pytest
import torch

from models.mantis_raptor import MantisRaptorTransformer
from models.mantis_raptor.tests.test_model import tiny
from shared.queue.manifest import load_manifest
from shared.spectral_graft.compression import (
    Correction,
    capture_batch,
    corrected_exit,
    cycle_pools,
    reduced_rank_ridge,
    shuffled_targets,
)
from shared.spectral_graft.rules import check_disjoint, paired_effect, renamed, roster


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_closed_form_rank_and_stability():
    torch.manual_seed(17)
    x = torch.randn(256, 12)
    y = x @ torch.randn(12, 3) @ torch.randn(3, 12)
    fits = reduced_rank_ridge(x, y, 1e-6, [1, 3, 12])
    torch.testing.assert_close(fits[3](x), y, atol=1e-4, rtol=1e-4)
    assert (fits[1](x) - y).norm() > 1
    gram = x.T @ x
    w = torch.linalg.solve(gram + torch.eye(12) * (1e-6 * gram.diag().mean()), x.T @ y)
    torch.testing.assert_close(fits[12](x), x @ w, atol=1e-4, rtol=1e-4)
    with pytest.raises(ValueError):
        reduced_rank_ridge(x, y * float("nan"), 0.1, [3])


def test_shuffle_preserves_hops_and_whole_sequences():
    t = torch.arange(48).reshape(8, 3, 2)
    hops = torch.tensor([1, 2] * 4)
    a = shuffled_targets(t, hops, 154)
    assert torch.equal(a, shuffled_targets(t, hops, 154))
    assert (a != t).all()
    for hop in (1, 2):
        assert sorted(a[hops == hop].tolist()) == sorted(t[hops == hop].tolist())


@torch.inference_mode()
def test_causal_capture_and_decode():
    torch.manual_seed(1729)
    m = MantisRaptorTransformer(tiny()).eval()
    x = torch.randint(2, 64, (2, 6))
    y = torch.randint(2, 64, (2, 2))
    a, d = capture_batch(m, x, y, check=True)
    with cycle_pools(m) as pools:
        m.forward_hidden(torch.cat([x, y], dim=1), cycles=9)
    torch.testing.assert_close(a, pools[6][:, -3:], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(a + d, pools[9][:, -3:], atol=1e-5, rtol=1e-5)
    a2, d2 = capture_batch(m, x, (y + 2) % 64)
    torch.testing.assert_close(a[:, 0], a2[:, 0])
    torch.testing.assert_close(d[:, 0], d2[:, 0])
    ref = m(x, cycles=6)[0]
    deep = m(x, cycles=9)[0]
    gen = m.generate_asymmetric(x, 3, cycles_answer=6)
    keys = set(m.state_dict())
    zero = Correction(torch.zeros(32, 4), torch.randn(4, 32))
    with corrected_exit(m, zero):
        assert torch.equal(m(x, cycles=6)[0], ref)
        assert torch.equal(m.generate_asymmetric(x, 3, cycles_answer=6), gen)
    fit = Correction(torch.randn(32, 4) * 0.1, torch.randn(4, 32) * 0.1)
    with corrected_exit(m, fit):
        assert torch.equal(m(x, cycles=9)[0], deep)
        with cycle_pools(m, (6,)):
            logits = m(x, cycles=6)[0]
        assert not torch.equal(logits, ref)
        assert set(m.state_dict()) == keys
        cache = m.make_cache(batch_size=2, device="cpu", dtype=torch.float32)
        m(x[:, :-1], cycles=0, prefix_only=True, cache=cache)
        last = m(x[:, -1:], cycles=6, cache=cache)[0]
        torch.testing.assert_close(logits[:, -1:], last, atol=1e-5, rtol=1e-5)
    assert torch.equal(m(x, cycles=6)[0], ref)
    assert not hasattr(m, "cycle6_correction")


def test_rosters(tmp_path):
    p = tmp_path / "rows"
    rows = [
        {
            "hops": i % 3 + 1,
            "family_id": f"{5 * i + 2:08x}",
            "pair_id": str(i),
            "a": {"prompt": f"One {i}."},
            "b": {"prompt": f"Two {i}."},
        }
        for i in range(15)
    ]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    chosen = roster(p, "train", 8, 17)
    assert len(chosen) == 8 and chosen == roster(p, "train", 8, 17)
    check_disjoint({"train": chosen})
    with pytest.raises(ValueError):
        check_disjoint({"train": chosen, "dev": chosen[:1]})
    with pytest.raises(ValueError):
        roster(p, "dev", 5, 17)
    assert renamed("Liz is a bat. Jim is a cat. Liz is cool.") == (
        "Zemira is a bat. Orvind is a cat. Zemira is cool."
    )
    assert (
        load_manifest(Path("queues/raptor_cycle_compression_v1.yaml")).jobs[0].group
        == "gpu"
    )


def test_paired_bootstrap():
    ref = [{"pair_id": i, "hops": i % 2 + 4, "both": i < 3} for i in range(10)]
    other = [dict(r, both=r["pair_id"] >= 1) for r in ref]
    p = paired_effect(other, ref, 42)
    assert (p["gained"], p["lost"], p["delta_pp"]) == (7, 1, 60)
    assert p["ci95_pp"][0] < 60 < p["ci95_pp"][1]
    with pytest.raises(ValueError):
        paired_effect(ref, reversed(ref), 42)


def test_batched_scoring_preserves_original_order_and_stops_at_eos():
    from types import SimpleNamespace

    from tokenizers import Tokenizer, models

    from shared.spectral_graft.rules import evaluate

    tok = Tokenizer(models.WordLevel({"q": 0, "<|eos|>": 1, "True": 2, "False": 3}))

    def generate(prompt, **kwargs):
        # The first unpaired item has only EOS, followed by a spurious correct token.
        return torch.tensor(
            [[1, 2, 1] if int(row[0]) == 0 else [int(row[0]), 1, 2] for row in prompt]
        )

    model = SimpleNamespace(
        tok_emb=torch.nn.Embedding(4, 2),
        cfg=SimpleNamespace(eos_id=1),
        generate_asymmetric=generate,
    )
    rows = [
        {"hops": 2, "pair_id": n, "a": {"answer": " True"}, "b": {"answer": " False"}}
        for n in (1, 2)
    ]
    items = [(ids, [], 2) for ids in [[0, 2], [3], [2], [3, 2]]]
    summary, records = evaluate(model, tok, rows, items, 6, batch_size=2)
    assert summary["both"] == 1
    assert [r["both"] for r in records] == [False, True]
    assert records[0]["a"]["prediction"] == ""
    assert evaluate(model, tok, rows, items, 6, batch_size=1)[1] == records
