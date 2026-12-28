import json
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from shared.dashboard.research_api import ResearchAPI, compare
from shared.inspection.research.artifacts import digest, save_json, signature
from shared.inspection.research.capture import samples
from shared.inspection.sae.index import explain, load, score_rules, validate
from shared.inspection.sae.train import batches, train


@pytest.fixture
def capture(tmp_path):
    key = "a" * 24
    folder = tmp_path / "run" / "research" / "1" / key
    folder.mkdir(parents=True)
    data = np.array([[-4, 0], [0, 0], [2, 0], [3, 0], [7, 0]], dtype=np.float32)
    np.save(folder / "demo.npy", data)
    table = pa.table(
        {
            "token": [1, 2, 3, 1, 4],
            "piece": list("abcad"),
            "pos": [0, 1, 2, 0, 1],
            "sample": ["one"] * 3 + ["two"] * 2,
            "domain": ["code"] * 3 + ["prose"] * 2,
        }
    )
    pq.write_table(table, folder / "tokens.parquet")
    meta = {
        "id": key,
        "schema": 1,
        "step": 1,
        "created": 10,
        "depth": 2,
        "split": "diagnostic",
        "arch": "test",
        "mode": "test",
        "checkpoint": "x",
        "tokenizer": "y",
        "ema": False,
        "count": 5,
        "width": 2,
        "sites": {"demo": 2},
        "files": {p.name: digest(p) for p in folder.iterdir()},
    }
    save_json(folder / "manifest.json", meta)
    return folder, meta


def test_query(capture, tmp_path):
    root, m = capture
    api = ResearchAPI(tmp_path)

    def get(**kw):
        return api.get("/api/research/view", {"capture": m["id"], **kw})

    d = get(domain="code", unit="0")
    assert d["count"] == sum(d["counts"]) == 3 and sum(d["hist"]) == 5
    assert d["cells"][0] == [-4, 0, 2] and d["zero"] == 1
    assert d["mean"] == pytest.approx(-2 / 3)
    assert d["examples"]["Lowest"][0]["piece"] == "a"
    assert get(q="AD")["count"] == 2
    assert get(token="1")["count"] == 2
    assert get(q="none")["count"] == 0
    assert get(find="44")["noUnits"]
    assert get(unit=1)["zero"] == 5
    assert get(bin="23")["examples"]["Highest"][0]["value"] == 7
    assert get(sort="negative")["ranked"][0]["score"] == -4
    assert get(first=1, last=2)["count"] == 2
    for query in (
        {"site": "../demo"},
        {"unit": -1},
        {"unit": 2},
        {"bin": 24},
        {"row": 5},
    ):
        with pytest.raises(ValueError):
            get(**query)
    (root / "demo.npy").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="checksum"):
        get()


def test_sparse_alignment(capture, tmp_path):
    _, m = capture
    key = "b" * 24
    dest = tmp_path / "run" / "features" / m["id"] / key
    dest.mkdir(parents=True)
    np.save(dest / "decoder.npy", np.eye(3, 2))
    pq.write_table(
        pa.table({"row": [0, 0, 3], "unit": [0, 1, 1], "value": [2.0, 1.0, 2.0]}),
        dest / "features.parquet",
    )
    save_json(dest / "labels.json", {"1": {"label": "digit"}})
    info = {"signature": signature(m, "demo")}
    save_json(
        dest / "manifest.json",
        {
            "id": key,
            "capture": m["id"],
            "site": "demo",
            "provenance": info,
            "width": 3,
            "files": {p.name: digest(p) for p in dest.iterdir()},
        },
    )
    result = ResearchAPI(tmp_path).get(
        "/api/research/view",
        {"capture": m["id"], "sae": key, "find": "digit", "other": "0"},
    )
    assert result["unit"] == 1 and result["zero"] == 3
    assert (
        result["comparison"]["overlap"] == 0.5 and result["comparison"]["cosine"] == 0
    )
    assert result["comparison"]["correlation"] == pytest.approx(
        np.corrcoef([1, 0, 0, 2, 0], [2, 0, 0, 0, 0])[0, 1]
    )
    assert compare(np.zeros(10), np.ones(10))["correlation"] is None
    with pytest.raises(ValueError, match="checkpoint"):
        validate(info, m | {"checkpoint": "wrong"}, "demo")


def test_document_splits_and_explanations(tmp_path):
    docs = tmp_path / "docs.jsonl"
    docs.write_text(
        "".join(json.dumps({"text": str(i)}) + "\n" for i in range(300)) * 2
    )
    parts = [
        {row[2] for row in samples([docs], s, 17)}
        for s in ("train", "val", "test", "discovery")
    ]
    assert all(parts) and len(set.union(*parts)) == sum(map(len, parts)) == 300
    z = np.array([[1, 0]] * 5 + [[0, 0]] * 5)
    rules = explain(z, {"token": [8] * 5 + [7] * 5, "piece": list("aaaaabbbbb")})
    assert set(rules) == {"0"} and rules["0"]["support"] == 5
    score_rules(rules, z, {"token": [8] * 10})
    assert rules["0"]["test"]["precision"] == 0.5 and rules["0"]["test"]["recall"] == 1


def test_resume_batch_boundary():
    x = np.arange(17)
    iterator = batches(x, 6, 3)
    original = torch.cat([next(iterator) for _ in range(10)])
    assert sorted(original[:17].tolist()) == list(range(17))
    later = batches(x, 6, 3, 24)
    assert torch.equal(torch.cat([next(later) for _ in range(6)]), original[24:])


def test_sae_resume_and_local_loading(capture, tmp_path):
    pytest.importorskip("sae_lens")
    folder, m = capture
    m["split"] = "train"
    save_json(folder / "manifest.json", m)
    args = SimpleNamespace(
        capture=folder,
        site="demo",
        width=8,
        k=2,
        batch=3,
        steps=6,
        device="cpu",
        seed=17,
        lr=0.001,
        save_every=3,
        output=tmp_path / "pilot",
        resume=None,
    )
    train(args)
    a, original = load(args.output / "model", m, "demo")
    args.resume = args.output / "step-3"
    args.output = tmp_path / "resumed"
    train(args)
    b, resumed = load(args.output / "model", m, "demo")
    assert original["config"] == resumed["config"]
    x = torch.randn(11, 2)
    torch.testing.assert_close(a.encode(x), b.encode(x), rtol=0, atol=0)
