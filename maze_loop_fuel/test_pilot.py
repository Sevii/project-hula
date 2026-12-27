"""Run explicitly with python -m pytest maze_loop_fuel."""

import json
from collections import Counter
from itertools import chain

import pytest
import torch
from tokenizers import Tokenizer

from models.trapdoor24.icot import LoopFuelBatchSampler
from scripts.loop_fuel.schema import FAMILIES, digest, sides
from shared.evaluation.maze import generate, suite

from . import TOKENIZER
from .corpus import FAMILY, SPLITS, audit, build, load, tasks
from .evaluate import fresh, one_move
from .layouts import layout_id, pack, reserved, unpack
from .observations import direction, infer, parse, replay
from .schedule import Step, direct
from .train import batch, logical_batches


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    path = tmp_path_factory.mktemp("maze") / "fixture"
    build(path, smoke=True)
    return path


def test_replay_symmetries_and_frozen_sets():
    ids, demo = reserved()
    assert len(demo) == 24
    assert all(layout_id(board[0]) in ids for board in demo)
    assert len({layout_id(pack(b, "")[0]) for b in suite()}) == 5
    for rotation in range(4):
        b = generate(6, 13, rotation)
        packed = pack(b, "")
        assert unpack(packed)[0].edges == b.edges
        assert layout_id(packed[0]) == layout_id(pack(generate(6, 13, 0), "")[0])
    # Mirror the 3x3 seed-1 maze across its vertical axis.
    assert layout_id("2ec695129") == layout_id("6e853c381")
    for data in demo:
        b, moves = unpack(data)
        task, _, trace, _ = infer(b.goal, replay(b, moves))
        assert task == "memory" and len(trace) == 4
    with pytest.raises(ValueError, match="passage"):
        unpack(["1c29", 0, 3, ""])


def test_ties_and_loops_rejected():
    b = generate(3, 1, 0)
    with pytest.raises(ValueError, match="unique"):
        infer(b.goal, replay(b, "E"))
    with pytest.raises(ValueError, match="invalid replay"):
        replay(b, "N")
    with pytest.raises(ValueError, match="loop"):
        replay(b, "EWEWEW")


def test_observable_labels_independently_match_ground_truth(smoke):
    used, _ = reserved()
    all_text = set()
    with (smoke / "boards.jsonl").open() as boards:
        for split in SPLITS:
            for item in load(smoke, split):
                meta = json.loads(next(boards))
                pair_ids = set()
                for row, data in zip(sides(item), meta["boards"], strict=True):
                    assert "boards" not in row and "edges" not in row
                    assert row["prompt"] not in all_text
                    all_text.add(row["prompt"])
                    b, moves = unpack(data)
                    goal, h = parse(row["prompt"])
                    assert goal == b.goal and h == replay(b, moves)
                    here = h[-1]["position"]
                    dist = b.distances_to_goal()
                    # Check the text-derived label against the hidden shortest path.
                    assert row["answer"] == direction(
                        here, min(b.edges[here], key=dist.get)
                    )
                    pair_ids.add(layout_id(data[0]))
                    if row["template_id"] in ("chain", "nested"):
                        walked = {t["position"] for t in h}
                        assert b.edges[here] <= walked
                assert not used & pair_ids
                used.update(pair_ids)
                a, b = sides(item)
                if a["template_id"] in ("memory", "chain", "nested"):
                    ga, ha = parse(a["prompt"])
                    gb, hb = parse(b["prompt"])
                    assert one_move(ga, ha, "NESW") == one_move(gb, hb, "NESW")
                    assert a["answer"] != b["answer"]
                if split == "control":
                    assert a["answer"] == b["answer"]
    for b in fresh(smoke, 12):
        key = layout_id(pack(b, "")[0])
        assert key not in used
        used.add(key)


def test_audit_fails_even_if_changed_files_rehashed(tmp_path, smoke):
    path = tmp_path / "second"
    build(path, smoke=True)
    assert (path / "manifest.json").read_bytes() == (
        smoke / "manifest.json"
    ).read_bytes()
    train = path / "train.jsonl"
    rows = train.read_text().splitlines()
    item = json.loads(rows[0])
    item["a"]["answer"] = item["b"]["answer"]
    rows[0] = json.dumps(item)
    train.write_text("\n".join(rows) + "\n")
    with pytest.raises(ValueError, match="files changed"):
        load(path, "train")
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["files"]["train.jsonl"] = digest(train)
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="mismatch"):
        audit(path)


def test_collator_and_matching(smoke):
    tok = Tokenizer.from_file(str(TOKENIZER))
    rows = load(smoke, "train")
    assert FAMILY not in FAMILIES
    items = [
        (s["prompt"], s["trace"], s["answer"], 0)
        for group in rows[:10]
        for s in sides(group)
    ]
    step = Step(0, 8, 1, items)

    def simulate(arm):
        # Exercise the real automatic 1024-bucket batch halving without a release dependency.
        source = LoopFuelBatchSampler(
            rows, tok, max_len=1024, buckets=(1024,), balance_mode="row"
        )
        return list(logical_batches(source, step, arm))

    continued, a, b = map(simulate, ("continued", "direct", "drop"))
    for i in (0, 2):
        assert continued[i] == a[i] == b[i]
    assert a[1] == direct(b[1]) and b[1] == items
    assert all(len(mb) == 20 for mb in chain(continued, a, b))
    _, targets, weights, mask, _, _ = batch(tok, a[1], torch.device("cpu"))
    for i, (_, _, answer, _) in enumerate(items):
        assert targets[i, mask[i]].tolist() == [
            tok.token_to_id(answer),
            tok.token_to_id("<|eos|>"),
        ]
        assert weights[i, mask[i]].tolist() == [4.0, 1.0]


def test_quotas_and_delays():
    plan = tasks("train", False)
    assert Counter(kind for kind, _ in plan) == {
        "visible": 500,
        "forced": 500,
        "chain": 1600,
        "nested": 400,
        "memory": 3000,
    }
    for split in SPLITS:
        delays = {d for kind, d in tasks(split, False) if kind in ("control", "memory")}
        assert delays == ({2, 4} if split in ("train", "val") else {6, 8})


def test_mantis_turbo_update_and_causal_eval(tmp_path, smoke):
    from models.mantis_turbo.config import MantisTurboModelConfig
    from models.mantis_turbo.model import MantisTurboTransformer
    from shared.optim import save_checkpoint

    from . import TOKENIZER_SHA
    from .evaluate import CAUSAL_INTERVENTIONS, evaluate
    from .train import initialize, update

    tok = Tokenizer.from_file(str(TOKENIZER))
    cfg = MantisTurboModelConfig(
        vocab_size=tok.get_vocab_size(),
        d_model=64,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff_prelude=64,
        d_ff_sync=64,
        d_ff_coda=64,
        anchor_bottleneck=16,
        n_routed_experts=4,
        n_shared_experts=1,
        d_expert=32,
        top_k=2,
        k_lanes=4,
        mhc_sig_dim=8,
        mhc_delta_dim=16,
        mhc_hidden_dim=16,
        sinkhorn_iters=4,
        compare_rank=8,
        r_sync=2,
        default_eval_cycles=2,
        max_train_cycles=4,
        max_seq_len=512,
    )
    torch.manual_seed(7)
    tiny = MantisTurboTransformer(cfg)
    ckpt = tmp_path / "tiny_mantis.pt"
    opt = torch.optim.AdamW(tiny.parameters(), lr=1e-3)
    save_checkpoint(
        ckpt,
        tiny,
        opt,
        {"model": cfg.to_dict(), "train": {"tokenizer_sha256": TOKENIZER_SHA}},
        0,
        0,
        0.0,
        arch="mantis_turbo",
        extra_payload={"tokenizer_sha256": TOKENIZER_SHA},
    )

    # 1. Verify Mantis-Turbo train.initialize + train.update
    rows = load(smoke, "train")
    twin = next(g for g in rows if g["a"]["template_id"] == "memory")
    items = [(s["prompt"], s["trace"], s["answer"], 0) for s in sides(twin)]
    model, tok2, mopt = initialize(ckpt, torch.device("cpu"))
    before = model.tok_emb.weight.detach().clone()
    res = update(
        model,
        mopt,
        0,
        2,
        [batch(tok2, items, torch.device("cpu")), batch(tok2, direct(items), torch.device("cpu"))],
    )
    assert res["loss"] > 0 and (before - model.tok_emb.weight.detach()).norm().item() > 0

    # 2. Verify Mantis-Turbo evaluate + parity + Gear B causal probe
    out_dir = tmp_path / "eval_out"
    ev = evaluate(
        smoke,
        ckpt,
        "cpu",
        depths=(0, 1, 2),
        episodes=2,
        trace_pairs=1,
        eval_depth=2,
        out_dir=out_dir,
        causal_probe=True,
    )
    report = json.loads((out_dir / "report.json").read_text())
    assert ev["report"] == str(out_dir / "report.json")
    assert report["arch"] == "mantis_turbo"
    assert report["depths"] == [0, 1, 2]
    assert report["eval_depth"] == 2
    assert "episodes_r2" in report and "traces_r2" in report
    probe = report["causal_probe"]
    assert probe["depth"] == 2
    for name, _ in CAUSAL_INTERVENTIONS:
        assert f"{name}/all" in probe["splits"]["val"]
        assert f"{name}/all" in probe["splits"]["long"]
