"""Offline checks of the tiny interactive MazeEval suite and its model interface."""

import json
from collections import Counter
from itertools import batched
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from shared.evaluation import maze
from shared.evaluation.maze import runner


def test_trees_views_and_rotation_balance():
    boards = maze.suite()
    assert boards == maze.suite()
    assert Counter(m.size for m in boards) == {2: 4, 3: 8, 4: 8}
    forced = Counter()
    for m in boards:
        distances = m.distances_to_goal()
        assert len(distances) == m.size**2
        assert sum(map(len, m.edges.values())) == 2 * (m.size**2 - 1)
        assert all(p in m.edges[q] for p in m.edges for q in m.edges[p])
        assert distances[m.start] == {2: 2, 3: 4, 4: 8}[m.size]
        (first,) = [d for d, n in m.view(m.start).items() if n]
        forced[first] += 1
    assert forced == dict.fromkeys("NESW", 5)
    assert boards[4].view((0, 0)) == {"N": 0, "E": 2, "S": 0, "W": 0}
    assert boards[4].view((1, 0)) == {"N": 0, "E": 1, "S": 1, "W": 1}


def test_pairs_hide_the_answer_and_flip_after_exploration():
    probes = [maze.recovery(m, maze.explore) for m in maze.suite() if m.size > 2]
    assert maze.recovery_metrics(probes) == {"correct": 16, "questions": 16, "both_correct": 8, "pairs": 8}
    for a, b in batched(probes, 2):
        assert a["goal"] == b["goal"] and a["choices"] == b["choices"]
        assert a["target"] != b["target"]
        assert a["history"][-1] == b["history"][-1]
        for r in (a, b):
            h = r["history"]
            assert "action" not in h[-1]
            assert h[1]["action"] != r["target"]
            assert h[-1]["position"] == h[1]["position"]
            assert r["goal"] not in {s["position"] for s in h}
        # With identical first moves the prompts at the fork must be identical.
        assert runner.prompt(a["goal"], [a["history"][0], a["history"][-1]]) == runner.prompt(
            b["goal"], [b["history"][0], b["history"][-1]]
        )
    fixed = [dict(r, answer=r["choices"][0]) for r in probes]
    assert maze.recovery_metrics(fixed)["correct"] == 8
    assert maze.recovery_metrics(fixed)["both_correct"] == 0


def test_attempts_loops_and_success_on_final_step():
    m = maze.generate(3, 1, 0)

    def replay(actions):
        return maze.play(m, lambda goal, history, choices: actions[len(history) - 1])

    blocked = replay("NNN")
    assert blocked["stop"] == "loop" and blocked["final"] == m.start
    assert blocked["wall_hits"] == 3 and blocked["revisits"] == 0
    assert maze.metrics([blocked])["mean_efficiency"] is None
    cycle = replay("EWEWEW")
    assert cycle["stop"] == "loop" and cycle["revisits"] == 5
    assert cycle["best_progress"] == 0.25
    assert replay("NNENSEWWSSSNENENNS")["stop"] == "budget"
    win = replay("NNENSEWWSSSNENENSS")
    assert win["stop"] == "goal" and win["efficiency"] == 4 / 18
    assert maze.metrics([blocked, win])["mean_efficiency"] == win["efficiency"]
    with pytest.raises(ValueError, match="Invalid maze action"):
        maze.play(m, lambda *args: "N", legal_only=True)


def test_controls():
    controls = maze.baselines(maze.suite())
    dfs = controls["dfs"]["overall"]
    assert dfs["solved"] == 20 and dfs["pairs_solved"] == 8 and dfs["wall_rate"] == 0
    assert controls["random_legal"]["overall"]["wall_rate"] == 0
    assert controls["random_four"]["overall"]["wall_rate"] > 0


@pytest.mark.parametrize(
    ("arch", "expected"),
    [
        ("shrew16", {"n_passes": 6, "kv_policy": "per_loop"}),
        ("mantis_prime", {"cycles": 9, "intra_doc_mask": False}),
        ("mantis_hive", {"cycles": 9, "intra_doc_mask": False}),
    ],
)
def test_checkpoint_runner(tmp_path, monkeypatch, arch, expected):
    vocab = {s: i for i, s in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    args = SimpleNamespace(
        device="cpu",
        ckpt=tmp_path / "test.pt",
        tokenizer=tmp_path / "tok.json",
        tokenizer_sha256=None,
        output=tmp_path,
    )
    tok.save(str(args.tokenizer))
    args.ckpt.touch()

    def forward(ids, **kwargs):
        assert kwargs == expected
        return torch.ones(*ids.shape, 1), None

    # A higher-scoring non-action must be ignored. North beats other directions.
    weight = torch.zeros(len(vocab), 1)
    weight[vocab["Z"]] = 3
    weight[vocab["N"]] = 2
    model = SimpleNamespace(
        ARCH=arch,
        cfg=SimpleNamespace(vocab_size=len(vocab), max_seq_len=2048, mode=arch, default_eval_cycles=9),
        forward_hidden=forward,
        tok_emb=SimpleNamespace(weight=weight),
    )
    state = {"tokenizer_sha256": runner.digest(args.tokenizer)}

    def load(path, device, *, kernel_backend):
        assert path == args.ckpt and device.type == "cpu" and kernel_backend == "torch"
        return model, state

    monkeypatch.setattr(runner, "load_model_from_ckpt", load)
    result = runner.run(args)
    assert result["maze_hash"] == "e7cb7fee35f4b33c10515813e3856746abdad80a521538fe1151bd06d3167cbb"
    assert result["four"]["actions"] == {"N": 71}
    assert result["legal"]["overall"]["wall_rate"] == 0
    assert result["recovery"]["both_correct"] == 0
    (folder,) = tmp_path.glob("eval/0/maze_v1/*")
    assert json.loads((folder / "summary.json").read_text()) == result
    assert len((folder / "items.jsonl").read_text().splitlines()) == 40
    assert len((folder / "recovery.jsonl").read_text().splitlines()) == 16
    model.cfg.max_seq_len = 8
    with pytest.raises(ValueError, match="exceeds"):
        maze.play(maze.suite()[0], runner.model_policy(model, tok, torch.device("cpu")))
    state.clear()
    with pytest.raises(ValueError, match="Legacy"):
        runner.run(args)
