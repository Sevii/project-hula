"""Exercise the maze entry points with a real, small Raptor checkpoint."""

from dataclasses import replace

import pytest
import torch
from tokenizers import Tokenizer

from models.mantis_raptor import MantisRaptorTransformer
from models.mantis_raptor.tests.test_model import tiny
from scripts import eval_maze_retention
from scripts.eval_maze_cycle_sweep import make_policy
from shared.evaluation import maze

from . import TOKENIZER
from .rollout import _update_scaled
from .train import initialize, update


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(1729)
        tok = Tokenizer.from_file(str(TOKENIZER))
        cfg = replace(tiny(), vocab_size=tok.get_vocab_size(), max_seq_len=2048)
        net = MantisRaptorTransformer(cfg)
        path = tmp_path_factory.mktemp("raptor") / "model.pt"
        torch.save(
            {"model_config": cfg.to_dict(), "model_state_dict": net.state_dict()}, path
        )
        yield path
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("rollout", [False, True])
def test_both_routers_exclude_padding_but_count_prompt(
    checkpoint, rollout, monkeypatch
):
    model, tok, opt = initialize(checkpoint, torch.device("cpu"))
    pad = tok.token_to_id("<|pad|>")
    x = torch.tensor([[5, 6, 7, 8, pad], [9, 10, 11, pad, pad]])
    valid = torch.tensor(
        [[False, False, True, True, False], [False, True, True, False, False]]
    )
    batches = [(x, x, valid.float(), valid, False, 7)]
    counts = []
    original = model.update_load_balance_biases

    def record(eta):
        for moe in (model.base.burrow_core.moe, model.compare.moe):
            counts.append(int(moe._load_total))
        return original(eta)

    monkeypatch.setattr(model, "update_load_balance_biases", record)
    if rollout:
        result = _update_scaled(model, opt, 0, 100, 3, batches, lr_scale=0.6)
        assert result["lr_mult"] == pytest.approx(0.06)
    else:
        result = update(model, opt, 0, 3, batches)
    assert result["loss"] > 0 and result["grad_norm"] > 0
    assert counts == [7 * 3 * 2, 7 * 3 * 2]


@torch.inference_mode()
def test_cycle_sweep_and_lua_retention(checkpoint, tmp_path, monkeypatch):
    device = torch.device("cpu")
    model, tok, _ = initialize(checkpoint, device)
    model.eval()
    policy = make_policy(model, tok, device, cycles=2, gear="flip_diff")
    assert policy((1, 1), [], ["N", "S"]) in ("N", "S")

    # Keep one real board at each size for the retention summary.
    boards = {board.size: board for board in maze.suite()}
    monkeypatch.setattr(eval_maze_retention, "suite", lambda: list(boards.values()))
    lua = tmp_path / "cases.jsonl"
    lua.write_text('{"prompt":"return 1","answer":"1"}\n')
    result = eval_maze_retention.evaluate_checkpoint(
        "tiny",
        checkpoint,
        tok,
        device=device,
        kernels="torch",
        eval_depth=2,
        demo_pairs=None,
        lua_id=lua,
        lua_ood=lua,
        max_lua_items=1,
    )
    assert result["inference"]["cycles"] == 2
    for split in ("val_id", "test_ood"):
        assert result["lua_exec"][split]["n_items"] == 1


def test_raptor_memory_train_policy_and_runner(tmp_path):
    from models.mantis_raptor_memory import (
        MantisRaptorMemoryModelConfig,
        MantisRaptorMemoryTransformer,
    )
    from shared.evaluation.maze.runner import model_policy
    from shared.evaluation.maze.runner import prompt as maze_prompt

    from .evaluate import Policy

    torch.manual_seed(1729)
    tok = Tokenizer.from_file(str(TOKENIZER))
    base_cfg = {k: v for k, v in tiny().to_dict().items() if k != "arch"}
    base_cfg["vocab_size"] = tok.get_vocab_size()
    base_cfg["max_seq_len"] = 2048
    cfg = MantisRaptorMemoryModelConfig(
        **base_cfg,
        memory_max_events=8,
        memory_n_heads=4,
        memory_head_dim=4,
        memory_read_cycles=(2, 5),
    )
    net = MantisRaptorMemoryTransformer(cfg)
    ckpt = tmp_path / "raptor_memory.pt"
    torch.save(
        {
            "arch": net.ARCH,
            "model_config": cfg.to_dict(),
            "model_state_dict": net.state_dict(),
            "tokenizer_sha256": None,
        },
        ckpt,
    )

    history = [
        {"position": (0, 0), "view": {"N": 0, "E": 1, "S": 1, "W": 0}, "action": "E"},
        {"position": (1, 0), "view": {"N": 0, "E": 0, "S": 1, "W": 1}},
    ]
    text = maze_prompt((1, 1), history)
    ids = tok.encode(text, add_special_tokens=False).ids
    target_id = tok.token_to_id("S")
    eos_id = tok.token_to_id("<|eos|>")
    seq = ids + [target_id, eos_id]

    device = torch.device("cpu")
    model, loaded_tok, opt = initialize(ckpt, device)
    assert model.ARCH == "mantis_raptor_memory"
    gates_before = model.episodic_memory.cycle_gates.detach().clone()

    x = torch.tensor([seq[:-1]], dtype=torch.long)
    y = torch.tensor([seq[1:]], dtype=torch.long)
    valid = torch.zeros_like(y, dtype=torch.bool)
    valid[0, len(ids) - 1 :] = True
    batches = [(x, y, valid.float(), valid, False, len(seq) - 1)]
    # Step with cycles=5 so both active read cycles (2, 5) execute on the parsed Maze event.
    res = update(model, opt, 0, 5, batches)
    assert res["loss"] > 0 and res["grad_norm"] > 0
    assert (model.episodic_memory.cycle_gates.detach() - gates_before).abs().sum().item() > 0

    # Save updated weights (with nonzero cycle gates!) and verify Policy + MemoryCache parity.
    from . import TOKENIZER_SHA

    ckpt2 = tmp_path / "raptor_memory_trained.pt"
    torch.save(
        {
            "arch": model.ARCH,
            "model_config": model.cfg.to_dict(),
            "model_state_dict": model.state_dict(),
            "tokenizer_sha256": TOKENIZER_SHA,
        },
        ckpt2,
    )
    policy = Policy(ckpt2, depths=(0, 3, 5), device="cpu", eval_depth=5)
    policy.parity(text)
    interventions = policy.score_interventions(text, depth=5)
    assert "close_memory_gates" in interventions
    assert interventions["baseline"][0] != interventions["close_memory_gates"][0]
    trace_stats = policy.trace({"prompt": text, "trace": [], "answer": "S"})
    assert trace_stats["rows"] == 1

    # Shared MazeEval runner policy also activates episodic memory cleanly.
    model.eval()
    runner_fn = model_policy(model, loaded_tok, device, settings={"cycles": 5, "intra_doc_mask": False})
    assert runner_fn((1, 1), history, ["S", "W"]) in ("S", "W")
