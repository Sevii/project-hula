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
