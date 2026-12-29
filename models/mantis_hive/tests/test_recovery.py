"""A numerical retry must behave like one complete, accepted optimizer step."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from models.mantis50.training import train_step
from models.mantis_hive.config import MantisHiveTrainConfig
from shared.data import Microbatch, StepBatch
from shared.kernels.registry import KernelConfig
from shared.muon import MuonAdamW
from shared.optim import ModelEMA


class Probe(torch.nn.Module):
    def __init__(self, fail):
        super().__init__()
        self.cfg = SimpleNamespace(grad_checkpoint_burrow=False)
        self.kernels = KernelConfig(default="custom")
        self.head = torch.nn.Embedding(5, 5)
        self.fail = fail
        self.calls = []
        self.commits = 0

    def reset_load_stats(self):
        self.votes = 0

    def update_load_balance_biases(self, eta):
        self.commits += 1
        return {"votes": self.votes}

    def forward(self, ids, *, use_flex_mask, active_mask, **kwargs):
        self.votes += int(active_mask.sum())
        self.calls.append((ids[0, 0].item(), self.kernels.default, use_flex_mask))
        x = self.head(ids) + torch.rand_like(self.head.weight[0])
        if ids[0, 0] == 2 and (self.fail == "always" or (self.fail and use_flex_mask)):
            x.register_hook(lambda grad: grad * float("inf"))
        return x, None, None


def setup_step(fail):
    torch.manual_seed(123)
    model = Probe(fail)
    opt = MuonAdamW([{"params": list(model.parameters())}])
    micro = [
        Microbatch(
            torch.tensor([[i, 1]]),
            torch.tensor([[1, 3]]),
            torch.ones(1, 2),
            torch.ones(1, 2),
            ["test"],
            torch.ones(1, 2, dtype=torch.bool),
        )
        for i in (1, 2)
    ]
    batch = StepBatch(micro, 4, 4, {})
    return SimpleNamespace(
        args=(
            MantisHiveTrainConfig(),
            model,
            opt,
            batch,
            100,
            6,
            ModelEMA(model, decay=0.9),
        ),
        model=model,
        opt=opt,
    )


def test_retry_replays_same_batch_and_applies_exactly_one_update():
    control = setup_step(False)
    ref = train_step(*control.args)
    after = torch.get_rng_state()
    run = setup_step(True)
    result = train_step(*run.args, retry_nonfinite=True)
    assert result["fp32_retry"] and result["votes"] == 4
    assert run.model.calls[-2:] == [(1, "torch", False), (2, "torch", False)]
    assert run.model.commits == 1 and run.model.kernels.default == "custom"
    assert result["loss_weighted"] == ref["loss_weighted"]
    assert torch.equal(torch.get_rng_state(), after)
    for i in (1, 2, 6):
        torch.testing.assert_close(
            run.args[i].state_dict(), control.args[i].state_dict(), rtol=0, atol=0
        )


@pytest.mark.parametrize("enabled", [False, True])
def test_persistent_nonfinite_never_commits(enabled):
    run = setup_step("always")
    before = deepcopy(run.model.state_dict())
    with pytest.raises(FloatingPointError, match="head.weight"):
        train_step(*run.args, retry_nonfinite=enabled)
    assert not run.opt.state and run.model.commits == 0
    assert run.model.kernels.default == "custom"
    torch.testing.assert_close(run.model.state_dict(), before)
