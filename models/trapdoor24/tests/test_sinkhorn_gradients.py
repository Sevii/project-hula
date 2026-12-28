import pytest
import torch

from models.trapdoor24.kernels.reference import sinkhorn_4x4_ref
from models.trapdoor24.kernels.verify import verify_sinkhorn_extremes


def test_extreme_logits():
    verify_sinkhorn_extremes(torch.device("cpu"))
    if torch.cuda.is_available():
        verify_sinkhorn_extremes(torch.device("cuda"))


@pytest.mark.parametrize("iters", [0, 1, 12, 32])
def test_finite_logits_match_autograd(iters):
    gen = torch.Generator().manual_seed(1729)
    x = torch.randn(128, 4, 4, generator=gen).requires_grad_()
    y = (x - x.amax(dim=(-2, -1), keepdim=True)).exp()
    for _ in range(iters):
        for dim in (-1, -2):
            y = y / (y.sum(dim=dim, keepdim=True) + 1e-8)
    g = torch.randn(y.shape, generator=gen)
    (expected,) = torch.autograd.grad(y, x, g)
    actual = sinkhorn_4x4_ref(x, iters)
    (dx,) = torch.autograd.grad(actual, x, g)
    torch.testing.assert_close(actual, y, atol=0, rtol=0)
    torch.testing.assert_close(dx, expected, atol=2e-6, rtol=1e-5)
