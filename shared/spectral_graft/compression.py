"""Raptor cycle compression. Apply a fitted residual only to the normalized C6 pool."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch

from models.trapdoor24.model import parameter_free_rms


@dataclass(frozen=True)
class Correction:
    left: torch.Tensor
    right: torch.Tensor

    def __post_init__(self):
        if self.left.ndim != 2 or self.left.T.shape != self.right.shape:
            raise ValueError("Expected factors [width, rank] and [rank, width]")
        if not (self.left.isfinite().all() and self.right.isfinite().all()):
            raise ValueError("Nonfinite correction factors")

    def __call__(self, pool):
        return (pool @ self.left @ self.right).float()

    def to(self, device):
        return Correction(self.left.to(device), self.right.to(device))

    def tensors(self):
        return {"left": self.left, "right": self.right}


@contextmanager
def corrected_exit(model, correction):
    """Temporarily attach a sidecar without adding parameters to the parent state dict."""
    if model.training or model.ARCH != "mantis_raptor" or not model.cfg.exit_normalize:
        raise ValueError("Expected a frozen Raptor with normalized exits")
    if correction is None:
        yield
        return
    if correction.left.size(0) != model.cfg.d_model or hasattr(
        model, "cycle6_correction"
    ):
        raise ValueError("Mismatched or already installed C6 correction")
    model.cycle6_correction = correction
    try:
        yield
    finally:
        del model.cycle6_correction


def reduced_rank_ridge(x, y, multiplier, ranks):
    """Solve min ||X W - Y||² + lambda ||W||² at each requested rank, no intercept."""
    if x.ndim != 2 or x.shape != y.shape or not len(x) or multiplier <= 0:
        raise ValueError(
            "Expected paired nonempty matrices and positive regularization"
        )
    if not ranks or min(ranks) < 1 or max(ranks) > x.shape[1]:
        raise ValueError("Invalid rank")
    x, y = x.double(), y.double()
    if not (x.isfinite().all() and y.isfinite().all()):
        raise ValueError("Nonfinite fit inputs")
    gram = x.T @ x
    gram.diagonal().add_(multiplier * gram.diagonal().mean())
    # For G = L L^T, truncate L^-1 X^T Y before undoing the whitening.
    chol = torch.linalg.cholesky(gram)
    z = torch.linalg.solve_triangular(chol, x.T @ y, upper=False)
    u, s, vh = torch.linalg.svd(z, full_matrices=False)
    root = s.sqrt()
    a = torch.linalg.solve_triangular(chol.T, u * root, upper=True)
    b = root[:, None] * vh
    return {
        r: Correction(a[:, :r].float().contiguous(), b[:r].float().contiguous())
        for r in ranks
    }


def shuffled_targets(targets, hops, seed):
    """Permute whole examples within hop strata, preserving answer positions."""
    if targets.ndim != 3 or len(hops) != len(targets):
        raise ValueError(
            "Expected [examples, positions, width] and one hop per example"
        )
    rng = torch.Generator().manual_seed(seed)
    out = torch.empty_like(targets)
    for hop in hops.unique():
        ids = (hops == hop).nonzero().flatten()
        if len(ids) < 2:
            raise ValueError("Need more than one example per hop")
        order = ids[torch.randperm(len(ids), generator=rng)]
        out[order] = targets[order.roll(1)]
    return out


@contextmanager
def cycle_pools(model, cycles=(6, 9)):
    """Capture after Gear B without modifying routing or writing to the KV cache."""
    pools = {}
    count = 0

    def observe(module, inputs, output):
        nonlocal count
        count += 1
        if count in cycles:
            pooled = model._pool_lanes(output[0])
            pools[count] = parameter_free_rms(pooled.float(), model.cfg.rmsnorm_eps)

    hook = model.compare.register_forward_hook(observe)
    try:
        yield pools
    finally:
        hook.remove()
    if count != max(cycles) or set(pools) != set(cycles):
        raise RuntimeError(f"Unexpected number of gear B calls ({count})")


@torch.inference_mode()
def capture_batch(model, prompts, answers, *, check=False):
    """Equal-length prompts. Predict each answer token and its EOS from strictly causal prefixes."""
    if prompts.shape[1] < 2 or answers.shape[0] != prompts.shape[0]:
        raise ValueError("Invalid capture batch")
    device = prompts.device
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tail = torch.cat((prompts[:, -1:], answers), dim=1)

    def read(depth, cycles):
        cache = model.make_cache(
            batch_size=len(prompts),
            max_seq_len=prompts.size(1) + answers.size(1),
            dtype=dtype,
            device=device,
        )
        model.forward_hidden(prompts[:, :-1], cache=cache, cycles=0, prefix_only=True)
        with cycle_pools(model, cycles) as pools:
            model.forward_hidden(tail, cache=cache, cycles=depth)
        return pools

    with torch.autocast(
        device.type, enabled=device.type == "cuda", dtype=torch.bfloat16
    ):
        both = read(9, (6, 9))
        if check:
            torch.testing.assert_close(both[6], read(6, (6,))[6], atol=0, rtol=0)
    return both[6], both[9] - both[6]
