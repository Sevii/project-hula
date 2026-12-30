"""Fit a tied embedding and selected Kestrel front-end rows from Mantis donors."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass
class Projection:
    states: torch.Tensor  # [depth, position, PCA component]
    table: torch.Tensor  # all vocabulary rows in the same basis
    basis: torch.Tensor | None = None  # donor coordinates for projecting other weights


def rms(x):
    return x.float().square().mean().sqrt().clamp_min(1e-12)


def pca(states, table, n_fit, components=128):
    """One basis per donor. A held-out position never enters a moment estimate."""
    if not 0 < n_fit <= states.size(1) or components > states.size(-1):
        raise ValueError("Invalid PCA dimensions")
    x = F.normalize(states.float(), dim=-1)
    mean = x[:, :n_fit].mean(1, keepdim=True)
    x.sub_(mean)
    scale = x[:, :n_fit].square().sum(-1).mean(1, keepdim=True).sqrt().unsqueeze(-1)
    if not (torch.isfinite(scale) & (scale > 1e-10)).all():
        raise ValueError("Degenerate fit activations")
    x.div_(scale)
    cov = sum(part.T @ part for part in x[:, :n_fit])
    basis = torch.linalg.eigh(cov.double()).eigenvectors[:, -components:].float()
    emb = (F.normalize(table.float(), dim=-1) - mean[0]) / scale[0]
    return Projection(x @ basis, emb @ basis, basis)


def consensus(donors, n_fit, rank=64, iterations=12):
    """Generalized orthogonal Procrustes using precomputed cross-products."""
    if (
        not donors
        or not 0 < rank <= donors[0].states.size(-1)
        or not 0 < n_fit <= donors[0].states.size(1)
    ):
        raise ValueError("Invalid alignment dimensions")
    xs = [d.states[:, :n_fit].flatten(0, 1) for d in donors]
    n = len(xs)
    cross = {
        (i, j): (x.T @ y).double()
        for i, x in enumerate(xs)
        for j, y in enumerate(xs)
        if i <= j
    }

    def gram(i, j):
        return cross[i, j] if i <= j else cross[j, i].T

    def rotation(m):
        u, _, vh = torch.linalg.svd(m, full_matrices=False)
        return u @ vh

    # Align to donor zero, then refit to the current average. No new fit to check rows.
    rotations = [rotation(gram(i, 0)) for i in range(n)]
    for _ in range(iterations):
        rotations = [
            rotation(sum(gram(i, j) @ r for j, r in enumerate(rotations)) / n)
            for i in range(n)
        ]
    cov = sum(
        rotations[i].T @ gram(i, j) @ rotations[j] for i in range(n) for j in range(n)
    ) / (n * n)
    basis = torch.linalg.eigh(cov).eigenvectors[:, -rank:]
    maps = [(r @ basis).float() for r in rotations]

    def project(key):
        return sum(getattr(d, key) @ m for d, m in zip(donors, maps, strict=True)) / n

    return Projection(project("states"), project("table"))


@torch.no_grad()
def capture(model, batches, *, block=None, layer=None):
    """Hook native front-end calls, preserving the actual anchored inputs at each pass."""
    if model.training:
        raise ValueError("Expected evaluation mode")
    device = model.tok_emb.weight.device
    depth = model.cfg.r_sync + 2
    chunks = []
    for ids, mask in batches:
        ids, mask = ids.to(device), mask.to(device)
        outputs, inputs, features = [], [], []
        hooks = []

        def after(module, args, out, mask=mask, outputs=outputs):
            outputs.append(out[mask].float())

        def before(module, args, mask=mask, inputs=inputs):
            inputs.append(args[0][mask].float())

        def feature(module, args, mask=mask, features=features):
            features.append(args[0][mask].float())

        if block is None:
            sync = model.base.sync_core
            modules = [
                model.tok_emb,
                model.base.prelude,
                *(list(sync) if isinstance(sync, torch.nn.ModuleList) else [sync]),
            ]
            hooks = [m.register_forward_hook(after) for m in modules]
        else:
            # Inputs to the block or to its MLP norm are the residual streams to update.
            residual = block if layer == "wo" else block.mlp_norm
            hooks = [
                residual.register_forward_pre_hook(before),
                getattr(block, layer).register_forward_pre_hook(feature),
            ]
        try:
            kwargs = {"r_burrow": 0} if model.ARCH == "kestrel25" else {"cycles": 0}
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                model.forward_hidden(
                    ids, use_flex_mask=False, intra_doc_mask=True, **kwargs
                )
        finally:
            for h in hooks:
                h.remove()
        if block is None:
            if len(outputs) != depth:
                raise ValueError("Unexpected donor depth")
            chunks.append((torch.stack(outputs),))
        else:
            expected = 1 if block is model.base.prelude else model.cfg.r_sync
            if len(inputs) != expected or len(features) != expected:
                raise ValueError("Incomplete student pass")
            chunks.append((torch.stack(inputs), torch.stack(features)))
    return tuple(torch.cat(parts, dim=1) for parts in zip(*chunks, strict=True))


def batches(packed, batch_size=2):
    # Preserve all fitting positions before all reconstruction checks.
    return [
        (x, m)
        for split in ("fit", "check")
        for x, m in zip(
            packed[split][0].split(batch_size),
            packed[split][1].split(batch_size),
            strict=True,
        )
    ]


def ridge_rows(x, y, ridge):
    """Solve one ridge system over all uses of the tied block."""
    if not ridge > 0 or x.shape[:-1] != y.shape[:-1]:
        raise ValueError("Invalid ridge system")
    # Accumulate moments in FP64 in chunks, then solve the small system on CPU.
    gram = torch.zeros((x.size(-1), x.size(-1)), device=x.device, dtype=torch.float64)
    xy = gram.new_zeros(x.size(-1), y.size(-1))
    for features, targets in zip(x, y, strict=True):
        for a, b in zip(features.split(8192), targets.split(8192), strict=True):
            a = a.double()
            gram.addmm_(a.T, a)
            xy.addmm_(a.T, b.double())
    gram = gram.cpu()
    gram.diagonal().add_(ridge * gram.diagonal().mean())
    rows = torch.cholesky_solve(xy.cpu(), torch.linalg.cholesky(gram)).T.float()
    if not rows.isfinite().all():
        raise ValueError("Nonfinite fitted weights")
    return rows.to(x.device)


def scaled_table(projection, seeded, fit_tokens):
    rank = projection.table.shape[1]
    return projection.table * (
        rms(seeded[fit_tokens, :rank]) / rms(projection.table[fit_tokens])
    )


@torch.no_grad()
def fit_blocks(model, stream, targets, n_fit, *, ridge=0.01):
    """Update only selected rows. Replay all passes after each solve, including Sync."""
    width = targets.shape[-1]
    if not 0 < n_fit < targets.shape[1] or width >= model.cfg.d_model:
        raise ValueError("Expected fit and held-out positions")
    reference = capture(model, stream)[0]
    # Match each target to the RMS of the student's residual stream on fit positions.
    scales = torch.stack(
        [
            rms(a[:n_fit]) / rms(b[:n_fit])
            for a, b in zip(reference, targets, strict=True)
        ]
    )
    desired = targets * scales[:, None, None]

    def errors(actual):
        return (
            (actual[:, n_fit:, :width] - desired[:, n_fit:])
            .square()
            .mean((1, 2))
            .tolist()
        )

    report = {"initial": errors(reference)}
    del reference
    for name, depths in (("prelude", slice(1, 2)), ("sync_core", slice(2, None))):
        block = getattr(model.base, name)
        for layer in ("wo", "w_down"):
            residual, features = capture(model, stream, block=block, layer=layer)
            delta = desired[depths, :n_fit] - residual[:, :n_fit, :width]
            weight = ridge_rows(features[:, :n_fit], delta, ridge)
            getattr(block, layer).weight[:width].copy_(weight)
            del residual, features, delta
            report[f"{name}.{layer}"] = errors(capture(model, stream)[0])
    return report
