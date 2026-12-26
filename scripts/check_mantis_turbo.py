"""FP32 design reference for Mantis-Turbo. Run with python -m scripts.check_mantis_turbo.

Uses Trapdoor's actual front end, memory, routed step and readout weights. This is
a small-input CPU check, outside the model registry and production training path.
"""

import math
import random
from collections import Counter
from typing import Any, Literal, get_args

import torch
from torch import nn
from torch.nn import functional as F

from models.trapdoor24 import (
    Trapdoor24KVCache,
    Trapdoor24ModelConfig,
    Trapdoor24TrainConfig,
    Trapdoor24Transformer,
)
from models.trapdoor24.model import parameter_free_rms as rms
from shared.blocks import build_intra_doc_dense_mask, compute_doc_ids

GearMode = Literal["compare", "uniform", "flip_diff", "zero_diff", "skip", "skip_last"]


def lane_inputs(unit: torch.Tensor, read: torch.Tensor, peers: torch.Tensor):
    """Two FP32 reductions. Never build per-lane peer values or contrasts."""
    coeff = read - (read.unsqueeze(-2) @ peers).squeeze(-2)
    context, diff = (torch.stack((read, coeff), dim=-2) @ unit).unbind(-2)
    power = unit.square().mean((-2, -1)).unsqueeze(-1)
    denom = (diff.square().mean(-1, keepdim=True) + 0.01 * power + 1e-6).sqrt()
    return rms(context), diff / denom


def boundary(pooled, sync, normalize: bool, alpha: float):
    """The injection coefficient scales a normalized Sync vector."""
    residual = rms(pooled.float()) if normalize else pooled.float()
    return (residual + alpha * rms(sync.float())).to(pooled.dtype)


class CompareLanes(nn.Module):
    """Gear B. Read four local lanes, execute one gated update and redistribute it."""

    rank = 32

    def __init__(self, cfg: Trapdoor24ModelConfig, *, context_only=False) -> None:
        super().__init__()
        if cfg.k_lanes != 4:
            raise ValueError("Mantis-Turbo requires four lanes")
        self.context_only = context_only
        d = cfg.d_model
        self.qk = nn.Linear(d, 2 * self.rank, bias=False)
        self.read = nn.Parameter(torch.zeros(self.rank))
        self.write = nn.Parameter(torch.zeros(self.rank))
        self.read_bias = nn.Parameter(torch.tensor([0.6, 0.2, -0.2, -0.6]))
        # Slightly asymmetric so a uniform downstream read can see B from step one.
        self.write_bias = nn.Parameter(torch.tensor([-0.4, -0.2, 0.2, 0.6]))
        self.gate = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, d, bias=False)
        self.down = nn.Linear(d, d, bias=False)
        for layer in (self.qk, self.gate, self.up):
            nn.init.normal_(layer.weight, std=cfg.init_std)
        nn.init.normal_(self.down.weight, std=cfg.residual_init_std)
        self.register_buffer(
            "diagonal", torch.eye(4, dtype=torch.bool), persistent=False
        )

    def forward(
        self, lanes: torch.Tensor, *, mode: GearMode = "compare"
    ) -> torch.Tensor:
        # Keep controller weights FP32. Only the three FFN projections use autocast.
        with torch.autocast(device_type=lanes.device.type, enabled=False):
            unit = rms(lanes.float())
            q, k = self.qk(unit).chunk(2, dim=-1)
            scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.rank)
            if mode == "uniform":
                scores = torch.zeros_like(scores)
            peers = scores.masked_fill(self.diagonal, -torch.inf).softmax(-1)
            read = (q @ self.read + self.read_bias).softmax(-1)
            write = (k @ self.write + self.write_bias).tanh()
            context, diff = lane_inputs(unit, read, peers)
        if self.context_only:
            diff = context
        elif mode == "flip_diff":
            diff = -diff
        elif mode == "zero_diff":
            diff = torch.zeros_like(diff)
        update = self.down(F.silu(self.gate(diff)) * self.up(context))
        return (lanes.float() + write.unsqueeze(-1) * update.float().unsqueeze(-2)).to(
            lanes.dtype
        )


class MantisTurbo(nn.Module):
    """One tied A/B pair. Caches hold a single document per row."""

    def __init__(self, *, context_only: bool = False) -> None:
        super().__init__()
        self.base = Trapdoor24Transformer(Trapdoor24ModelConfig())
        self.compare = CompareLanes(self.base.cfg, context_only=context_only)

    def param_groups(
        self,
        weight_decay: float,
        *,
        use_muon: bool = False,
        muon_weight_decay: float = 0.05,
        core_lr_mult: float = 1.0,
    ) -> list[dict[str, Any]]:
        groups = self.base.param_groups(
            weight_decay,
            use_muon=use_muon,
            muon_weight_decay=muon_weight_decay,
            core_lr_mult=core_lr_mult,
        )
        b = self.compare
        for params, muon, decay in (
            ([b.qk.weight], False, weight_decay),
            ([b.read, b.write, b.read_bias, b.write_bias], False, 0.0),
            (
                [b.gate.weight, b.up.weight, b.down.weight],
                use_muon,
                muon_weight_decay if use_muon else weight_decay,
            ),
        ):
            trainable = [p for p in params if p.requires_grad]
            if trainable:
                groups.append(
                    {
                        "params": trainable,
                        "use_muon": muon,
                        "weight_decay": decay,
                        "lr_mult": core_lr_mult if muon else 1.0,
                    }
                )
        return groups

    def forward(
        self,
        ids: torch.Tensor,
        cycles: int,
        *,
        cache: Trapdoor24KVCache | None = None,
        prefix_only: bool = False,
        gear: GearMode = "compare",
        normalize: bool = True,
        alpha: float = 0.1,
    ) -> torch.Tensor | None:
        m = self.base
        start = 0 if cache is None else cache.seq_len
        end = start + ids.shape[1]
        if gear not in get_args(GearMode):
            raise ValueError(f"Unknown gear mode {gear!r}")
        if self.compare.context_only and gear not in ("compare", "skip", "skip_last"):
            raise ValueError("Peer interventions require the comparison architecture")
        if cycles < 0 or end > m.cfg.max_seq_len or (cache and end > cache.max_seq_len):
            raise ValueError("Invalid cycle count or context length")
        if prefix_only and (cache is None or cycles != 0):
            raise ValueError("Prefix-only calls need a cache and zero cycles")
        cos = m.rope_cos[:, :, start:end]
        sin = m.rope_sin[:, :, start:end]
        mask = (
            None
            if cache
            else build_intra_doc_dense_mask(compute_doc_ids(ids, m.cfg.eos_id))
        )
        opts = {
            "rmsnorm_backend": "torch",
            "swiglu_backend": "torch",
            "dense_mask": mask,
            "start_pos": start,
        }
        e = m.prelude(m.tok_emb(ids), cos, sin, cache=cache, bank_idx=0, **opts)
        h = e
        for i in range(m.cfg.r_sync):
            if i:
                h, _ = m.sync_anchor(h, e)
            h = m.sync_core(h, cos, sin, cache=cache, bank_idx=i + 1, **opts)
        k, v = m.latch(h, cos, sin, rmsnorm_backend="torch")
        if cache is not None:
            k, v = cache.update(cache.latch_bank_idx, k, v, start)
            cache.seq_len = end
        if prefix_only:
            return None

        a = m.burrow_core
        lanes = h.unsqueeze(-2) + a.p_lane
        for i in range(cycles):
            lanes, _, _ = a.step_mhc(
                lanes, h, k, v, cos, sin, is_cached=cache is not None, **opts
            )
            if gear == "skip" or (gear == "skip_last" and i == cycles - 1):
                continue
            lanes = self.compare(lanes, mode=gear)

        # The new boundary acts on the residual path after lane collapse.
        c = m.coda
        scores = torch.einsum("btkd,kd->btk", rms(lanes), c.w_ro) + c.b_ro
        pooled = (lanes * scores.softmax(-1).unsqueeze(-1)).sum(-2)
        x = boundary(pooled, h, normalize, alpha)
        z = c.coda_norm(x)
        out = x + c.w_down(F.silu(c.w_gate(z)) * c.w_up(z))
        return F.linear(m.final_norm(out), m.tok_emb.weight)


def check_controller(net: MantisTurbo) -> None:
    """Compare values and derivatives with an explicit peer-by-peer calculation."""
    try:
        CompareLanes(Trapdoor24ModelConfig(k_lanes=6))
    except ValueError:
        pass
    else:
        raise AssertionError("Unexpected lane count accepted")

    unit = rms(torch.randn(3, 4, 512)).requires_grad_()
    r = torch.randn(3, 4, requires_grad=True)
    s = torch.randn(3, 4, 4, requires_grad=True)
    a = r.softmax(-1)
    p = s.masked_fill(net.compare.diagonal, -torch.inf).softmax(-1)
    ctx, diff = lane_inputs(unit, a, p)
    centered = unit - unit.mean(-2, keepdim=True)
    explicit = (a.unsqueeze(-1) * (centered - p @ centered)).sum(-2)
    scale = 0.01 * unit.square().mean((-2, -1))[:, None] + 1e-6
    ref = explicit / (explicit.square().mean(-1, keepdim=True) + scale).sqrt()
    torch.testing.assert_close(diff, ref, atol=2e-6, rtol=2e-5)
    probe = torch.randn_like(diff)
    fast_grad = torch.autograd.grad(diff, (unit, r, s), probe, retain_graph=True)
    ref_grad = torch.autograd.grad(ref, (unit, r, s), probe)
    for actual, expected in zip(fast_grad, ref_grad, strict=True):
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)

    b = net.compare
    with torch.no_grad():
        # Check both even and odd responses at fixed context.
        y = b(unit)
        flip = b(unit, mode="flip_diff")
        assert (y - flip).abs().max() > 1e-5
        assert (y + flip - 2 * unit).abs().max() > 1e-5
        assert (y.mean(-2) - unit.mean(-2)).abs().max() > 1e-6
        # A single writable lane leaves the other three exactly untouched.
        saved = b.write_bias.clone()
        b.write_bias.copy_(torch.tensor([0.0, 0.5, 0.0, 0.0]))
        isolated = b(unit)
        b.write_bias.copy_(saved)
        assert torch.equal(isolated[:, [0, 2, 3]], unit[:, [0, 2, 3]])
        assert not torch.equal(isolated[:, 1], unit[:, 1])
        # A positively rescaled Sync state cannot swamp a normalized exit.
        sync = torch.randn_like(ctx)
        torch.testing.assert_close(
            boundary(ctx, sync, True, 0.1), boundary(ctx, sync * 100, True, 0.1)
        )

    # Synthetic stress cases, with BF16 storage and FP32 controller arithmetic.
    near = torch.randn(2, 1, 512) * 0.09 + torch.randn(2, 4, 512) * 1e-4
    spread = torch.tensor([7.0, 14.0, 28.0, 47.6])[:, None] * unit.detach()
    for sample in (near, spread):
        x = sample.bfloat16().requires_grad_()
        out = b(x)
        grad = torch.autograd.grad(out.float().square().mean(), x)[0]
        assert out.dtype == x.dtype and out.isfinite().all() and grad.isfinite().all()


def check_groups(net: MantisTurbo) -> None:
    for muon in (False, True):
        groups = net.param_groups(0.1, use_muon=muon, core_lr_mult=0.7)
        owners = {id(p): g for g in groups for p in g["params"]}
        assert len(owners) == sum(len(g["params"]) for g in groups)
        assert set(owners) == {id(p) for p in net.parameters() if p.requires_grad}
        for name, param in net.compare.named_parameters():
            group = owners[id(param)]
            is_core = muon and name in ("gate.weight", "up.weight", "down.weight")
            assert group["use_muon"] == is_core
            assert group["lr_mult"] == (0.7 if is_core else 1)
            assert group["weight_decay"] == (
                0.05 if is_core else 0 if param.ndim == 1 else 0.1
            )


def check_reference(net: MantisTurbo) -> None:
    ids = torch.randint(2, 8192, (1, 8))
    with torch.no_grad():
        lanes = torch.randn(2, 3, 4, 512)
        after = net.compare(lanes)
        same = lanes[..., :1, :].expand_as(lanes)
        # Reassociated FP32 reductions can leave roundoff at identical lanes.
        torch.testing.assert_close(net.compare(same), same, atol=1e-6, rtol=0)
        assert (net.compare(lanes, mode="uniform") - after).abs().max() > 1e-6
        disturbed = lanes.clone()
        disturbed[1] *= 1e4
        disturbed[0, 1:] *= 1e4
        torch.testing.assert_close(net.compare(disturbed)[0, 0], after[0, 0])

        # Both switches off must recover the exact path of the donor model.
        ref = net.base(ids, r_burrow=3, use_flex_mask=False)[0]
        donor = net(ids, 3, gear="skip", normalize=False, alpha=0)
        torch.testing.assert_close(donor, ref, atol=1e-6, rtol=1e-6)
        assert (net(ids, 3, normalize=False, alpha=0) - donor).abs().max() > 1e-6
        torch.testing.assert_close(
            net(ids, 1, gear="skip_last"), net(ids, 1, gear="skip")
        )
        regular = net(ids, 3)
        for mode in ("skip", "skip_last", "zero_diff", "flip_diff", "uniform"):
            assert (net(ids, 3, gear=mode) - regular).abs().max() > 1e-6, mode
        torch.testing.assert_close(
            net(ids, 3, gear="zero_diff"), net(ids, 3, gear="skip")
        )
        control = MantisTurbo(context_only=True).eval()
        assert control(ids, 2).isfinite().all()

        for cycles in (6, 9, 12):
            full = net(ids, cycles)
            cache = net.base.make_cache(
                max_seq_len=8, device="cpu", dtype=torch.float32
            )
            net(ids[:, :5], 0, cache=cache, prefix_only=True)
            for i in range(5, 8):
                step = net(ids[:, i : i + 1], cycles, cache=cache)
                torch.testing.assert_close(
                    step, full[:, i : i + 1], atol=2e-5, rtol=2e-5
                )
            assert cache.seq_len == 8

        packed = ids.clone()
        packed[:, 3] = net.base.cfg.eos_id
        changed = packed.clone()
        changed[:, 0] = 2 + (changed[:, 0] - 1) % 8190
        changed[:, -1] = 2 + (changed[:, -1] - 1) % 8190
        torch.testing.assert_close(net(packed, 3)[:, 4:7], net(changed, 3)[:, 4:7])

    # Final-exit loss must reach the first B invocation through the next A/B pair.
    states = []
    hook = net.compare.register_forward_hook(lambda _m, _args, out: states.append(out))
    try:
        logits = net(ids[:, :-1], 2)
    finally:
        hook.remove()
    states[0].retain_grad()
    F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten()).backward()
    for name, tensor in [
        *net.compare.named_parameters(),
        ("first B output", states[0]),
        ("A router", net.base.burrow_core.moe.router.weight),
        ("latch", net.base.latch.wk.weight),
        ("embedding", net.base.tok_emb.weight),
    ]:
        grad = tensor.grad
        assert grad is not None and grad.isfinite().all() and grad.abs().max() > 0, name


def pilot_depths(seed: int = 1729) -> tuple[list[int], list[int]]:
    """Return ordered and shuffled cycle counts per optimizer update for the 100M pilot."""
    cfg = Trapdoor24TrainConfig.for_stage("trapdoor24", pilot_scale=0.1)
    batch = cfg.batch_tokens
    # Shuffle equal-token blocks. Each early block spans two half-batch updates.
    assert batch == 2 * cfg.initial_batch_tokens
    ramp, growth, cooldown, end = (
        math.ceil(t / batch)
        for t in (
            cfg.batch_ramp_tokens,
            65_000_000,
            cfg.stable_end_tokens,
            cfg.total_tokens,
        )
    )
    assert math.ceil(cfg.batch_ramp_tokens / cfg.initial_batch_tokens) == 2 * ramp
    early = [6] * growth + [12] * (cooldown - growth)
    n = end - cooldown
    side = round(0.30 * n)
    tail = [6] * side + [9] * (n - 2 * side) + [12] * side
    shuffled = early.copy()
    rng = random.Random(seed)
    rng.shuffle(tail)
    rng.shuffle(shuffled)
    assert Counter(early) == Counter(shuffled)
    assert Counter(tail) == {6: 92, 9: 121, 12: 92}
    assert cooldown - growth == 229

    def expand(depths: list[int]) -> list[int]:
        return (
            [depth for depth in depths[:ramp] for _ in range(2)] + depths[ramp:] + tail
        )

    return expand(early), expand(shuffled)


def report_cost(net: MantisTurbo) -> None:
    cfg, b = net.base.cfg, net.compare
    count = sum(p.numel() for p in net.parameters())
    assert net.base.count_parameters() == cfg.expected_param_count() == 24_833_704
    assert count == 25_652_976
    cache = net.base.make_cache(device="cpu", dtype=torch.bfloat16)
    assert cache.persistent_bytes() == 12 * 1024**2
    print(
        f"{count:,} parameters, {2 * count / 1024**2:.2f} MiB BF16, 12 MiB KV at T=2048"
    )

    # Include QK, a^T P and the two pooled vectors. No 4x4 by 4x512 product.
    k, d = cfg.k_lanes, cfg.d_model
    per_lane = b.qk.weight.numel() + b.read.numel() + b.write.numel()
    active = k * per_lane + 2 * k + 3 * d * d
    b_flops = 6 * (active + k * k * (b.rank + 1) + 2 * k * d)
    assert active == 917_768 and b_flops == 5_534_352
    ordered, shuffled = pilot_depths()
    assert ordered != shuffled and ordered[-305:] == shuffled[-305:]
    print(
        f"{len(ordered)} updates, 229 deep updates before cooldown, "
        f"cooldown exit counts {dict(sorted(Counter(ordered[-305:]).items()))}"
    )
    for length in (512, 2048):

        def trapdoor(steps: int, seq_len: int = length) -> float:
            return cfg.training_flops_per_token(seq_len, steps) / 1e6

        def mantis(cycles: int) -> float:
            return trapdoor(cycles) + cycles * b_flops / 1e6

        print(f"T={length} training MFLOP/token")
        print(" C    T24(C)    Mantis(C)   T24(2C)    savings vs 2C")
        for c in (3, 4, 6, 8, 9, 12):
            saving = 1 - mantis(c) / trapdoor(2 * c)
            print(
                f"{c:2} {trapdoor(c):9.3f} {mantis(c):12.3f} {trapdoor(2 * c):9.3f} {saving:16.2%}"
            )
        # Nominal token shares: 65% shallow, 15% deep, 20% mixed 30/40/30.
        mt = 0.71 * mantis(6) + 0.08 * mantis(9) + 0.21 * mantis(12)
        td = 0.71 * trapdoor(8) + 0.08 * trapdoor(12) + 0.21 * trapdoor(16)
        print(
            f"Pilot: Mantis {mt:.3f}, T24 {td:.3f}, relative difference {mt / td - 1:+.2%}"
        )


def main() -> None:
    torch.manual_seed(1729)
    torch.set_num_threads(1)
    net = MantisTurbo().eval()
    report_cost(net)
    check_groups(net)
    check_controller(net)
    check_reference(net)
    print(
        "Controller, optimizer, schedule, donor, cache, causality and gradient checks passed."
    )


if __name__ == "__main__":
    main()
