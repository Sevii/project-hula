"""CPU reference for the Kestrel-38M concept. Run with python -m scripts.check_kestrel38.

Checks the proposed FFN in isolation and accounts for the rest via the real
Trapdoor model. The explicit expert gathers are for tiny reference inputs only.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from models.trapdoor24.config import Trapdoor24ModelConfig
from models.trapdoor24.model import Trapdoor24Transformer, parameter_free_rms


def nvfp4_roundtrip(x, global_scale):
    """CPU numerical oracle for 1D NVFP4, with an externally fixed FP32 scale.

    Simulate quantize/dequantize along K. No packed layout or hardware timing.
    """
    assert x.ndim == 2 and x.shape[1] % 16 == 0 and global_scale > 0
    groups = x.float().reshape(x.shape[0], -1, 16)
    local = groups.abs().amax(-1, keepdim=True) / (6 * global_scale)
    scale = local.clamp_max(448).to(torch.float8_e4m3fn).float() * global_scale
    mags = groups.abs() / torch.where(scale > 0, scale, 1.0)
    levels = x.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
    mid = (levels[:-1] + levels[1:]) / 2
    idx = torch.bucketize(mags, mid)
    # Exact halfway values go to the even E2M1 code.
    idx += ((idx % 2 == 1) & (mags == mid[idx.clamp_max(6)]) & (idx < 7)).long()
    return (groups.sign() * levels[idx] * scale).reshape_as(x)


@torch.no_grad()
def check_nvfp4(block):
    # Non-unit global scale, a zero block and all rounding boundaries.
    x = torch.tensor([[0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0]])
    x = torch.cat((x, -x, torch.zeros(1, 16)), dim=1)
    rounded = nvfp4_roundtrip(x, 0.125)
    torch.testing.assert_close(
        rounded[0, :8], torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0])
    )
    torch.testing.assert_close(rounded[0, 8:16], -rounded[0, :8])
    assert rounded[0, 16:].count_nonzero() == 0

    # Exercise the actual 512 -> 1024 dense projection with both operands
    # rounded. A large outlier in another row must not alter the first row.
    w = block.gu.weight
    w4 = nvfp4_roundtrip(w, w.abs().max().item() / (448 * 6))
    z = torch.randn(4, 512)
    z4 = nvfp4_roundtrip(z, 4 / (448 * 6))
    y = F.linear(z4, w4)
    z[1:] *= 1e4
    disturbed = nvfp4_roundtrip(z, 4 / (448 * 6))
    assert y.isfinite().all() and torch.equal(z4[0], disturbed[0])
    torch.testing.assert_close(y[0], F.linear(disturbed, w4)[0])


class KestrelFFN(nn.Module):
    """Compute two private control vectors once, then reuse them for all steps."""

    def __init__(self):
        super().__init__()
        self.router = nn.Linear(512, 32, bias=False)
        self.register_buffer("balance", torch.zeros(32))
        self.expert_gu = nn.Parameter(torch.empty(32, 1024, 512))
        self.expert_down = nn.Parameter(torch.empty(32, 512, 512))
        self.gu = nn.Linear(512, 1024, bias=False)
        self.down = nn.Linear(512, 512, bias=False)
        self.gain = nn.Parameter(torch.full((8, 1), math.atanh(0.1)))
        for w in (self.router.weight, self.expert_gu, self.expert_down, self.gu.weight):
            nn.init.normal_(w, std=0.02)
        nn.init.normal_(self.down.weight, std=0.02 / math.sqrt(44))

    def prepare(self, h_sync):
        """Reference FP32 calculation for a small matrix of [tokens, 512]."""
        h = parameter_free_rms(h_sync)
        logits = self.router(h)
        ids = (logits + self.balance).topk(2, dim=-1).indices
        scores = logits.gather(1, ids)
        gu = (self.expert_gu[ids] @ h[:, None, :, None]).squeeze(-1)
        gate, up = gu.chunk(2, dim=-1)
        value = (self.expert_down[ids] @ (F.silu(gate) * up).unsqueeze(-1)).squeeze(-1)
        codes = parameter_free_rms(value).tanh().reshape(-1, 2, 8, 64)
        return codes, scores

    def forward(self, z, codes, scores):
        """z is the current normalized state after prompt attention."""
        a, b = codes.unbind(dim=1)
        delta = a - b
        p = torch.sigmoid(
            (z.reshape(-1, 8, 64) * delta).sum(-1) / 8 + (scores[:, :1] - scores[:, 1:])
        )
        offset = self.gain.tanh() * (b + p.unsqueeze(-1) * delta)
        gate, up = self.gu(z).chunk(2, dim=-1)
        return self.down(F.silu(gate + offset.flatten(1)) * up)


def check_block(block):
    h = torch.randn(4, 512, requires_grad=True)
    codes, scores = block.prepare(h)
    z = torch.randn_like(h)
    y = block(z, codes, scores)
    # Independent two-way softmax oracle, including a sentinel perturbation
    # to other tokens that must not change the first token's output.
    with torch.no_grad():
        dots = torch.einsum("ngd,nigd->nig", z.reshape(4, 8, 64), codes) / 8
        probs = (scores.unsqueeze(-1) + dots).softmax(dim=1)
        mix = (probs.unsqueeze(-1) * codes).sum(dim=1)
        gate, up = block.gu(z).chunk(2, dim=-1)
        ref = block.down(F.silu(gate + (block.gain.tanh() * mix).flatten(1)) * up)
        torch.testing.assert_close(y, ref)
        torch.testing.assert_close(y, block(z, codes.flip(1), scores.flip(1)))
        other = h.clone()
        other[1:] = torch.randn_like(other[1:]) * 1e4
        torch.testing.assert_close(y[0], block(z, *block.prepare(other))[0])
    # Reuse the original pair through a second, different state.
    block(z + y, codes, scores).square().mean().backward()
    for x in (h, *block.parameters()):
        assert x.grad is not None and x.grad.isfinite().all() and x.grad.abs().max() > 0


def main():
    torch.manual_seed(1729)
    cfg = Trapdoor24ModelConfig()
    base = Trapdoor24Transformer(cfg)
    assert base.count_parameters() == cfg.expected_param_count() == 24_833_704
    old = base.burrow_core.moe
    block = KestrelFFN()
    retained = base.count_parameters() - sum(p.numel() for p in old.parameters())
    total = retained + sum(p.numel() for p in block.parameters())
    assert total == 37_793_456
    check_block(block)
    check_nvfp4(block)
    print(f"FFN and simulated NVFP4 checks passed. Kestrel parameters = {total:,}")

    old_step = cfg.active_non_emb_params(2) - cfg.active_non_emb_params(1)
    old_ffn = old.router.weight.numel() + (
        3 * cfg.d_model * cfg.d_expert * (cfg.n_shared_experts + cfg.top_k)
    )
    setup = block.router.weight.numel() + 2 * (
        block.expert_gu[0].numel() + block.expert_down[0].numel()
    )
    new_step = (
        old_step
        - old_ffn
        + block.gu.weight.numel()
        + block.down.weight.numel()
        + block.gain.numel()
    )
    assert (old_step, setup, new_step) == (1_789_284, 1_589_248, 1_363_308)
    print(
        "R   Burrow reduction   Trapdoor MFLOP/tok   Kestrel MFLOP/tok  (training estimate, T=2048)"
    )
    for r in (1, 4, 8, 12, 16):
        saved = r * (old_step - new_step) - setup
        before = cfg.training_flops_per_token(2048, r)
        after = before - 6 * saved
        print(
            f"{r:2} {saved / (r * old_step):17.2%} {before / 1e6:20.3f} {after / 1e6:19.3f}"
        )


if __name__ == "__main__":
    main()
