"""CPU reference for the Kestrel-25M concept. Run with:
  uv run --no-sync python -m scripts.check_kestrel25

Verifies the improved Kestrel FFN in isolation and accounts for the rest via
the live Trapdoor24Transformer:
  - 32 width-256 specialists, top-4 selected once (4-vector simplex)
  - Shift-invariant bounded router prior: 2 * tanh((s_sel - mean(s_sel)) / 2)
  - Gate-aligned per-group 4-way softmax mixing + FiLM (shift + scale) modulation
  - Separate w_gate/w_up parameters (Muon-clean) and 1D gains (no decay / no Muon)
  - Exact parameter count, gradient flow, permutation/shift invariance, kill-switch,
    and simulated per-depth 1D NVFP4 rounding.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from models.trapdoor24.config import Trapdoor24ModelConfig
from models.trapdoor24.model import Trapdoor24Transformer, parameter_free_rms


def nvfp4_roundtrip(x: torch.Tensor, global_scale: float) -> torch.Tensor:
    """CPU numerical oracle for 1D NVFP4 along K with a fixed FP32 global scale."""
    assert x.ndim == 2 and x.shape[1] % 16 == 0 and global_scale > 0
    groups = x.float().reshape(x.shape[0], -1, 16)
    local = groups.abs().amax(-1, keepdim=True) / (6.0 * global_scale)
    scale = local.clamp_max(448.0).to(torch.float8_e4m3fn).float() * global_scale
    mags = groups.abs() / torch.where(scale > 0, scale, 1.0)
    levels = x.new_tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
    mid = (levels[:-1] + levels[1:]) / 2.0
    idx = torch.bucketize(mags, mid)
    # Ties to even E2M1 code.
    idx = idx + ((idx % 2 == 1) & (mags == mid[idx.clamp_max(6)]) & (idx < 7)).long()
    return (groups.sign() * levels[idx] * scale).reshape_as(x)


class Kestrel25FFN(nn.Module):
    """Compute 4 private specialist basis vectors once per token, then mix them
    in the gate coordinate basis on every Burrow step via FiLM modulation."""

    def __init__(
        self,
        d_model: int = 512,
        n_experts: int = 32,
        d_expert: int = 256,
        top_k: int = 4,
        d_ff: int = 512,
        group_size: int = 64,
        prior_bound: float = 2.0,
        init_gain: float = 0.1,
    ) -> None:
        super().__init__()
        assert d_ff % group_size == 0
        self.d_model = d_model
        self.n_experts = n_experts
        self.d_expert = d_expert
        self.top_k = top_k
        self.d_ff = d_ff
        self.group_size = group_size
        self.n_groups = d_ff // group_size
        self.prior_bound = prior_bound

        # One-time sparse specialist setup (skipped when R_burrow == 0).
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.register_buffer("balance_bias", torch.zeros(n_experts, dtype=torch.float32))
        # Separate gate/up weights so Muon orthogonalizes them identically to Trapdoor24;
        # concatenate along dim=1 on the fly (or cache per step) for grouped_mm.
        self.expert_w_gate = nn.Parameter(torch.empty(n_experts, d_expert, d_model))
        self.expert_w_up = nn.Parameter(torch.empty(n_experts, d_expert, d_model))
        self.expert_w_down = nn.Parameter(torch.empty(n_experts, d_ff, d_expert))

        # Recurrent dense SwiGLU (L2-resident: 1.50 MiB BF16 at d_ff=512).
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

        # Strictly 1D gains so param_groups() excludes them from weight decay & Muon.
        self.gain_shift = nn.Parameter(torch.full((self.n_groups,), init_gain))
        self.gain_scale = nn.Parameter(torch.full((self.n_groups,), init_gain))

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        init_std = 0.02
        resid_std = init_std / math.sqrt(44.0)  # matches Trapdoor24 residual_init_std
        for w in (
            self.router.weight,
            self.expert_w_gate,
            self.expert_w_up,
            self.expert_w_down,
            self.w_gate.weight,
            self.w_up.weight,
        ):
            nn.init.normal_(w, mean=0.0, std=init_std)
        nn.init.normal_(self.w_down.weight, mean=0.0, std=resid_std)

    def prepare(self, h_sync: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reference FP32 specialist setup for [N, d_model]. Runs once before the Burrow loop."""
        h = parameter_free_rms(h_sync)
        s_raw = self.router(h).float()
        idx = (s_raw + self.balance_bias).topk(self.top_k, dim=-1).indices
        s_sel = s_raw.gather(-1, idx)
        # Shift-invariant, bounded prior in (-prior_bound, +prior_bound).
        s_centered = s_sel - s_sel.mean(dim=-1, keepdim=True)
        s_prior = self.prior_bound * torch.tanh(s_centered / self.prior_bound)

        # Tiny-input reference gather (GPU path uses sorted F.grouped_mm on fused [w_gate; w_up]).
        h_in = h[:, None, :, None]
        g_e = (self.expert_w_gate[idx] @ h_in).squeeze(-1)
        u_e = (self.expert_w_up[idx] @ h_in).squeeze(-1)
        raw = (self.expert_w_down[idx] @ (F.silu(g_e) * u_e).unsqueeze(-1)).squeeze(-1)
        codes = torch.tanh(parameter_free_rms(raw)).reshape(-1, self.top_k, self.n_groups, self.group_size)
        return codes, s_prior, idx

    def forward(
        self,
        z: torch.Tensor,
        codes: torch.Tensor,
        s_prior: torch.Tensor,
        *,
        freeze_p: torch.Tensor | None = None,
        uniform_p: bool = False,
        disable_conditioning: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one Burrow FFN step. `z` is the post-fetch, mlp_norm'd state [N, d_model]."""
        # Fused W_gu matmul in production; separate weights here for Muon parity.
        w_gu = torch.cat((self.w_gate.weight, self.w_up.weight), dim=0)
        gate, up = F.linear(z, w_gu).chunk(2, dim=-1)

        if disable_conditioning:
            p_dummy = torch.full(
                (z.shape[0], self.top_k, self.n_groups),
                1.0 / self.top_k,
                dtype=torch.float32,
                device=z.device,
            )
            return self.w_down(F.silu(gate) * up), p_dummy

        # Compute 4-way mixing weights in the gate coordinate basis (same basis as `codes`).
        g_view = gate.reshape(-1, self.n_groups, self.group_size)
        g_hat = parameter_free_rms(g_view).float()  # per-group RMSNorm over 64 channels
        dots = torch.einsum("ngd,nkgd->nkg", g_hat, codes.float()) / math.sqrt(self.group_size)
        logits = s_prior.float().unsqueeze(-1) + dots

        if freeze_p is not None:
            p = freeze_p
        elif uniform_p:
            p = torch.full_like(logits, 1.0 / self.top_k)
        else:
            p = F.softmax(logits, dim=1)

        mix = torch.einsum("nkg,nkgd->ngd", p, codes.float())
        shift = (self.gain_shift.float().view(1, self.n_groups, 1) * mix).reshape_as(gate).to(gate.dtype)
        scale = (1.0 + self.gain_scale.float().view(1, self.n_groups, 1) * mix).reshape_as(up).to(up.dtype)
        act = F.silu(gate + shift) * (up * scale)
        return self.w_down(act), p


def check_param_group_hygiene(block: Kestrel25FFN) -> None:
    """Verify Trapdoor24's param_groups() heuristics classify Kestrel params cleanly."""
    for name, p in block.named_parameters():
        is_gain = "gain" in name
        if is_gain:
            assert p.ndim == 1, f"{name} must be 1D so it is excluded from weight decay & Muon"
        else:
            assert p.ndim >= 2, f"{name} expected matrix/expert tensor"
        if "router" in name:
            assert p.shape == (block.n_experts, block.d_model)
    assert block.w_gate.weight.shape == (block.d_ff, block.d_model)
    assert block.w_up.weight.shape == (block.d_ff, block.d_model)
    assert block.expert_w_gate.shape == (block.n_experts, block.d_expert, block.d_model)
    assert block.expert_w_up.shape == (block.n_experts, block.d_expert, block.d_model)


def check_block(block: Kestrel25FFN) -> None:
    n = 4
    h = torch.randn(n, block.d_model, requires_grad=True)
    codes, s_prior, idx = block.prepare(h)
    z = torch.randn(n, block.d_model)
    y, p = block(z, codes, s_prior)

    with torch.no_grad():
        # 1. Permutation invariance over the 4 selected specialists.
        perm = torch.tensor([2, 0, 3, 1])
        y_perm, p_perm = block(z, codes[:, perm], s_prior[:, perm])
        torch.testing.assert_close(y, y_perm, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(p[:, perm], p_perm, atol=1e-6, rtol=1e-6)

        # 2. Router constant-shift invariance and bounded prior under extreme router logits.
        s_raw = block.router(parameter_free_rms(h)).float()
        s_sel = s_raw.gather(-1, idx)
        s_shifted = s_sel + 50.0
        prior_orig = block.prior_bound * torch.tanh((s_sel - s_sel.mean(-1, keepdim=True)) / block.prior_bound)
        prior_shift = block.prior_bound * torch.tanh((s_shifted - s_shifted.mean(-1, keepdim=True)) / block.prior_bound)
        torch.testing.assert_close(prior_orig, prior_shift, atol=1e-5, rtol=1e-5)
        prior_huge = block.prior_bound * torch.tanh((s_sel * 1e4 - (s_sel * 1e4).mean(-1, keepdim=True)) / block.prior_bound)
        assert prior_huge.abs().max().item() <= block.prior_bound + 1e-6

        # 3. Token isolation: huge perturbation to other tokens leaves token 0 bit-exact.
        other = h.clone()
        other[1:] = torch.randn_like(other[1:]) * 1e4
        y_other, _ = block(z, *block.prepare(other)[:2])
        torch.testing.assert_close(y[0], y_other[0], atol=1e-6, rtol=1e-6)

        # 4. Dynamic mixing actually responds to state changes across steps.
        _, p2 = block(z + 2.0 * torch.randn_like(z), codes, s_prior)
        assert (p2 - p).abs().mean().item() > 1e-3

    # 5. Full BPTT gradient flow across two distinct steps reusing the same 4 codes.
    y2, _ = block(z + y, codes, s_prior)
    y2.square().mean().backward()
    for name, tensor in [("h", h), *block.named_parameters()]:
        assert tensor.grad is not None, f"Missing grad for {name}"
        assert tensor.grad.isfinite().all(), f"Non-finite grad for {name}"
        assert tensor.grad.abs().max().item() > 0.0, f"Zero grad for {name}"

    # 6. Zero-gain kill-switch matches pure unconditioned SwiGLU.
    with torch.no_grad():
        y_off, _ = block(z, codes, s_prior, disable_conditioning=True)
        saved_shift = block.gain_shift.clone()
        saved_scale = block.gain_scale.clone()
        block.gain_shift.zero_()
        block.gain_scale.zero_()
        y_zero_gain, _ = block(z, codes, s_prior)
        block.gain_shift.copy_(saved_shift)
        block.gain_scale.copy_(saved_scale)
        torch.testing.assert_close(y_off, y_zero_gain, atol=1e-6, rtol=1e-6)


@torch.no_grad()
def check_nvfp4(block: Kestrel25FFN) -> None:
    # Ties-to-even, zero block, non-unit global scale.
    x = torch.tensor([[0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0]])
    x = torch.cat((x, -x, torch.zeros(1, 16)), dim=1)
    rounded = nvfp4_roundtrip(x, 0.125)
    torch.testing.assert_close(
        rounded[0, :8], torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0])
    )
    torch.testing.assert_close(rounded[0, 8:16], -rounded[0, :8])
    assert rounded[0, 16:].count_nonzero() == 0

    # Fused 512 -> 1024 dense projection with per-depth global scales and row isolation.
    w_gu = torch.cat((block.w_gate.weight, block.w_up.weight), dim=0)
    w4 = nvfp4_roundtrip(w_gu, w_gu.abs().max().item() / (448.0 * 6.0))
    z_step1 = torch.randn(4, 512)
    z_step12 = torch.randn(4, 512) * 3.0  # different dynamic range at deeper loop step
    g_scale_1 = 4.0 / (448.0 * 6.0)
    g_scale_12 = 12.0 / (448.0 * 6.0)
    z1_4 = nvfp4_roundtrip(z_step1, g_scale_1)
    z12_4 = nvfp4_roundtrip(z_step12, g_scale_12)
    y1 = F.linear(z1_4, w4)
    y12 = F.linear(z12_4, w4)
    assert y1.isfinite().all() and y12.isfinite().all()

    # Cross-row outlier isolation under fixed global scale.
    z_disturbed = z_step1.clone()
    z_disturbed[1:] *= 1e4
    z1_4_d = nvfp4_roundtrip(z_disturbed, g_scale_1)
    assert torch.equal(z1_4[0], z1_4_d[0])
    torch.testing.assert_close(y1[0], F.linear(z1_4_d, w4)[0])


def main() -> None:
    torch.manual_seed(1729)
    cfg = Trapdoor24ModelConfig()
    base = Trapdoor24Transformer(cfg)
    assert base.count_parameters() == cfg.expected_param_count() == 24_833_704
    old = base.burrow_core.moe

    block = Kestrel25FFN()
    check_param_group_hygiene(block)
    check_block(block)
    check_nvfp4(block)

    retained = base.count_parameters() - sum(p.numel() for p in old.parameters())
    total_25 = retained + sum(p.numel() for p in block.parameters())
    assert retained == 11_824_808
    assert total_25 == 25_210_552

    block_64 = Kestrel25FFN(n_experts=64)
    total_38 = retained + sum(p.numel() for p in block_64.parameters())
    assert total_38 == 37_809_848

    old_step = cfg.active_non_emb_params(2) - cfg.active_non_emb_params(1)
    old_ffn = old.router.weight.numel() + (
        3 * cfg.d_model * cfg.d_expert * (cfg.n_shared_experts + cfg.top_k)
    )
    setup = block.router.weight.numel() + block.top_k * (
        block.expert_w_gate[0].numel()
        + block.expert_w_up[0].numel()
        + block.expert_w_down[0].numel()
    )
    new_step = (
        old_step
        - old_ffn
        + block.w_gate.weight.numel()
        + block.w_up.weight.numel()
        + block.w_down.weight.numel()
        + block.gain_shift.numel()
        + block.gain_scale.numel()
    )
    assert (old_step, setup, new_step) == (1_789_284, 1_589_248, 1_363_316)

    print(
        f"All Kestrel-25M checks passed. "
        f"Kestrel-25M = {total_25:,} params ({total_25 * 2 / 1024**2:.2f} MiB BF16) | "
        f"E=64 scale-up = {total_38:,} params ({total_38 * 2 / 1024**2:.2f} MiB BF16)"
    )
    print(
        "R   Burrow reduction   Total reduction   Trapdoor MFLOP/tok   Kestrel-25M MFLOP/tok  (T=2048)"
    )
    for r in (1, 4, 8, 12, 16, 24):
        saved = r * (old_step - new_step) - setup
        before = cfg.training_flops_per_token(2048, r)
        after = before - 6 * saved
        tot_red = (before - after) / before
        print(
            f"{r:2} {saved / (r * old_step):17.2%} {tot_red:16.2%} "
            f"{before / 1e6:20.3f} {after / 1e6:22.3f}"
        )


if __name__ == "__main__":
    main()
