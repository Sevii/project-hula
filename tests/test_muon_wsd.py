"""Unit tests for Phase 4 (PrOntoQA capacity/verifier) and Phase 5 (MuonAdamW + ModelEMA)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from scripts.generate_prontoqa_pretrain import (
    PROPERTIES,
    count_unreserved_1hop_capacity,
    generate_pretrain_prontoqa,
)
from shared.muon import MuonAdamW, zeropower_via_newtonschulz5
from shared.optim import ModelEMA


def test_batched_3d_newton_schulz_matches_per_expert_2d() -> None:
    """Verify 3D batched `[E, out, in]` orthogonalization matches independent 2D per-expert slices (< 1e-4)."""
    torch.manual_seed(0)
    g3 = torch.randn(32, 64, 128, dtype=torch.float32)
    out_batched = zeropower_via_newtonschulz5(g3, steps=5)
    out_loop = torch.stack([zeropower_via_newtonschulz5(g3[e], steps=5) for e in range(32)], dim=0)
    max_diff = (out_batched - out_loop).abs().max().item()
    assert max_diff < 1e-4, f"Batched 3D Newton-Schulz diverged from per-expert 2D: {max_diff}"

    # Verify singular-value bulk clusters tightly in [0.65, 1.35] for square and rectangular matrices
    for shape in [(64, 64), (32, 64), (64, 32)]:
        m = torch.randn(*shape)
        orth = zeropower_via_newtonschulz5(m, steps=5)
        svals = torch.linalg.svdvals(orth)
        assert 0.65 <= svals.median().item() <= 1.20
        assert svals.max().item() < 1.35


def test_muon_adamw_step_core_lr_mult_and_checkpoint_resume() -> None:
    torch.manual_seed(42)

    class ToyMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 16)
            self.pre = nn.Linear(16, 16, bias=False)
            self.experts = nn.Parameter(torch.randn(8, 12, 16) * 0.02)
            self.norm = nn.LayerNorm(16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.pre(self.emb(x))
            # Use experts[0] + experts[1]
            e_out = torch.einsum("btd,ed->bte", h, self.experts[0])
            h = h + torch.einsum("bte,ed->btd", e_out, self.experts[0])
            return self.norm(h)

    def make_opt(m: ToyMoE) -> MuonAdamW:
        return MuonAdamW(
            [
                {"params": [m.pre.weight], "use_muon": True, "lr_mult": 1.0},
                {"params": [m.experts], "use_muon": True, "lr_mult": 0.7},
                {"params": [m.emb.weight, m.norm.weight, m.norm.bias], "use_muon": False, "lr_mult": 1.0},
            ],
            muon_lr=0.02,
            adam_lr=4e-4,
        )

    m1 = ToyMoE()
    m2 = ToyMoE()
    m2.load_state_dict(m1.state_dict())
    opt1 = make_opt(m1)
    opt2 = make_opt(m2)

    opt1.set_lrs(adam_lr=3e-4, muon_lr=0.015)
    assert abs(opt1.param_groups[0]["lr"] - 0.015) < 1e-12
    assert abs(opt1.param_groups[1]["lr"] - 0.015 * 0.7) < 1e-12
    assert abs(opt1.param_groups[2]["lr"] - 3e-4) < 1e-12
    opt2.set_lrs(adam_lr=3e-4, muon_lr=0.015)

    # Run 3 steps on m1, snapshot via real torch.save/load serialization after step 1 and resume into m2!
    import io

    inputs = [torch.randint(0, 32, (2, 8)) for _ in range(3)]
    for idx, inp in enumerate(inputs):
        opt1.zero_grad()
        m1(inp).pow(2).mean().backward()
        opt1.step()
        if idx == 0:
            buf = io.BytesIO()
            torch.save({"m": m1.state_dict(), "o": opt1.state_dict()}, buf)
            buf.seek(0)
            snap = torch.load(buf, map_location="cpu", weights_only=False)
            m2.load_state_dict(snap["m"])
            opt2.load_state_dict(snap["o"])
        else:
            opt2.zero_grad()
            m2(inp).pow(2).mean().backward()
            opt2.step()

    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters(), strict=True):
        assert n1 == n2
        assert torch.allclose(p1, p2, atol=1e-6), f"MuonAdamW resume mismatch on {n1}"


def test_model_ema_apply_restore_and_resume() -> None:
    torch.manual_seed(0)
    m = nn.Linear(8, 8, bias=False)
    ema = ModelEMA(m, decay=0.9)
    w0 = m.weight.detach().clone()

    with torch.no_grad():
        m.weight.add_(1.0)
    ema.update(m)
    w1 = m.weight.detach().clone()

    with ema.apply_to(m):
        w_ema = m.weight.detach().clone()
        # EMA should lie strictly between w0 and w1
        assert (w_ema - w0).abs().max().item() > 1e-3
        assert (w_ema - w1).abs().max().item() > 1e-3
    # Restored cleanly!
    assert torch.equal(m.weight, w1)

    ema2 = ModelEMA(m, decay=0.5)
    ema2.load_state_dict(ema.state_dict())
    assert ema2.num_updates == ema.num_updates
    assert torch.equal(ema2.shadow["weight"], ema.shadow["weight"])


def test_prontoqa_1hop_capacity_guard_and_smoke_generation(tmp_path: Path) -> None:
    """Verify exact 19,000 1-hop ceiling assertion (Astra #1) and verifier-checked smoke pairs."""
    import json

    cfg = json.loads(Path("data_build/prontoqa_100k.json").read_text())
    pools = cfg["source"]["concept_pools"]
    nouns = pools["fictional_default"] + pools["irrelevant_concept_names"]
    cap = count_unreserved_1hop_capacity(nouns, list(PROPERTIES))
    assert sum(cap.values()) == 31_635
    assert cap["dev"] == 6_409
    assert cap["test_in_range"] == 6_226
    assert cap["train"] == 19_000

    # Requesting 75,000 unique 1-hop pairs MUST fail immediately with ValueError!
    with pytest.raises(ValueError, match="exceeds unreserved 1-hop family capacity"):
        generate_pretrain_prontoqa(tmp_path / "fail", {1: 75_000, 2: 100, 3: 100})

    # Smoke generation with full solver verification on every single pair
    summary = generate_pretrain_prontoqa(
        tmp_path / "ok",
        {1: 20, 2: 30, 3: 30},
        verify_sample=80,
    )
    assert summary["total_unique_pairs"] == 80
    assert summary["verified_with_solver"] == 80
    assert (tmp_path / "ok/train_full_pairs.jsonl.zst").exists()
    assert (tmp_path / "ok/train_easy_pairs.jsonl.zst").exists()
