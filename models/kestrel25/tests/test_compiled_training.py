"""Compare ten compiled Muon warmup updates with only FiLM dispatch changed."""

import unittest

import torch

from models.kestrel25.bench import _kestrel_kernels
from models.kestrel25.config import Kestrel25TrainConfig
from models.kestrel25.model import Kestrel25Transformer
from shared.muon import MuonAdamW
from shared.optim import weighted_cross_entropy_sum_and_z_loss


def _losses(backend: str) -> list[float]:
    cfg = Kestrel25TrainConfig()
    torch.manual_seed(cfg.seed)
    kernels = _kestrel_kernels("custom")
    kernels.overrides["kestrel_film_swiglu"] = backend
    raw = Kestrel25Transformer(cfg.model, kernels).cuda()
    model = torch.compile(raw)
    opt = MuonAdamW(
        raw.param_groups(
            cfg.weight_decay,
            use_muon=True,
            muon_weight_decay=cfg.muon_weight_decay,
            core_lr_mult=cfg.core_lr_mult,
        ),
        muon_lr=cfg.muon_lr,
        adam_lr=cfg.peak_lr,
        adam_betas=(cfg.beta1, cfg.beta2),
        adam_eps=cfg.adam_eps,
        adam_weight_decay=cfg.weight_decay,
        muon_weight_decay=cfg.muon_weight_decay,
    )
    rng = torch.Generator(device="cuda").manual_seed(cfg.seed)
    shape = (cfg.micro_batch_size, cfg.seq_len)
    weights = torch.ones(shape, device="cuda")
    losses = []
    for i in range(10):
        seen = i * cfg.initial_batch_tokens
        adam, muon = cfg.lr_at_tokens(seen)
        opt.set_lrs(adam_lr=adam, muon_lr=muon)
        raw.reset_load_stats()
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(cfg.initial_batch_tokens // weights.numel()):
            x = torch.randint(
                2, cfg.model.vocab_size, shape, device="cuda", generator=rng
            )
            x[:, 83::84] = cfg.model.eos_id
            y = torch.randint(
                2, cfg.model.vocab_size, shape, device="cuda", generator=rng
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _, _ = model(
                    x, r_burrow=8, track_load=True, active_mask=weights > 0
                )
            ce, _, _, z = weighted_cross_entropy_sum_and_z_loss(
                logits, y, weights, z_loss_coeff=cfg.z_loss_coeff
            )
            ((ce + z) / cfg.initial_batch_tokens).backward()
            total += ce.item() / cfg.initial_batch_tokens
        torch.nn.utils.clip_grad_norm_(
            raw.parameters(), cfg.grad_clip, error_if_nonfinite=True
        )
        opt.step()
        raw.update_load_balance_biases(cfg.load_balance_eta_at_tokens(seen))
        losses.append(total)
    print(backend, losses, flush=True)
    return losses


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestCompiledTraining(unittest.TestCase):
    def test_fused_loss_parity(self):
        ref = _losses("torch")
        fused = _losses("custom")
        delta = max(abs(a - b) for a, b in zip(ref, fused, strict=True))
        print(
            f"Max absolute loss difference over ten updates = {delta:.8g}", flush=True
        )
        self.assertLess(delta, 1e-3)
