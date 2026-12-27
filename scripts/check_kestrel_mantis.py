"""Executable Kestrel-Mantis concept. Run with uv run --no-sync python -m scripts.check_kestrel_mantis."""

from __future__ import annotations

from collections import Counter

import torch

from models.kestrel25.config import Kestrel25ModelConfig
from models.kestrel25.model import Kestrel25Transformer
from models.mantis_turbo.config import (
    PAIRED_TRAPDOOR_MAP,
    MantisTurboModelConfig,
    MantisTurboTrainConfig,
)
from models.mantis_turbo.model import CompareLanes
from shared.kernels.registry import KernelConfig, list_custom_kernels

CUSTOM_OPS = (
    "trapdoor_sinkhorn",
    "trapdoor_mhc_scatter_combine",
    "trapdoor_mhc_mix_writeback",
    "kestrel_film_swiglu",
    "mantis_compare_prep",
    "mantis_compare_writeback",
    "mantis_compare_decode",
)


class KestrelMantisReference(Kestrel25Transformer):
    """Keep Kestrel's exit and use r_burrow as the number of complete A/B cycles."""

    ARCH = "kestrel_mantis"

    def __init__(self, *, custom: bool = False, context_only: bool = False) -> None:
        kernels = KernelConfig(overrides={op: "custom" for op in CUSTOM_OPS} if custom else {})
        super().__init__(Kestrel25ModelConfig(default_eval_burrow=9, max_train_burrow=12), kernels)
        self.compare = CompareLanes(MantisTurboModelConfig(compare_context_only=context_only))
        self.skip_b = False
        self.capture_p: list[torch.Tensor] | None = None

    def _burrow_step(self, *args, **kwargs):
        # The parent prepares the four codes once, outside its checkpointed loop.
        lanes, p, stats = super()._burrow_step(*args, **kwargs)
        if self.capture_p is not None:
            assert p is not None, "Only capture mixture weights on the reference path"
            self.capture_p.append(p.detach().clone())
        if not self.skip_b:
            backend = self.kernels.backend_for
            lanes, _ = self.compare(
                lanes,
                swiglu_backend=backend("swiglu"),
                prep_backend=backend("mantis_compare_prep"),
                writeback_backend=backend("mantis_compare_writeback"),
                decode_backend=backend("mantis_compare_decode"),
            )
        return lanes, p, stats

    def param_groups(self, weight_decay, *, use_muon=False, muon_weight_decay=0.05, core_lr_mult=1.0):
        groups = super().param_groups(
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


@torch.no_grad()
def check_cycle(model: KestrelMantisReference, ids: torch.Tensor) -> None:
    donor = Kestrel25Transformer(Kestrel25ModelConfig()).eval()
    donor.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("compare.")})
    torch.testing.assert_close(model(ids, r_burrow=0)[0], donor(ids, r_burrow=0)[0], rtol=0, atol=0)
    model.skip_b = True
    model.capture_p = []
    baseline = model(ids, r_burrow=2)[0]
    torch.testing.assert_close(baseline, donor(ids, r_burrow=2)[0], rtol=0, atol=0)
    original = model.capture_p
    model.skip_b = False
    model.capture_p = []
    with_b = model(ids, r_burrow=2)[0]
    first, second = model.capture_p
    model.capture_p = None
    torch.testing.assert_close(first, original[0], rtol=0, atol=0)
    assert not torch.equal(second, original[1]) and not torch.equal(with_b, baseline)
    model.capture_p = []
    model(ids, r_burrow=2, freeze_p=True)
    torch.testing.assert_close(model.capture_p[1], first, rtol=0, atol=0)
    model.capture_p = None
    control = KestrelMantisReference(context_only=True).eval()
    control.load_state_dict(model.state_dict(), strict=True)
    assert control.count_parameters() == model.count_parameters()
    context_logits = control(ids, r_burrow=2)[0]
    assert context_logits.isfinite().all() and not torch.equal(context_logits, with_b)
    print(
        f"Random initialization, cycle 2 mean |p_with_B - p_skip_B| = {(second - original[1]).abs().mean():.3g}"
    )

    # The prefix populates the same cache regardless of the eventual depth.
    cache = model.make_cache(device="cpu", dtype=torch.float32)
    model.reset_load_stats()
    prefix = model(ids[:, :-1], r_burrow=0, cache=cache, prefix_only=True, track_load=True)[0]
    assert prefix is None and cache.seq_len == ids.size(1) - 1
    assert model.kestrel_ffn._load_total.item() == 0
    last = model(ids[:, -1:], r_burrow=9, cache=cache, track_load=True)[0]
    assert model.kestrel_ffn._load_total.item() == 4
    full = model(ids, r_burrow=9, intra_doc_mask=False)[0]
    torch.testing.assert_close(last, full[:, -1:], atol=1e-5, rtol=1e-5)
    packed = ids.clone()
    packed[:, 2] = model.cfg.eos_id
    suffix = model(packed, r_burrow=2)[0][:, 3:]
    packed[:, :2] += 1
    torch.testing.assert_close(suffix, model(packed, r_burrow=2)[0][:, 3:])


def check_backward(model: KestrelMantisReference, ids: torch.Tensor) -> None:
    model.train()
    for use_muon in (False, True):
        groups = model.param_groups(0.1, use_muon=use_muon, core_lr_mult=0.7)
        assert Counter(id(p) for g in groups for p in g["params"]) == Counter(map(id, model.parameters()))
    model.cfg.grad_checkpoint_burrow = True
    model.reset_load_stats()
    _, loss, _ = model(ids[:, :-1], targets=ids[:, 1:], r_burrow=3, track_load=True)
    assert loss is not None and loss.isfinite()
    loss.backward()
    assert model.kestrel_ffn._load_total.item() == 4 * (ids.size(1) - 1)
    for name, param in model.named_parameters():
        if name.startswith(("compare.", "kestrel_ffn.")):
            grad = param.grad
            assert grad is not None and grad.isfinite().all() and grad.abs().max() > 0, name


def print_budget() -> None:
    train = MantisTurboTrainConfig()
    train.apply_pilot_scale(0.1)
    depths = train.build_depth_schedule().depths
    tokens = Counter()
    seen = 0
    for c in depths:
        n = train.current_batch_tokens(seen)
        tokens[c] += n
        seen += n
    assert len(depths) == 1984 and seen == 100_007_936
    k, m = Kestrel25ModelConfig(), MantisTurboModelConfig()
    print("T=2048 training MFLOP/token    Kestrel    Mantis    Hybrid")
    totals = [0.0] * 3
    for c, r in PAIRED_TRAPDOOR_MAP.items():
        hybrid = k.training_flops_per_token(2048, c) + c * m.compare_flops_per_token()
        costs = (
            k.training_flops_per_token(2048, r),
            m.training_flops_per_token(2048, c),
            hybrid,
        )
        print(f"R={r:2} vs C={c:2}                 " + "".join(f"{v / 1e6:10.3f}" for v in costs))
        totals = [total + v * tokens[c] for total, v in zip(totals, costs, strict=True)]
    print("100M pilot, token-weighted   " + "".join(f"{v / seen / 1e6:10.3f}" for v in totals))


def main() -> None:
    torch.manual_seed(1729)
    torch.set_num_threads(2)
    model = KestrelMantisReference().eval()
    assert set(CUSTOM_OPS) <= set(list_custom_kernels())
    b_params = sum(p.numel() for p in model.compare.parameters())
    assert b_params == MantisTurboModelConfig().compare_param_count() == 819_272
    assert model.count_parameters() == model.cfg.expected_param_count() + b_params == 26_029_824
    assert model.make_cache(device="cpu", dtype=torch.bfloat16).persistent_bytes() == 12 * 1024**2
    print_budget()
    ids = torch.randint(2, model.cfg.vocab_size - 1, (1, 7))
    check_cycle(model, ids)
    check_backward(model, ids)
    print("Kestrel-Mantis CPU checks passed. 26,029,824 parameters, 12 MiB BF16 KV. CUDA kernels untested.")


if __name__ == "__main__":
    main()
