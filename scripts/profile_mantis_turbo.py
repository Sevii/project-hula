"""Profile Mantis-Turbo training (B=4, T=2048, C=12) and decode (B=1,32, C=12) on CUDA."""

from __future__ import annotations

import time
import torch
from torch.profiler import ProfilerActivity, profile

from models.mantis_turbo.bench import CUSTOM_OVERRIDES
from models.mantis_turbo.config import MantisTurboModelConfig, MantisTurboTrainConfig
from models.mantis_turbo.model import MantisTurboTransformer
from shared.kernels.registry import KernelConfig
from shared.optim import weighted_cross_entropy_sum_and_z_loss


def _sync() -> None:
    torch.cuda.synchronize()


def _ms(fn, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    _sync()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    _sync()
    return s.elapsed_time(e) / iters


def profile_train() -> None:
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.cache_size_limit = 32

    kcfg = KernelConfig(default="torch", overrides=dict(CUSTOM_OVERRIDES))
    tcfg = MantisTurboTrainConfig.for_stage("mantis_turbo")
    raw = MantisTurboTransformer(tcfg.model, kcfg).to(device)
    model = torch.compile(raw)

    b, t, cycles = 4, 2048, 12
    x = torch.randint(2, tcfg.model.vocab_size, (b, t), device=device)
    y = torch.randint(2, tcfg.model.vocab_size, (b, t), device=device)
    w = torch.ones((b, t), dtype=torch.float32, device=device)

    def _step():
        raw.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, _, _ = model(x, targets=None, cycles=cycles, track_load=True)
        ce, _, _, z = weighted_cross_entropy_sum_and_z_loss(logits, y, w, z_loss_coeff=tcfg.z_loss_coeff)
        (ce / (b * t) + z / (b * t)).backward()

    for _ in range(3):
        _step()
    _sync()
    t_full = _ms(_step, warmup=2, iters=10)
    print(f"\n=== TRAIN COMPILED (B={b}, T={t}, C={cycles}) ===\n  1 microbatch fwd+bwd: {t_full:.2f} ms")

    with profile(activities=[ProfilerActivity.CUDA], record_shapes=False) as prof:
        _step()
        _sync()
    print("\nTop 25 CUDA kernels (compiled train fwd+bwd):")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25))

    # Isolated CompareLanes (Gear B) fwd+bwd micro-profile (eager & compiled)
    lanes = torch.randn((b, t, 4, 512), device=device, dtype=torch.bfloat16, requires_grad=True)
    comp = raw.compare
    comp_c = torch.compile(comp)

    def _comp_eager():
        lanes.grad = None
        comp.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out, _ = comp(lanes)
        out.sum().backward()

    def _comp_compiled():
        lanes.grad = None
        comp.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out, _ = comp_c(lanes)
        out.sum().backward()

    t_ce = _ms(_comp_eager, warmup=5, iters=30)
    t_cc = _ms(_comp_compiled, warmup=5, iters=30)
    print(
        f"\nIsolated CompareLanes (B={b}, T={t}, 1 cycle fwd+bwd):\n"
        f"  eager:    {t_ce:.3f} ms (x12 = {t_ce*12:.2f} ms, {100*t_ce*12/t_full:.1f}% of full step)\n"
        f"  compiled: {t_cc:.3f} ms (x12 = {t_cc*12:.2f} ms, {100*t_cc*12/t_full:.1f}% of full step)"
    )

    with profile(activities=[ProfilerActivity.CUDA]) as prof_b:
        _comp_compiled()
        _sync()
    print("\nTop 15 CUDA kernels inside compiled CompareLanes (1 cycle fwd+bwd):")
    print(prof_b.key_averages().table(sort_by="cuda_time_total", row_limit=15))


@torch.no_grad()
def profile_decode() -> None:
    device = torch.device("cuda")
    dtype = torch.bfloat16
    kcfg = KernelConfig(default="torch", overrides=dict(CUSTOM_OVERRIDES))
    cfg = MantisTurboModelConfig()
    mt = MantisTurboTransformer(cfg, kcfg).to(device=device, dtype=dtype).eval()

    for b in (1, 32):
        cache = mt.make_cache(batch_size=b, max_seq_len=640, dtype=dtype, device=device)
        prompt = torch.randint(2, cfg.vocab_size, (b, 512), device=device)
        tok = torch.randint(2, cfg.vocab_size, (b, 1), device=device)
        cache.seq_len = 0
        mt(prompt[:, :-1], cycles=0, cache=cache, prefix_only=True)
        mt(prompt[:, -1:], cycles=12, cache=cache)
        _sync()

        def _dec_step():
            cache.seq_len = 512
            mt(tok, cycles=12, cache=cache)

        t_dec = _ms(_dec_step, warmup=10, iters=50)

        def _dec_skip_b():
            cache.seq_len = 512
            mt(tok, cycles=12, cache=cache, gear="skip")

        t_skip = _ms(_dec_skip_b, warmup=10, iters=50)
        lanes = torch.randn((b, 1, 4, 512), device=device, dtype=dtype)
        t_b1 = _ms(lambda: mt.compare(lanes), warmup=20, iters=100)
        print(
            f"\n=== DECODE (B={b}, prompt=512, C=12) ===\n"
            f"  full step:   {t_dec:.3f} ms/tok ({b*1000/t_dec:.1f} tok/s)\n"
            f"  skip Gear B: {t_skip:.3f} ms/tok (Gear B share = {t_dec - t_skip:.3f} ms, {100*(t_dec-t_skip)/t_dec:.1f}%)\n"
            f"  CompareLanes x12 isolated: {t_b1*12:.3f} ms ({t_b1:.3f} ms/cycle)"
        )

        if b == 1:
            with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof_d:
                _dec_step()
                _sync()
            print("\nTop 20 ops in Decode B=1 C=12 (by self_cuda_time_total):")
            print(prof_d.key_averages().table(sort_by="self_cuda_time_total", row_limit=20))
            print("\nTop 20 ops in Decode B=1 C=12 (by cpu_time_total):")
            print(prof_d.key_averages().table(sort_by="cpu_time_total", row_limit=20))


if __name__ == "__main__":
    import sys
    if "--decode-only" in sys.argv:
        profile_decode()
    else:
        profile_train()
        profile_decode()
