"""Step 0 Go/No-Go Profile for Kestrel-25M on RTX 5070 Ti (docs/model_concepts/kestrel25_concept.md).

Measures:
  1. Exact torch.profiler CUDA kernel share on compiled Trapdoor-24M (custom kernels, B=4, T=2048, R=12):
     MoE dispatch/grouped_mm vs Attention vs mHC/Sinkhorn vs Dense GEMMs vs Elementwise.
  2. Exact isolated & end-to-end head-to-head BF16 speed/VRAM on RTX 5070 Ti:
     Trapdoor-24M (custom kernels) vs Kestrel-25M prototype (GPU grouped_mm once + R x dense FiLM SwiGLU)
     at R=12 and R=16 (compiled train) and B=1 / B=32 decode (eager + CUDA-graphed!).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import models.trapdoor24.kernels  # noqa: F401
from models.trapdoor24.config import Trapdoor24ModelConfig
from models.trapdoor24.model import Trapdoor24KVCache, Trapdoor24Transformer, parameter_free_rms
from shared.kernels.registry import KernelConfig


class GPUKestrel25FFN(nn.Module):
    """Production GPU Kestrel-25M FFN using Blackwell F.grouped_mm once per token + dense FiLM loop."""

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
        self.d_model = d_model
        self.n_experts = n_experts
        self.d_expert = d_expert
        self.top_k = top_k
        self.d_ff = d_ff
        self.group_size = group_size
        self.n_groups = d_ff // group_size
        self.prior_bound = prior_bound

        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.register_buffer("balance_bias", torch.zeros(n_experts, dtype=torch.float32))
        self.expert_w_gate = nn.Parameter(torch.empty(n_experts, d_expert, d_model))
        self.expert_w_up = nn.Parameter(torch.empty(n_experts, d_expert, d_model))
        self.expert_w_down = nn.Parameter(torch.empty(n_experts, d_ff, d_expert))

        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.gain_shift = nn.Parameter(torch.full((self.n_groups,), init_gain))
        self.gain_scale = nn.Parameter(torch.full((self.n_groups,), init_gain))

        for w in (self.router.weight, self.expert_w_gate, self.expert_w_up, self.expert_w_down, self.w_gate.weight, self.w_up.weight):
            nn.init.normal_(w, 0.0, 0.02)
        nn.init.normal_(self.w_down.weight, 0.0, 0.02 / math.sqrt(44.0))

    def prepare(self, h_sync: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_tok = h_sync.shape[0]
        h = parameter_free_rms(h_sync)
        s_raw = self.router(h).float()
        idx = (s_raw + self.balance_bias).topk(self.top_k, dim=-1).indices  # [N, K]
        s_sel = s_raw.gather(-1, idx)
        s_prior = self.prior_bound * torch.tanh((s_sel - s_sel.mean(dim=-1, keepdim=True)) / self.prior_bound)

        if n_tok == 1:
            sel = idx[0]
            h_k = h.expand(self.top_k, -1).unsqueeze(-1)
            g_e = torch.bmm(self.expert_w_gate[sel].to(h.dtype), h_k).squeeze(-1)
            u_e = torch.bmm(self.expert_w_up[sel].to(h.dtype), h_k).squeeze(-1)
            raw = torch.bmm(self.expert_w_down[sel].to(h.dtype), (F.silu(g_e) * u_e).unsqueeze(-1)).squeeze(-1)
            codes = torch.tanh(parameter_free_rms(raw)).reshape(1, self.top_k, self.n_groups, self.group_size)
            return codes, s_prior, idx

        # Batched GPU grouped_mm path
        k = self.top_k
        flat_idx = idx.reshape(-1)
        flat_tok = torch.arange(n_tok, device=h.device).repeat_interleave(k)
        order = torch.argsort(flat_idx)
        sorted_exp = flat_idx[order]
        sorted_tok = flat_tok[order]
        sorted_h = h.index_select(0, sorted_tok).contiguous()
        counts = torch.bincount(sorted_exp, minlength=self.n_experts)
        offs = torch.cumsum(counts, dim=0, dtype=torch.int32)

        mm_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else sorted_h.dtype
        h_mm = sorted_h.to(mm_dtype).contiguous()
        w_gu_t = torch.cat((self.expert_w_gate, self.expert_w_up), dim=1).to(mm_dtype).transpose(-2, -1)
        w_d_t = self.expert_w_down.to(mm_dtype).transpose(-2, -1)
        gu_all = F.grouped_mm(h_mm, w_gu_t, offs=offs)
        g_all, u_all = gu_all.chunk(2, dim=-1)
        act_all = (F.silu(g_all) * u_all).to(mm_dtype).contiguous()
        sorted_raw = F.grouped_mm(act_all, w_d_t, offs=offs)

        # Unsort back into [N, K, D] preserving each token's 4 separate basis vectors
        raw_flat = torch.empty_like(sorted_raw)
        raw_flat.index_copy_(0, order, sorted_raw)
        raw = raw_flat.view(n_tok, k, self.d_ff)
        codes = torch.tanh(parameter_free_rms(raw)).reshape(n_tok, k, self.n_groups, self.group_size)
        return codes, s_prior, idx

    def step(self, z: torch.Tensor, codes: torch.Tensor, s_prior: torch.Tensor) -> torch.Tensor:
        w_gu = torch.cat((self.w_gate.weight, self.w_up.weight), dim=0)
        gate, up = F.linear(z, w_gu).chunk(2, dim=-1)
        g_view = gate.reshape(-1, self.n_groups, self.group_size)
        g_hat = parameter_free_rms(g_view).float()
        dots = torch.einsum("ngd,nkgd->nkg", g_hat, codes.float()) / math.sqrt(self.group_size)
        p = F.softmax(s_prior.float().unsqueeze(-1) + dots, dim=1)
        mix = torch.einsum("nkg,nkgd->ngd", p, codes.float())
        shift = (self.gain_shift.float().view(1, self.n_groups, 1) * mix).reshape_as(gate).to(gate.dtype)
        scale = (1.0 + self.gain_scale.float().view(1, self.n_groups, 1) * mix).reshape_as(up).to(up.dtype)
        return self.w_down(F.silu(gate + shift) * (up * scale))


def _categorize_kernel(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("grouped", "moe", "radix", "sort", "bincount", "hist", "topk", "index_add", "index_select", "scatter", "gather", "cumsum")):
        return "moe_dispatch_and_grouped_mm"
    if any(k in n for k in ("flex", "flash", "fmha", "sdpa", "attention")):
        return "attention"
    if any(k in n for k in ("sinkhorn", "mhc_")):
        return "mhc_and_sinkhorn"
    if any(k in n for k in ("nvjet", "cutlass", "cublas", "gemm", "gemv", "wmma", "mma", "ampere_bf16", "sm120", "sm90", "sm80")):
        return "dense_gemm"
    return "elementwise_norm_and_other"


def _make_trapdoor(device: torch.device, *, custom_kernels: bool = True, grad_ckpt: bool = False) -> Trapdoor24Transformer:
    cfg = Trapdoor24ModelConfig(grad_checkpoint_burrow=grad_ckpt, intra_doc_mask=True)
    kernels = (
        KernelConfig(
            default="torch",
            overrides={
                "trapdoor_sinkhorn": "custom",
                "trapdoor_mhc_scatter_combine": "custom",
                "trapdoor_mhc_mix_writeback": "custom",
                "trapdoor_moe_decode": "custom",
            },
        )
        if custom_kernels
        else KernelConfig(default="torch")
    )
    return Trapdoor24Transformer(cfg, kernels).to(device)


def profile_trapdoor_train(device: torch.device, *, r_burrow: int = 12, b_micro: int = 4, seq_len: int = 2048) -> dict:
    raw = _make_trapdoor(device, custom_kernels=True, grad_ckpt=False)
    model = torch.compile(raw)
    opt = torch.optim.AdamW(raw.param_groups(0.1, use_muon=False), lr=3e-4, fused=True)
    x = torch.randint(2, 8192, (b_micro, seq_len), device=device)
    x[:, 83::84] = 1
    y = torch.randint(2, 8192, (b_micro, seq_len), device=device)

    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(x, targets=y, r_burrow=r_burrow, track_load=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()

    # Timed wall-clock throughput (16 steps)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    n_rep = 16
    for _ in range(n_rep):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(x, targets=y, r_burrow=r_burrow, track_load=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    tok_s = (n_rep * b_micro * seq_len) / dt
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)

    # torch.profiler CUDA kernel breakdown (3 steps)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,
    ) as prof:
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss, _ = model(x, targets=y, r_burrow=r_burrow, track_load=True)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()

    cat_us: dict[str, float] = defaultdict(float)
    top_kernels = []
    for ev in prof.key_averages():
        cuda_t = getattr(ev, "self_device_time_total", None)
        if cuda_t is None:
            cuda_t = getattr(ev, "self_cuda_time_total", 0.0)
        if cuda_t > 0:
            cat_us[_categorize_kernel(ev.key)] += float(cuda_t)
            top_kernels.append((float(cuda_t), ev.key, _categorize_kernel(ev.key), ev.count))
    total_us = sum(cat_us.values()) or 1.0
    top_kernels.sort(reverse=True)

    del model, raw, opt
    torch.cuda.empty_cache()
    return {
        "r_burrow": r_burrow,
        "tok_s": round(tok_s, 1),
        "peak_alloc_gib": round(peak_gib, 3),
        "total_cuda_ms_per_step": round((total_us / 3.0) / 1000.0, 2),
        "category_pct": {k: round(100.0 * v / total_us, 2) for k, v in sorted(cat_us.items(), key=lambda kv: -kv[1])},
        "top_15_kernels": [
            {"ms_per_step": round(t / 3000.0, 3), "pct": round(100.0 * t / total_us, 2), "cat": c, "count": cnt, "name": nm[:90]}
            for t, nm, c, cnt in top_kernels[:15]
        ],
    }


def bench_isolated_ffn(device: torch.device, *, r_burrow: int = 12, n_tok: int = 8192) -> dict:
    """Head-to-head isolated R-step Burrow FFN (fwd+bwd train AND B=1/B=32 decode): Trapdoor MoE vs Kestrel-25M."""
    cfg = Trapdoor24ModelConfig()
    td_model = _make_trapdoor(device, custom_kernels=True)
    td_ffn = td_model.burrow_core.moe
    ks_ffn = GPUKestrel25FFN().to(device)

    results: dict = {"r_burrow": r_burrow, "n_tok": n_tok}

    # 1. Compiled Fwd+Bwd for R steps (8,192 tokens = 4 x 2,048)
    z_in = torch.randn(n_tok, 512, device=device, dtype=torch.bfloat16)
    h_sync = torch.randn(n_tok, 512, device=device, dtype=torch.bfloat16)
    delta = torch.randn(n_tok, 512, device=device, dtype=torch.bfloat16)

    def run_td_loop(z, d):
        cur = z
        for _ in range(r_burrow):
            out, _ = td_ffn(cur.unsqueeze(0), d.unsqueeze(0), swiglu_backend="torch", moe_decode_backend="custom")
            cur = cur + out.squeeze(0)
        return cur

    def run_ks_loop(z, h):
        codes, s_prior, _ = ks_ffn.prepare(h)
        cur = z
        for _ in range(r_burrow):
            cur = cur + ks_ffn.step(cur, codes, s_prior)
        return cur

    c_td = torch.compile(run_td_loop)
    c_ks = torch.compile(run_ks_loop)

    for label, fn, arg2 in (("trapdoor_moe_compiled", c_td, delta), ("kestrel25_ffn_compiled", c_ks, h_sync)):
        for _ in range(4):
            z = z_in.detach().clone().requires_grad_(True)
            a2 = arg2.detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = fn(z, a2)
            y.float().square().mean().backward()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        n_rep = 12
        for _ in range(n_rep):
            z = z_in.detach().clone().requires_grad_(True)
            a2 = arg2.detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = fn(z, a2)
            y.float().square().mean().backward()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / n_rep
        alloc_mib = torch.cuda.max_memory_allocated(device) / (1024**2)
        results[label] = {"ms": round(ms, 2), "peak_mib": round(alloc_mib, 1)}

    results["isolated_train_speedup"] = round(
        results["trapdoor_moe_compiled"]["ms"] / max(1e-6, results["kestrel25_ffn_compiled"]["ms"]), 3
    )

    # 2. Isolated B=1 and B=32 decode (R steps, eager & CUDA-graphed)
    td_ffn.eval()
    ks_ffn.eval()
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for bs in (1, 32):
            zb = torch.randn(bs, 512, device=device, dtype=torch.bfloat16)
            hb = torch.randn(bs, 512, device=device, dtype=torch.bfloat16)
            db = torch.randn(bs, 512, device=device, dtype=torch.bfloat16)

            for name, fn in (
                (f"td_decode_b{bs}_eager", lambda: run_td_loop(zb, db)),
                (f"ks_decode_b{bs}_eager", lambda: run_ks_loop(zb, hb)),
            ):
                for _ in range(10):
                    fn()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                n_rep = 80
                for _ in range(n_rep):
                    fn()
                torch.cuda.synchronize()
                results[name] = round((time.perf_counter() - t0) * 1000.0 / n_rep, 3)

            # CUDA Graph capture for B=1 decode
            if bs == 1:
                for name, fn in (
                    ("td_decode_b1_graph", lambda: run_td_loop(zb, db)),
                    ("ks_decode_b1_graph", lambda: run_ks_loop(zb, hb)),
                ):
                    s = torch.cuda.Stream()
                    s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s):
                        for _ in range(5):
                            fn()
                    torch.cuda.current_stream().wait_stream(s)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        _out = fn()
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    n_rep = 200
                    for _ in range(n_rep):
                        g.replay()
                    torch.cuda.synchronize()
                    results[name] = round((time.perf_counter() - t0) * 1000.0 / n_rep, 4)

    del td_model, td_ffn, ks_ffn
    torch.cuda.empty_cache()
    return results


@torch.inference_mode()
def profile_trapdoor_decode_b1(device: torch.device, *, r_burrow: int = 12, prompt_len: int = 512) -> dict:
    """Measure full Trapdoor-24M B=1 decode latency (eager + CUDA Graph) and MoE GPU time share."""
    model = _make_trapdoor(device, custom_kernels=True).eval()
    cfg = model.cfg
    cache = Trapdoor24KVCache(cfg, batch_size=1, max_seq_len=cfg.max_seq_len, dtype=torch.bfloat16, device=device)
    prompt = torch.randint(2, cfg.vocab_size, (1, prompt_len), device=device)
    trigger = prompt[:, -1:]

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        model(prompt[:, :-1], r_burrow=0, cache=cache)
        for _ in range(10):
            cache.seq_len = prompt_len - 1
            model(trigger, r_burrow=r_burrow, cache=cache)
    torch.cuda.synchronize()

    # Eager timing
    t0 = time.perf_counter()
    n_rep = 50
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(n_rep):
            cache.seq_len = prompt_len - 1
            model(trigger, r_burrow=r_burrow, cache=cache)
    torch.cuda.synchronize()
    eager_ms = (time.perf_counter() - t0) * 1000.0 / n_rep

    # CUDA Graph timing
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(5):
            cache.seq_len = prompt_len - 1
            model(trigger, r_burrow=r_burrow, cache=cache)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    cache.seq_len = prompt_len - 1
    with torch.cuda.graph(g), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _out = model(trigger, r_burrow=r_burrow, cache=cache)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_g = 200
    for _ in range(n_g):
        g.replay()
    torch.cuda.synchronize()
    graph_ms = (time.perf_counter() - t0) * 1000.0 / n_g

    # Profiler breakdown on eager B=1 decode
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    ) as prof:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(10):
                cache.seq_len = prompt_len - 1
                model(trigger, r_burrow=r_burrow, cache=cache)
        torch.cuda.synchronize()

    cat_us: dict[str, float] = defaultdict(float)
    for ev in prof.key_averages():
        cuda_t = getattr(ev, "self_device_time_total", None)
        if cuda_t is None:
            cuda_t = getattr(ev, "self_cuda_time_total", 0.0)
        if cuda_t > 0:
            cat_us[_categorize_kernel(ev.key)] += float(cuda_t)
    total_us = sum(cat_us.values()) or 1.0

    del model, cache
    torch.cuda.empty_cache()
    return {
        "r_burrow": r_burrow,
        "prompt_len": prompt_len,
        "eager_ms": round(eager_ms, 3),
        "eager_tok_s": round(1000.0 / eager_ms, 1),
        "graph_ms": round(graph_ms, 3),
        "graph_tok_s": round(1000.0 / graph_ms, 1),
        "cuda_kernel_ms_per_tok": round((total_us / 10.0) / 1000.0, 3),
        "category_pct": {k: round(100.0 * v / total_us, 2) for k, v in sorted(cat_us.items(), key=lambda kv: -kv[1])},
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    print("=== 1. Profiling compiled Trapdoor-24M training (R=12, custom kernels) ===", flush=True)
    tr12 = profile_trapdoor_train(device, r_burrow=12)
    print(json.dumps(tr12, indent=2), flush=True)

    print("\n=== 2. Profiling isolated 12-step Burrow FFN (Trapdoor MoE vs Kestrel-25M) ===", flush=True)
    iso = bench_isolated_ffn(device, r_burrow=12)
    print(json.dumps(iso, indent=2), flush=True)

    print("\n=== 3. Profiling Trapdoor-24M B=1 decode (R=12, eager + CUDA Graph) ===", flush=True)
    dec = profile_trapdoor_decode_b1(device, r_burrow=12)
    print(json.dumps(dec, indent=2), flush=True)

    summary = {
        "gpu": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "trapdoor_train_r12": tr12,
        "isolated_ffn_r12": iso,
        "trapdoor_decode_b1_r12": dec,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved -> {args.out_json}")


if __name__ == "__main__":
    main()
