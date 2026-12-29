# Project Hula — Custom CUDA & Triton Kernel Authoring Guide

This guide defines the exact contracts, tooling, profiling workflow, and acceptance gates for writing custom GPU kernels in Project Hula (Loop30, ProbeLoop50, and shared ops). It is designed for **both human engineers and coding LLMs** (e.g., DeepSeek 4.1 Flash, Qwen, Claude, Gemini) to produce fast, bug-free, `torch.compile`-compatible kernels on the first or second iteration.

For ready-to-paste LLM mission prompts and profiler-feedback iteration loops, see [kernel_prompts.md](kernel_prompts.md).

---

## 1. Target Hardware & Toolchain (`popos`)

All kernels are verified and benchmarked on `popos`:

| Component | Spec | Kernel Design Implication |
|---|---|---|
| **GPU** | NVIDIA GeForce RTX 5070 Ti (Blackwell, `sm_120` / CC `12.0`) | Compile with `-arch=sm_120`; `70` SMs, `48` max warps/SM |
| **VRAM / Bandwidth** | 16 GB GDDR7, **~896 GB/s** peak HBM bandwidth | Memory-bound ops (`rmsnorm_gate`, `swiglu`, `rope`) live or die on 128-bit vectorized loads/stores and L2 cache residency |
| **CUDA Toolkit** | **CUDA 13.2** (`/usr/local/cuda-13.2/bin/nvcc`) | **WARNING:** `/usr/bin/nvcc` is legacy CUDA 11.5 — never invoke it! Always load CUDA extensions through `shared.kernels.cuda_loader.load_cuda_extension`, which pins `CUDA_HOME=/usr/local/cuda-13.2` and prepends `/usr/local/cuda/bin` to `PATH`. |
| **PyTorch / Triton** | PyTorch `2.14.1+cu130`, Triton `3.8.0`, `ninja 1.13.2`, Python `3.12` | Use `torch.library.custom_op` + `register_fake` + `register_autograd` for zero `torch.compile` graph breaks |
| **Sanitizer & Profilers** | `/usr/local/cuda/bin/compute-sanitizer`, `torch.profiler`, `nsys`, `ncu` | Every kernel must pass `compute-sanitizer --tool memcheck` with `0 errors` |

---

## 2. Three-Backend Registry & File Layout

Project Hula separates every operator into three backends in [`shared/kernels/registry.py`](../../shared/kernels/registry.py):

- **`ref`** — Pure, simple FP32-math PyTorch ground truth (`shared/kernels/reference.py`, `models/loop30/kernels/reference.py`). Never optimized; used as the numerical oracle.
- **`torch`** — Fast PyTorch / Inductor / FlexAttention baseline (`shared/kernels/torch_ops.py`, `models/loop30/kernels/torch_ops.py`). Every custom kernel must beat **both** eager `torch` and `torch.compile(torch)`.
- **`custom`** — Verified custom CUDA/Triton kernels dropped into:
  - `shared/kernels/custom/<op_name>/` — Shared transformer ops (`rmsnorm`, `swiglu`, `rope`, `rope_single`, `cross_entropy`).
  - `models/loop30/kernels/custom/<op_name>/` — Loop30-specific ops (`rmsnorm_gate`, `pass2_attn`).
  - `models/probeloop50/kernels/custom/<op_name>/` — ProbeLoop50-specific ops.

### Reference Template (Gold Standard)
Before writing a new kernel, inspect our verified reference implementation:
- CUDA source: [`models/loop30/kernels/custom/rmsnorm_gate/rmsnorm_gate.cu`](../../models/loop30/kernels/custom/rmsnorm_gate/rmsnorm_gate.cu)
- PyTorch binding + registration: [`models/loop30/kernels/custom/rmsnorm_gate/__init__.py`](../../models/loop30/kernels/custom/rmsnorm_gate/__init__.py)
- JIT loader: [`shared/kernels/cuda_loader.py`](../../shared/kernels/cuda_loader.py)
- Auto-import hook: [`models/loop30/kernels/__init__.py`](../../models/loop30/kernels/__init__.py)

Enabling a custom kernel in Loop30 training requires zero model edits — just pass the per-op CLI flag:
```bash
uv run python -m models.loop30.train --stage stage2a --kernel-rmsnorm-gate custom
uv run python -m models.loop30.train --stage stage2a --kernel-pass2-attn custom
```

---

## 3. Prioritized Optimization Backlog (Measured on Loop30 v0.2)

From `torch.profiler` on `popos` (`RTX 5070 Ti`, compiled BF16, `B=4, T=4096`, `111.0 ms/step` = `106.4 ms` CUDA fwd+bwd; decode `B=1, ctx=3840`, `11.69 ms` / 10 steps):

| Priority | Operator | Where It Runs | Measured Baseline (`torch.compile`) | Share of Total | Hardware Floor / Opportunity | Status |
|---:|---|---|---:|---:|---|---|
| **P0** | **`pass2_attn`** (train fwd+bwd) | Loop30 4 core layers (Pass 2) | `17.89 ms` (`13.84` bwd + `4.05` fwd) | **16.9% of train** | `1.78×` slower/layer than FlashAttention (`2.82 ms` vs `4.47 ms`/layer). Fused two-bank causal+local CUDA/Triton kernel can save **~6–9 ms/step (+6–9% end-to-end)**. | Open (Top Target) |
| **P1** | **`pass2_decode`** (cached decode) | Loop30 Pass-2 decode (`T_q=1`) | `851.5 µs` `CatArrayBatchedCopy` + `837 µs` `splitkv` | **7.3–14.5% of decode** | Split-KV two-bank attention reading `(k1,v1)` and `(k2,v2)` directly eliminates `torch.cat([k1, k2])` completely. | Open (Top Decode Target) |
| **P2** | **`resid_add_rmsnorm_gate`** (super-fused) | Loop30 16 gated core branches | `~5.0 ms` (norm + gate + upstream resid add) | **~4.7% of train** | Fusing `x = x + g_prev * f_prev` into `rmsnorm_gate` removes Inductor's fusion barrier at the `custom_op` boundary (saves 1 full `[B,T,D]` read+write per branch). | Open |
| **P3** | **`swiglu`** (fwd+bwd) | All 12 Loop30 + all ProbeLoop50 MLPs | `4.42 ms` (`3.69` bwd + `0.73` fwd) | **4.2% of train** | Vectorized BF16 `uint4` kernel over `[N, 1536]`; consider fusing with residual/gate or matching Inductor's fusion. | Open |
| **P4** | **`rmsnorm_gate`** (standalone) | Loop30 16 gated core branches | `184.9 µs`/call (`3.84 ms` total) | **3.6% of train** | **Done (Reference Example):** `77.5 µs`/call (`884 GB/s` bwd = `98.6%` peak, **`2.39×` GPU / `2.43×` Event faster** than `torch.compile`, `-1.02 ms/step` end-to-end). | **Verified** |
| **P5** | **`cross_entropy`** (fused linear + CE) | Output head (`V=8192`) | Memory-heavy `[B*T, 8192]` logits | VRAM + bandwidth | Chunked linear-CE avoids materializing the `[16384, 8192]` BF16 logits buffer (`268 MB`), cutting peak VRAM and HBM traffic. | Open |

> **Important architectural lesson from `rmsnorm_gate`:** Even though our standalone `rmsnorm_gate` CUDA kernel ran **2.39× faster** than `torch.compile` (`77.5 µs` vs `184.9 µs`), end-to-end step time improved by `-1.02 ms/step` (not the full `-2.5 ms`) because `torch.compile` (Inductor) cannot fuse the preceding `x = x + g * F(z)` residual add across an opaque `custom_op` boundary. **Rule of thumb:**
> - Target **heavy compute/attention ops** (`pass2_attn`, `pass2_decode`, chunked `linear_cross_entropy`) for large end-to-end speedups.
> - For memory-bound pointwise/norm ops, **fuse across the full memory boundary** (e.g., `resid_add + rmsnorm + gate`) so you eliminate whole `[B, T, D]` HBM round-trips rather than trading Inductor fusion for a custom launch.

---

## 4. Non-Negotiable Implementation Rules

Every submitted kernel **must** follow all 8 rules below. Violations are automatic rejections.

### Rule 1 — Wrap with `torch.library.custom_op` + `register_fake` + `register_autograd`
Never wrap a custom kernel in a bare `torch.autograd.Function` — `torch.compile` cannot trace through bare C++/CUDA `autograd.Function` calls and will emit graph breaks on every layer.

Use this exact skeleton (copied from `models/loop30/kernels/custom/rmsnorm_gate/__init__.py`):
```python
@torch.library.custom_op("hula::<op>_fwd", mutates_args=())
def _op_fwd(x: torch.Tensor, w: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    return _ext().fwd(x, w, eps)

@_op_fwd.register_fake
def _op_fwd_fake(x: torch.Tensor, w: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty((x.numel() // x.shape[-1],), dtype=torch.float32, device=x.device)

@torch.library.custom_op("hula::<op>_bwd", mutates_args=())
def _op_bwd(x: torch.Tensor, w: torch.Tensor, saved: torch.Tensor, dy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _ext().bwd(x, w, saved, dy)

@_op_bwd.register_fake
def _op_bwd_fake(x: torch.Tensor, w: torch.Tensor, saved: torch.Tensor, dy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(w)

def _setup_context(ctx, inputs, output):
    x, w, _eps = inputs
    _y, saved = output
    ctx.save_for_backward(x, w, saved)

def _backward(ctx, dy, _d_saved):
    x, w, saved = ctx.saved_tensors
    if dy is None:
        dy = torch.zeros_like(x)
    dx, dw = _op_bwd(x, w, saved, dy)
    return dx, dw, None

_op_fwd.register_autograd(_backward, setup_context=_setup_context)
```
*Check:* `torch.compile(fn, fullgraph=True)` MUST succeed with 0 graph breaks.

### Rule 2 — Handle `torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)` Cleanly
During training, master weights (`norm_weight`, `gate_w`, `gate_b`, `local_head_bias`) are **FP32** while activations (`x`, `q`, `k`, `v`) are **BF16**.
- Align input/weight dtypes in the Python wrapper **before** calling the `custom_op`:
  ```python
  target_dtype = torch.bfloat16 if (x.is_cuda and torch.is_autocast_enabled("cuda")) else x.dtype
  if x.dtype != target_dtype: x = x.to(target_dtype)
  if w.dtype != target_dtype: w = w.to(target_dtype)
  ```
- PyTorch's autograd automatically casts gradients back to each parameter's original FP32 dtype — zero extra CUDA code needed.

### Rule 3 — Always Use `at::cuda::getCurrentCUDAStream()` + `C10_CUDA_KERNEL_LAUNCH_CHECK()`
Never launch kernels on the implicit default stream `0` (`<<<grid, block>>>`):
```cpp
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

cudaStream_t stream = at::cuda::getCurrentCUDAStream();
my_kernel<<<grid, block, smem_bytes, stream>>>(...);
C10_CUDA_KERNEL_LAUNCH_CHECK();
```
This is required for `torch.compile`, CUDA Graphs, and multi-stream safety.

### Rule 4 — Support Both `FP32` and `BF16`, with FP32 Internal Accumulation
- Keep all reductions (sums of squares, softmax `max` / `sum_exp`, parameter gradient accumulations) in **`float` (FP32)** even on the BF16 path.
- Support both `torch.float32` (for tight `1e-5` math checks) and `torch.bfloat16` (for production speed).
- Always check `.contiguous()` (no-op if already contiguous) and validate alignment before `uint4`/`float4` casts.

### Rule 5 — Never Detach Cross-Branch Softmax Gradients (`pass2_attn` Trap)
For Loop30 Pass-2 hybrid attention, **never** merge two separate FlashAttention outputs using their returned log-sum-exp (`lse1`, `lse2`) values via standard autograd — FlashAttention's backward ignores gradients arriving through `lse`, silently breaking training gradients!

Every `pass2_attn` kernel must pass **Astra's 2-Key Cross-Branch Gradient Test** (`verify_two_key_softmax_grad`):
- Single key per bank (`k1`, `k2`), equal attention scores, `v1 = 0`, `v2 = 1`:
  - Forward output = **`0.5`**
  - `dO / d(score_1)` = **`-0.25`** (detached LSE gives `0.0` ❌)
  - `dO / d(score_2)` = **`+0.25`** (detached LSE gives `0.0` ❌)
- In a custom FlashAttention-style backward for two banks, compute the joint `D_i = dot(dO_i, O_i)` using the **joint** output `O_i` and **joint** `LSE_i = logaddexp(lse1_i, lse2_i)` across both banks `(K1, V1)` and `(K2, V2)`.

### Rule 6 — Avoid Global Atomics in Hot Backward Loops
Never `atomicAdd` into parameter gradients (`dnw`, `dgw`, `dK`, `dV`) from thousands of thread blocks.
- For parameter reductions (`dnw`, `dgw`, `dgb`): use **persistent grid-stride blocks** (`num_blocks = min(N, 280)` = 4 blocks/SM on RTX 5070 Ti), accumulate in FP32 registers across rows, write a single contiguous L2-resident partial buffer, and finish with a **coalesced 2D parallel reduction kernel** (`grid=(D/32, 1)`, `block=(32, 8)`).
- Consolidate temporary buffers into **one** `torch::empty` workspace allocation to minimize caching-allocator overhead.

### Rule 7 — Guard Edge Shapes & Small Batches
Every kernel is tested on edge sequence lengths (`T = 1, 17, 255, 256, 257, 600, 1024`) as well as production shapes (`B=4, T=4096`).
- Always bound-check `row < N`, `col < D`, `kv_idx < T`, and `num_blocks = min(N, max_blocks)`.
- Handle `dz is None` / `dg is None` in `_backward`.
- Never hardcode `B=4, T=4096`; if specializing on `D == 512` or `head_dim == 64`, either validate via `TORCH_CHECK` or dispatch to a generic fallback path.

### Rule 8 — Respect Numerical Tolerances
| Dtype | Forward (`atol`, `rtol`) | Backward (`atol`, `rtol`) |
|---|---|---|
| `float32` | `1e-5` (`1e-4` for attention) | `1e-4` (`4e-4` for attention) |
| `bfloat16` | `2e-2` | `2e-2` atol / `3e-2` rtol (`8e-2` for attention) |

---

## 5. Step-by-Step Workflow & Automated Gatekeeper

### Step 1 — Implement the Kernel
1. Create `models/loop30/kernels/custom/<op_name>/` (or `shared/kernels/custom/<op_name>/` for shared ops).
2. Add `<op_name>.cu` (or Triton `.py`) and `__init__.py` calling `register_custom_kernel("<op_name>", ...)`.
3. Import the module inside `models/loop30/kernels/__init__.py` (keep CUDA compilation **lazy** inside `_ext()` so importing on macOS/CPU never compiles CUDA!).

### Step 2 — Sync to `popos`
```bash
./scripts/sync_to_popos.sh
```

### Step 3 — Run the 5-Stage Gatekeeper on `popos`
Every custom kernel must pass all 5 stages before merging:

```bash
# Always put uv and CUDA 13.2 first on PATH over SSH
export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
cd ~/Projects/hula

# Stage 1: Exact FP32 + BF16 + autocast + torch.compile(fullgraph=True) parity
uv run python -m models.loop30.kernels.verify --op rmsnorm_gate --backend custom

# Stage 2: Zero memory/race errors under NVIDIA compute-sanitizer
uv run python -m models.loop30.kernels.verify --op rmsnorm_gate --backend custom --sanitizer

# Stage 3: CUDA Event microbenchmark + GB/s roofline + torch.profiler vs eager AND torch.compile
uv run python -m models.loop30.kernels.verify --op rmsnorm_gate --backend custom --bench --profile

# Stage 4: Full unit test suite (including non-CUDA and multi-model tests)
uv run pytest -v

# Stage 5: End-to-end compiled Loop30 check (graph breaks + 10-step AdamW loss parity + step ms)
uv run python -m models.loop30.train --stage stage2a --pilot-scale 0.01 \
  --kernel-rmsnorm-gate custom --log-every 5
```

### Acceptance Criteria (Pass / Fail Bar)
A kernel is accepted **only** if all 5 hold:
1. **Parity:** Passes Stage 1 across all edge shapes, FP32, BF16, mixed-dtype `autocast`, and `torch.compile(fullgraph=True)` (plus Astra's 2-key gradient test for `pass2_attn`).
2. **Sanitizer:** `compute-sanitizer --tool memcheck` reports **`ERROR SUMMARY: 0 errors`**.
3. **Microbenchmark:** Strictly beats **both** eager `torch` and `torch.compile(torch)` on `fwd+bwd` CUDA Event time and `torch.profiler` Self CUDA time.
4. **Zero Graph Breaks:** Does not increase `torch._dynamo.explain` graph breaks on `Loop30Transformer`.
5. **End-to-End Parity & Speed:** Matches baseline compiled training loss (`max |Δloss| < 1e-3` over 10 identical steps) and improves (or does not regress) full-step ms.

---

## 6. Profiler-Driven Optimization Playbook (Blackwell `sm_120`)

Do **not** stop at the first working kernel. Always inspect `torch.profiler` output and compare against the hardware roofline:

### 6.1 Compute Your Roofline First
For a memory-bound op on RTX 5070 Ti (`896 GB/s` peak GDDR7):
$$\text{Theoretical Min Time} = \frac{\text{Minimum HBM Bytes Read} + \text{Minimum HBM Bytes Written}}{896 \text{ GB/s}}$$
Example (`rmsnorm_gate`, `B=4, T=4096, D=512`, BF16 = `16.78 MB` per `[B,T,D]` tensor):
- **Forward:** Read `x` (`16.78 MB`) + Write `z` (`16.78 MB`) = `33.55 MB` → **`37.4 µs`** HBM floor (faster when L2-hot!).
- **Backward:** Read `x` (`16.78 MB`) + Read `dz` (`16.78 MB`) + Write `dx` (`16.78 MB`) = `50.33 MB` → **`56.2 µs`** HBM floor.

### 6.2 Real Case Study: How Profiling Made `rmsnorm_gate` 1.36× Faster in One Pass
On our first working build of `rmsnorm_gate.cu`, `--bench --profile` reported:
```
rmsnorm_gate_bwd_bf16_d512_kernel   61.86 us  (58.6%)  # 814 GB/s (91% of peak)
reduce_partials_kernel              22.05 us  (20.9%)  <-- BOTTLENECK! Only 2 blocks launched!
rmsnorm_gate_fwd_bf16_d512_kernel   20.90 us  (19.8%)
Total Self CUDA:                   105.57 us  (vs 188.2 us torch.compile)
```
**Diagnosis:** `reduce_partials_kernel<<<2, 256>>>` left 68 of 70 SMs idle while each thread did 560 serial loads from a `2.3 MB` buffer!

**Fix (3 changes in 20 lines):**
1. Changed `reduce_partials_kernel` to `grid=(16, 1)`, `block=(32, 8)` — `tx` (0..31) reads coalesced 128-byte cache lines across columns while `ty` (0..7) splits `num_blocks` rows in parallel via shared memory.
2. Tuned persistent `num_blocks` from `560` → `280` (`4 blocks/SM` = `8 warps/SM`), cutting partial buffers in half to `1.15 MB` so they stay hot inside L2 cache.
3. Consolidated `partial_dnw`, `partial_dgw`, `partial_dgb` into a single `torch::empty` workspace.

**Result (immediately verified on `popos`):**
```
rmsnorm_gate_bwd_bf16_d512_kernel   56.96 us  (73.5%)  # 884 GB/s = 98.6% of RTX 5070 Ti peak!
rmsnorm_gate_fwd_bf16_d512_kernel   16.67 us  (21.5%)  # L2-cached (2,012 GB/s effective)
reduce_partials_kernel               3.07 us   (4.0%)  # 7.2x faster! (22.05 us -> 3.07 us)
Total Self CUDA:                    77.47 us  (2.39x faster than torch.compile's 184.9 us!)
```

### 6.3 Quick Blackwell Tuning Checklist
- **Vectorize to 128 bits:** Load/store `uint4` (8 BF16 elements) or `float4` (4 FP32 elements) per thread.
- **Check register spills:** Pass `extra_cuda_cflags=("--ptxas-options=-v",)` temporarily to `load_cuda_extension` and verify `0 bytes spill stores, 0 bytes spill loads`.
- **Keep small reductions L2-resident:** Target `4–8 blocks/SM` (`280–560` blocks on RTX 5070 Ti) for grid-stride reductions so partials stay under ~2 MB.
- **Triton vs Raw CUDA:**
  - Use **Raw CUDA (`.cu`)** for row-wise/fused norm+gate/RoPE/SwiGLU/decode kernels where explicit `uint4` vectorization, warp shuffles, and zero-atomic persistent blocks easily hit 95–99% of GDDR7 bandwidth.
  - Use **Triton (`triton 3.8.0`) or CUTLASS/CuTe CUDA** for tiled Tensor Core kernels (`pass2_attn` fwd+bwd) — Triton is faster to prototype with exact single-softmax two-bank tiling, while CUDA/WMMA/WGMMA gives maximum control if Triton leaves performance on the table. Either way, wrap with `torch.library.custom_op`!
