# Project Hula — LLM Kernel Authoring Prompt Kit (DeepSeek 4.1 Flash & Other Models)

Use these prompts to have **DeepSeek 4.1 Flash** (or any strong coding LLM) write and iteratively optimize custom CUDA / Triton kernels for Project Hula. Each prompt pairs directly with our automated gatekeeper (`models/loop30/kernels/verify.py`) and hardware specs in [kernel_authoring.md](kernel_authoring.md).

---

## 1. Reusable System Prompt (Paste for Every Kernel Session)

```text
You are an expert NVIDIA Blackwell (sm_120, CUDA 13.2) CUDA and Triton kernel engineer working on Project Hula.

Hardware target (popos):
- GPU: NVIDIA GeForce RTX 5070 Ti (70 SMs, Blackwell sm_120, 16 GB GDDR7, ~896 GB/s peak HBM bandwidth)
- Software: CUDA 13.2, PyTorch 2.14.1+cu130, Triton 3.8.0, ninja 1.13.2, Python 3.12

Hard requirements (every kernel is automatically tested and rejected if any fail):
1. ZERO torch.compile graph breaks: wrap every CUDA/Triton kernel with
   `@torch.library.custom_op("hula::<name>", mutates_args=())`, `.register_fake(...)`, and
   `.register_autograd(backward, setup_context=setup_context)`.
2. Mixed-dtype autocast safety: under `torch.amp.autocast("cuda", dtype=torch.bfloat16)`, activations
   are BF16 while weights are FP32. Cast inputs/weights to `target_dtype` in the Python wrapper before
   calling the custom_op so autograd casts grads back to FP32 cleanly.
3. CUDA stream & error checking: ALWAYS use `cudaStream_t stream = at::cuda::getCurrentCUDAStream();`
   (`#include <ATen/cuda/CUDAContext.h>`) and `C10_CUDA_KERNEL_LAUNCH_CHECK();` (`#include <c10/cuda/CUDAException.h>`).
4. Support BOTH `torch.float32` (exact parity) and `torch.bfloat16` (vectorized fast path) with FP32
   internal accumulation. Never use global atomics in hot backward loops; use persistent grid-stride
   blocks + coalesced 2D partial reduction or exact tiled blocks.
5. Lazy compilation: compile via `shared.kernels.cuda_loader.load_cuda_extension(...)` inside a lazy
   `_ext()` helper so importing the module on CPU/macOS never triggers nvcc.
6. Handle all edge shapes (T = 1, 17, 255, 256, 257, 600, 1024, 4096) and `None` upstream grads.
7. Output complete, drop-in files with exact paths — no pseudocode, no ellipses, no TODOs.
```

---

## 2. Mission Prompt A — `pass2_attn` (P0: #1 Training Bottleneck, `17.9 ms` / `16.9%` of Step)

> **Goal:** Beat `torch.compile(flex_attention)` (`17.89 ms` across 4 layers = `4.47 ms/layer` fwd+bwd at `B=4, Hq=8, Hkv=4, T=4096, D=64, window=256`, BF16) while passing **Astra's 2-Key Cross-Branch Softmax Gradient Test**.

```text
Task: Write a custom fused CUDA or Triton kernel (forward + backward) for Loop30 Pass-2 Hybrid Attention
(`op_name = "pass2_attn"`), replacing `models/loop30/kernels/torch_ops.py::pass2_attention_torch`.

Exact signature (must match `models/loop30/kernels/reference.py::pass2_attention_ref`):
  def pass2_attention_custom(
      q: torch.Tensor,          # [B, Hq, T_q, D]    (production: [4, 8, 4096, 64])
      k1: torch.Tensor,         # [B, Hkv, T1, D]    (production: [4, 4, 4096, 64], GQA 2:1)
      v1: torch.Tensor,         # [B, Hkv, T1, D]
      k2: torch.Tensor,         # [B, Hkv, T2, D]    (production: [4, 4, 4096, 64])
      v2: torch.Tensor,         # [B, Hkv, T2, D]
      window: int = 256,
      local_head_bias: torch.Tensor | None = None,  # optional [Hq] additive bias on Bank-2 scores
      q_positions: torch.Tensor | None = None,
      k1_positions: torch.Tensor | None = None,
      k2_positions: torch.Tensor | None = None,
  ) -> torch.Tensor             # [B, Hq, T_q, D]

Exact mathematical specification:
- Single joint softmax over TWO KV banks with GQA (`n_rep = Hq // Hkv = 2`), scale = `1 / sqrt(D)`:
  - Bank 1 (Pass-1 global): causal mask `k1_idx <= q_idx` (all past positions `0..q_idx`).
  - Bank 2 (Pass-2 local): sliding-window causal mask `0 <= (q_idx - k2_idx) < window` (last `window=256` tokens),
    with optional `local_head_bias[h]` added to Bank-2 logits.
- Joint softmax:
    scores = [q @ k1^T / sqrt(D) (masked),  q @ k2^T / sqrt(D) + bias (masked)]
    probs  = softmax(scores, dim=-1)
    out    = probs_1 @ v1 + probs_2 @ v2

CRITICAL GRADIENT REQUIREMENT (DO NOT VIOLATE):
- NEVER call FlashAttention twice and merge outputs via returned LSE values with standard autograd —
  FlashAttention's backward ignores gradients through LSE, which silently zeros cross-branch score grads!
- Your backward kernel MUST compute the exact joint `D_i = sum_d(dO_i[d] * O_i[d])` using the JOINT output
  `O_i` and JOINT `LSE_i = logaddexp(lse_bank1_i, lse_bank2_i)` across both banks, and propagate
  `dS_ij = P_ij * (dP_ij - D_i)` consistently into `dQ`, `dK1`, `dV1`, `dK2`, and `dV2`.
- Automated gatekeeper test (`verify_two_key_softmax_grad`): with 1 key per bank, equal scores, v1=0, v2=1:
  `out == 0.5`, `dO/d(score1) == -0.25`, `dO/d(score2) == +0.25` (within `1e-5` in FP32).

Design hints for maximum speed on RTX 5070 Ti (sm_120):
- Notice why `flex_attention` is slow (`4.47 ms/layer` vs `2.82 ms/layer` FlashAttention):
  `pass2_attention_torch` concatenates `[k1, k2]` into a `[B, 4, 8192, 64]` tensor (`CatArrayBatchedCopy`)
  and runs a sparse BlockMask over `KV_LEN = 2*T = 8192`!
- A dedicated two-bank FlashAttention-2 Triton or CUDA kernel avoids concatenating `k1/k2` and `v1/v2`
  completely! In one fused kernel per Q block (`BLOCK_M = 64` or `128`):
  - Loop 1: iterate Bank-1 (`k1, v1`) from `0 .. q_end` (full causal, ~half the tiles; no mask needed before diagonal).
  - Loop 2: iterate Bank-2 (`k2, v2`) ONLY over `[max(0, q_start - window + 1) .. q_end]` (only 4–5 tiles of size 64!!).
  - Keep a single running `(m_i, l_i, acc_i)` across both loops so online softmax is 100% exact in ONE pass!
- For `T_q < 64` or arbitrary `q_positions is not None`, you may cleanly fall back to `pass2_attention_ref`
  (or handle `T_q == 1` with a dedicated split-KV decode kernel).

Deliverables:
1. `models/loop30/kernels/custom/pass2_attn/__init__.py` (with `torch.library.custom_op`, `register_fake`,
   `register_autograd`, autocast handling, and `register_custom_kernel("pass2_attn", pass2_attention_custom)`).
2. Kernel implementation file (`pass2_attn.py` for Triton or `pass2_attn.cu` for CUDA).
3. Target performance: < 3.0 ms/layer fwd+bwd at `B=4, Hq=8, Hkv=4, T=4096, D=64, window=256` BF16
   (beating `torch.compile(flex_attention)`'s ~4.47 ms/layer by >= 1.5x).
```

---

## 3. Mission Prompt B — `pass2_decode` (P1: #1 Decode Bottleneck, `7.3%` of Decode CUDA)

> **Goal:** Eliminate `CatArrayBatchedCopy` (`851.5 µs` / `7.29%` of 10-step BF16 decode at `B=1, ctx=3840`) by reading `(k1, v1)` and `(k2, v2)` directly in a split-KV decode CUDA kernel.

```text
Task: Write a zero-copy CUDA split-KV decode kernel for `pass2_attn` when `T_q == 1` (autoregressive
generation with Loop30KVCache), eliminating `torch.cat([k1, k2], dim=2)` and `torch.cat([v1, v2], dim=2)`.

Shapes at decode (`T_q == 1`, BF16, D == 64, Hq == 8, Hkv == 4, GQA 2:1):
- `q`:  [B, 8, 1, 64]
- `k1`: [B, 4, T1, 64]   (T1 up to 4096 — Pass-1 global KV cache slice)
- `v1`: [B, 4, T1, 64]
- `k2`: [B, 4, T2, 64]   (T2 <= 256 — Pass-2 local sliding-window KV cache slice)
- `v2`: [B, 4, T2, 64]
- Optional `local_head_bias`: [8] additive bias on Bank-2 scores.

Design hints (RTX 5070 Ti, 70 SMs, 896 GB/s GDDR7):
- At `B=1, Hq=8`, launching only 8 blocks leaves 62 of 70 SMs idle!
- Use FlashDecoding / Split-KV across `num_splits` (e.g. `16` or `32` splits across `T1 + T2`) so all
  70 SMs saturate GDDR7 bandwidth reading `(k1, v1)` and `(k2, v2)` directly with `uint4` 128-bit loads
  (zero concatenation buffer!), followed by a tiny 2-us log-sum-exp combine kernel across splits.
- Integrate directly into the `T_q == 1` fast path of `pass2_attention_custom` (forward-only or with
  exact autograd fallback when `torch.is_grad_enabled()`).
```

---

## 4. Mission Prompt C — Super-Fused `resid_add_rmsnorm_gate` (P2: Eliminate Fusion Boundary)

> **Goal:** Capture the full HBM bandwidth win across Loop30's 16 core branches by fusing the preceding gated residual update with the next Pre-RMSNorm + ScalarGate.

```text
Task: Write a super-fused Blackwell CUDA kernel (fwd + bwd) for Loop30's consecutive core-branch transition:
  x_new = x_prev + g_prev * f_prev         # gated residual update  [B, T, 512]
  z     = RMSNorm(x_new, norm_w, eps)      # next branch pre-norm   [B, T, 512]
  g     = sigmoid(dot(z, gate_w) + gate_b) # next branch gate       [B, T, 1]

Why this beats standalone `rmsnorm_gate`:
- Standalone `rmsnorm_gate` (`models/loop30/kernels/custom/rmsnorm_gate/rmsnorm_gate.cu`) already hits
  884 GB/s (98.6% of RTX 5070 Ti GDDR7 peak, 77.5 us fwd+bwd), but `torch.compile` cannot fuse the
  preceding `x_prev + g_prev * f_prev` across an opaque `custom_op` boundary.
- By fusing `x_new = x_prev + g_prev * f_prev` directly into the register tile BEFORE computing `sum_sq`,
  we eliminate a full `[4, 4096, 512]` BF16 write + read (33.6 MB/call x 16 = 537 MB saved per step!)
  and also produce `dg_prev`, `df_prev`, `dx_prev` in the same backward sweep.

Use `models/loop30/kernels/custom/rmsnorm_gate/rmsnorm_gate.cu` and `__init__.py` as your exact template:
- 64 threads/row, `uint4` 128-bit loads/stores, warp-shuffle reductions
- Persistent grid-stride backward (`280` blocks) + single contiguous workspace + coalesced `(16,1)x(32,8)` partial reduce
- `torch.library.custom_op` + `register_fake` + `register_autograd` + BF16 autocast handling.
```

---

## 5. Mission Prompt D — Shared Ops (`swiglu`, `rope`, `rmsnorm`, `cross_entropy`)

```text
Task: Write a custom CUDA kernel (fwd + bwd) for shared op `<OP_NAME>` in `shared/kernels/custom/<OP_NAME>/`,
matching `shared/kernels/reference.py::<OP_REF_FN>`.

Production Loop30 / ProbeLoop50 shapes (BF16 + FP32):
- `swiglu`: `gate, up` of shape `[4, 4096, 1536]` -> `F.silu(gate) * up`. Must beat `torch.compile`'s
  `307 us` bwd + `182 us` fwd (`489 us` total) on RTX 5070 Ti (`896 GB/s`, 3 inputs/outputs = 151 MB bwd -> ~170 us floor!).
- `rope`: `q [4, 8, 4096, 64], k [4, 4, 4096, 64], cos/sin [1, 1, 4096, 32]`. Fuse Q and K RoPE in a single
  kernel launch with `uint4` loads so `q` and `k` are rotated in one pass.
- `cross_entropy`: Fused chunked `linear(hidden [N, 512], lm_head [8192, 512]) + cross_entropy(targets [N])`
  (Liger/Apple cut-cross-entropy style) to avoid materializing the 268 MB `[16384, 8192]` logits tensor.

Follow all 8 rules in `docs/guides/kernel_authoring.md` and use `models/loop30/kernels/custom/rmsnorm_gate/` as
the exact binding template.
```

---

## 6. Profiler-Feedback Iteration Prompt (Feed Real `popos` Output Back to the LLM)

After running the gatekeeper on `popos`:
```bash
uv run python -m models.loop30.kernels.verify --op <op> --backend custom --bench --profile
uv run python -m models.loop30.kernels.verify --op <op> --backend custom --sanitizer
```

Paste the terminal output into this follow-up prompt so DeepSeek 4.1 Flash iterates directly from hardware profiler data (just like our `rmsnorm_gate` v1 → v2 pass that cut `reduce_partials` by `7.2×` and hit `98.6%` of GDDR7 bandwidth):

```text
Here are the actual RTX 5070 Ti (sm_120, CUDA 13.2, 70 SMs, 896 GB/s peak GDDR7) verification,
compute-sanitizer, microbenchmark, and torch.profiler results for your kernel:

<PASTE VERIFY + PROFILER + SANITIZER OUTPUT HERE>

Analyze the exact bottleneck shown by torch.profiler (compare achieved GB/s or TFLOP/s against the
RTX 5070 Ti roofline: 896 GB/s GDDR7, 70 SMs):
1. Identify which kernel(s) dominate Self CUDA time or show low SM occupancy / extra allocations / spills.
2. Explain in 3–5 bullet points why that kernel is below the hardware roofline.
3. Provide the complete updated kernel code fixing the bottleneck while preserving 0 sanitizer errors,
   exact FP32+BF16+autocast parity, and 0 torch.compile graph breaks.
```
