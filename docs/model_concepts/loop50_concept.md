# Loop-50: training on an RTX 5070 Ti, 16 GB

*One-page concept · Revised 23 December 2026 · Design and memory arithmetic; GPU measurements pending.*

**Target:** fully train a **49.16M-parameter** English/code model on the supplied RTX 5070 Ti: 16,303 MiB VRAM, approximately 250 MiB desktop use, `sm_120`, 300 W, driver 595.104.02. Retain model capacity and control activation memory through microbatching.

## Model and batch configuration

| Component | Specification |
| --- | --- |
| Layout | One stem block + six-block shared core × **1 or 2 passes** + one output block; **8 or 14 executed blocks** |
| Width / attention / FFN | **640** width; **10 × 64** causal attention heads; SwiGLU intermediate **1,664** |
| Vocabulary / context | **16,384-token** byte-level BPE; tied embeddings; **1,024-token** context |
| Blocks | Pre-RMSNorm, RoPE, bias-free projections; two learned norm scales/block and one final norm |
| Precision | **BF16 autocast**, with FP32 parameters, gradients, and AdamW moments |
| Starting batch | **2 sequences × 1,024 tokens × 32 accumulation steps = 65,536 tokens/update** |
| Throughput option | Benchmark **4 sequences × 16 accumulation steps** at the same effective batch |

Exact parameters: **49,162,880** = 10,485,760 embedding + 8 × 4,834,560 blocks + 640 final norm. Core weights/norms share across passes; hidden states evolve, token positions stay fixed. Run stem/output once. Disable training KV caching; decoding caches remain separate per logical block/pass.

## Training recipe

- **Budget/data:** 1B tokens, approximately **15,259 optimizer updates**. Deduplicate and pretokenize a proposed 70% educational prose / 20% permissive code / 10% math-solutions mixture; hold out complete documents.
- **Curriculum:** first 100M tokens use one pass; next 800M sample one/two passes equally per optimizer update; final 100M use two. Average execution is **11 blocks**, saving 21% of block applications versus always using two passes.
- **Optimization:** final-pass next-token cross-entropy; full backpropagation. AdamW LR **3e-4**, betas **(0.9, 0.95)**, matrix weight decay **0.1**, clip **1.0**; 500-update warmup, cosine decay to **3e-5**. Initialize matrices at standard deviation 0.02; scale attention/FFN output projections by **1/√28**.
- **Memory discipline:** backward after each microbatch, dividing loss by accumulation count; accumulate gradients without retaining earlier graphs. Use PyTorch fused causal SDPA and fused AdamW. Start without activation checkpointing; enable per-block `use_reentrant=False` checkpointing if required. Benchmark compilation after establishing the eager baseline.

## Memory and software acceptance

FP32 weights + gradients + two Adam moments require **750 MiB (0.73 GiB)**; BF16 weight copies can add approximately **94 MiB**. Activations, logits, loss buffers, CUDA workspaces, and allocator reservation are additional. These figures establish feasibility, not measured peak usage.

**Before the long run:** warm up, then profile 20 complete **two-pass optimizer updates**, including accumulation and optimizer-state allocation. Require **≤12 GiB peak PyTorch reserved memory** and **≥2 GiB free device memory**. Select the fastest passing microbatch; recheck after compilation or kernel changes.

Use an official stable PyTorch build containing **`sm_120`** support with a compatible CUDA runtime (**12.8+**). Verify `torch.version.cuda`, `torch.cuda.get_arch_list()`, and a fused-attention backward pass. If “CUDA 13.2” comes from `nvidia-smi`, it describes driver compatibility rather than the installed PyTorch runtime.

## Go/no-go

Record actual training tokens/second: **1B-token hours = 277,778 / tokens-per-second**, plus evaluation and saving. At 250M/500M/1B tokens, compare one/two-pass held-out loss and arithmetic/state-tracking accuracy. Compare against an eight-block, 49.16M nonlooped control at equal GPU-hours, including inference latency. Extend to 2B only if recurrence earns its compute.

**References:** [Huginn](https://arxiv.org/abs/2502.05171), [PyTorch Blackwell support](https://pytorch.org/blog/pytorch-2.7/), [SDPA](https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.scaled_dot_product_attention.html), [checkpointing](https://docs.pytorch.org/docs/2.16/utils/checkpoint.html), [NVIDIA driver/runtime distinction](https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html). Model dimensions and budgets are proposed choices.
