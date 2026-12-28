# LoopLong-50: 32K context on a 16 GB GPU

*One-page concept · 23 December 2026 · Proposed architecture; hardware fit and useful context unmeasured.*

**Goal:** a **50.31M-parameter** model for document reading and code on the RTX 5070 Ti. Train a **32,768-token total input/output window** with direct access to distant positions. Extend to 64K only after additional training and evaluation.

## Architecture

| Component | Specification |
| --- | --- |
| Layout | One local stem; shared core of **six local blocks + one global block**, repeated **1 or 2 times**; one local output block |
| Size | **50,311,040 parameters**; nine distinct blocks; **9/16 executed blocks** |
| Width / attention | **640** width; grouped-query attention: **10 query heads, 2 KV heads**, head width **64** |
| Attention reach | Local: **1,024 positions**, including the current token; global: all causal positions within the context |
| FFN / normalization | SwiGLU width **1,792**; pre-RMSNorm; bias-free projections; two learned norm scales/block and one final norm |
| Vocabulary / positions | **16,384-token** byte-level BPE, tied embeddings; RoPE base **1,000,000** throughout training |

Core weights/norms share across passes; positions stay fixed. Each pass queries distant evidence using updated representations. Keep loop count fixed throughout prefill/generation. Two passes execute fourteen local blocks and two global blocks; global attention still has quadratic computation.

## Making 32K training fit

- **Attention kernels:** fused, memory-efficient global attention and block-sparse local attention, such as FlexAttention with a sliding-window `BlockMask`. Verify GQA forward/backward on `sm_120`. A materialized 10-head 32K score tensor occupies **20 GiB in BF16**.
- **Activations:** BF16 autocast; FP32 weights, gradients, and Adam moments total **768 MiB**. At 8K+, checkpoint every executed block with `use_reentrant=False`; retain gradients through both passes.
- **Output loss:** checkpoint vocabulary projection and cross-entropy together on **1,024-token hidden-state chunks**. Full 32K logits occupy **1 GiB BF16 / 2 GiB FP32**; chunk before projection and release/recompute intermediates during backward.
- **Decoding cache:** **39 MiB** at 32K, batch one, two passes, BF16: 32 MiB global + 7 MiB local. Separate caches per block/pass; evict local entries beyond 1,024 tokens. Other memory is additional; training uses no KV cache.

## Training plan: 1B tokens

| Tokens | Sequence length | Microbatch × accumulation |
| --- | --- | --- |
| 700M | 2,048 | 4 × 8 |
| 100M | 8,192 | 1 × 8 |
| 100M | 16,384 | 1 × 4 |
| 100M | 32,768 | 1 × 2 |

Every update processes **65,536 tokens**. Use one pass for 50M tokens, then sample one/two passes equally per update; use two throughout the 32K stage. AdamW: LR **3e-4**, betas **(0.9, 0.95)**, matrix weight decay **0.1**, clip **1.0**; 500-update warmup, cosine decay to **3e-5**. Initialize matrices with σ=0.02; residual-output projections use σ/√32.

Use coherent documents/code; devote 10% of later-stage tokens to document-grounded retrieval, copying, and cross-reference examples. Split by source before generating tasks.

## Acceptance gates

Measure complete, warmed-up **32K/two-pass optimizer updates**: require **≤12 GiB peak reserved memory** and **≥2 GiB device memory free**. Record throughput at every length. Evaluate held-out loss, position-swept retrieval, multiple relevant spans, and multi-hop references at 2K/8K/16K/32K. Compare against a one-pass control at equal GPU-hours. Report effective context from these results; the configured window alone establishes access, not reliable recall.

**Basis:** [Mistral’s GQA/window attention](https://arxiv.org/abs/2310.06825), [Huginn recurrence](https://arxiv.org/abs/2502.05171), [FlexAttention](https://docs.pytorch.org/docs/2.16/nn.attention.flex_attention.html), [RULER evaluation](https://arxiv.org/abs/2404.06654). This combination, sizing, and curriculum are design proposals.
