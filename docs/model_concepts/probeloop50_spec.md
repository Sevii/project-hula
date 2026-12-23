# ProbeLoop-50M

**Version:** 0.2 · **Date:** 22 December 2026 · **Status:** proposed, untrained research model  
**Exact size:** 50,054,400 trainable parameters, including embeddings, normalization, and controllers.

## Concept

Each round runs equal-and-opposite perturbations of a token's working state through the same transformer core. A learned controller consumes the signed response and carries it into the next round. The hypothesis is that the model can learn which internal experiments improve its subsequent computation.

## Architecture

| Component | Specification |
| --- | --- |
| Topology | **2 causal input blocks → 4 shared cross-attention core blocks → 2 causal output blocks**; eight distinct blocks |
| Width / FFN | **640 / 2,240**; SwiGLU FFNs |
| Attention | GQA: **10 query heads / 5 KV heads**, head dimension **64** |
| Tokens / context | **8,192-token byte-fallback BPE**, specials included; tied embedding/output matrix; **4,096-token** context |
| Position / normalization | RoPE base **10,000**; pre-RMSNorm, epsilon **1e-6**; two learned norm scales per block, plus memory and final norms |
| Probe controller P | Bias-free GELU MLP: **1,280 → 80 → 640** |
| Update controller U | Bias-free GELU MLP: **1,920 → 160 → 640** |
| Execution | Train with **2–4 probe rounds**; evaluate initially at **4 rounds** |
| Parameter conventions | Bias-free projections; standard residuals; dropout **0**; core weights and norms shared across branches and rounds |

## One probe round

Let E be the input blocks' residual output. For position t, initialize **h = E[t]**, **s = 0**. Core memory is **C = RMSNorm(E)**. Response memory s persists across rounds and resets for each token.

With RMS and clipping computed over features independently at each position:

```text
v     = P(concat(h, s))
u     = v / max(RMS(v), 1e-6)
a     = 0.1 * max(RMS(h), 1e-3)
y_pos = F(h + a*u, C)
y_neg = F(h - a*u, C)
d     = (y_pos - y_neg - 2*a*u) / (2*a)
s_new = d * min(1, 5 / max(RMS(d), 1e-6))
h_new = (y_pos + y_neg)/2 + 0.1 * U(concat(u, s_new, s))
```

F is the four-block residual core, with no final normalization inside F. Subtracting **2au** removes its identity skip. Probe normalization and clipping are parameter-free; both 0.1 multipliers are fixed. Initialize P nonzero and only U's output projection to zero. Prototype paired core evaluations and subtraction in **FP32**.

## Causality and caching

Core queries come from the working state; each core layer projects keys/values exclusively from C. Both branches read identical memory, restricted to **j ≤ t** when predicting token t+1. Reuse original token positions for RoPE and cache each layer's projected memory across branches/rounds. Temporary branches never modify this memory. Only final committed states enter the causal output blocks. Preserve gradients through both branches and C during training.

## Exact parameter budget

| Component | Parameters |
| --- | ---: |
| Eight blocks, including their norms | 44,247,040 |
| Tied embedding/output matrix | 5,242,880 |
| Probe controller | 153,600 |
| Update controller | 409,600 |
| Memory and final norms | 1,280 |
| **Total** | **50,054,400** |

Four rounds require **eight core evaluations**, or **32 core-block applications**, plus four input/output-block applications and controller work. Repeated execution adds compute without duplicating parameters.

For a consistent size sweep, choose width d in multiples of 128, FFN width 3.5d, query/KV heads d/64 and d/128, and controller bottlenecks d/8 and d/4. With all other choices fixed:

**P(d) = 109.375d² + 8210d.** This specification uses d = 640.

## Starting training and evaluation plan

Warm-start the same architecture with one ordinary core evaluation for **1B tokens**; then train **200M tokens** with paired probes, sampling 2–4 rounds uniformly per minibatch. Use next-token cross-entropy and include graph/state-tracking examples with relevant and irrelevant input edits. These budgets are starting choices, not validated optima.

Starting optimizer: AdamW **β=(0.9, 0.95), ε=1e-8**, matrix weight decay **0.1** excluding norms, gradient clipping **1.0**, and global batch **131,072 tokens**. Warm-start/probe-stage peak learning rates: **3e-4 / 1e-4**; warmup **200 / 50 steps**, then cosine decay to 10% of peak.

Compare with ordinary recurrence using the same memory architecture, accounting for controller overhead when matching measured training/inference FLOPs. Include random-probe and mean-only trained controls, plus response-scrambling at evaluation. Report held-out loss, task exact match, latency, and peak memory. Accuracy gains that survive removal of the response signal do not establish that the proposed mechanism helped.

## Novelty boundary

Paired perturbations, latent branching, loop memory, and Jacobian-based recurrence have precedents [1–4]. The candidate contribution is **learned paired probes whose signed vector response becomes persistent state for the next inference loop**. The targeted review found no exact match; broader novelty and usefulness remain unverified. Latent sensitivity alone does not establish semantic counterfactuals or correctness.

1. [NC-GRPO / Perturb the Thought, Not the Pixels](https://arxiv.org/abs/2608.21595) — primary text reviewed through a public mirror.
2. [LatentHarness](https://arxiv.org/html/2609.39740v1).
3. [RecurTrace](https://arxiv.org/html/2609.03379v3).
4. [Jacobian switching linear dynamical systems](https://papers.nips.cc/paper/2021/file/8b77b4b5156dc11dec152c6c71481565-Paper.pdf).
