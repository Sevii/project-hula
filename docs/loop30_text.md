Purpose / size gates.
Execution executed blocks. Fixed two-pass deployment.
Dimensions attention and MLP projections.
Tokens / positions Normalization Dropout 0.
Loop30: GLM-inspired model spec
DESIGN PROPOSAL v0.1 | 22 DECEMBER 2026 | ONE-PAGE SPECIFICATION
Basis: GLM-5.4 discloses a pretrained-model conversion with a twice-run middle block, per-token update gates,
and shared-global plus fresh-local KV [1]. Dimensions, gate equations, and training choices below are proposed.
Text-only experimental decoder; 29,377,040 distinct parameters including embeddings and
2 input blocks + (4 shared core blocks) x 2 passes + 2 output blocks: 8 distinct / 12
Width 512; SwiGLU hidden 1,536; GQA 8 query / 4 KV heads, head dimension 64. Bias-free
8,192-token byte-fallback BPE, including specials; tied embedding/output matrix, no output
bias. Context 4,096; RoPE base 10,000, same token positions on both passes.
Pre-RMSNorm (epsilon 1e-6), two learned norm scales per distinct block; final RMSNorm.
Gated residual updates
For each core layer, pass, and attention/MLP branch, use a separate scalar-per-token gate on the existing
normalized input z:
x ← x + sigmoid(wTz + b) F(z)
Share attention/MLP weights and norms across passes. Initialize gate vectors to zero; biases +4.595 / -4.595
give pass-1 / pass-2 gates 0.99 / 0.01, approximately preserving the pretrained path. Gates then learn freely.
Attention and cache contract
Pass 1 uses dense causal attention. At each core layer, pass 2 uses one softmax over that layer's pass-1 global
KV plus pass-2 KV from the latest 256 tokens, including the current token. Allow overlapping positions. Use
identical causal/window masks in training, prefill, and decode; retain full gradients. Input/output blocks use
ordinary causal attention. Dense global attention is the small-model simplification; no sparse indexer.
Starting training recipe
Train the 8-block, one-pass base on 1B tokens, then add gates and continue for 200M tokens at two passes;
next-token cross-entropy throughout. Proposed mix: 60% English prose / 30% code / 10% arithmetic and
state-tracking data. Use BF16, full backpropagation, batch 131,072 tokens, AdamW (0.9, 0.95; epsilon 1e-8),
weight decay 0.1 excluding norms/gates, and gradient clipping 1.0. Base/conversion peak LR: 3e-4 / 1e-4;
warmup 200 / 50 steps, then cosine decay to 10% of peak.
Budget and acceptance check
Parameters: 4,194,304 tied embeddings + 25,174,016 block weights/norms + 512 final norm + 8,208 gates. At
4K context, batch 1, BF16: approximately 33 MiB persistent KV, excluding workspace. Compare against the
continued one-pass base at matched training FLOPs; report held-out loss, arithmetic/state-tracking exact
match, latency, and peak memory.
[1] Z.ai: GLM-5.4 official architecture documentation. This proposal has not been trained or benchmarked.