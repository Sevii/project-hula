# Gemma-48M | One pretrained block, four passes

**Concept v0.1 · 30 December 2026 · Text only · CPU initialization checked · Training untested**

Can a small recurrent model reuse a large donor's weights more effectively if it keeps the donor's full width? Build a **47,980,548-parameter** Hula model around the first local attention block of Gemma 4 E2B base. Keep the 1,536-dimensional residual stream and the 6,144-channel feed-forward network (FFN). Fit the budget by reducing the vocabulary and sharing one block across four passes.

**45,690,368 parameters (95.23%) can start as exact donor values.** That percentage measures how much of the recipient we can fill. It says nothing about how much of Gemma's behavior survives or how much training we can skip. The decisive comparison is a copied block versus a freshly initialized block with identical Gemma embeddings.

## Why try this instead of another Kestrel projection?

The [Gemma 512 experiment](../results/kestrel25_gemma_base_width.md) improved Kestrel-25M's bits per byte (BPB) by 2.43% over scratch at 100M training positions. It compressed each matched embedding from 1,536 to 512 values. The [Kestrel FFN experiment](../../plans/kestrel25_gemma_ffn.md) also compresses intermediate neurons and adapts Gemma's gated GELU to Kestrel's gated SiLU.

This design removes both conversions. A donor embedding enters the donor's own attention and FFN in the coordinates those matrices learned. The risk moves to depth. Gemma trained layer 0 to hand its output to another layer. Here it receives its own output three more times, then has to support next-token prediction directly.

## Architecture

```text
Hula token IDs  →  tied embedding E [8,192 × 1,536]  →  multiply by √1,536
                                    │
                                    ▼
                 ┌─────────────────────────────────────┐
                 │ Gemma layer 0, shared across passes │
                 │   local causal attention + residual │
                 │   gated GELU FFN         + residual │
                 │   fixed donor layer scalar          │
                 └──────────────────┬──────────────────┘
                                    │
                 pass 1 takes the full block output
                 passes 2–4 mix it with the pass input
                                    │
                                    ▼
                 fresh RMSNorm  →  Eᵀ  →  scale and cap  →  8,192 logits
```

Use [google/gemma-4-E2B at revision 433813a](https://huggingface.co/google/gemma-4-E2B/tree/433813a669639fd7eaa83155828e9000ed357d53). Layer 0 is the first block to see raw embeddings. It has its own key and value projections, unlike later layers that reuse another layer's cache. Its local heads are 256 wide. A full-attention block uses 512-wide heads and would exceed the budget with this FFN.

| Component | Proposed specification |
|---|---|
| Tokenization | Hula 8,192 vocabulary, tied input and output weights, original special IDs. Use the same 6,702 byte-exact matches as the [tokenizer audit](../audits/kestrel25_gemma_base_overlap_v1.json). |
| Sequence | 2,048 positions per training sequence. Causal attention over the current token and up to 511 earlier tokens in the same document. Reset positions at document boundaries. |
| Attention | 8 query heads, 1 shared key/value head, 256 values per head. Q projects to 2,048 even though the residual width is 1,536. Use explicit projection dimensions. |
| Position and scale | Normalize each Q and K head with RMSNorm using one 256-element gain per projection. Normalize V without a gain. Apply full rotary position encoding to Q and K with base 10,000. Set the attention logit multiplier to **1.0** explicitly. |
| FFN | Three bias-free projections. Multiply the tanh-approximate GELU of the gate by the up projection, then project down. |
| Normalization | Four separate residual-width RMSNorms, before and after each sublayer. Compute RMS in FP32 with epsilon `1e-6`. Use the stored gains directly. |
| Readout | Fresh unit-gain RMSNorm, tied unscaled embedding matrix, learned positive logit multiplier initialized at 0.25 and a final tanh cap of 30. |

Keep the attention and FFN operations in the [Gemma text configuration](https://huggingface.co/google/gemma-4-E2B/blob/main/config.json) and [reference implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4/modeling_gemma4.py). Omit the per-layer token input branch, its projections and norm, all other decoder layers, multimodal towers and Gemma's final norm. The missing branch changes even the first pass. Compare against a reference with that branch disabled.

### Recurrence

Let `B` be the retained block. Each `N` below has its own gain. The block's scalar `c` is a fixed buffer, read from the checkpoint as **0.0185546875**. Apply it to the complete residual output before interpolation.

```text
u    = x + N_post_attn(Attention(N_in(x)))
z    = N_pre_ffn(u)
v    = u + N_post_ffn(Down(GELU_tanh(Gate(z)) * Up(z)))
B(x) = c * v

x0 = √1536 * E[token_ids]
x1 = B(x0)
xr = x(r-1) + sigmoid(ar) * (B(x(r-1)) - x(r-1))     for r = 2, 3, 4
logits = 30 * tanh(exp(b) * (N_final(x4) @ Eᵀ) / 30)
```

Initialize the three scalar gate logits `ar` to `log(0.1 / 0.9)` and `b` to `log(0.25)`. Start with a small update on repeated passes so the network can learn how much to reuse. Backpropagate through all four passes from the final loss. Share the block weights and recompute keys and values at each pass. During decoding, keep a separate rolling cache per pass.

Four passes can reach at most **2,045 positions** including the current one (`1 + 4 × 511`). This falls three positions short of a full 2,048-token document. Do not silently switch to global attention to close that gap.

## Weight transfer and budget

Copy the retained tensors from `model.language_model.layers.0`. For the tied table, copy rows from `model.language_model.embed_tokens.weight` by matched token bytes. Keep the other 1,490 rows at their seeded values. No PCA, neuron selection, row normalization or rescaling of imported weights. Verify equality to the BF16 source before the first optimizer update.

| Trainable component | Shape or calculation | Total | Copied |
|---|---|---:|---:|
| Tied table, counted once | 8,192 × 1,536 | 12,582,912 | 10,294,272 |
| Attention Q and output | 2 × 2,048 × 1,536 | 6,291,456 | 6,291,456 |
| Attention K and V | 2 × 256 × 1,536 | 786,432 | 786,432 |
| FFN gate, up and down | 3 × 6,144 × 1,536 | 28,311,552 | 28,311,552 |
| Four sublayer norms and Q/K gains | 4 × 1,536 + 2 × 256 | 6,656 | 6,656 |
| Fresh final norm | 1,536 | 1,536 | 0 |
| Three repeat gates and one output scale | 3 + 1 | 4 | 0 |
| **Total** | **One physical block** | **47,980,548** | **45,690,368** |

BF16 weights occupy **91.52 MiB**. Four BF16 rolling KV caches use **2 MiB per sequence** at a 512-token window. These figures exclude activations, gradients, optimizer state and framework overhead.

Sharing saves parameters. Each pass still applies 35.39M matrix weights per token. Four passes plus the tied readout cost about **325M forward FLOPs per token** at a full local window, counting two FLOPs per multiply-add and excluding elementwise work. Measure throughput and peak memory before budgeting a run. Kestrel's H100 timings do not carry over.

## CPU check before training

A small [initialization audit](../audits/gemma48_initialization_probe_v1.json) used the pinned BF16 weights in a NumPy FP32 forward pass. Six hand-written prose, Lua and logic snippets supplied 94 positions, all with matched tokens. We measured the mean probability assigned to the token already at each position after four passes. No labels, optimizer steps or validation documents were used.

| Initialization | Output scale 1.0 | Output scale 0.25 | Hidden RMS at pass 4 |
|---|---:|---:|---:|
| Scratch | 99.97% | 1.78% | 1.926 |
| Gemma embeddings only | 96.40% | 1.21% | 1.945 |
| Gemma embeddings and block | 0.020% | 0.014% | 0.548 |

With the original scale, both controls assigned almost all probability to copying the input. Start **every arm at 0.25** to reduce that distortion. The lower scale changed confidence while preserving the ranking. The current token still ranked first on all 94 control positions and none of the copied-block positions. The copied block's output was nearly uniform at the lower scale. These differences make early loss alone a poor way to pick a winner.

For an independent check, we loaded the 13 retained parameter tensors and the fixed scalar into the Transformers 5.23.0 decoder layer with the per-layer input branch disabled. The largest absolute difference between NumPy and PyTorch hidden states was **0.0000105** across all three initializations and four passes. This checks the arithmetic on short inputs. It leaves long sequences, cached decoding, gradients and training quality untested.

## Smallest useful experiment

Run three fresh starts on the **same 48M architecture**. Historical Kestrel scores are context only. All trainable parameters update from step zero.

| Arm | Initialization | Question |
|---|---|---|
| S | Fresh tied table and block | How well does this architecture learn unaided? |
| E | Same fresh block as S, 6,702 Gemma embedding rows | How much comes from the embeddings? |
| F | Same table as E, plus the retained Gemma block and scalar | Does the internal block add anything? |

Use unit-length Gaussian rows for fresh embeddings and Gaussian matrices with standard deviation `1/√fan_in` for fresh projections. Fresh Q and K norm gains start at 0.25 each, other gains at one, and the fresh block scalar at one. The audit records the exact random streams. F versus E tests the complete block initialization, including its norm gains and fixed scalar.

1. **Verify the implementation.** Check tensor counts, token hashes, first-pass agreement with the branch-disabled reference, document isolation, cached versus full decoding, nonzero gradients and exact checkpoint restart. Test window boundaries and prompts with unmatched tokens. Confirm that disabling passes 2–4 reproduces the single-pass logits.
2. **Profile before committing compute.** Run the same short training smoke test for S, E and F. Check finite gradients, hidden RMS per pass, gate values, logit entropy, input-copy probability, throughput and memory. Reset all states afterward. If one arm collapses, fix the recipe and repeat the checks for all arms.
3. **Compare completed schedules.** Use seed 1729 and the [shared Loop30 and Gemma-48M protocol](../../plans/loop30_gemma48_100m.md#evaluation-protocol). Keep four passes fixed, match data cursors, optimizer, batch sizes and cooldown across arms, and train each for 100,007,936 positions. Measure reasoning separately on 588 paired PrOntoQA questions. Retain the 135-document aggregate and full weighted loss for continuity.
4. **Test whether the loop earns its cost.** At the final checkpoint, also score one and two passes with the same readout. Report quality and latency by depth. This is an inference ablation. A claim about the training benefit of recurrence requires a separately trained one-pass control.

### Decision

Use the [shared decision rule](../../plans/loop30_gemma48_100m.md#decide-what-worked). Test F against S before adding E, then test F against E. Require a positive 95% gain interval on pooled prose and Lua BPB and a decrease in weighted validation loss excluding PrOntoQA. Apply the 1% regression limit to prose and Lua alone and retain the paired Lua execution check. Report PrOntoQA results separately from promotion. These intervals describe one training seed.

If F passes, test a control that permutes the block's residual coordinates while leaving the embeddings fixed. It preserves layer scales and internal neuron pairings while breaking their alignment to the token table. If F and E tie, keep the simpler embedding transfer. If extra passes add no measurable value, compare a shallower model before scaling up.

Only after replication should we test a shorter schedule with its own cooldown, matched scratch control and end-to-end compute accounting. **The goal is less training for the same quality.** Copying 95% of the recipient is the experimental setup.
