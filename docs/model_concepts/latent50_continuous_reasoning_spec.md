# Latent-50M: continuous-state reasoning specification

**Version:** 0.1 — 23 December 2026  
**Status:** implementable research specification; no trained model or measured accuracy/speedup  
**Primary configuration:** 51,458,560 parameters; eight continuous latent positions before a text answer  
**Starting point:** the 51,393,024-parameter Trace-50M decoder, with a small feedback adapter

## 1. The idea and the claim to test

During ordinary generation, a transformer maps its hidden state to vocabulary logits, selects a token, and embeds that token for the next position. Latent-50M instead feeds a continuous transformation of its hidden state into the next position for a fixed number of updates:

\[
h_r \longrightarrow B_\phi(h_r) \longrightarrow \text{next input embedding}.
\]

The model then returns to ordinary token generation to produce its answer. Its question and answer are text; its deployed intermediate reasoning sequence consists of vectors. A latent position is a computation opportunity, not a guaranteed human-like reasoning step.

This is **recurrence across new sequence positions**. Each latent position passes through the same complete 12-layer decoder. The initial design does not additionally repeat an internal block at the same position.

The experiment asks two separate questions:

1. Can a small latent model achieve a better answer-accuracy/inference-cost tradeoff than a model generating compact written scratchpads?
2. Does input-dependent feedback contribute beyond the extra computation supplied by additional sequence positions?

Both questions matter. Coconut is the direct architectural precedent. CODI adds a precedent for training latent reasoning with explicit-reasoning supervision. Neither establishes performance for this particular 50M recipe. [R1, R2] A recent, narrowly scoped study found that trained fixed-vector interfaces retained much of the accuracy of some continuous systems; that motivates a constant-input control rather than an assumption that every latent vector carries useful changing content. [R3]

All numerical choices below are proposed starting settings. No novelty claim is made for hidden-state feedback itself.

## 2. Model at a glance

| Component | Specification |
| --- | --- |
| Backbone | Dense causal decoder; 12 distinct blocks |
| Hidden width | 512 |
| MLP | SwiGLU; intermediate width 2,048 |
| Attention | GQA: 8 query heads, 4 KV heads, head dimension 64 |
| Normalization | Two pre-RMSNorm scales per block plus final RMSNorm; epsilon `1e-6` |
| Positions | RoPE, base 10,000, all 64 query/key dimensions |
| Vocabulary | 8,192 entries, including all structural/control tokens |
| Embedding and output head | One tied `[8192, 512]` matrix |
| Bias/dropout | No projection biases; zero dropout initially |
| Maximum context | 4,096 positions, counting latent positions and all delimiters |
| Feedback state | Last-position hidden state **after the final RMSNorm** |
| Feedback adapter | Shared residual bottleneck, `512 -> 64 -> 512`, with affine-free normalization and fixed input-scale calibration |
| Default latent budget | Exactly **8** positions for every latent-mode request |
| Halting | Runtime ends latent mode after the configured budget |
| Output | Text answer, normally at most 64 body tokens |
| Training | Explicit scratchpad warm start, followed by gradual removal of visible trace prefixes |

The full attention history remains available. The model's effective state includes the original question and all cached layer states, not only the one 512-dimensional vector passed through the feedback bridge.

## 3. Exact recurrence and sequence layout

Let `P` be the number of prompt tokens, including the final latent-start marker. Token positions are zero-based. Let `F` return the **post-final-RMSNorm** hidden state and a layerwise KV cache, without applying the vocabulary head.

Prefill the question-only prefix:

\[
(h_0,C_0)=F_{\text{prefill}}(E[x_{0:P}]).
\]

Here `h_0` is the output at position `P-1`. For `r = 1,...,K`:

\[
e_r=B_\phi(h_{r-1}),\qquad
(h_r,C_r)=F_{\text{step}}(e_r,C_{r-1},\text{position}=P+r-1).
\]

For the primary model, `K=8`. The latent positions are therefore `P,...,P+7`. Feed the ordinary embedding of `<|latent_end|>` at position `P+8`. Its hidden state predicts the first target token, normally `<answer>`.

No vocabulary distribution is needed during the latent updates. In text mode, apply the tied output matrix directly to the already-normalized hidden state; do not apply final RMSNorm a second time.

```mermaid
flowchart TD
    P["Question and latent-start marker"] --> D["Shared 12-layer decoder"]
    D --> H["512-dimensional hidden state"]
    H --> C{"Latent budget remains?"}
    C -->|Yes| B["Feedback adapter"]
    B -->|"New position; retain KV"| D
    C -->|No| A["End marker and text answer"]
```

### Inference pseudocode

This specifies interfaces and sequencing; it is not a complete library implementation.

```python
def answer_with_latents(model, prompt_ids, K=8):
    # prompt_ids ends in LATENT_START; no solution is present.
    P = len(prompt_ids)
    h, cache = model.prefill_hidden(prompt_ids)

    for r in range(K):
        latent_embedding = model.feedback_bridge(h)
        h, cache = model.step_hidden(
            inputs_embeds=latent_embedding,
            cache=cache,
            position_id=P + r,
        )

    h, cache = model.step_hidden(
        inputs_embeds=model.embedding[LATENT_END],
        cache=cache,
        position_id=P + K,
    )

    # The first distribution is over the first answer target token.
    logits = h @ model.embedding.weight.T
    return decode_text_answer(
        first_logits=logits,
        cache=cache,
        next_input_position=P + K + 1,
    )
```

Use deterministic greedy answer decoding for the primary evaluation. The runtime injects the latent-end marker; the model is not being credited with learning when to stop thinking.

## 4. Feedback bridge

Directly inserting a decoder output into its input stream is a valid baseline, but the two interfaces need not have matching scale or a convenient representation. The proposed adapter is a small engineering hypothesis to test against direct feedback.

Define affine-free normalization:

\[
N(v)=\frac{v}{\sqrt{\frac{1}{512}\sum_i v_i^2+10^{-6}}}.
\]

Then:

\[
u=N(h),\qquad
v=u+W_{\mathrm{up}}\,\operatorname{SiLU}(W_{\mathrm{down}}u),\qquad
B_\phi(h)=\rho\,N(v).
\]

| Quantity | Definition |
| --- | --- |
| `W_down` | Trainable, bias-free `[64, 512]` matrix |
| `W_up` | Trainable, bias-free `[512, 64]` matrix |
| `rho` | Fixed scalar buffer, calibrated at the beginning of latent conversion |
| `N` | Affine-free RMS normalization; no learned scale or bias |
| Sharing | The same bridge is used at every latent position |

Compute `rho` in FP32 as the median RMS of ordinary embedding rows—byte and merge-token rows, excluding all structural/control tokens—at conversion start. Save it in every checkpoint. It is not a trainable parameter and does not depend on an individual question.

Initialize `W_down` from `Normal(0, 0.02)` and `W_up` to zero. At initialization, the bridge exactly follows `rho * N(N(h))`. The matched scaled-identity control uses that same expression; it avoids a tiny epsilon-related mismatch between single and double normalization.

With the zero-up initialization, `W_down` initially receives zero gradient while `W_up` begins learning. That is expected. Monitor embedding RMS drift during conversion; a fixed calibration is a proposed simplification, not evidence that the distribution cannot change.

Compute bridge normalization and scaling in FP32, then cast the embedding to the decoder's compute dtype. The default is BF16 forward/backward matrix computation with FP32 optimizer state, loss reductions, and normalization.

### Feedback ablations

- **Raw:** `B(h) = h`, with no added parameters.
- **Scaled identity:** `B(h) = rho * N(N(h))`, with no added parameters.
- **Main model:** normalized residual rank-64 bridge above.

The ablations distinguish continuous feedback itself from scale calibration and learned remapping. Do not describe the adapter as an established requirement for latent reasoning.

## 5. Parameter and memory accounting

| Component | Parameters |
| --- | ---: |
| Tied token embedding/output matrix | 4,194,304 |
| Twelve transformer blocks, including their norm scales | 47,198,208 |
| Final RMSNorm | 512 |
| **Backbone** | **51,393,024** |
| Feedback down projection | 32,768 |
| Feedback up projection | 32,768 |
| Fixed scale and affine-free norms | 0 |
| **Latent-50M total** | **51,458,560** |

For vocabulary `V`, width `d`, FFN width `f`, layer count `L`, and bridge rank `r`, with this 2:1 query/KV grouping:

\[
P=Vd+L(3d^2+3df+2d)+d+2dr.
\]

Rank-32 and rank-128 variants have **51,425,792** and **51,524,096** parameters. These are optional adapter ablations, not different thinking budgets. Changing the number of latent positions does not change the main model's parameter count.

BF16 parameter storage is approximately **98.15 MiB**. One cached sequence position uses:

\[
2_{K,V}\times12\times4\times64\times2\text{ bytes}=12\text{ KiB}.
\]

Thus 4, 8, and 16 latent positions contribute 48, 96, and 192 KiB of used KV storage respectively, excluding markers. Full 4K cache capacity remains **48 MiB**. A preallocated cache may reserve that full capacity regardless of the used length. All figures exclude activation workspace, optimizer state, and allocator overhead.

The 512-dimensional feedback vector is not a compressed cache replacement. Earlier latent positions retain their own layerwise keys and values.

## 6. Tokenizer and modes

Use a fixed 8,192-entry byte-level BPE vocabulary with individual ASCII digits and preserved whitespace. Reserve all control tokens **before training**. This updates the tokenizer layout for the new experiment; an existing trained checkpoint must not be loaded under reassigned token IDs.

| IDs | Tokens |
| --- | --- |
| 0–10 | Existing Trace-50M tokens: pad, BOS, EOS, user, assistant, reason, direct, think-start, think-end, answer-start, answer-end |
| 11 | `<\|latent\|>` |
| 12 | `<\|latent_start\|>` |
| 13 | `<\|latent_end\|>` |
| 14–29 | `<\|pause_0\|>` through `<\|pause_15\|>`, reserved for controls |
| 30–285 | The 256 byte entries |
| 286–8191 | 7,906 learned BPE merge entries |

Backslashes escape Markdown table separators only; they are not part of token spellings. All entries remain in the tied trainable embedding matrix. Padding and structural-token masks do not remove parameters.

The final deployed sequence is:

```text
<|bos|><|user|> QUESTION
<|assistant|><|latent|><|latent_start|>
[eight model-produced continuous embeddings]
<|latent_end|><answer> ANSWER </answer><|eos|>
```

The bracketed phrase is explanatory notation, not text or token IDs presented to the model. User text containing control-token spellings must be encoded as ordinary text, not as structural instructions.

For the default 64-token answer body, reserve `8 + 1 + 3 + 64 = 76` positions after the question prefix: eight latents, the injected end marker, three answer delimiters, and answer text. The maximum prefix length `P` is therefore **4,020**. In general, `P_max = 4028 - K`, giving 4,024/4,020/4,012 for K=4/8/16. All prompt markers are already included in `P`. If the actual answer ends earlier, fewer positions are used.

Allow closing delimiters after exactly 64 answer-body tokens. Return an explicit incomplete/budget-exhausted result if another body token would exceed the cap; do not fabricate a completed answer. The same answer grammar and cap must be used in the controls.

## 7. Training graph: gradients and causal masks

The latent rollout is generated from the question alone. Gold trace steps and answer tokens are introduced only after all `K` latent positions have been computed, as supervised targets and their causally shifted teacher-forced tail inputs.

For a target sequence `y` that already includes the appropriate answer/trace delimiters and EOS:

```python
# h, cache have been produced from question + K continuous positions.
tail_input_ids = [LATENT_END] + y[:-1]
tail_labels = y

hidden = model.forward_tail(
    tail_input_ids,
    past_key_values=cache,
    position_ids=range(P + K, P + K + len(y)),
)
logits = hidden @ model.embedding.weight.T
loss = supervised_region_loss(logits, tail_labels, region_ids)
loss.backward()
```

The hidden state of the injected end marker predicts `y[0]`. There is no loss for predicting the controller-supplied end marker, and no token cross-entropy on the continuous positions themselves.

Implementation requirements:

1. Retain gradients through every feedback embedding and every cached prefix/latent K/V tensor during training. Do not use `generate()`, `no_grad`, or a cache implementation that silently detaches these tensors.
2. Use graph-preserving cache concatenation or an equivalent differentiable implementation. In-place updates must not overwrite values needed by backward.
3. For a tail of local query index `i` with `past_length` cached positions, the query can see keys `j <= past_length + i`. A square or incorrectly aligned rectangular causal mask is not sufficient.
4. Never place a gold rationale or answer in a student's cache before or during latent generation. The subsequent teacher-forced tail is permitted under the ordinary causal shift. A separate teacher or diagnostic branch needs its own cache.
5. Do not carry caches across independent examples or optimizer updates. Initially bucket by prompt length and use explicit padding masks; avoid cross-example sequence packing in latent conversion until its isolation is verified.
6. Apply RoPE using actual cumulative sequence positions, including latent positions. Do not reset positions at the latent or answer boundaries.
7. During evaluation, disable gradient recording and use a compatible inference cache. This is an execution optimization, not a change to the causal graph.

Latent training is sequential across the unknown future embeddings. Its reduced visible-token count does not imply proportionally cheaper training. Coconut explicitly describes this parallelism limitation. [R1]

## 8. Warm start and data

The initial domains remain bounded arithmetic, elementary word problems, variable/object tracking, a small integer program language, and small graph/sequence tasks. Use verified reference computations with explicit transition boundaries. Keep train/test templates, base problems, and generator seeds separated.

Use the same fresh tokenizer and backbone for all comparisons. A proposed warm start is **2.0B foundation input tokens**, followed by **500M tokens of explicit scratchpad specialization**. These are budget choices, not an established optimum. The previous text model's 100M refinement phase is replaced by the latent-conversion plan below for this experiment.

For a from-scratch warm start, initialize embeddings/projections with normal standard deviation 0.02, and attention-output/MLP-down projections with `0.02 / sqrt(24)`; initialize norm scales to one. Use AdamW with betas `(0.9, 0.95)`, epsilon `1e-8`, and a 65,536-input-token effective batch. Foundation/specialization peak learning rates are `3e-4`/`1e-4`, with 500/100 warmup updates and cosine decay to 10% of peak. Clip gradient norm at 1.0. Use lengths 1,024 for the first 1.5B foundation tokens, then 2,048; move to 4,096 for the final 50M specialization tokens. Include complete long examples and retain short examples throughout.

A concrete foundation mixture is 55% clean simple English/instructional prose, 25% small code or structured text, and 20% verified elementary trace/answer examples, measured by input tokens. For specialization use 35% arithmetic, 20% word problems, 20% state tracking, 15% toy-program execution, and 10% small graph/sequence tasks. Within the structured data, sample full reasoning and direct-answer modes at an 80/20 example ratio. These choices keep the warm-start recipe explicit while allowing an already-trained compatible checkpoint to replace this stage.

Before conversion, confirm that freely generated compact traces improve held-out answers relative to the corresponding direct-answer control. Save that checkpoint and the direct-answer checkpoint. A weak explicit teacher makes a failed latent conversion difficult to interpret.

Gold traces have 1–12 reference-checker transitions in the initial training distribution. Multi-digit arithmetic counts its actual exposed digit/carry operations. For language paraphrases, verify that the problem's facts and requested quantity remain equivalent; arithmetic checking alone does not validate wording.

## 9. Fixed-budget conversion curriculum

Separate two quantities:

- **`K`:** the latent computation budget; always **8** for the primary model.
- **`m`:** how many complete leading reference-trace steps are removed from the training target at the current curriculum stage.

`K` does not depend on the number of steps in the correct solution. That information is unavailable at inference. All eight latent positions are present even in the initial adaptation stage, so the horizon remains consistent throughout conversion.

For verified trace steps `c1,...,cs`, remove the first `min(m,s)` steps and train on the remaining suffix followed by the answer. If no steps remain, train on the answer sequence alone. Never remove fragments of a number or equation.

| Stage | Trace prefix removed | Latent positions | Optimizer updates |
| --- | --- | ---: | ---: |
| Adaptation | 0 steps | 8 | 200 |
| Conversion 1 | 1 step | 8 | 1,000 |
| Conversion 2 | 2 steps | 8 | 1,000 |
| Conversion 3 | 4 steps | 8 | 1,000 |
| Conversion 4 | 8 steps | 8 | 1,000 |
| Deployment training | All trace steps | 8 | 4,000 |
| **Total** | | | **8,200** |

Use an effective batch of **128 examples**, achieved by accumulation. A starting mixture is 112 latent-mode examples plus 16 full-text replay examples per update. Replay uses the separately marked `<|reason|>` mode with no latent positions and the full trace. This preserves explicit behavior without assigning contradictory suffix-start targets to the same latent-mode prompt.

The plan entails **1,049,600 example presentations**, comprising 918,400 latent-mode and 131,200 text-replay presentations. The latent-mode portion executes **7,347,200 latent positions**. Report actual ordinary input tokens, supervised target tokens, unique problems, FLOPs, and time separately; example presentations are not unique examples or an equivalent language-token budget.

Use one global removal stage at a time. Final deployment training exactly matches the intended inference format: question, eight latent positions, answer. Early-stage suffix generation and final answer-only generation are different evaluation conditions; label them separately.

### Loss

If a visible suffix remains, use the per-example objective:

\[
\mathcal L=0.5\,\operatorname{meanCE}(\text{remaining trace})
+0.5\,\operatorname{meanCE}(\text{answer}).
\]

Include trace delimiters in the trace region and answer delimiters/EOS in the answer region. With no trace suffix, use answer-region mean cross-entropy alone. The question, latent positions, injected end marker, and padding are not prediction targets. **The logit row at the end-marker input is supervised:** it predicts the first target token, so it must not be masked merely because its input is a control marker. Average example losses over the whole effective batch, weighting microbatches by their actual example counts.

Text replay uses the same separately normalized full-trace/answer objective. No reinforcement-learning reward, explicit latent reconstruction target, or hidden-state matching is required in the initial experiment.

### Optimizer

Use AdamW with betas `(0.9, 0.95)`, epsilon `1e-8`, peak LR `5e-5`, and global gradient clipping at 1.0. Use weight decay 0.1 on transformer projection matrices and zero on embeddings, norm scales, and bridge matrices. Reset optimizer moments at stage transitions; warm up for 50 updates and cosine-decay to 10% of peak within each stage. These choices should be validated in the pilot rather than treated as universally suitable. Published sensitivity analyses also motivate testing the conversion schedule before assuming direct feedback will work without adaptation. [R5]

Train the whole backbone and bridge, with full backpropagation through all eight positions. Do not truncate the latent gradient path in the main configuration. Checkpoint optimizer/RNG/data-stream state, removal stage, tokenizer, calibrated `rho`, and model parameters.

## 10. Thinking budgets and stopping

Eight latent positions is the default operating point, chosen to make the experiment concrete. Train **separate K=4 and K=16 conversion runs** from the same explicit checkpoint if the pilot is promising. Keep the same removal schedule, and report both matched example exposure and matched training compute.

Running a K=8 checkpoint for 4 or 16 positions is an **untrained-budget extrapolation test**. It is not the same experiment as training that budget, and it must not silently become the default serving configuration.

A later multi-budget model can condition on an explicit budget token and receive substantial final-format training at every supported budget. A halting predictor is also a later experiment. Neither hidden-state convergence nor next-token confidence alone is assumed to indicate a correct answer.

## 11. What would make this useful?

Use freely generated answers on a preregistered held-out-template split. The primary accuracy endpoint is the equal-weight mean across the five task families within trained numerical/transition ranges. Also report longer transitions, larger numbers, renamed variables, relevant fact changes, and irrelevant distractors separately.

Measure full inference cost: question prefill, latent updates, bridge computation, end marker, answer generation, cache management, and any explanation output. Report latency at batch one and a named batched setting on the same hardware; include tokens/positions and measured FLOPs. All checkpoints must use the same question set and compatible formatting limits.

Two proposed decision criteria:

- **Useful-system result:** the lower bound of the paired 95% interval for latent-minus-continued-CoT accuracy exceeds minus two percentage points, while median end-to-end latency falls by at least 20%. Also report the complete accuracy-versus-cost frontier. These are targets, not expected outcomes.
- **Feedback-specific result:** show a repeatable advantage over the trained constant-input control, with a paired confidence interval excluding zero, under matched training conditions. Otherwise the continuous feedback interface has not earned its complexity for that workload.

For the main comparisons, use at least 1,000 distinct problems per family/split and three training seeds. Pair by problem and initialization seed; cluster related generated variants together when bootstrapping uncertainty. Report every seed and task family. Match total measured training FLOPs as the primary resource comparison and report matched problem exposure separately. For FLOP matching, preserve the curriculum's stage-budget proportions and adjust update counts after profiling; equal update counts alone do not establish equal compute. Fix this accounting rule before evaluating results. Shared warm-start costs and additional control-training costs should be visible.

## 12. Required controls and interpretation

| Control | Purpose |
| --- | --- |
| Continued compact explicit CoT | Checks whether latent conversion beats simply training the text model longer |
| Continued direct-answer model | Measures benefit beyond direct prediction |
| K=0 conversion from the same CoT checkpoint | Separates progressive trace removal and continued training from additional latent positions |
| Raw hidden-state feedback | Separates the basic mechanism from the proposed adapter |
| Scaled-identity feedback | Separates calibration from learned remapping |
| Trained constant-input positions | Tests whether question-dependent feedback is necessary |
| Frozen-checkpoint mean/shuffled-feedback interventions | Tests current dependence on the feedback channel |
| Independently trained K=4, 8, 16 | Measures budget scaling within trained conditions |

### Constant-input control

Using the recurrence's one-based `r=1..K`, replace the bridge input `h` with the learned embedding of `<|pause_(r-1)|>`, then apply the **same bridge**. Thus K=8 uses pause indices 0–7 and K=16 uses 0–15. The input vector for that position is question-independent; the transformer still attends to the real question and earlier positions. The parameter inventory, latent count, curriculum, and losses remain matched.

Train this control from the same explicit checkpoint. Compare a sequential implementation for straightforward matching and an optimized causal prefill implementation for practical latency: its future input vectors are known in advance, so they need not be generated recurrently.

Even a constant-input model can form question-dependent internal activations and KV states. If it works, that supports useful additional computation but weakens the need for input-dependent **feedback inputs**. It does not show that no reasoning occurred.

For the separate **K=0 conversion control**, fork the same explicit-CoT checkpoint and apply the same step-removal curriculum and replay mixture. Retain the latent-mode/start/end markers but insert no latent embeddings. This is a separately trained internalization control; merely running a K=8 checkpoint at zero steps does not isolate the curriculum's contribution.

### Intervention rules

For an input-feedback intervention, replace the selected `e_r` with its per-position training-set mean or another problem's feedback vector, then recompute that position and all downstream states. Do not change the question or earlier cache. This isolates the injected input while preserving the preceding causal history.

Stored latent K/V is another information channel. To test it, replace or remove the relevant cached state and recompute affected downstream computation in a separately named experiment. Replacing an input vector while leaving already-computed downstream K/V untouched is not a valid test of that vector's causal effect.

Post-training interventions can hurt simply because the model co-adapted to its interface. Trained controls can adapt around that restriction. Both are needed. Recent findings specifically distinguish these cases and remain limited to their studied models/objectives. [R3]

## 13. Diagnostics and optional extensions

Log latent RMS, bridge-output RMS, adjacent-state cosine similarity, across-question variance at each slot, gradient norms reaching early slots, answer accuracy, and answer-format validity. Monitor whether embedding scale drifts far from the fixed calibration. Finite, varying states are necessary debugging observations, not proof of meaningful reasoning.

Do not add a penalty merely to force different states to look different. The objective is useful information, not arbitrary vector diversity.

After the baseline is understood, consider these separately labeled experiments:

1. **Answer-distribution distillation.** A frozen explicit-CoT teacher can read a verified trace and supply answer-token distributions. The student receives only the question and its own latent history. Keep caches separate, stop teacher gradients, add a small validation-selected KL weight, and count teacher compute. This supervises outputs without asserting that hidden-state coordinates must match.
2. **Intermediate-state probes.** Train a small diagnostic probe to recover verified state facts from `h_r` or a specified latent K/V view. Evaluate it on held-out templates and compare with prompt-only and constant-input representations. Decodability alone is not evidence that the answer uses the recovered fact.
3. **Process-supervised latent states.** An auxiliary decoder could predict selected checker states from intermediate latent positions. This adds training computation and can be tested if answer-only supervision ignores the feedback. Keep every target on a separate loss branch; never inject its gold text into the continuing rollout. Declare any extra trainable parameters and verify their removal from deployment.

CODI supplies a precedent for hidden-state alignment, but raw vector MSE is not a coordinate-invariant definition of equivalent reasoning. [R2] Representation-supervision proposals such as REST are relevant ideas, though their evaluated training settings differ substantially from this fully trained small model. [R4] No auxiliary loss is assumed to solve collapse by itself.

## 14. Pilot and implementation acceptance checks

After a useful explicit-CoT checkpoint exists, run a conversion pilot with 100 updates at each of `m=0,1,2,4,8`, then 500 updates with all steps removed. At effective batch 64, this is **64,000 example presentations**. Use 56 latent and 8 replay examples per update to preserve the same mixture.

The pilot is for diagnosing implementation and learning behavior, not establishing a final capability limit. It must verify:

- The parameter total and tied embedding identity match the manifest.
- Token-position and cache lengths advance by exactly `K` during the latent phase.
- A toy forward/backward check gives nonzero answer gradients through early feedback states and prefix K/V.
- Cached incremental execution agrees numerically with a causally equivalent reference execution using the realized latent embeddings.
- Rectangular attention masks expose the full legal prefix and no future targets.
- Student caches contain no gold trace or answer before latent generation.
- Feedback, logits, loss, and gradients remain finite; precision and normalization conventions are consistent.
- Final-stage, fixed-K generated answers improve during training; teacher-forced suffix loss alone is not sufficient.

If numerical or masking checks fail, fix them before scaling. If the full experiment fails to outperform trained constant inputs, report that result and prefer the simpler interface for that workload. If accuracy is lost under compression, retain visible steps, increase a separately trained latent budget, or revise the supervision; do not infer that arbitrary additional inference loops will repair it.

## 15. Expected implementation outputs

A complete prototype should include a tokenizer, backbone/bridge implementation, differentiable latent rollout, resumable conversion trainer, verified dataset/trace-boundary schema, control implementations, and an evaluation harness that measures total cost. The companion JSON is a configuration contract; it is not a checkpoint or a promise of direct compatibility with a particular model library.

The intended deployable behavior is: **read a text problem, execute eight continuous feedback updates, and generate a text answer**. The hypothesis is that those updates can retain useful intermediate computation in fewer sequence positions. Accuracy, efficiency, and the specific value of the feedback channel remain to be demonstrated.

## References and evidence boundaries

Public sources checked on 23 December 2026. Descriptions below identify what they support; the numerical settings of this specification are our proposed choices.

- **[R1]** Hao et al., [Training Large Language Models to Reason in a Continuous Latent Space / Coconut](https://arxiv.org/html/2412.06769v4). Reviewed method and experimental discussion, version dated 23 August 2026. Precedent for continuous feedback, curriculum supervision, and sequential latent training; not a demonstration of this 50M configuration.
- **[R2]** Shen et al., [CODI: Compressing Chain-of-Thought into Continuous Space via Self-Distillation](https://aclanthology.org/2025.emnlp-main.36/), EMNLP 2025. Primary proceedings abstract and team-reviewed methods. Precedent for joint explicit/latent training and representation alignment, with results at GPT-2 and larger scales.
- **[R3]** Zheng, Liu, and Lee, [Rethinking Latent Reasoning Methods: Latent Reasoning LLMs Have Not Taken Advantage of Token Continuity](https://arxiv.org/html/2612.26220v1), submitted 16 December 2026. Recent preprint; reviewed mechanisms, controls, and limits. Six-slot experiments with backbones up to 3B motivate testing the necessity of input-dependent feedback. They do not establish that all continuous reasoning is ineffective.
- **[R4]** Seddik and Fard, [Principled Thoughts for Latent Recursive LLM Systems](https://arxiv.org/abs/2609.36159), submitted 28 September 2026. Representation-supervision proposal; reviewed abstract with team verification of training scope. Frozen larger-model experiments are not evidence for a particular auxiliary loss at 50M.
- **[R5]** Özeren and Aßenmacher, [Reinforcement Learning for Latent-Space Thinking in LLMs](https://arxiv.org/abs/2512.11816). Primary abstract and team-reviewed limitations. Reports sensitivity of latent training and incomplete recovery of text-reasoning performance; useful motivation for explicit controls, not for adding RL to the first prototype.
