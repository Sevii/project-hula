# Trace-50M: specification for a small model trained to generate chain of thought

**Version:** 0.1 — 23 December 2026  
**Status:** proposed architecture and training experiment; no trained checkpoint or benchmark results  
**Parameter count:** **51,393,024**, including the tied embedding/output matrix  
**Primary deliverable:** a causal language model that generates short, useful intermediate steps and then a final answer

## 1. Design decision and intended capability

Trace-50M is a conventional, dense, 12-layer decoder trained explicitly on a **scratchpad followed by an answer**. Its additional reasoning computation happens through generated tokens: later predictions can attend to earlier equations, intermediate values, and state updates. It also learns a direct-answer mode for short tasks and for controlled comparisons.

The first target is a compact English-language reasoner for arithmetic, elementary word problems, variable tracking, short program traces, and small graph/sequence tasks. Aim for clear, local computations with roughly 1–12 verified transitions during training. Treat more steps, unfamiliar compositions, and larger numbers as separate generalization tests. Open-domain knowledge and broad assistant behavior are outside the initial success criterion.

The architecture has no probe controller or latent-state perturbation mechanism. Depth recurrence is specified as a separate experiment in Section 13. Establishing the contribution of the training data and explicit scratchpad is the first research question.

**Evidence behind the choice.** Scratchpad supervision can be applied to ordinary decoders. Nye et al. evaluate long addition across models from 2M to 1B parameters; their much broader Python-execution experiments use a 137B model, so those results do not establish that a 50M model will execute arbitrary programs. [R1] TinyStories supports the value of a constrained language distribution at small scale, without establishing broad reasoning competence. [R2] Scratchpad representation itself matters: some formats help while others add operations that make a task harder. [R3]

All dimensions, token budgets, mixtures, optimizer settings, and decision thresholds below are **proposed starting choices**, not literature-derived optima or promised results.

## 2. Architecture

| Component | Required configuration |
| --- | --- |
| Model family | Autoregressive, text-only, dense causal decoder |
| Distinct transformer blocks | 12; no layer sharing in the primary model |
| Hidden width | 512 |
| Feed-forward network | SwiGLU; intermediate width 2,048 |
| Attention | Grouped-query attention: 8 query heads, 4 key/value heads, head dimension 64 |
| Attention visibility | Full causal attention over the current example |
| Vocabulary | Exactly 8,192 entries, including every byte and special token |
| Embedding/output weights | One shared matrix of shape `[8192, 512]`; no output bias |
| Normalization | Pre-RMSNorm; two learned scale vectors per block and one final scale vector; epsilon `1e-6` |
| Position encoding | RoPE on all 64 dimensions of each query/key head; base 10,000 |
| Maximum context | 4,096 tokens, including prompt, scratchpad, final answer, and delimiters |
| Biases | None in attention or MLP projections |
| Dropout | 0 in the starting recipe |
| Auxiliary heads | None |
| Training precision | BF16 matrix operations; FP32 normalization, attention softmax accumulation, loss reduction, and optimizer state |

Grouped-query attention shares keys and values across groups of query heads. The original GQA work provides the architectural precedent; its measured tradeoffs do not guarantee the same outcome at this scale. [R4]

### Forward computation

For each block, with attention and MLP norm parameters kept distinct:

```text
z = rms_norm_attention(x)
x = x + attention(z, causal_mask, original_token_positions)
z = rms_norm_mlp(x)
x = x + W_down(silu(W_gate(z)) * W_up(z))
```

After block 12:

```text
logits = rms_norm_final(x) @ embedding_weight.T
```

Scale attention logits by `1 / sqrt(64)`. Each KV head serves two query heads. Initialize projection and embedding weights with a zero-mean normal distribution of standard deviation 0.02; initialize the attention output and MLP down projections with standard deviation `0.02 / sqrt(24)`. Initialize RMSNorm scales to one. These initialization settings are part of the proposal and should be logged with the run.

### Causality and caching

Token position `t` may attend to positions `0..t` from the same example. It must not see later solution tokens. Use a block-diagonal causal mask when packing independent examples; reset position IDs at each example boundary. Prevent the end of one packed example from predicting the first token of the next.

During incremental decoding, maintain one ordinary KV cache per layer. The scratchpad remains in the same causal history when the model generates the final answer. Do not reset the cache or position IDs at `</think>`. Full-sequence prefill and incremental decoding must implement the same graph.

## 3. Exact parameter budget

The table counts all trainable entries, including embeddings, normalization scales, and reserved-token rows. There are no learned positional embeddings, adapter weights, scalar gates, or extra answer head.

| Component | Shape or calculation | Parameters |
| --- | --- | ---: |
| Tied input/output matrix | `8192 × 512` | 4,194,304 |
| Query projection, per block | `512 × 512` | 262,144 |
| Key projection, per block | `512 × 256` | 131,072 |
| Value projection, per block | `512 × 256` | 131,072 |
| Attention output, per block | `512 × 512` | 262,144 |
| SwiGLU gate, per block | `512 × 2048` | 1,048,576 |
| SwiGLU up, per block | `512 × 2048` | 1,048,576 |
| SwiGLU down, per block | `2048 × 512` | 1,048,576 |
| Two RMSNorm scales, per block | `2 × 512` | 1,024 |
| **One block** | Attention + MLP + norms | **3,933,184** |
| **12 blocks** | `12 × 3,933,184` | **47,198,208** |
| Final RMSNorm | `512` | 512 |
| **Total** | Embedding + 12 blocks + final norm | **51,393,024** |

For this attention grouping, the general count is:

\[
P = Vd + L(3d^2 + 3df + 2d) + d.
\]

Here `V=8192`, `d=512`, `f=2048`, and `L=12`. The non-embedding count is **47,198,720**. Tying weights means sharing the same parameter object; making a second initialized copy would invalidate this count.

At batch one and 4,096 cached positions, BF16 KV storage is:

\[
2_{K,V}\times12\times4096\times4\times64\times2\text{ bytes}
=48\text{ MiB}.
\]

BF16 parameter storage is approximately **98.02 MiB**. These are tensor-storage calculations, not total process or training-memory estimates; activations, attention workspace, optimizer states, and runtime overhead are additional.

## 4. Tokenizer and output protocol

Train one byte-level BPE tokenizer on training data only and freeze it before model training. The 8,192 entries include the 256 byte symbols and the 11 special tokens below. The remaining 7,925 entries are learned merges. Use a lossless pretokenizer that isolates each ASCII digit, disallows merges across digit boundaries, and preserves whitespace and newlines. Apply exactly the same rules at training and inference. Thus `24` appears normally in displayed text but is encoded as separate digit tokens.

| ID | Token | Purpose |
| ---: | --- | --- |
| 0 | `<\|pad\|>` | Padding; never an output target |
| 1 | `<\|bos\|>` | Beginning of an example |
| 2 | `<\|eos\|>` | End of an assistant completion |
| 3 | `<\|user\|>` | Task/question boundary |
| 4 | `<\|assistant\|>` | Completion boundary |
| 5 | `<\|reason\|>` | Request scratchpad plus answer |
| 6 | `<\|direct\|>` | Request answer without scratchpad |
| 7 | `<think>` | Beginning of scratchpad |
| 8 | `</think>` | End of scratchpad |
| 9 | `<answer>` | Beginning of final answer |
| 10 | `</answer>` | End of final answer |

The backslashes in this Markdown table escape table separators; they are not part of the token strings. IDs 11–266 are byte entries and IDs 267–8191 are learned merges. Literal text matching special-token strings inside user content must be encoded as ordinary bytes, not interpreted as structural delimiters. All embedding rows remain part of the counted trainable matrix; the padding mask is not a parameter-removal rule.

### Reasoning mode example

```text
<|bos|><|user|>
A shop has 6 boxes with 4 pencils in each box. It gives away 7 pencils.
How many pencils remain?
<|assistant|><|reason|><think>
total = 6 * 4 = 24
remaining = 24 - 7 = 17
</think><answer>17 pencils</answer><|eos|>
```

### Direct mode example

```text
<|bos|><|user|>
A shop has 6 boxes with 4 pencils in each box. It gives away 7 pencils.
How many pencils remain?
<|assistant|><|direct|><answer>17 pencils</answer><|eos|>
```

During generation the prompt ends immediately after the mode token. The model generates the opening delimiter and the completion. Include both modes on matched task families during training; the mode is supplied by the caller in version 0.1.

The scratchpad uses concise equations, named intermediate quantities, or explicit state updates. For multi-digit arithmetic, expose the relevant digit/carry/borrow state instead of requiring a whole difficult operation in one line. For program traces, record only changed variables plus the current instruction when possible. Add an explicit check only when it is independently checkable and useful. Do not reward verbosity, self-praise, or a claim that a check passed.

A generated trace is an observable computation artifact. Its fluency is not proof that it faithfully describes every internal cause of an answer; research has demonstrated misleading CoT explanations in other models. [R5]

## 5. Training objective

Use causal next-token prediction throughout. There is no separate reasoning head, learned verifier, or reinforcement-learning phase in the initial recipe.

For a structured reasoning example, let `C` contain its scratchpad target tokens, including `<think>` and `</think>`. Let `A` contain `<answer>`, the answer text, `</answer>`, and `<|eos|>`. Define:

\[
\ell_C=-\frac{1}{|C|}\sum_{t\in C}\log p_\theta(y_t\mid x,y_{<t}),
\qquad
\ell_A=-\frac{1}{|A|}\sum_{t\in A}\log p_\theta(y_t\mid x,y_{<t}).
\]

The proposed example loss is:

\[
\mathcal L_{\mathrm{reason}}=0.5\ell_C+0.5\ell_A,
\qquad
\mathcal L_{\mathrm{direct}}=\ell_A.
\]

Average the structured-example losses across examples, retaining example/segment IDs when packing. Normalize over all examples in the effective optimizer batch; weight microbatches by their example counts instead of averaging unequal microbatch means. This gives the answer region a defined contribution even when traces are long. Mask the user prompt, role/mode prefix, padding, and packing boundaries. Ensure the causal-label shift masks the *target token*, not an adjacent input token.

For unstructured pretraining text, use ordinary next-token loss averaged over valid tokens within each sequence. When a batch mixes text and structured examples, take the arithmetic mean of their sequence/example losses. Log the text, trace, and answer components separately. The sampler's token-mixture percentages specify exposure, not an implicit additional loss weighting.

The 0.5/0.5 split is a tunable proposal. Compare it with standard completion-token-mean cross-entropy in the pilot. Ordinary teacher forcing is used during training; all headline task accuracy must come from freely generated traces at evaluation.

## 6. Data and verification contract

The central training asset is a set of problems with **checked intermediate transitions and checked answers**. Start with deterministic generators and reference interpreters. Use controlled language templates for the initial word problems. Admit teacher-written paraphrases only after an independent semantic-equivalence check or manual review confirms the facts and requested quantity; an arithmetic checker alone cannot validate the wording.

| Task family | Share of Stage B input tokens | Initial scope and trace |
| --- | ---: | --- |
| Arithmetic and expressions | 35% | Addition/subtraction on 1–4 digit operands; multiplication initially at most two digits per factor; small exact divisions. Digit states or local expression evaluations. |
| Simple word problems | 20% | Quantities, grouping, transfers, and comparisons; short wording grounded in a generated expression/state graph. |
| Variable and object tracking | 20% | Assignments, transfers, swaps, counters, and object locations; explicit changed-state records. |
| Short program execution | 15% | A defined toy language with assignment, arithmetic, comparisons, branches, and bounded loops; instruction/state traces from its interpreter. |
| Small graph and sequence tasks | 10% | Reachability/path following, counting, and simple list operations; local, checkable transitions. |

Within each family, sample reasoning mode for approximately 80% of examples and direct mode for 20%. Report both example and token shares: these will differ because reasoning completions are longer. Use the same problem distribution for the two modes.

For the toy-program family, define eight integer registers `r0..r7` and operations for constant assignment, register copy, addition, subtraction, and multiplication by an integer constant in `[-9, 9]`. Add `if_lt` with two branches and `repeat k` with `k` in `0..4`; cap nesting at two levels. Use mathematical integer semantics and reject training programs whose values leave `[-9999, 9999]`, rather than silently overflowing. Record assignments, branch decisions, and loop-iteration boundaries as explicit checker transitions. Freeze the grammar and reference interpreter before generating the corpus; all traces must come from that version.

Required record fields are `problem_id`, `task_family`, `generator_version`, `template_id`, `split`, `question`, `mode`, `trace`, `answer`, `difficulty`, `reference_state_trace`, `verification_status`, and source/provenance metadata. The model sees only the serialized question and completion; metadata is for data management and evaluation.

For every accepted reasoning example:

1. Compute the answer using the reference implementation.
2. Validate each emitted transition against the previous state and operation.
3. Confirm the final state yields the answer and any required units.
4. Check that wording preserves the generated problem's facts and requested quantity.
5. Reject invalid or ambiguous traces, and regenerate overlong examples rather than truncating away the answer.

Keep all variants of a base problem in one split. Split generator structures/templates and random seeds before producing examples, and deduplicate normalized expressions/programs as well as text. The tokenizer must not see held-out examples. Reserve external test sets from all model and tokenizer training. Keep source licenses and corpus versions in the run manifest.

## 7. Starting training recipe

### Budget

Use **2.6 billion processed, non-padding input tokens** as a first full-run target, including prompt, trace, answer, and delimiters. This is a budget proposal, not a claim of compute optimality. Count repeated examples as repeated tokens, and report distinct problems separately. Supervised target-token counts must also be reported because prompts have masked loss.

| Stage | Token budget | Distribution and purpose |
| --- | ---: | --- |
| A: foundation | 2.0B | 55% clean, simple English and instructional prose; 25% small code/structured examples; 20% verified elementary problem/trace/answer examples. Learn language and begin learning the protocol. |
| B: scratchpad specialization | 0.5B | Task mixture from Section 6; explicit mode-conditioned solutions and clean stopping. |
| C: refinement | 0.1B | 70% fresh verified solutions, 20% correction tasks, 10% direct short responses, measured by input tokens. |

For Stage C correction tasks, place an explicitly labeled, incorrect proposed solution in the **prompt** and train on a verified corrected solution. Never present an unmarked incorrect trace as a positive target. This teaches a separate checking task; it does not establish spontaneous self-correction.

### Length and difficulty schedule

- Stage A: first 1.5B tokens at sequence length 1,024; remaining 0.5B at 2,048.
- Stage B: first 0.45B at 2,048; final 0.05B at 4,096. Include complete long examples so 4K batches are not merely packs of unrelated short sequences.
- Stage C: mix complete examples up to 4,096 tokens; include short examples throughout.
- During Stage B, use transition ranges 1–4 for the first 100M tokens, 1–8 for the next 200M, and 1–12 for the final 200M. Retain at least 25% short, 1–3-transition problems in every portion.
- Normally cap training scratchpads at 512 tokens; include a minority up to 1,024 where they remain complete and useful. Distribute difficulties within each stage instead of training only on its maximum.

A transition is one operation in the task family's reference checker, not a line of arbitrary prose. Count every emitted digit/carry/borrow update in arithmetic traces: a multi-digit operation can consume several transitions. Reject or defer examples exceeding the current transition cap rather than collapsing the count to make them fit. The primitive definition is fixed within each family; report operand size and transition count separately. Length generalization has been found sensitive to representation and random seed, so training context length is not a competence guarantee. [R6]

### Optimization

| Setting | Starting value |
| --- | --- |
| Effective batch | 65,536 non-padding input tokens per optimizer update; achieve by accumulation |
| Optimizer | AdamW; betas `(0.9, 0.95)`; epsilon `1e-8` |
| Peak learning rate | Stage A `3e-4`; B `1e-4`; C `5e-5` |
| Warmup | A: 500 updates; B: 100; C: 50 |
| Decay | Cosine to 10% of the stage's peak after warmup |
| Weight decay | 0.1 on projection matrices; 0 on RMSNorm scales and the tied embedding matrix |
| Gradient clipping | Global norm 1.0 |
| Precision | BF16 forward/backward where supported; FP32 reductions and optimizer state |
| Seed policy | One development seed; three independent seeds for the decisive comparison |
| Optimizer transition | Carry model weights between stages; restart optimizer moments and the LR schedule at each stage |

These budgets correspond to approximately 30,518, 7,630, and 1,526 optimizer updates respectively, allowing a smaller final batch. Save tokenizer, config, optimizer/RNG state, data-stream position, and corpus/generator versions with each resumable checkpoint.

First run a **150M-token pilot**: 100M foundation plus 50M scratchpad training. Its purpose is to catch data, numerical, formatting, and learning failures. A weak pilot does not prove the architecture cannot work at the full budget. Tune the few explicit choices using validation data; keep the final test sets untouched.

## 8. Decoding and resource limits

Default to greedy decoding for reproducible evaluation. Supply `<|reason|>` or `<|direct|>` in the input; automatic mode selection is outside this version.

For reasoning mode, allow **512 scratchpad-body tokens** and **64 answer-body tokens**, plus the five completion delimiters. Reserve that space before accepting the prompt: the maximum prompt at these defaults is `4096 - 512 - 64 - 5 = 3515` tokens. Direct mode reserves 64 answer-body tokens plus three delimiters.

Stop successfully only when a well-formed answer is followed by `<|eos|>`. Body quotas count only body tokens; a closing delimiter is allowed after exactly 512 scratchpad tokens or 64 answer tokens. If the next selected token would overrun a body quota before closing, or the context is exhausted before completion, return `budget_exhausted` and retain the partial text. Do not force closure by masking all further body tokens, fabricate a delimiter, or report an unfinished response as valid. Natural completion can occur much earlier than the limit.

Mask structural prompt-only tokens and padding from generation. Apply the same simple delimiter grammar in all primary comparisons: reasoning must open and close one scratchpad, then open and close one answer, then end; direct mode has only the answer sequence. The grammar enforces format, never arithmetic or answer correctness. Separately record unconstrained format validity so a decoder mask does not conceal a training failure.

Run answer-quality comparisons at scratchpad caps of 128, 256, 512, and 1,024 tokens, adjusting prompt limits accordingly. Report budget-exhausted cases as failures in the primary accuracy metric. More available tokens need not improve accuracy. Best-of-N sampling, a calculator, or an external verifier may be separate experiments and must include their full computation in the report.

## 9. Evaluation plan

The headline metric is **final-answer exact match on unseen problems using freely generated scratchpads**, with task-appropriate normalization fixed before evaluation. The primary endpoint is the equal-weight macro-average across the five task families on the held-out-template split, within trained operand/transition ranges. Use the default 512-token scratchpad cap. Compare runs at the same measured total training FLOPs; report inference costs separately. Also report per-family results so one easy task does not dominate the mean.

| Evaluation | What it establishes |
| --- | --- |
| Unseen instances within trained ranges | Whether the model learned beyond memorized examples |
| Held-out structures/templates | Transfer to different compositions and phrasings |
| More checker transitions | Performance at 13–16 and 17–24 steps where that task supports the range |
| Larger operands/longer lists/graphs | Difficulty-specific extrapolation curves |
| Relevant fact changes | Whether answers respond appropriately to changed problem conditions |
| Irrelevant distractors and renaming | Whether the solution survives superficial changes |
| Free-running trace validation | Valid transition fraction, full-trace validity, and earliest invalid step |
| Budget sweep | Accuracy, completion rate, generated tokens, and latency versus available scratchpad length |
| External word problems | Transfer beyond the synthetic generator distribution |

Use at least 1,000 examples per principal task/split and at least 20 held-out templates or generator-structure groups per family, subject to having enough distinct underlying problems. Pair evaluations by base problem and seed, keeping all paraphrases/variants in the same cluster. Use a paired hierarchical bootstrap over seed pairs and template/structure clusters within each family, with 10,000 resamples, for a 95% confidence interval on the primary difference. Report each seed, mean, token counts, and wall-clock latency on named hardware; three seeds still give a limited view of run-to-run variation. Build these split definitions before selecting training settings.

GSM8K can be an external transfer check; its official release contains multi-step word problems and solution annotations. [R7] In this initial specification, exclude both its train and test questions from training to make the transfer setting clear. Run the model without a calculator for the main result and label tool-assisted results separately. Do not choose a promised GSM8K score as the success criterion for an untrained 50M design.

### Required controls

1. **Direct-only training:** same architecture and source problem distribution, with intermediate targets removed. Train this control from the start, including direct versions of Stage A's structured data. This tests the whole training recipe.
2. **Same-model direct mode:** compare the reason and direct prompts on the mixed-mode Trace-50M checkpoint. This tests the inference behavior within that checkpoint, not the effect of scratchpad training in isolation.
3. **Data exposure and compute:** compare both matched problem exposures and matched measured training FLOPs. Traces add tokens; these matching conditions answer different questions. Add an equal-input-token view if convenient.
4. **Trace format:** compare compact state/equation traces with concise natural-language explanations from the same underlying computations.
5. **Objective:** compare the separately normalized region loss with standard completion-token-mean cross-entropy.
6. **Trace intervention:** in a separately labeled diagnostic, insert a wrong intermediate state, a corrected state, or an irrelevant line and test downstream behavior. Treat this as evidence about sensitivity to the supplied trace, not proof of complete faithfulness.

The central claim is earned only if scratchpad training and generation improve held-out answer quality at an explicitly stated budget. Printing `<think>` tags or matching teacher-forced traces is insufficient.

## 10. Proposed decision gates

These thresholds guide project decisions; they are not projected results.

- **Implementation gate:** exact parameter count, causal masks, loss boundaries, and prefill/incremental-cache equivalence are verified. No target leakage across packed examples.
- **Protocol gate:** at least 99% unconstrained, well-formed completions on a fixed set of short validation tasks; record budget failures separately.
- **Learning gate:** clear improvement in free-running answer accuracy over the pilot's early checkpoints, with a falling trace-invalidity rate. Investigate mismatches between teacher-forced loss and generated performance.
- **Reasoning gate:** at least a 5 percentage-point gain over the direct-only control on the primary endpoint in Section 9, with its paired 95% confidence interval excluding zero, at matched total training FLOPs. Use the measured compute of the planned full Trace-50M run as the common budget and preregister this accounting rule before training. Also show results at matched problem exposure and all inference costs.
- **Robustness gate:** repeat the decisive comparison with three seeds and report held-out compositions and length curves, including failures. Generalization is characterized, not guaranteed.

If the reasoning gate fails, inspect task representation, target correctness, data diversity, and error accumulation before increasing architecture complexity. A failure can also mean the chosen tasks do not benefit from the extra scratchpad operations.

## 11. Configuration snapshot

This is a specification schema, not a claim that a particular library accepts every field unchanged.

```json
{
  "name": "Trace-50M",
  "spec_version": "0.1",
  "parameter_count": 51393024,
  "vocab_size": 8192,
  "num_hidden_layers": 12,
  "hidden_size": 512,
  "intermediate_size": 2048,
  "num_attention_heads": 8,
  "num_key_value_heads": 4,
  "head_dim": 64,
  "hidden_act": "silu",
  "mlp_type": "swiglu",
  "max_position_embeddings": 4096,
  "rope_theta": 10000.0,
  "rms_norm_eps": 0.000001,
  "tie_word_embeddings": true,
  "attention_bias": false,
  "mlp_bias": false,
  "attention_dropout": 0.0,
  "residual_dropout": 0.0,
  "depth_recurrence": false,
  "pad_token_id": 0,
  "bos_token_id": 1,
  "eos_token_id": 2,
  "user_token_id": 3,
  "assistant_token_id": 4,
  "reason_token_id": 5,
  "direct_token_id": 6,
  "think_start_token_id": 7,
  "think_end_token_id": 8,
  "answer_start_token_id": 9,
  "answer_end_token_id": 10,
  "reasoning_body_token_limit": 512,
  "answer_body_token_limit": 64,
  "trace_loss_weight": 0.5,
  "answer_loss_weight": 0.5,
  "loss_normalization": "per_region_then_per_example"
}
```

## 12. Parameter-size experiments

The previous discussion requested an adjustable parameter size. Keep width, tokenizer, attention grouping, FFN width, data protocol, and output format fixed, and first vary the number of distinct layers:

| Variant | Layers | Exact parameters |
| --- | ---: | ---: |
| Trace-32M | 7 | 31,727,104 |
| **Trace-50M** | **12** | **51,393,024** |
| Trace-71M | 17 | 71,058,944 |

This is a depth/capacity sweep, so it also changes per-token computation; it is not a pure storage intervention. Scale residual-projection initialization with `sqrt(2L)` for each variant and allow a small, equal-budget learning-rate search. Keep the primary model fixed until the data and evaluation pipeline work.

## 13. Optional depth-loop experiment: Trace-50M-R2

To continue the looping research direction, reuse the **same 12 parameterized blocks** in this unrolled order:

```text
blocks 0,1,2
blocks 3,4,5,6,7,8
blocks 3,4,5,6,7,8 again, with shared weights
blocks 9,10,11
```

This has **18 block applications**, **12 distinct blocks**, and the same **51,393,024 parameters**. There are no learned pass embeddings or gates. Both repetitions use the original token positions, causal masks, and shared norm parameters. The state entering the second application is the first application's output.

Use this as a separately trained fixed-two-pass configuration. For a controlled post-foundation experiment, fork both R1 and R2 from the same Stage A checkpoint and continue each on Stages B/C, reporting matched compute and matched tokens separately. To soften the transition, ramp a nonlearned scalar `alpha` from 0 to 1 across the first 250 updates around the second core application:

```text
first = core(prefix_state)
second = core(first)
state = first + alpha * (second - first)
```

After that ramp, keep `alpha=1` for training and inference. Keep `alpha` fixed for an entire sequence and its KV-cache lifetime; rebuild caches if it or the loop count changes. Training caches do not persist across optimizer updates. The ramp is an experimental initialization choice. Retain the original one-pass checkpoint for the one-pass condition; do not assume the adapted checkpoint supports arbitrary loop counts.

Use **separate KV caches for every logical layer application**, including the two visits to each shared core block. At 4K/BF16/batch one, those caches occupy **72 MiB**. Backpropagate through the complete unrolled graph. The second core's intermediate states must not overwrite first-pass caches. The entire prefill must use the same fixed loop count and graph as subsequent decoding.

Recurrent depth has established precedents, including Universal Transformers. [R8] This variant tests whether recurrence adds value *on top of* explicit scratchpad training. Its extra six block applications are approximately 50% more transformer-block work per token; total FLOPs and latency need measurement because output projection, caching, and runtime overhead also matter. It is not the initial default.

## 14. Delivery and acceptance scope

An implementation following this specification should produce a frozen tokenizer, model configuration, parameter-count manifest, dataset schema and generators/checkers, a resumable training run, generation code for both modes, and an evaluation report with the controls above. Validate causal correctness and the loss mask before committing a full training budget.

The intended outcome is a **small model explicitly trained to use generated intermediate work**. Whether that work improves accuracy, how far it generalizes, and whether an additional depth loop helps are empirical questions left for the experiment.

## References and evidence boundaries

Sources checked on 23 December 2026. These support the design rationale; they do not report results for Trace-50M.

- **[R1]** Nye et al. (2021), [Show Your Work: Scratchpads for Intermediate Computation with Language Models](https://arxiv.org/html/2112.00114v1). Targeted full-text review of method and addition setup. Supports supervised intermediate tokens in ordinary decoders; the task/model-size distinctions matter.
- **[R2]** Eldan and Li (2023), [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759). Primary abstract reviewed. Supports constrained language/data design at small scale, not a general mathematical-reasoning claim.
- **[R3]** Hattie Zhou et al. (2023/2024), [What Algorithms Can Transformers Learn? A Study in Length Generalization](https://arxiv.org/html/2310.16028v1). Targeted full-text review of scratchpad-format results. Different formats can help or hurt algorithmic tasks.
- **[R4]** Ainslie et al. (2023), [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://aclanthology.org/2023.emnlp-main.298/). Primary abstract reviewed. Architectural precedent for grouped keys and values.
- **[R5]** Turpin et al. (2023), [Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting](https://arxiv.org/abs/2305.04388). Primary abstract reviewed. A generated explanation can omit influences on an answer.
- **[R6]** Yongchao Zhou et al. (2024), [Transformers Can Achieve Length Generalization But Not Robustly](https://arxiv.org/abs/2402.09371). Primary abstract reviewed. Representation, initialization, and training order can materially affect addition extrapolation.
- **[R7]** OpenAI, [GSM8K / Grade School Math official repository](https://github.com/openai/grade-school-math). Dataset documentation reviewed. Supplies the external word-problem evaluation reference; no score for this proposed model is inferred.
- **[R8]** Dehghani et al. (2018/2019), [Universal Transformers](https://arxiv.org/abs/1807.03819). Primary abstract reviewed. Precedent for shared computation across depth; not evidence for this specific recurrent configuration.
