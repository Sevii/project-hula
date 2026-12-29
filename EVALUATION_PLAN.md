# Evaluating Hula’s tiny looping LLMs

[Run the implemented Quick and Mid suites](docs/guides/evaluation.md) to prepare the data, evaluate a checkpoint and compare results.

**Does another pass help the model follow more steps, and what does it cost in language quality, code quality and latency?** Start with [Loop30](docs/loop30_glm_inspired_spec.md), a 29.4M-parameter base model with a 4,096-token context. Use plain continuations, short answers and executable tasks. Measure how much probability the model gives the right answer even when it rarely gets the whole thing right.

| Suite | When to run | Target per checkpoint on the RTX 5070 Ti |
| --- | --- | --- |
| **Quick** | After a pilot, a checkpoint conversion or an inference change. Catch broken behavior and decide what merits a longer run. | **60–90 seconds** |
| **Mid** | At the end of a training stage and before claiming a loop gain. Compare the base, loop and control on identical examples. | **5–10 minutes**, up to 30 minutes for all three |

**Generate answers normally.** Give the model just the prompt, let it generate one token at a time with its KV cache, save the output, then compare it with the reference. Every answer accuracy and code execution result comes from that output. Keep probability measurements separate.

The original budgets above are targets for a warm BF16 run on `popos`, including scoring and code tests. Full generation could exceed them, especially with Mid’s gate replays. Measure cold start, compilation and one-time dataset preparation separately. Mid includes every Quick item. The counts below are totals for each suite.

## What runs

| Test | Quick | Mid | What to report |
| --- | ---: | ---: | --- |
| Held-out prose, code and synthetic text | 2 × 4,096 tokens per domain | 32 × 4,096 per domain | Loss and perplexity per domain, 60/30/10 weighted loss |
| Hula arithmetic and state tracking | 10 per family per split = 100 | 100 per family per split = 1,000 | Exact match and answer loss, separately for familiar and harder cases |
| Pointer chasing | 4 per cell = 80 | 50 per cell = 1,000 | Accuracy and answer loss by hop count and prompt length |
| Paired pointer edits | — | 128 graphs × 3 prompts | Does the model change its answer only when it should? |
| bAbI stories | 12 per task = 48 | 96 per task = 384 | Generated answer accuracy by task and gain over hiding the story |
| Reasoning Gym | 16 per task = 48 | 128 per task = 384 | Greedy answer accuracy by difficulty and answer loss |
| LAMBADA final-word completion | 64 passages | 512 passages | Whole-word accuracy and mean negative log probability per target word |
| BLiMP grammar | 32 pairs per task = 64 | 256 pairs per task = 512 | Fraction preferring the grammatical sentence |
| HellaSwag endings | — | 256 contexts | Raw and length-normalized choice accuracy |
| Free prose continuation | 4 prefixes | 16 prefixes | Repetition, early stops and side-by-side samples |
| Private code completion | 4 lines per language = 16 | 32 lines per language = 128 | Exact next line and bits per byte by language |
| Python writing | 4 expressions + 4 bodies | 24 expressions + 24 bodies | Parse rate, tests passed and functions passing all tests on one attempt |

Draw fixed blocks from the packed validation split via [Hula’s data loader](hula/data.py). Compute weighted loss as `0.60 × prose + 0.30 × code + 0.10 × synthetic` in nats per token. Exponentiate each domain’s loss to get its perplexity. Keep the private code and external tasks separate from this training-mixture measure.

## The loop experiment

Use the [training plan’s](LOOP30_TRAINING_PLAN.md) **Stage 2A minus Stage 2B** as the main comparison. Both start from the same Stage 1 checkpoint. Stage 2A runs two gated passes for 200M more tokens. Stage 2B spends approximately the same training FLOPs on one pass for about 295M more tokens. Check the recorded FLOPs and token counts, including pilot scaling. Keep Stage 1 as the reference for continued training and add Stage 2C for a token-matched comparison when available.

1. **Check familiar skills and extrapolation.** Sample [Hula’s generator](crates/hula-synth/src/main.rs) by family within both `val_id.jsonl` and `val_ood.jsonl`. Cover arithmetic, S₅ permutations, variable updates, pointers and stack/counter tracking. Balance arithmetic operators, single-element versus full permutations, and stacks versus counters. Report each family and their equal-weight mean. These templates occur in training, so report transfer to English tasks separately.
2. **Hold length steady while changing depth.** Use every cell in `pointer_grid.jsonl` at 128, 256, 512 and 1,024 nominal tokens by 2, 4, 6, 8 and 10 hops. The generator estimates length from edge count. Record actual tokenizer lengths and match their distributions across depths within each row before attributing gains to depth. Plot the paired accuracy difference in percentage points and the change in answer loss.
3. **Check for shortcuts.** For Mid, make 64 graphs each at 2 and 8 hops with the same token budget near 512. Put two disjoint chains of equal depth into each shuffled graph, with distinct endpoints and distractors. Ask from start A, then change only the start to B, then return to A and swap two irrelevant destinations. Verify the three answers with a graph walker. Generate the endpoint each time without showing candidate nodes. Report how often both starts are correct, how often the irrelevant edit flips the prediction, and how often all three are correct. A model that always picks the most plausible node cannot pass the start swap.
4. **Isolate the second pass.** On Stage 2A, rescore the Quick grid with `disable_p2`. In Mid use the full grid with learned gates, Pass 2 disabled, Pass 2 fixed to per-gate means from separate calibration data, and Pass 2 gates shuffled within each prompt. Leave Pass 1 learned. Extend the [current overrides](hula/model.py) for the last two conditions. Shuffle only real prompt positions, excluding answer and padding, to avoid leaking future answers. Record local attention mass on one 4K sequence. Disabling gates still executes the blocks, so measure speed on the actual one-pass control.

For future variable-depth models, repeat the Quick grid at each supported depth and plot accuracy against measured milliseconds. Loop30 has two fixed passes. For [ProbeLoop50](docs/probeloop50_spec.md), compare 2, 3 and 4 rounds and include response scrambling.

## Transfer and text completion

Build fixed local examples once from the three checkouts in `~/Projects/llms/`. Keep their dependencies out of the training loop. The clones contain generators and task definitions. Some tasks need separate dataset files.

| Local source and revision | Preparation and scoring |
| --- | --- |
| [bAbI-tasks](https://github.com/facebookarchive/bAbI-tasks/tree/ccd8fd6af76d35346109e7bb5f7de9138d055e01) | Use English QA1, QA2, QA3 and QA6 for one, two and three supporting facts and yes/no. Prefer task-labelled English 1k test files. If unavailable, generate once with the clone’s Lua/Torch tool and freeze the raw files by hash. Its CLI seeds from the clock. Keep regenerated data under a distinct version. |
| [reasoning-gym](https://github.com/open-thought/reasoning-gym/tree/e6afae9dd186f1590addfc58262f6d8fad031ba6) | Use `create_dataset` with fixed seeds and equal easy/harder halves. For `chain_sum` use 2 vs 5 single-digit terms, for `letter_counting` use 2 vs 8 words, and for `spell_backward` use 3–4 vs 6–8 letters. Save the original question, answer and difficulty metadata. |
| [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/tree/65a25f43a712bceced763bcb2a1e31e16936253f) | Cache `lambada_openai` test, `blimp_regular_plural_subject_verb_agreement_1` and `blimp_anaphor_number_agreement` on their configured splits, and `hellaswag` validation. Use pinned zero-shot prompts with explicit sample IDs. Label the results as subsets and identify the LAMBADA generation variant. |

- **bAbI.** Take one question per story. Show only preceding facts and the current question, stripping line numbers, other questions, answers and support IDs. Balance answers. Generate a location for QA1–3 or yes/no for QA6. Stop at newline, EOS or 12 tokens. Compare the full trimmed answer. Repeat with the story removed to expose answer preferences.
- **Reasoning Gym.** Give one fixed worked example per family from a separate pool, then the original question ending in an answer cue. Decode greedily to newline, EOS or 12 tokens. Compare the full trimmed answer, allowing case folding for spelling. Keep partial `score_answer` rewards separate from exact matches. Compare counting with always answering 1.
- **Language.** For LAMBADA generate the next word to a word boundary, EOS or 16 tokens. Score the complete generated word, including punctuation, and label this Hula’s generation variant. On Mid, separately compare target-word log probability with full context versus the last 32 tokens on passages longer than 32 tokens. BLiMP and HellaSwag use their standard choice rankings with 50% and 25% chance references. For open-ended text, take 128-token prefixes from distinct held-out prose documents and generate up to 64 tokens greedily. Save every sample, the share of repeated four-grams and the fraction stopping before 16 tokens. Read identical prefixes side by side with model names hidden.

## Can it write code?

**Complete real files.** Use [Track A](TRAINING_DATA_PLAN.md) from `hula_custom/holdout_native/holdout_000.jsonl.zst` on the desktop. Split packed documents at file headers, strip metadata and select one unique nontrivial line per file from Python, Java, TypeScript and Ruby. Exclude blank lines, comments, imports and punctuation-only targets. Give up to 512 tokens from the same file. Score only the next line, including indentation and newline. Divide total target negative log likelihood by target UTF-8 bytes and by ln(2) for bits per byte. Keep this holdout out of training, tokenizer fitting and gate calibration.

**Write small Python functions.** Create 48 original, self-contained prompts across numbers, strings, lists and simple state updates. Half end immediately after `return` and allow 24 new tokens through the first newline. Half supply the signature and docstring and allow 64 tokens through EOS or the next top-level statement. For example, ask for the last digit of a nonnegative integer in the first tier and a count of adjacent equal pairs in the second. Include one example in each docstring. Keep at least five normal and boundary tests hidden per task and check the reference solutions first.

Use one greedy attempt, preserving whitespace, with no repairs or retries. Log syntax errors, exceptions, timeouts, fraction of tests passed per problem and **pass@1** separately by tier. Run generated code only in a disposable, unprivileged sandbox with no network, credentials or host mounts, and enforce CPU, memory, process, output and wall-time limits. Without isolation, record execution as unavailable and retain static scores.

## How to keep it fast and reproducible

1. **Freeze the inputs.** Start with seed 1729. Sample without replacement by task, split and difficulty. Save ordered IDs and draw Quick from each Mid group. [The current evaluator](hula/eval.py) takes the first rows of files grouped by task or grid cell. With the generator defaults, `--max-em 300` covers only arithmetic in each split and two grid cells. Before freezing, deduplicate prompts, check that prompts plus outputs fit the context, replace rejected items within their groups and log counts. Check training overlap where possible and flag unverified sources. Reserve unused examples and independent generator seeds for confirmation after tuning.
2. **Decode each answer.** Use `model.eval()`, inference mode, greedy decoding and a fresh cache per prompt. Stop Hula synthetic answers at EOS or 24 tokens and code lines at the first newline, EOS or 64 tokens. Record the raw generation, stop reason and generated length. Compare the whole answer, retaining code whitespace. Never stop at the first mismatch or use reference length to end generation. Mark missing required terminators and truncations as failures.
3. **Keep likelihood metrics separate.** Compute perplexity, answer loss, bits per byte and choice rankings in their own scoring path. Mask prompt and padding from target loss. Report answer loss as mean negative log probability per reference answer token. Time these diagnostics separately from generation. Test with a deliberately changed reference to verify that the saved generation stays identical.
4. **Measure inference cost.** Adapt [the profiler](hula/bench.py) to use loaded checkpoints. At batch size 1, warm up, synchronize CUDA and record median prefill time, decode ms/token, peak VRAM and persistent KV size. Quick uses 512-token prefill and 1,024-token decode context. Mid adds 2,048 and 4,096 prefill, plus 256 and 3,840 decode contexts. Use 64 decode steps per context. Record total elapsed time by section.

### How much time could a single-forward-pass check save?

The prompt forward pass already predicts the first token. Suppose each new answer averages five emitted tokens including its stop, leaving **four cached decode steps**. The approximate time spent on those steps is `answers × 4 / effective decode tokens per second`. The table estimates just the decoding work a shortcut could skip, using two hypothetical throughput rates.

| Per checkpoint | Newly generated answers | At 30 tokens/s | At 100 tokens/s |
| --- | ---: | ---: | ---: |
| Quick, ordinary run | 356 | 47 s | 14 s |
| Quick, including Pass 2 disabled | 436 | 58 s | 17 s |
| Mid, ordinary run | 3,792 | 8 min 26 s | 2 min 32 s |
| Mid, including all gate conditions | 6,792 | 15 min 6 s | 4 min 32 s |

Counts include synthetic answers, the grid, paired edits, both bAbI conditions, LAMBADA words and private code lines. The extra grid runs add 80 Quick prompts or 3,000 Mid prompts. Gym, free prose and Python writing already used generation. The estimate holds other costs fixed. Actual savings depend on stopping behavior, batching, prompt length and the cost of scoring reference answers or multiple choices. At eight cached steps per answer the estimates double.

Time a representative pilot for each model, tracking prompt processing and decode separately. If generation is too slow, batch independent equal-length prompts and check that their outputs agree with single-prompt decoding. If necessary, reduce sample counts evenly in a new manifest for all models. Keep real generation for every answer.

## How to read the results

**Quick is a smoke test.** Block comparisons on missing groups, nonfinite losses, tokenizer mismatches or failed scoring checks. Flag incomplete sections explicitly. A single Python success moves the pooled Quick pass rate by 12.5 percentage points, so use Mid for model selection.

**Mid answers three questions.**

- **Do extra passes help at depth?** Preselect mean exact match across the eight 8/10-hop cells. Compare the Stage 2A gain there with the gain at 2/4 hops. Look for agreement with the paired edits and a drop when Pass 2 is disabled. If only answer loss improves, report that the model assigns more probability to correct answers. Solving more problems remains unproven.
- **What did we trade?** Show prose and code loss, LAMBADA, transfer accuracy, Python pass@1 and decode latency alongside the pointer result. Keep separate columns for each model and the paired difference. Avoid a combined score that hides regressions.
- **How uncertain is it?** Show successes and denominators. Use 2,000 paired bootstrap resamples within strata for 95% intervals, keeping each graph’s edits together and resampling loss by document or block. These intervals cover item variability. Repeat promising results on fresh examples and another training seed before making a general claim.

## Implementation and build order

Keep [`hula/eval.py`](hula/eval.py) as the entry point. Put shared Python code in a proposed `hula/evaluation/` package. Quick and Mid use the same runner and scorers with different lists of examples and diagnostic settings. Loop30 can use its existing PyTorch checkpoint and tokenizer directly. No retraining, new CUDA kernels or model conversion is required.

### 1. Get a trusted comparison on existing checkpoints

| Proposed component | Work needed |
| --- | --- |
| `manifest.py` | Read Hula’s three synthetic files and packed validation blocks. Save stable item IDs, task, split, difficulty, group ID, prompt, target or choices, stop rule and source hashes. Store block offsets for packed data. Validate quotas and Quick membership in Mid before loading a model. |
| `scoring.py` | Extend cached `greedy_generate` with per-task stops. Compare saved outputs with references after generation. Use `score_continuations` only for probability metrics and ranked choices. |
| `runner.py` | Add `--suite quick` and `--suite mid` to the CLI. Reuse checkpoint loading and domain loss. Restore evaluation mode after [`evaluate_val_losses`](hula/train.py), which currently calls `model.train()` on exit. Save one result per item and condition, including failures and elapsed time. |

**The first milestone is a repeatable comparison** of packed loss, five synthetic families and all 20 grid cells on both one-pass and two-pass checkpoints. Verify cached generation against decoding that recomputes the entire generated prefix each step. Test multi-token answers, leading spaces, EOS, padding and the 256-token cache boundary. Label these runs as partial until all required sections are available.

### 2. Prepare the external tasks and code tests

Create a one-time builder under `scripts/` using a separate `uv` environment for dataset dependencies. Cache the versioned inputs alongside the training data on `popos`. Routine evaluation should run offline.

- **bAbI and Gym.** Parse task-labelled stories and generate the three seeded Gym sets. Save the exact prompts, demonstrations and answers. Test that story answers and support IDs never enter the prompt.
- **Evaluation harness.** Export LAMBADA prompts for generation. Preserve the harness’s choice ordering and likelihood metrics for BLiMP and HellaSwag. Check a small set against the harness, including length normalization.
- **Text and code.** Extract prose prefixes and private next-line examples. Author the 48 Python tasks, reference implementations and hidden tests. Implement a separate sandbox worker that receives one completion and returns structured results. Test passing, failing, invalid and nonterminating submissions. Keep the Python execution metric unavailable if isolation fails.

### 3. Add loop diagnostics, costs and paired reports

- **Loop controls.** Generate and independently solve the paired graphs. Extend [`_apply_gate_override`](hula/model.py) with Pass-2-only calibration and prompt-bounded shuffling. Test that Pass 1 is unchanged and that changing an answer cannot affect the prompt’s gates.
- **Performance.** Refactor [`bench_mode`](hula/bench.py) to accept a loaded model and return structured timings. It currently constructs a fresh model. Time both suites on the pilot before freezing the sample counts.
- **Reporting.** Store item results, generations, timings and hashes under `runs/<run>/eval/<step>/<suite>/`. Append summaries to `evals.jsonl`. Add a comparison command that joins on item ID and condition, checks coverage and computes paired intervals. Update the [dashboard](hula/dashboard.py) to select matching suite and manifest versions. Comparing the last entry in each run can accidentally compare Quick with Mid.

**Before freezing v1**, run Quick twice on the same pilot, verify identical selections and predictions, then run Mid on the loop and control. Confirm both fit the runtime targets, inspect sample failures and verify that the comparison rejects mismatched manifests.
