# PrOntoQA proof training for Hula

**Does writing a proof help a looped mini-model solve longer problems?** Train on one to three rule applications and hold back four and five. Compare a model that writes each deduction before answering with one that gives only the answer. Repeat both runs on the one-pass control to see whether the second pass changes the benefit of writing a proof.

Start with **Loop30, 1,000 training prompts and four fine-tunes** on the 16 GB RTX 5070 Ti. First check the pipeline on 100 prompts. Use ProbeLoop-50M for a second experiment once the Loop30 comparison works. Keep the tokenizer, pretraining, Quick and Mid fixed.

**Status** — The local data checks below are complete. The dataset, verifier, SFT trainer and model comparisons are proposed. No model scores are available yet.

## Why use pairs?

The [PrOntoQA checkout](https://github.com/asaparov/prontoqa/tree/0a6412b6fddf46324a1cb96e066dd7b3d89b87d6) includes a generator and an archive. All 7,900 `test_example` entries in the 79 files in `generated_ood_data.zip` ask for a proof and lack an `answer` field. Generate fresh labelled problems. Reserve the archive for a separate proof-only evaluation, excluding its in-context examples from training.

**A shortcut answered 365 of 365 sampled stock questions correctly without reading a single starting fact.** In the fictional Modus Ponens setting with relevant distractors, two rules mention the queried property. In this sample only one of their subject classes appeared as the subject of another rule. Take that rule's property sign and compare it with the query sign. Even a perfect answer score on these examples would tell us little about following a chain.

For the Hula experiment, give two entities equally long paths to opposite conclusions. Each class is the subject of exactly one rule. Make a second problem by swapping two destinations at the same depth. Keep the question, sentence positions, word counts and terminal rules fixed. A model that ignores the edit can get half the labels right and **zero pairs** right.

### A two-hop example from the local check

```text
User
Every grimpus is a zumpus. Every rompus is not luminous. Every zumpus is luminous. Max is an impus. Every impus is a rompus. Wren is a grimpus.
True or false: Max is not luminous.
Assistant
Max is an impus.
Every impus is a rompus.
Max is a rompus.
Every rompus is not luminous.
Max is not luminous.
Answer: True
```

In the twin, change the first sentence to `Every grimpus is a rompus.` and the fifth to `Every impus is a zumpus.` Max is now luminous, so the same query takes `Answer: False`. The direct-answer model sees the identical prompt through `Assistant` and emits only the final line. Each model sees one problem at a time.

### Local feasibility check

I sampled 50 pairs per depth. Parsing the sentences and following the rules reproduced all 500 answers. All 250 edits reversed the label and preserved the count of every word. Exclude these exploratory examples from training and scored evaluation.

| Rule applications | Stock rows solved by shortcut | Median prompt tokens in paired data | Median proof + answer tokens | Longest full example |
|---:|---:|---:|---:|---:|
| 1 | 100/100 | 54 | 36 | 98 |
| 2 | 100/100 | 76 | 57 | 153 |
| 3 | 100/100 | 98 | 79 | 198 |
| 4 | 47/47 | 118 | 100 | 238 |
| 5 | 18/18 | 139 | 123 | 279 |

Each direct answer used **8 tokens**. Target lengths include one end-of-sequence token (EOS). The longest proof target used 134 tokens. Use a 512-token training cap and check every release against the actual checkpoint tokenizer.

At the proposed 1,000-prompt mix, the sample means predict about **80,300 prompt tokens per epoch** for either model. The direct model gets 8,000 supervised tokens and the proof model about 61,400. Report both counts alongside the accuracy difference.

<details>
<summary>How to reproduce the sampling checks</summary>

Use `../Reference_Repositories/prontoqa` at `0a6412b6fddf46324a1cb96e066dd7b3d89b87d6` as the working directory. [run_experiment.py](https://github.com/asaparov/prontoqa/blob/0a6412b6fddf46324a1cb96e066dd7b3d89b87d6/run_experiment.py#L327-L664) reads `bad_patterns.txt` on import. Use an isolated Python 3.12 environment with NumPy 2.5.5, SciPy 1.18.1 and tokenizers 0.22.2. Set `PYTHONHASHSEED=0`. The local `data/lua_sft/tokenizer.json` SHA-256 was `de37056106f0516cc6233a49e0c1029c9f17b55be51486ea8f914774f9d2a16d`.

For each depth `h`, seed both Python's global RNG and NumPy with `1700 + h`. Call `generate_question(h + 1, None, formula_ordering="random", no_adjectives=True, distractors="relevant")` until 100 successes or 5,000 attempts. Skip null draws. Count antecedents in the returned universal rules, excluding facts. Among rules ending in the queried property, select the unique one with antecedent count above one. Count absence or ambiguity as failure. The attempt limit explains the smaller samples at four and five hops.

For pairs, reseed both with `2700 + h` and switch to `distractors="none"`. Use a separate `random.Random(3700 + h)` to choose a second entity, sample unused classes in the generator's default list order and shuffle the sentence indices, in that order. Keep the source query sign. Use edit position `pair_index % h`, starting at zero. Follow the construction below until 50 distinct families per depth. Encode prefix and target separately, without automatic special tokens. Use the upper middle observation for each median.

</details>

## Build and freeze the dataset

1. **Get the source proof.** Call the pinned generator directly with the paired settings above, fictional ontology, `ModusPonens`, `proofs_only=False` and DFS off. The six outputs are context, query, logical forms, proof sentences, string label and proof steps. The generator counts the initial axiom, hence `h + 1`. Check for exactly `h` applications and `2h + 1` proof sentences. Parse `"False"` explicitly. A false query needs a proof of its negation. Missing evidence never earns a false label.
2. **Construct the twin.** Preserve the original path and add a different entity with `h` distinct unused classes, ending in the opposite sign of the same property. Render both paths with the same singular `Every` template and shuffle all facts and rules together. At position zero swap the two starting classes. At position `k` from 1 through `h−1`, swap the consequents of the two class rules at step `k`. Preserve sentence slots by subject. Recompute both proofs from the rendered contexts and check the original against the upstream logical proof. This is a Hula adaptation of PrOntoQA. Report stock results separately.
3. **Group before splitting.** A family key contains the unsigned property and the ordered levels of the graph, each level a sorted pair of class names. Ignore entity names, path assignment, query polarity and sentence order. Keep all edits, renamings and rephrasings derived from a source in one family. Reserve evaluation families first. Reject cross-split family or normalized prompt collisions, including overlap with the exploratory draws and frozen evaluation sources. Record which pretraining overlaps could be checked.
4. **Balance within each depth.** Each pair contributes one True and one False. Give half the pairs a negated query. Spread edits evenly across positions and randomize the order of rows independently of the label. Use separate deterministic seed streams per split and depth. Bound retries, report rejected draws and stop on a short quota. Keep the reference checkout read-only.

| Split | 1 hop | 2 hops | 3 hops | 4 hops | 5 hops | Prompts |
|---|---:|---:|---:|---:|---:|---:|
| Training smoke test | 20 | 40 | 40 | 0 | 0 | 100 |
| Training pilot | 200 | 400 | 400 | 0 | 0 | 1,000 |
| Training expansion | 4,000 | 8,000 | 8,000 | 0 | 0 | 20,000 |
| Development | 100 | 100 | 100 | 0 | 0 | 300 |
| In-range test | 200 | 200 | 200 | 0 | 0 | 600 |
| Depth transfer test | 0 | 0 | 0 | 400 | 400 | 800 |

Training sets are nested. Count one pair per family, so the depth test has 400 families. Freeze all evaluation splits before the first update. Use development data for decisions and open both test splits only after locking the runs.

Write versioned files under `data/prontoqa/v1/`. Export separate proof and direct `train.jsonl` files with matching IDs and `messages` in Hula's [assistant format](ASSISTANT_SFT_PLAN.md). Store evaluation prompts separately from keys. Keep family IDs, source seeds, edit positions, logical forms, gold steps and labels in audit files outside the prompt. Hash the source, generator settings, tokenizer, split IDs and files in a manifest. Rebuilding twice must give identical bytes.

## Train the smallest useful comparison

Start from the [post-training plan's](POST_TRAINING_PLAN.md) Loop30 candidates `stage2a_v02_warm_unshared_400M` and `stage2b_v02_ctrl_591M`. Verify the saved modes, parent hashes, tokenizer and actual pretraining budgets on `popos`. Keep the frozen parents as baselines. Every branch starts fresh from its own parent.

| Parent | Direct supervision | Proof supervision | Diagnostic |
|---|---|---|---|
| Loop30 one pass | Answer + EOS | Proof + answer + EOS | Trained control |
| Loop30 two passes | Answer + EOS | Proof + answer + EOS | Replay both with `gate_override={"mode": "disable_p2"}` |

- **Objective.** Use the planned `shared/posttrain/` completion-only SFT path. Encode the prefix through the newline after `Assistant`, then the target and one EOS. Shift once. Mask the prompt and padding with `-100`. Divide summed FP32 cross-entropy by the number of supervised tokens across each accumulated batch. The [chunked pretraining loss](shared/kernels/torch_ops.py) divides by all positions for large batches. Verify padding invariance, first target and EOS before updating weights. Reject overlength rows.
- **Schedule.** Fine-tune all parameters including gates with fresh AdamW, peak LR `2e-5`, betas `(0.9, 0.95)`, weight decay 0.01 excluding gates, norms and embeddings, gradient norm cap 1, 5% warmup and cosine decay to `2e-6`. Use 20 prompts per update via accumulation, two shuffled epochs and seed 1729. The pilot gives 100 updates per branch. Keep the final checkpoint. Start with pure PrOntoQA so the comparison is interpretable.
- **Cost.** Match prompt IDs, order and updates across all four runs. Proofs add supervision and compute. Measure real and padded tokens, supervised tokens, training FLOPs, GPU minutes, peak memory and greedy decoding cost. Time a short dry run and reset weights before starting. Budget one hour for the four pilot training runs combined, excluding evaluation. If needed, reduce all four to one epoch before starting. For an efficiency claim, also compare at a common measured training budget and report the extra examples the cheaper arm sees.
- **ProbeLoop-50M replication.** Use `probe` and `ordinary_recurrence` checkpoints from the same warm start when available. Preserve strict FP32 core settings and sample the checkpoint's `valid_train_rounds` explicitly. Pair the [current presets](models/probeloop50/config.py) at 2/3/4 probe rounds versus 4/6/8 ordinary rounds. Evaluate first at the saved defaults, then sweep those pairs. Hold `n_rounds` constant through prefill and every decode step. Compare costs within this architecture.

## Grade the generated answer and proof separately

Decode greedily with a fresh KV cache per problem, no demonstrations, gold history or constrained choices. Stop at EOS with caps of 16 new tokens for direct answers and 192 for proofs. Check all gold lengths before freezing. Never supply the hop count. Save raw tokens, stop reason, timings and first failure per ID.

| Measure | Scoring rule |
|---|---|
| **Both answers correct** | Primary outcome. Both members must end with the correct single `Answer: True` or `Answer: False` line and EOS. Direct outputs must contain only that line. Missing EOS, multiple answers or trailing text fail. |
| Answer accuracy | Score individual rows with the same rule. Credit a correct proof-arm label even if its proof fails, then count these cases separately. |
| Verified proof and answer | Parse the starting fact, then alternating rule and conclusion lines. Check the fact and each rule against the prompt, apply each rule to the preceding fact for the same entity, and require the last signed literal to support the answer. Reject skips, invented facts, loops, contradictions and extraneous steps. Accept equivalent valid paths. |
| Failure location | Report malformed output, wrong starting fact, first invalid deduction, wrong final polarity and cap hits by depth and edit position. Track valid prefix length and the share of correct labels with invalid proofs. |
| Cost and retention | Report generated tokens, median and p95 latency per problem, GPU time per correct pair, and [Quick](docs/guides/evaluation.md) prose and code loss changes from each parent. |

### What would count as a gain?

On the four- and five-hop test, compute three differences in percentage points.

| Question | Difference in pair accuracy |
|---|---|
| Do proofs help two-pass Loop30? | Two-pass proof − two-pass direct |
| Do proofs help the control? | One-pass proof − one-pass direct |
| Does the second pass change the benefit? | Two-pass gain − one-pass gain |

Report each depth separately and pooled. Give 95% intervals from 2,000 paired bootstrap samples of whole families, stratified by depth. Use the same sampled IDs for all arms. For each proof arm also report the share of pairs with **both proofs verified and both labels correct**. A label gain with low proof validity is weak evidence of proof transfer.

Disabling Pass 2 measures reliance on its updates. Use the trained one-pass checkpoint for the runtime comparison. A readable proof demonstrates a checkable output. It cannot establish what an internal pass computed.

Run the shortcut with a fixed True fallback. Separately evaluate the models on queries alone, reshuffled sentences and fresh class names. To separate input length from depth, pad shorter contexts to ten rules with disconnected class chains and compare overlapping prompt-token ranges. Break out examples crossing Loop30's 256-token local window during generation. Keep variants grouped with their source families and outside the primary score.

## Build order and decisions

1. **Data and verifier first.** Build `scripts/generate_prontoqa.py` and a small independent rule checker in `shared/posttrain/verifiers/prontoqa.py`. Require 100% gold replay, opposite labels in every pair and zero split collisions. Test swapped entities, negations, skipped steps, unsupported rules, duplicate answers and truncation. Inspect at least one pair per depth and edit position.
2. **100 prompts for mechanics.** The shared SFT stack is still planned. Implement its renderer, masked loss and checkpoint round trip through [the model registry](models/__init__.py). Overfit eight training rows to debug both formats, verify cached versus full decoding and run the 100-row smoke test. Discard these updates before the comparison.
3. **1,000 prompts for the decision.** Run the four branches. Proposed expansion gates are at least 95% well-formed answer lines in each arm, at least 50% verified one-hop proofs with correct answers in both proof arms, and no Quick prose or code increase above 0.05 nats/token. If a gate fails, inspect the first invalid step, masking and retention before scaling. If the first deduction works but longer proofs fail, test a one-hop-first curriculum against the shuffled baseline at equal exposure.
4. **20,000 prompts for confirmation.** If the gates pass, repeat from the original parents. Lock the recipe on development data and repeat the final comparison with seeds 1729, 1730 and 1731. Report per-seed changes. Treat gains as tentative if their signs disagree or the paired interval includes zero. Require valid proofs on the new depths before interpreting a label gain as successful proof transfer. Run Mid on finalists.

If the proof model transfers, the next experiment is to mix direct and proof requests with explicit format cues and test whether the gains survive short answers. Leave reinforcement learning and latent supervision for later. The first result should tell us what verified proof supervision buys at its measured cost.

The upstream authors describe [PrOntoQA](https://openreview.net/forum?id=qFVVBzXxR2V) and [PrOntoQA-OOD](https://proceedings.neurips.cc/paper_files/paper/2023/file/09425891e393e64b0535194a81ba15b7-Paper-Conference.pdf). Cite both with the pinned generator and describe the paired transformation when reporting Hula results.
