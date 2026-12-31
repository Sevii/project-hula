# Osprey-50M chain-of-thought post-training and RL

**Proposal · v1 · 31 December 2026**

**First decision** — Does training on the model's own verified solutions improve greedy reasoning over spending the same prompt budget on more supervised examples?

Build one reasoning path in [`shared/posttrain/`](../shared/posttrain/README.md). Start with Osprey's four tasks and native token format. Establish a supervised fine-tuning (SFT) control and a REINFORCE leave-one-out (RLOO) baseline before adding clipped group relative policy optimization (GRPO). Use exact attention for training. Evaluate the speed and accuracy of Read Once, Loop Many (ROLM) decoding separately.

The first deliverable is a **2K probe that makes no weight updates**. It should tell us which tasks have a usable reward signal, whether sampled probabilities can be reproduced, and how much GPU time the comparison would cost. Keep the [current training schedule](osprey50_training_schedule.md), its checkpoints and its promotion criteria intact. All new module names, jobs, thresholds and budgets below are proposed.

## Build order

| When | Work | Evidence required to proceed |
|---|---|---|
| While Osprey trains | 1. Fix verification, freeze fresh task splits and share the renderer between SFT and RL | Canonical solutions pass, deliberately broken solutions fail, no split overlap |
| While Osprey trains | 2. Add stochastic decoding, cache expansion and differentiable completion scoring | Tiny CPU model passes replay, gradient and restart tests. Existing Lua behavior stays intact |
| First available GPU slot | 3. Preflight the full model on synthetic fixtures, including the reference model and optimizer | Measured memory, throughput and probability agreement at 2K |
| Once the selected EMA is frozen | 4. Record parent scores and probe each family. Run a short SFT warm-up only where necessary | Per-family probe results and a common starting checkpoint |
| First comparison | 5. Compare continued SFT and RLOO. Add GRPO if sampling produces useful groups | Paired scores, retention and cost against both parent and SFT |
| After a repeatable gain | 6. Expand tasks and context length one axis at a time | New probe and evaluation at each tier |

## What already works and where it breaks

The [shared trainer](../shared/posttrain/rloo.py) already computes group advantages, rescored log probabilities, a frozen-reference penalty and reward-spread probes. The [CLI](../shared/posttrain/cli.py) accepts three Lua tasks. Osprey already has [paired work and direct examples](../models/osprey50/data.py), [greedy generation](../models/osprey50/model.py), [world generation and grading](../models/osprey50/dataset.py) and [paired evaluation](../models/osprey50/eval.py).

Local checks on the working tree found three issues worth testing first.

| Observation | Consequence |
|---|---|
| The shipment and Lua state graders accepted a correct final number with a calculation equivalent to `answer + 0` after the required citations. | A model could earn full credit by guessing the number and fabricating a derivation. Version and harden the grader before using its reward. |
| `sample_group_batched` calls `_broadcast_trapdoor_cache`, which reads `cache.cfg`. [Osprey's cache](../models/osprey50/cache.py) has no such field. | Single-sample decoding works. Four-way sampling raises `AttributeError`. Add model-specific cache expansion. |
| The generic scorer visits every prompt position with FlexAttention disabled. Osprey's tiled loss reduces token scores to aggregate cross-entropy. | RL needs differentiable log probabilities for each generated token. Reuse Osprey's query selection and tiling, preserving those individual values. |

With a temporary in-memory cache adapter, four samples of eight tokens on one generated training prompt per family agreed with compact replay to within `7.7e-6` in summed log probability. Constructed correct/incorrect pairs produced finite nonzero gradients in all four families. This used a tiny random CPU model, FP32, three cycles and 621–754 token prompts. Full-size BF16 parity, rollout quality and memory remain unmeasured.

### Separate data issue before 32K

The [32K evaluation builder](../models/osprey50/prepare_data.py) targets `0.75 × (32768 − 4096 − 512 − 4) = 21117` prompt tokens. The [shipment generator](../models/osprey50/dataset.py) then requests `floor((21117 − 96) / 16.5) = 1274` distractors. It retries collisions in a range of 900 shipment IDs, one already in use. Generation cannot finish at that size. The 8K evaluation request is 337.

Give the new generator a versioned, sufficiently large ID space. Sample without replacement, check capacity before drawing, and bound all retries. Test the largest train and evaluation requests with a timeout, verify uniqueness and answer-changing edits, then remeasure token counts and evidence placement after encoding. Keep existing shards immutable. The short pilot can proceed independently.

## 1. Build a shared task and verification contract

Add a small `shared/posttrain/reasoning/` package. Keep model-specific caching and token rules in `models/osprey50/`. Leave [reviewed chat validation](../shared/posttrain/format.py) and [Lua v2](../docs/guides/posttrain_v2.md) unchanged. Osprey already has reserved IDs for reasoning, so this requires no vocabulary change.

| Proposed component | Responsibility |
|---|---|
| `tasks.py` | Produce an immutable prompt, task and world identifiers, variant, split, difficulty, mode, token caps and a separate private grader record. Only public prompt tokens enter the policy. |
| `render.py` | Render verified demonstrations and rollout prompts through the same adapter. Return spans and masks. Map the data label `work` to generation mode `reason` exactly once. |
| `verify.py` | Parse emitted IDs, dispatch a versioned task verifier and return final correctness, trace validity, first invalid step, bad citations, termination reason and scalar reward. |
| `rollout.py` and `score.py` | Store sampled IDs, per-token behavior log probabilities and stop positions. Recompute policy and frozen-reference scores on identical histories. |
| `objectives.py` and `runner.py` | Share sampling, metrics, checkpoint handling and budget accounting across probe, supervised, RLOO and GRPO runs. Reuse tested RLOO helpers where their contracts match. |

### One representation from SFT through evaluation

Use the [frozen 8,192-token BPE and ID mapping](../models/osprey50/config.py). IDs 0–7 in order are BOS, EOS, PAD, REASON, DIRECT, OPEN, CLOSE and ANSWER. Escape user content with `encode_text_clean`, inject control IDs once and parse generated IDs before decoding ordinary text.

```text
supplied prompt                 sampled or supervised completion
BOS  question + records   REASON    OPEN  work  CLOSE  ANSWER  result  EOS
BOS  question + records   DIRECT                       ANSWER  result  EOS
```

- **SFT** — Use `encode_world_example` and `forward_tiled_loss`. In reasoning mode give OPEN through CLOSE half the weight and ANSWER through EOS half. Direct answers receive weight one. Preserve per-example means across accumulation. Mask prompt, padding and document boundaries. During warm-up, keep paired variants and modes together in the logical update.
- **RL** — Score every sampled decision through EOS or the actual stopping token, including sampled delimiters and invalid tokens. Mask supplied tokens, filler after stopping and batch padding. Keep failed attempts in the denominator. Avoid rewarding verbosity, tags or the number of cited records.
- **Budget** — Count BOS and the supplied mode token in the prompt. Reserve `work_cap + answer_cap + 4` positions for reasoning or `answer_cap + 2` for direct output. Reject oversized prompts before sampling. Never discard early evidence or truncate a demonstration into a plausible answer.

### Strengthen the verifier before optimizing it

Introduce `osprey_grounded_v2`. Recompute each solution from the visible records with an independent deterministic solver. Accept equivalent valid derivations within the supported grammar. Require the claimed result to follow from the verified steps as well as match the independently solved answer.

| Family | Required proof | Negative fixture with the correct final answer |
|---|---|---|
| `shipment_join` | Follow the queried order to its shipment. Subtract the latest applicable damage count from actual receipts. | Cite the right records but use unrelated operands, a stale amendment or another shipment. |
| `pointer_path` | Follow a connected path from the start for exactly the requested hops, respecting overrides and the terminal lookup. | List true edges in a disconnected order, follow the stale edge or jump to a known terminal. |
| `ledger_correction` | Apply effective transactions once in sequence, replacing the original entry. Recompute every balance. | Count both the correction and the old entry, reset the balance or insert a cancelling duplicate. |
| `lua_state_trace` | Resolve patched config, replay the supported routine and verify branch decisions, operands and each state update. | Keep the citations and replace the routine with a true but unrelated equation. |

Test empty work, duplicated or misplaced controls, sampled PAD, early or missing EOS, extra output, budget overflow and a valid trace with the wrong answer. Run canonical, equivalent and adversarial fixtures over all placements and variants. Require all known positive fixtures to pass and all known negatives to fail. Save raw IDs and grader version for regrading. Rescore parent and children under the same version.

**Initial reward** — In reasoning mode award 1 only for a well-formed, in-budget, EOS-terminated completion with both verified work and a correct answer. Direct mode requires the same format checks and a correct answer. All model failures earn 0. A broken solver or missing grader invalidates the batch. Keep partial credit diagnostic until a separate controlled experiment demonstrates a benefit.

### Data release

Generate fresh training worlds with `generate_world_triple`. Store the private records needed for grading alongside a public prompt manifest. The packed pretraining arrays alone cannot reconstruct the full grading contract. Never repurpose dev or test JSONL as a rollout pool.

Split by underlying world before rendering. Keep base, decisive edit, irrelevant control, both modes, length variants and paraphrases together. Reserve distinct world ranges for warm-up, probe, optimization, development and confirmation. Audit normalized problem content as well as IDs against parent data and protected evaluations. Check that edits flip the answer, controls preserve it and evidence stays in budget. Pin seeds, generator, roster, exclusions, tokenizer, renderer and verifier with the [provenance standard](versioning_and_provenance_v1.md).

## 2. Make Osprey rollouts reproducible

1. **Prefill once.** Run the prompt except its last token with zero cycles and `prefix_only=True`. Consume the mode token at the selected depth. Expand this cache via `model.make_cache` and independent copies of the five physical ring buffers, live global prefix and absolute `seq_len`. Preserve wrapped slots. Clear transient ROLM state. Compare against independently prefilling every lane.
2. **Sample each lane independently.** Use the transition rules from `generate_osprey` with a separate phase, work count, answer count and stop reason per lane. Start with `ROLMConfig.exact()`, 12 cycles, temperature 1 and full support (`top_p=1`). Pass the exact configuration explicitly because the greedy generator defaults to four-read routing. Stop a malformed lane without repairing it or changing another lane.
3. **Replay by token ID.** For prompt length P and completion length L, feed the prompt and first L−1 completion IDs. Score positions P−1 through P+L−2. Never re-tokenize output. Use `forward_hidden(query_positions=...)` as the compact reference. Factor the tiled recurrence out of `forward_tiled_loss` for long inputs. Return gathered FP32 log probabilities and a validity mask. Keep signed advantages outside the supervised positive-weight selector.
4. **Control memory and policy drift.** Use identical projection precision, depth, attention, sampling distribution and model behavior in rollout and replay. Freeze load-balance buffers. Use gradient-enabled rescoring with deterministic recomputation. Osprey currently gates activation checkpointing on training mode, so test that the selected replay path actually checkpoints and preserves evaluation logits. Keep the reference frozen and score it without gradients.
5. **Restart safely.** Save only at completed rollout-batch boundaries. Persist the optimizer, scheduler, RNGs, prompt order and cursor, model and reference identities, counters and manifest hashes. Restore the same next prompts, draws and update in a deterministic CPU test. Discard incomplete batches on restart and replay from the last committed state.

### Acceptance tests

| Test | Pass condition |
|---|---|
| Cache and phase handling | Groups of 1, 4 and 8 match independent exact decoding before, at and after ring rollover. Cover mixed stopping times, prefix lengths around 1,024 and more than one full wrap. |
| Probability and gradient replay | Compare cached, full, compact and tiled paths on the same IDs. On tiny FP32 fixtures target maximum absolute token log-probability error ≤ `1e-4`. Compare gradients with a dense reference. Check finite, nonzero policy gradients on known mixed rewards. |
| Objective invariants | Rewards `[1,0,0,0]` yield RLOO advantages `[1,−1/3,−1/3,−1/3]`. Uniform batches leave weights, Adam moments, scheduler and router state untouched. Splitting a batch into microbatches preserves the update. |
| Shared interfaces | Reload the native Osprey checkpoint and verify tokenizer and control IDs. Existing Lua RLOO, chat SFT and Osprey generation tests continue to pass. |

The first integration test should generate one training world per family, check both modes, sample four completions with a tiny Osprey model and replay them without updating. In a second pass inject a known correct and a deliberately wrong completion to exercise backward, save and reload. Label these injected pairs as fixtures and exclude them from model-quality metrics.

## 3. GPU preflight and cost estimate

Use a separate queue snapshot. On the 16 GB workstation, measure the entire update with the full model, frozen reference, group caches, optimizer state, longest valid completion and backward pass. Exercise a constructed mixed group so an all-failure batch cannot pass by skipping backpropagation. Start with one prompt resident, four samples and replay microbatch one.

- Repeat 20 worst-case updates per requested tier using the [Osprey preflight](../models/osprey50/preflight.py) targets of at most 12 GiB reserved and at least 2 GiB free. Reduce query tiles from 256 to 128 to 64, then split physical sampling into smaller groups while preserving the logical group. Stop at the largest passing tier.
- Before updating, compare BF16 rollout and replay per token and per sequence, including the first token, delimiters and EOS. Record median, p99, maximum, nonfinite counts and the fraction of unchanged-policy ratios outside the proposed clip interval. As an initial guard require finite scores and fewer than 1% outside `[0.8,1.2]`. Investigate systematic mismatches even if the aggregate passes.
- Time prefill, sampling, grading, reference scoring, backward and evaluation separately. Estimate the run from measured seconds per group and update, including skipped groups. Report GPU seconds per verified solution and peak memory. Do not infer RL capacity from the pretraining preflight.

## 4. Probe the frozen checkpoint

Use a separate child run of the selected `ckpt_final_ema.pt`. Record the unmodified parent on fresh dev worlds in exact work and direct modes. Preserve the original 8K pilot decision independently. An RL child cannot substitute for the parent in that decision.

Start at 2,048 total positions, with 256 work tokens and 64 answer tokens. Follow the [curriculum's initial screen](training_curriculum_v1.md) for each family. Run one greedy completion and four independent samples on each of 64 new training prompts. The four families together cost **256 greedy and 1,024 sampled completions**. Balance variants, evidence placements and depths. A group contains four attempts on the **same** prompt and mode. Base, edit and control are separate prompts.

Record greedy final and strict accuracy, sampled strict accuracy, pass@4, the histogram of 0–4 successes, mixed groups, format failures, first invalid step, truncation, work length and replay error. Inspect prompts where greedy fails but a sample succeeds.

| Probe result per family | Next action |
|---|---|
| At least 16 of 64 groups have both a strict success and a failure | Admit this family and tier to the comparison. |
| Mostly all wrong | Diagnose format, retrieval and transition errors separately. Try one supervised pass on 128 fresh worlds per affected family, with complete triples in both modes. Reprobe on fresh prompts. |
| Mostly all correct | Increase depth or move relevant evidence farther away, then probe that tier separately. |
| Correct answers with invalid work | Inspect verifier disagreements and use verified demonstrations. Keep strict reward fixed. |
| Still too few mixed groups | Defer RL on that family. Report the SFT gain and remaining failure modes. |

If any warm-up changes the model, repeat eligibility checks for all candidate families and freeze the resulting common parent. Keep the original EMA as a separate baseline. A subsequent eight-sample probe can measure extra headroom and cost. Record it as a different budget.

## 5. Run the comparison

Freeze the eligible families, prompt roster, dev set and budget before training. Start each arm from the common parent with fresh optimizer state. Use seed 1729 first. Rotate base, edit and control evenly and balance families. Use the same ordered prompt stream and reasoning mode in all training arms.

| Arm | Training signal | Question |
|---|---|---|
| Frozen parent | None | What can the model already solve? |
| Continued SFT | One verified teacher completion per prompt, with the same work and answer caps | How much would more demonstrations buy? |
| RLOO | Fresh sampled completions, strict binary reward, one update opportunity per batch | Does on-policy training improve greedy success? |
| GRPO, second experiment | Same sampler and grader, stored per-token behavior probabilities, clipped updates | Does reusing samples pay for its added scoring cost? |

**First budget.** Use four prompts per logical batch and four completions per prompt. Accumulate across physical microbatches. Cap at 400 prompt groups, or **1,600 sampled completions and at most 100 RLOO updates**. Count skipped batches separately. Compare at equal prompt exposures and report actual updates, generated and rescored tokens and GPU time. Save and validate every 25 logical batches and at the endpoint. Evaluate a time-matched SFT continuation if RL costs substantially more.

**Initial optimizer.** Use AdamW with a fixed learning rate of `3e-6`, zero weight decay, gradient norm cap 1 and a frozen-reference coefficient of `0.02` for RL. Keep the first run free of auxiliary format rewards, trace dropping and extra replay data. Log reference drift separately on work and answer tokens. Preserve the direct-answer behavior through measured retention checks.

**Stop conditions.** Stop immediately for nonfinite scores or gradients, a failed verifier self-test, a replay discrepancy beyond tolerance or an unexpected router update. If 25 consecutive logical batches produce no mixed groups, stop and repeat the difficulty probe. Preserve the last good checkpoint and record the failure. A run with zero updates is ineligible for promotion.

### Objective details

- **RLOO.** For each completion subtract the mean reward of its siblings. Multiply that detached advantage by the sum of its sampled token log probabilities. Minimize the negative sum divided by the full logical rollout count. Preserve the [existing reference penalty and skip rules](../docs/guides/posttrain_v2.md). A wholly uniform batch skips the optimizer. On mixed batches all groups contribute to the reference term.
- **GRPO.** Center each reward within its group and divide by the population standard deviation plus `1e-6`. Set tied advantages to zero. Store detached behavior log probabilities at sampling time. For each sampled token set `r = exp(logp_current − logp_behavior)` and maximize `min(r × A, clamp(r, 0.8, 1.2) × A)`. Use the same token mask, sequence sum, batch denominator and reference penalty as RLOO for this comparison. The frozen reference remains the common parent throughout.
- **Exercise clipping.** A single full-batch update starts with ratios near one. Test a second pass over the same frozen samples, then discard them. Compare with a one-pass group-normalized control. At 400 groups two passes allow up to 200 updates. Also compare at the 100-update ceiling and report the exposure difference. Log ratio percentiles, clip fraction, reference drift and length by reward. Test both signs of the advantage and verify the behavior scores never change.

Use the local `microR1/train.py`, TRL `grpo_trainer.py` and TorchRL `GRPOLoss` checkouts in the sibling `llms` project as implementation references. Keep Hula's checkpoint, tokenizer, attention and queue interfaces native.

## 6. Decide what to keep

**Primary endpoint** — At the fixed pilot endpoint, measure greedy, exact-attention, C12 **complete-triple strict accuracy** on fresh 2K dev worlds. A world scores one only when base, decisive edit and irrelevant control all have verified work and correct answers. Start with 200 worlds per family, equally weighted across the four families. Report the eligible-family subset separately. Use a small fixed dev subset for interim checks. Never select a winner from training rewards or best-of-group samples.

Save an evaluation sidecar with world IDs, emitted IDs, stop reasons and verdicts. The [current CLI](../models/osprey50/eval.py) removes `by_world` from its compact report. Require identical world rosters, compare each child with both its parent and continued SFT, and resample whole worlds within each family for 2,000 paired bootstrap draws. Report 95% intervals, raw counts and per-family deltas.

| Decision | Proposed evidence |
|---|---|
| Does the work help? | Report final-answer accuracy in both modes on identical worlds, strict trace validity, changed-answer and irrelevant-edit accuracy, errors by depth and evidence location, and tokens per correct solution. Compare exact work with local-only work on distant evidence. Use oracle and evidence-removed prompts as diagnostics. |
| Is RL worth expanding? | Require positive lower 95% bounds for the primary gain over both the common parent and continued SFT. Repeat with a second training seed and require positive gains again. If uncertain, add fresh dev worlds. Keep SFT if gains are confined to formatting or sampled pass rates. |
| What might we lose? | Check direct answers, 8K reasoning where supported, short and long rules, paired Lua and original validation loss against the EMA and common parent. Hold promotion for a drop over 2 percentage points on a retained skill or an increase over 0.05 nats/token. Mark unavailable checks as pending. |
| Is GRPO worth its cost? | Compare with RLOO at matched prompt exposure and report time-matched results. Keep the simpler trainer if GRPO adds no repeatable benefit. Lock the recipe before opening fresh confirmation worlds. |

The [Trapdoor RLOO results](../docs/results/trapdoor24_rloo_results.md) motivate the greedy endpoint. Sampled Lua accuracy rose from 41.6% to 47.2% while greedy accuracy fell from 55.0% to 53.8%.

### Expansion after the first comparison

1. **Generalize at 2K.** Add [Loop-Fuel](../scripts/loop_fuel/schema.py) arithmetic, Boolean trees, tracking and order constraints, followed by [PrOntoQA proofs](../shared/posttrain/verifiers/prontoqa.py). Map verified demonstrations to Osprey IDs. Preserve visible work. Compare progressive trace dropping only as a separate ablation.
2. **Test transfer.** Add fresh Reasoning Gym arithmetic, logic and graph tasks using separate seeds and prompt exclusions from [Hula evaluation](../scripts/prepare_eval_sources.py). Where only answers can be checked, use a separately reported outcome-only arm. Never count unverified work as a strict trace pass. Keep Lua execution rewards in the existing WASM verifier.
3. **Lengthen context.** Hold task mix and depth fixed. Probe 8K, then 16K and 32K only as the parent and GPU preflight permit. Reuse the [stage caps](osprey50_training_schedule.md). Increase evidence distance separately from reasoning depth. Repeat retention tests at shorter lengths.
4. **Evaluate serving cost.** Compare ROLM with exact attention on identical histories under the existing promotion criteria. Keep RL sampling and replay on the same policy. Defer approximate-attention training until that path has its own probability and gradient tests.

## Handoff and regression checks

Proposed queue order under `queues/` is `osprey50_reasoning_data_v1` → `osprey50_reasoning_preflight_v1` → `osprey50_reasoning_probe_v1`. Materialize the comparison queue only after reading the probe report. Each job gets a separate run directory under `runs/osprey50/<stage>/<profile>/<run_id>/`. Preserve the parent's digest and the data, code snapshot and verifier hashes.

| Artifact | What it must answer |
|---|---|
| `manifest.json`, `verifier_audit.json` | Which data and checks passed? What was rejected? |
| `preflight.json`, `probe_summary.json` | Which lengths and tasks qualify? How expensive is each group? |
| `rollouts.jsonl`, `metrics.jsonl`, `ckpt_final.pt` | Can we regrade each sample, reproduce its probability and resume the run? |
| `eval_worlds.jsonl`, `comparison.json`, `decision.md` | Which worlds changed, which capabilities regressed and what should advance? |

Current CPU baseline, **54 passed** on the working tree. These tests cover existing components. Add the integration cases above before any policy update.

```sh
.venv/bin/python -B -m pytest -o addopts=--import-mode=importlib -q -p no:cacheprovider \
  models/osprey50/tests tests/test_osprey50_concept.py tests/test_rloo_trainer.py \
  tests/test_posttrain_regressions.py tests/test_model_api.py -rs
```
