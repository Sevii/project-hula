# Shrew16 SFT and evaluation implementation plan

**First deliverable — a reproducible baseline.** Load the frozen `shrew16_1B` checkpoint, run Quick at 2,048 tokens, generate answers on independent Lua and assistant prompts, and compare the checkpoint with itself. Once that comparison works, repeat it with one epoch of v9 SFT. This separates evaluator defects from changes caused by training.

This is a proposed implementation sequence following the [readiness assessment](docs/reviews/shrew16_v9_readiness.md). The [general post-training plan](POST_TRAINING_PLAN.md) covers later stages. Keep RL, replay, custom kernel work and mixture sweeps outside this first experiment.

## Implementation status

**Phases 1–6 implemented, verified, and executed on `popos` (RTX 5070 Ti).** Full paired results, frozen artifact hashes, and the gating decision are documented in [docs/results/shrew16_sft_v9_results.md](docs/results/shrew16_sft_v9_results.md).

- **Phases 1–2 (Model interface & 2,048-token Quick/Mid manifest):** Built `data/eval/quick_mid_2048_v1.json` (`6493756dbe402d0b5815422fc57f8d660f5e479e1e7f48d9fed67e0e8e57b819`) twice on `popos` with byte-identical output (`438` Quick / `4,464` Mid base items). Two Quick runs on frozen `runs/shrew16/shrew16_1B/ckpt_final.pt` matched across all `438/438` items with `0.0` delta.
- **Phase 3 (v9 renderer, contracts & masked CE fix):** Fixed chunked denominator in `shared/kernels/torch_ops.py::cross_entropy_torch`, implemented `shared/posttrain/{format,contracts,datasets}.py`, verified dense FP32 gradient parity and the exact full-v9 audit (`2,000` conversations, `381,841` rendered tokens, `169,068` supervised tokens, max `721`).
- **Phase 4 (Independent instruction panels & evaluator):** Implemented `shared/evaluation/instructions.py` with isolated Wasmoon Lua 5.4 grading, strict typed JSON/exact checks, explicit `rubric_pending` reporting, and family-cluster bootstrap 95% CIs. Froze `data/eval/instructions_v1/{dev,test}` (`120` dev / `240` blind test) with `0` cross-split hard overlaps against all 2,000 v9 training rows.
- **Phase 5 (Restartable SFT trainer):** Extended `shared/optim.py::save_checkpoint` and implemented `shared/posttrain/{sft,cli,__main__}.py`. Verified deterministic CPU 5-step vs 2+3 resume parity, standard loader compatibility, and incompatible-resume rejection.
- **Phase 6 (Matched `popos` experiment & decision):**
  - 16-row overfit diagnostic passed (`2.9795 → 0.3810`, `87.2%` drop in `100` updates / `12.1s`, `load_balance_bias` unchanged, weights discarded).
  - 1-epoch v9 SFT (`125` updates, `2,000` unique rows, `169,068` supervised tokens, `16.6s`, `1,582 MiB` peak VRAM) produced reloadable `runs/shrew16/shrew16_sft_v9_ep1/ckpt_final.pt` while keeping the parent read-only and routing entropy stable (`0.9685 → 0.9721`).
  - Quick drift checks **passed** (`loss/prose` `+0.0271`, `loss/code` `+0.0478`, both `<= 0.05` nats/tok). On 120 dev prompts, EOS termination rose from `0.0% → 51.7%` and teacher-forced answer NLL dropped `-0.4005` nats/tok (`95% CI [-0.4501, -0.3549]`), but verified task passes remained `0/120 → 0/120` (all 7 newly format-compliant prose outputs failed semantic inspection). Per Section 6.4, the 240-item blind test panel remains **sealed** and frozen `shrew16_1B` stays the fallback.

## Work order

| Change | Depends on | Evidence required before merging |
|---|---|---|
| 1. Share the final hidden state across consumers | Existing native model APIs | Cache, generation, likelihood and profiling tests for Shrew16 and existing models |
| 2. Freeze a 2,048-token Quick/Mid manifest | 1 for scoring | Validated quotas, historical compatibility and a zero-delta self-comparison |
| 3. Render v9 and fix masked loss | Can start alongside 1 | All 2,000 rows accounted for and gradients match a dense reference |
| 4. Build independent task evaluation | 1 and the renderer from 3 | Frozen prompts and keys, tested graders and a baseline report |
| 5. Implement SFT and restartable checkpoints | 1 and 3 | A 16-row overfit test and an interrupted run agree with their controls |
| 6. Run one matched comparison on the training host | 1–5 | Complete before/after reports, drift decision and reproducible checkpoints |

Begin authoring the evaluation panels while working on 1–3. Local fixtures cover most engineering work. The real manifest, checkpoint and CUDA measurements require the corresponding assets on `popos`.

## 1. Fix the model interface first

Add one helper in `shared/model_api.py` that calls `forward_hidden` and exposes final hidden states and diagnostics. Preserve gradients in training. Accept the native two-value result for Loop30, ProbeLoop50 and Gecko50 and the [Shrew16 three-value result](models/shrew16/model.py#L644). Keep the intermediate exit available to native pretraining. Reject unexpected result shapes.

- Use the helper in [cached decoding and continuation NLL](shared/evaluation/scoring.py), [profiling](shared/bench.py) and the new SFT loss path. The profiler runs before the first suite item and independently unpacks two values today.
- Keep existing Loop30 and ProbeLoop50 ablations. Make Shrew16 use six passes and per-loop KV consistently for cache creation, prefill, decode and uncached scoring. Record those settings. Leave training-time routing and model return signatures intact.
- **Tests** — Use tiny CPU models to compare cached and full-prefix logits over multiple steps, greedy token IDs and summed continuation NLL against direct logits. Exercise the profiler, including its decode budget, and reject a cache with a mismatched pass count. Run the existing [evaluation tests](tests/test_evaluation.py) and [Shrew16 tests](models/shrew16/tests/).

## 2. Make Quick and Mid context-aware

Keep existing `hula-1` manifests and the default 4,096-token build unchanged. Add an explicit `--context-length 2048` build in [manifest.py](shared/evaluation/manifest.py) with a new version and recorded context length. Write to a new private path such as `data/eval/quick_mid_2048_v1.json`.

1. Pass the selected length through shard construction, block offsets, calibration, prose sampling and validation. A length of 2,048 requires **2,049 IDs per loss block** for shifted labels. Retain 32 loss blocks and one disjoint calibration block per domain.
2. At build and load time check every scored variant, including story-free questions, edited graphs and multiple-choice continuations. Budget generation and teacher-forced scoring separately. Never trim a selected example. Count rejected candidates and fail with the deficient stratum if a quota cannot be filled.
3. In [runner.py](shared/evaluation/runner.py) validate the checkpoint against the manifest's context, vocabulary and tokenizer. Write the actual version and context into results. In [report.py](shared/evaluation/report.py) preserve manifest and ID matching and reject mismatched context or inference settings. Use the same frozen file on both sides.
4. Document and smoke-test the command path in [the evaluation guide](docs/guides/evaluation.md). Use `python -m shared.evaluation.manifest`, `python -m hula.eval --suite quick --manifest … --ckpt …` and `python -m shared.evaluation.report`. The legacy manifest and report shims currently only import modules.

**Feasibility check.** Applying the 2,048-token budget to the local bAbI, Gym, harness and Python pools excluded one bAbI QA3 candidate for length. The six remaining QA3 answer groups each had at least 25 candidates against a Mid requirement of 16. The other local groups also cover their quotas. Packed validation shards, synthetic splits and private code holdout still need a full build on the training host.

**Acceptance** — Quick has 438 base items and Mid has 4,464, including Quick. Test exact fit and one-token overflow, tampered lengths and legacy rejection on a 2,048-token model. Build twice with the same inputs and seed and compare hashes. Run the frozen base twice. Require identical greedy outputs, matching non-timing scores within numerical tolerance and no dropped IDs. Keep the historical 4,096-token baseline separate.

## 3. Make every supervised token count once

Implement `format.py`, `datasets.py` and `contracts.py` under [shared/posttrain](shared/posttrain/). Read both v9 `candidates_1000/candidates.jsonl` files. Verify bundle hashes, unique IDs, training split and family exclusions outside the renderer. Only message text and role markers enter the model. Keep keys, metadata, IDs and reference tests out of prompts.

For each conversation, encode the role-labelled history ending in `Assistant\n` as P. Encode the final answer separately and append exactly one EOS to form A. Preserve whitespace. Follow the [existing renderer](scripts/generate_assistant_sft.py#L132) and check the decoded round trip.

```text
input_ids = P + A[:-1]
labels    = [-100] * (len(P) - 1) + A
```

Right-pad inputs with PAD and labels with `-100`. Reject empty answers, embedded control tokens and overlength records with their IDs. Use a 1,024-token pilot limit. Test the first answer token, last EOS, P01's blank lines and GA-M07's earlier assistant turn.

| V9 check | Conversations | Rendered tokens including EOS | Supervised tokens | Longest |
|---|---:|---:|---:|---:|
| Lua | 1,000 | 217,992 | 98,752 | 652 |
| Assistant | 1,000 | 163,849 | 70,316 | 721 |
| Combined | 2,000 | 381,841 | 169,068 | 721 |

Fix the chunked denominator in [cross_entropy_torch](shared/kernels/torch_ops.py#L40) and retain unmasked pretraining parity. For SFT, project only supervised final hidden states through the tied embedding in chunks. Compute FP32 summed cross-entropy. Count valid labels across the **whole optimizer update** before backward, divide every microbatch sum by that same count and clip once after accumulation. Reject an update with no supervised tokens.

**Acceptance** — Compare loss and gradients to a dense FP32 reference with unequal answer lengths, different microbatch boundaries, extra right padding and fully masked chunks. With 1,024 valid targets and uniform four-class logits, both 4,096 and 4,097 positions must yield approximately 1.386294. Test the short final batch. Keep the CPU suite runnable on small fixtures and provide a separate full-v9 audit for hosts with the ignored data files.

## 4. Measure instruction following independently

Quick measures retention of general capabilities. Build a separate `shared/evaluation/instructions.py` for the behavior SFT should improve. Keep all 2,000 v9 rows in training. Author fresh cases using the [Lua](LUA_SFT_PLAN.md#L115) and [assistant](ASSISTANT_SFT_PLAN.md#L41) quotas.

| Panel | Development | Blind test | Balance |
|---|---:|---:|---|
| Lua | 70 | 140 | 10 dev and 20 test per intent across seven intents |
| Assistant | 50 | 100 | 5 dev and 10 test per intent across ten intents |

- Store visible turns in `prompts.jsonl` and private targets, rubrics and tests in `keys.jsonl`. Require a one-to-one ID join. Freeze family IDs, split membership, source hashes, grading versions and generation limits. Check exact matches, related source functions and paraphrases across train, dev and test using the [diversity audit](scripts/audit_sft_diversity.py). Resolve flagged overlaps before freezing. Record any unknown pretraining exposure.
- Generate greedily from the shared prefix with a fresh cache, including history for follow-ups. Save raw token IDs, text, EOS and stop reason before grading. Use a proposed 64-token cap for predictions and extractions, 128 for JSON and 640 for other tasks, counting EOS. A uniform 256-token cap would cut off 82 v9 targets. Check fit before freezing the panel. A cap hit fails completion. Changing an answer key must leave generation identical.
- Compare Lua output byte-for-byte, preserve blank lines, check exact extraction and parse typed JSON with duplicate-key rejection. Use the [pinned Lua worker](scripts/lua_worker.mjs) with fresh states, time and memory limits and trusted grading outside the submission environment. Check implementations against private cases and generated tests against correct and faulty implementations. Verify known passes, failures and timeouts. Record unavailable infrastructure separately from a wrong answer.
- For prose, use blinded rubric review and resolve disagreements before comparison. Report pending decisions explicitly. Format checks alone cannot establish correctness.

**Acceptance** — Report pass counts and rates by intent and dataset, EOS and cap rates, and separate teacher-forced answer NLL. Pair rows by ID and report uncertainty by resampling families within each dataset. Score a deliberately broken fixture, including a stale multi-turn reply, malformed JSON and a Lua whitespace error. The same scoring rules must apply to the base and tuned checkpoints. Keep blind prompts and keys out of development runs.

## 5. Build a small, restartable trainer

Add `shared/posttrain/__main__.py`, `cli.py` and `sft.py`. The proposed command is `python -m shared.posttrain sft` with explicit checkpoint, tokenizer, data root, run directory and seed. Support a data-only dry run, a fixed 16-row diagnostic and resume from a completed optimizer step. Preserve the existing PrOntoQA tools.

| Setting | Proposed first full run |
|---|---|
| Parent | `runs/shrew16/shrew16_1B/ckpt_final.pt`, loaded via [the registry](models/__init__.py) |
| Model | All trainable weights, six passes, final exit only, per-loop KV at evaluation, no cache during training |
| Routing | Train router weights, keep load-balance bias buffers fixed, disable load tracking during padded updates |
| Data | Seed 1729, one shuffle without replacement, one epoch, natural 58.4% Lua and 41.6% assistant target-token share |
| Batch | Start with four conversations per microbatch, accumulate to 16, exactly 125 optimizer updates |
| Optimizer | Fresh AdamW, model parameter groups, weight decay 0.01, betas 0.9 and 0.95, gradient clip 1.0 |
| Schedule | Peak LR 1e-5, six warmup steps, then [cosine decay](shared/optim.py) toward 1e-6 |
| Precision | Eager PyTorch, FP32 master weights, BF16 autocast on CUDA, FP32 loss reduction |

Extend [atomic checkpointing](shared/optim.py) with optional post-training state. Keep the native architecture and model config intact. Save parent and tokenizer hashes, dataset and evaluation hashes, code revision, optimizer, schedule position, RNG states, shuffled order and cursor. Separate stage counters from pretraining totals. Refuse incompatible resumes. Keep the parent read-only and write to a distinct run directory.

Use [existing telemetry](shared/telemetry.py) for loss, supervised and padded token counts, per-intent totals, gradient norms, learning rate, throughput and peak memory. Measure expert usage on fixed unpadded prompts. Stop on nonfinite values or unexpected changes to load-balance buffers.

**Acceptance** — On a deterministic CPU fixture compare five uninterrupted steps with two steps plus reload plus three steps. Match example order, counters, weights and logits within tolerance. Check that the standard loader can evaluate the child. On the real model, repeatedly fit 16 varied training rows including P01 and GA-M07. As a proposed diagnostic, require at least a 20% drop in fixed-batch answer loss within 100 updates, finite gradients and unchanged routing biases. Investigate a miss before scaling. Discard the diagnostic weights.

## 6. Run and decide

1. **Preflight on popos.** Verify checkpoint hash, architecture, mode, context, CUDA availability and the training tokenizer against the [v9 checksum](docs/reviews/shrew16_v9_readiness.md). Record any limits on proving historical tokenizer identity. Confirm the full data audit, sandbox checks and peak memory on a longest-batch trial. If memory is tight, reduce microbatch size and increase accumulation to keep 16 examples per step.
2. **Freeze the baseline.** Run Quick twice and score the 120 development prompts on the untouched parent. Save all artifact hashes. Keep the blind test sealed.
3. **Train once from the parent.** After the diagnostic passes, start a fresh optimizer. Save at update boundaries and at step 125. Verify 2,000 unique rows and 169,068 supervised tokens. Reload the final checkpoint in a separate process and repeat Quick and dev with identical settings.
4. **Decide from paired results.** Flag a rise above 0.05 nats/token in either Quick prose or code loss. A missing required score leaves the decision pending. A proposed rule for opening the blind panel is that at least one dataset improves on dev, neither loses correct responses overall, and both drift checks pass. Inspect per-intent regressions even when totals improve.
5. **Confirm once.** Compare the frozen parent and selected child on the same 240 blind items. Publish counts, paired deltas and 95% intervals alongside the retention results. Label uncertain gains as inconclusive. Keep the parent as the fallback. Revisit RL only after this comparison establishes a reliable supervised baseline.

The deliverables are a replayable run configuration, a reloadable SFT checkpoint, the frozen manifest hashes and paired reports. Infrastructure can pass every engineering check even if the model shows no measurable gain.
