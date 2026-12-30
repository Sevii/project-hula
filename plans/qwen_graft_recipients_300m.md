# Which Hula models benefit from Qwen initialization at 300M?

**Proposed experiment · Nine runs on seed 1730 · One Modal H100 at a time**

Train three fresh recipients and measure how much the same Qwen3.5-4B initialization improves each model over its own scratch baseline. Repeat the matrix on seed 1731 for confirmation. Keep the two passes separately budgeted.

[Earlier results](../docs/results/spectral_graft_findings.md) · [Kestrel-25M confirmation plan](kestrel_graft_300m.md) · [Broader donor comparison](external_spectral_initialization.md#4-test-which-recipients-benefit)

## Run matrix

| Fresh recipient | Parameters | Scratch (S) | Aligned Qwen (Q) | Shuffled Qwen (Qs) |
|---|---:|---:|---:|---:|
| Kestrel-25M | 25,210,552 | 300M | 300M | **270M** |
| Kestrel-50M | 50,461,840 | 300M | 300M | 300M |
| Raptor-50M | 50,068,592 | 300M | 300M | 300M |

All budgets count scheduled training positions, including padding. Start every run from step zero with a fresh optimizer and moving average. The [earlier 50M experiment](../docs/results/external_graft_screen.md) edited already trained checkpoints and scored them immediately. Here every weight can adapt during pretraining.

| Question | Comparison | What the result can establish |
|---|---|---|
| Does Qwen help after 300M? | Q300 vs S300 within each row | Benefit at equal training positions for all three recipients. |
| Does assigning the vectors to the right tokens matter? | Q300 vs Qs300 within each 50M row | Incremental benefit of alignment with the same vectors, scale, budget and schedule. |
| Which 50M model benefits more? | Difference between their percentage gains over scratch, with the shuffle comparison alongside | Relative benefit from this donor under matched training conditions. |
| Does the benefit increase with Kestrel size? | Compare Kestrel-50M's gain to Kestrel-25M's | A comparison of the two model recipes. Size, routing and depth schedule all change. |

**The 270M control has a different purpose.** Kestrel-25M Qs270 belongs to the shorter-budget experiment. Its cooldown begins at 216M. A 300M run starts cooldown at 240M, so even its 270M checkpoint is an imperfect match. Report Qs270 separately. The nine runs leave two follow-ups outside the budget.

- For an alignment comparison on all three models, add **Kestrel-25M Qs300**. This is the first extra run I would fund.
- For a 10% saving, complete **S270 and Q270** alongside Qs270 on Kestrel-25M. For a promising 50M model, run its own finished S270, Q270 and Qs270 against its S300. Use the [shorter-schedule criteria](kestrel_graft_300m.md#decide-before-looking-at-scores). An early crossing on a training curve cannot establish this saving.

## Keep the comparison paired

1. **Freeze the donor.** Use the [audited](../docs/audits/kestrel25_300m_preflight.json) local `outputs/spectral_graft/h100_starter_v1/qwen.pt` and [existing projection code](../scripts/kestrel_starter.py). Reuse the same 6,850 shared token rows, 5,480 fit rows, 128 principal components and fixed length-matched permutation on every recipient and seed. No donor inference is required.
2. **Clone each scratch model before applying the graft.** Match the projection to the root mean square of that model's fit rows. Overwrite only columns 0–127 on the shared rows in the tied 8,192 × 512 embedding and output table. For Qs, permute the scaled rows with no fixed points. Verify that Q and Qs have the same row multiset and that all untouched weights match S. This replaces 876,800 entries in every model, about 3.48% of Kestrel-25M and 1.74% of each 50M model.
3. **Pair runs at each budget.** Pin source, tokenizer, v3 manifest, data order, depth sequence, optimizer settings, validation documents and precision. Compare data cursor hashes, row counts and depths at every measurement. Apply the same checks across the two 50M recipients. Keep Kestrel-25M on its existing ordered v3 recipe to preserve the earlier comparison.
4. **Train the 50M pair together under the same recipe.** Use [Mantis-50M v1 data](../models/mantis50/data.py), [progressive v2 training](../models/mantis50/cli.py), 2,048-position rows, microbatch 4, BF16, Muon/AdamW, horizon-scaled EMA and the same 6/9/12-cycle draws. Use standard Kestrel-50M without mid-loop refresh and standard dual-bank Raptor. Hold activation checkpointing off if both pass the memory check. Recheck both configurations if either must change.

| Schedule | Updates | Final positions | Cooldown begins near |
|---|---:|---:|---:|
| Kestrel-25M 300M | 5,952 | 300,056,576 | 240M |
| Kestrel-25M 270M | 5,356 | 270,008,320 | 216M |
| Both 50M models 300M | 5,952 | 300,023,808 | 240M |

Batch rounding explains the small difference in final positions. The first pass covers **2,670,264,320 positions**. Record actual positions and compute separately.

## Decide how to read the scores before launch

The primary metric is final raw **bits per byte (BPB) at 12 cycles** on the original 74,643 scored bytes. Lower is better. Check the same comparisons on the separately reserved documents. Use a consistent sign for the report.

- **Graft gain** = `100 × (S300 − Q300) / S300`. Positive means Qwen helped.
- **Alignment gain** = `100 × (Qs300 − Q300) / Qs300`. Leave this blank for Kestrel-25M.
- **Recipient difference** = Kestrel-50M graft gain minus Raptor-50M graft gain in percentage points. Report both underlying gains. Absolute BPB answers which model performed best, a separate question.

Record step zero and common milestones near 30, 50, 90, 100, 150, 200, 240, 270, 285 and 300M where applicable. Plot the Q versus S percentage gain over actual positions for each recipient. Report EMA separately. Show when a lead appears, fades or survives cooldown. Treat each curve as one run.

**Decision rules**

- Count a 300M improvement when Q beats S on both validation sets and clears the retention checks. Attribute an additional gain to alignment only when Q also beats equal-budget Qs on both. If Q and Qs both beat S, report how much of the gain the shuffle retains. Beating a poor shuffle alone is insufficient.
- Compare Q to same-budget S for retention. Flag a weighted validation loss increase over 0.5%, a BPB increase over 1% on prose, Lua code or PrOntoQA, or a paired 95% bootstrap interval entirely below zero for Lua execution accuracy. Score the same 600 Lua pairs on every arm, with both variants required. Report counts because the pilot solved very few pairs.
- Treat seed 1730 as a screen. Repeat all nine cells on 1731 before reporting repeatability across recipients. Report both seeds separately. For a 50M preference, require the same ordering of graft gains on both sets and both seeds, with the leading model beating both controls and clearing retention. Otherwise report mixed results. Paired document bootstraps quantify evaluation noise. Two seeds and a fixed shuffle give limited evidence about broader effects.
- For either successful 50M model, the next test is 270M vs 300M. A lead at equal budget establishes no specific saving in positions, GPU time or dollars.

## Work required before training

**Checked locally.** I constructed both 50M models on CPU for seeds 1730 and 1731, verified the pinned projection and shuffled rows, and used a temporary 300M horizon to compare schedules. Both produced the same depth sequence within each seed, with 4,224 six-cycle, 1,248 nine-cycle and 480 twelve-cycle updates. These checks covered initialization and scheduling only.

- [ ] Add an explicit fresh 300M option to the [50M schedule](../models/mantis50/continuation.py). In the [shared trainer](../models/mantis50/training.py), verify and apply the patch once before optimizer creation. Verify its identity on resume. Preserve the existing pilots and 1B runs.
- [ ] Adapt the [BPB evaluator](../shared/spectral_graft/cohorts.py) and [Lua scorer](../scripts/kestrel_bc.py) for both model interfaces. Use `cycles=12`, `cycles_answer=12` and the explicit C12 weighted loss on 50M. The generic 50M validation loss defaults to nine cycles. Cross-check masked BPB against direct logits and verify that an unmodified scratch model reproduces its original outputs.
- [ ] Add a per-arm Modal launcher with unique run IDs. The existing [Kestrel-25M launcher](../scripts/modal_kestrel_bc.py) schedules **five** runs for a long confirmation. Calling it unchanged would add S270 and Q270. Reuse finished Kestrel runs from the other plan only when seed, full recipe, artifact hashes and evaluation sets match. Count overlapping runs once.
- [ ] Replay the 50M data budgets on the pinned shards. On H100, test every depth, a save and resume, finite loss, router activity, peak memory, paired data traces and scoring. Time warmed steps at both batch sizes. Recalculate the estimate before dispatching the full matrix.
- [ ] Run one arm at a time. Start with Raptor, the largest timing uncertainty, then Kestrel-50M and Kestrel-25M. Finish all recipients regardless of the first scores. Stop on technical failures or mismatched traces. Keep incomplete arms out of the comparison.

## Resources and reporting

| One seed, one H100 | Planning allowance |
|---|---:|
| Setup and GPU checks | 15–30 min |
| Kestrel-25M, three runs | 65–75 min |
| Kestrel-50M, three runs | 180–210 min |
| Raptor-50M, three runs | 210–285 min |
| **Nine runs including setup** | **About 8–10 hours, $36–45** |
| **Both seeds, 18 runs** | **About 16–20 hours, $72–90** |

Kestrel-25M uses [prior H100 timings](../docs/audits/kestrel25_h100_bc_v1.json). Our Kestrel-50M 1B H100 run processed 1,000,013,824 positions in 10,594 seconds, about 94,390 positions/s. That implies 53 minutes per 300M run before allowing for extra scoring and setup. For Raptor assume 60,000–80,000 positions/s plus scoring until measured. Its previous L40S run is an imperfect guide to H100 throughput.

At [Modal's published rates](https://modal.com/pricing), an H100 with two physical CPU cores and 16 GiB of host RAM costs about $4.51/hour. Estimates assume all runs are new and exclude storage, retries and optional follow-ups. Record actual GPU seconds, compilation, staging, graft preparation, evaluation and end-to-end cost separately.

Save the manifest, input hashes, logs, curves, raw and EMA checkpoints, per-document losses, Lua pair outcomes and timing for each run under a unique batch / recipient / seed / budget / arm path. Publish one score table, a plot of the three gains over time, and a decision for each recipient about testing a shorter schedule.
