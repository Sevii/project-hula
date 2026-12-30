# Does the Kestrel-25M graft advantage last to 300M?

**Ready for training.** Run two paired comparisons on fresh seeds 1730 and 1731. Give each seed its own scratch reference at each scale. Complete both scales even if the 90M finding varies across seeds. A long-run benefit is worth measuring independently.

[Earlier results](../docs/results/kestrel25_graft_bc.md) · [CPU preflight and hashes](../docs/audits/kestrel25_300m_preflight.json) · [Training and scoring](../scripts/kestrel_bc.py) · [Modal launcher](../scripts/modal_kestrel_bc.py)

The [three-recipient comparison](qwen_graft_recipients_300m.md) shares S300, Q300 and Qs270 with this plan on matching seeds. Reuse verified runs across the two studies.

## Questions and comparisons

On screening seed 1729, Qwen at 90M beat scratch at 100M by 1.52% in bits per byte (BPB). Scratch at 90M missed by just 0.14%. At 80M, Qwen missed by 0.63%. Keep seed 1729 out of the confirmation results.

| Question | Primary comparison for each new seed | Controls and interpretation |
|---|---|---|
| Does the 90M finding repeat? | Finished Q90 vs S100 | S90 and Qs90 check whether shortening the schedule or shuffling the donor rows works too. Q100 measures the gain at equal training cost in positions. |
| Does the same percentage saving hold at triple the budget? | Finished Q270 vs S300 | S270 and Qs270 test whether a win is attributable to the aligned graft. Use the new S300 score for that seed. |
| Does the early lead last? | Q300 vs S300 throughout training | Track the paired BPB gap at about 30, 50, 90, 100, 150, 200, 240, 270, 285 and 300M positions. Report final quality even if Q270 misses. |

S starts from scratch. Q projects Qwen3.5-4B embeddings onto 128 columns of Kestrel's tied embedding and output table across 6,850 shared token IDs. Qs reassigns the same rows within token length groups. Keep the projection, permutation, tokenizer, training mix and model fixed. Change the student seed and data order together. Within each seed and budget, check that the arms have the same data cursors, row counts and depth schedule. All weights train from the first step.

**Train each schedule from step zero.** The 90M checkpoint of a 300M run is still early in training. A 270M run cools down from 216M, while a 300M run cools down from 240M. Intermediate checkpoints explain how the gap changes. Only finished schedules answer how much training we can skip.

| Budget | Arms per seed | Steps per run | Actual training positions per run |
|---:|---|---:|---:|
| 100M | S, Q | 1,984 | 100,007,936 |
| 90M | S, Q, Qs | 1,786 | 90,046,464 |
| 300M | S, Q | 5,952 | 300,056,576 |
| 270M | S, Q, Qs | 5,356 | 270,008,320 |

Total across both seeds is 20 runs and 3,760,586,752 positions. The two proposed reductions are 9,961,472 and 30,048,256 positions per model. Use actual counts for percentages.

## Decide before looking at scores

Use raw BPB at 12 cycles, lower being better. Score both the original 74,643-byte validation set and the separate documents reserved during screening. For each scale, require all of the following on **each** fresh seed to confirm a saving attributable to the graft.

1. On both sets, short Q matches or beats full scratch, beats short S and Qs, and short S misses full scratch.
2. Relative to full scratch, short Q loses at most 0.5% on weighted loss and at most 1% in BPB on each of prose, Lua code and PrOntoQA.
3. The upper end of the paired 95% bootstrap interval for the difference in Lua execution accuracy is at least zero. Score the same 600 pairs for each arm. Few pairs were solved in the pilot, so treat this as a regression check with limited sensitivity.

Report per-seed differences as `100 × (Q / S − 1)` and show the two seeds individually before their mean. Include raw scores, EMA scores, per-domain results, execution counts and paired intervals. If Qs also matches full scratch, label alignment as helpful only where Q beats Qs. The shuffle may be sufficient to reach the target. If shorter scratch matches, the shorter schedule itself may suffice. A split between seeds is inconclusive. Two new seeds test repeatability for this donor, recipient and shuffle, with limited evidence about other setups.

Plot Q300 and S300 against actual positions with a second panel for their percentage difference. Use the 21 measurements per run as a trajectory. They share training history and cannot count as independent replications.

| Long-run result | Interpretation and next decision |
|---|---|
| Q270 passes on both seeds | Evidence for about 10% fewer positions at 300M. Check measured time and then test a larger saving on fresh runs. |
| Q270 misses but Q300 still leads consistently | The gain may be smaller than 30M. A separate follow-up at 290M with S, Q and Qs would test a fixed 10M head start. This follow-up is outside the current batch. |
| Q300 and S300 converge or cross | Report where the curves meet and whether the change survives cooldown. Avoid extrapolating a 10% saving to 1B. |

## Resources and launch

Use one H100 at a time. Based on [earlier timings](../docs/audits/kestrel25_h100_bc_v1.json), allow roughly 95–110 minutes for both short seeds and 105–120 minutes per long seed. Expect **5–6 H100 hours** for all 20 runs, about **$23–27** at [Modal's published rates](https://modal.com/pricing) for one H100, two CPU cores and 16 GiB of memory. Long runs alone account for about 3.5–4 hours and $16–18. Estimates exclude storage and retries. Dispatch deadlines total 390 minutes and do not cap the bill.

Report training seconds separately from end-to-end time. Account for compilation, graft preparation, data staging and evaluation. Compare similarly warmed runs and report one-time projection costs separately. A 10% position saving can yield a different dollar saving.

The CPU preflight on popos verified both seeds at both scales. The busiest pool supplies 2,051 of 7,153 rows for a 300M run. The staged launcher also verified read-only Modal inputs. No extra data preparation is needed for these schedules.

From the repository root, prepare a new launch folder and verify the inputs. Keep the resulting folder and batch IDs.

```sh
bin="$PWD/.venv/bin"
stage=$("$bin/python" -B -m scripts.stage_kestrel_bc)
cd "$stage"
"$bin/python" -B -m scripts.modal_kestrel_bc
```

Each of the next three commands starts a **billable** batch. Run them individually from the staged folder. Wait for the previous batch to finish and inspect its status before starting the next. Omitting `--confirm` would repeat the earlier screen.

**1. Repeat 90M vs 100M on both fresh seeds.**

```sh
"$bin/modal" run --detach scripts/modal_kestrel_bc.py --confirm 90 --minutes 120
```

**2. Train through 300M on seed 1730.**

```sh
"$bin/modal" run --detach scripts/modal_kestrel_bc.py --confirm 270 --seed 1730 --minutes 135
```

**3. Train through 300M on seed 1731.**

```sh
"$bin/modal" run --detach scripts/modal_kestrel_bc.py --confirm 270 --seed 1731 --minutes 135
```

The launcher records batch IDs in `launch.json` for the first session and `launch-270-<seed>.json` for the other two. On volume `hula-kestrel25-graft-bc`, inspect `<batch>/status.json` for errors, skips and all five completed arms per seed. A skipped or incomplete group gives no verdict. If a whole short seed was skipped, the 90M command accepts `--seed` to run that seed alone.

For each seed collect `reference.json`, the short budget's `decision.json` and each arm's `curve.json` and `metrics.json`. Check `candidate` for both seeds at each scale. The per-seed decision includes both validation sets and a separate full-budget Q vs S difference. Keep the 90M and 270M conclusions separate.
