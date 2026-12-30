# How much pretraining can a spectral graft save?

*Project Hula · Research note · 29 December 2026*

**A Qwen graft let Kestrel-25M beat the baseline with 9.96% fewer training positions.** On one seed, 90M positions with the graft beat 100M from scratch. At 80M the graft fell short. We have yet to measure net savings in GPU time or dollars.

**Follow-up on model selection.** The [PrOntoQA audit](kestrel25_prontoqa.md) found that all 105 PrOntoQA documents in the BPB sample had true answers. The 90M result holds on prose and Lua alone. On that measure Qwen 512 leads Qwen 128, and the random-direction control recovers 14% of Qwen 128's advantage over scratch.

## What we transferred

We matched tokens that represent the same bytes in both models. We used principal component analysis to compress Qwen3.5-4B’s embeddings, then copied 128 values into each of 6,850 matched rows in Kestrel’s shared input and output table. That initialized 876,800 weights, about 3.5% of Kestrel-25M. We trained the entire model from step zero.

## Which shorter runs beat 100M from scratch?

Every model completed its own warmup and cooldown. We held the data order, training depth and other starting weights fixed within each budget. The shuffled control reassigned the same vectors to tokens of similar length.

| Training positions | Scratch | Shuffled Qwen | Aligned Qwen | Aligned vs 100M scratch |
|---|---:|---:|---:|---:|
| 100M | 1.13460 | 1.10235 | 1.09153 | 3.80% better |
| 90M | 1.13622 | 1.13736 | **1.11739** | **1.52% better** |
| 80M | 1.15600 | 1.15247 | 1.14174 | 0.63% worse |

*Bits per byte (BPB) at 12 cycles on 135 held-out documents. Lower is better. Kestrel-25M used seed 1729.*

**At 90M, only the correctly matched graft cleared the target.** Weighted validation loss also fell 0.77%, and prediction improved on prose, Lua code and PrOntoQA text. Scratch at 90M missed the BPB target by just 0.14%, so another seed could change the conclusion.

**Why did shuffling sometimes help?** Shuffling preserves the embedding matrix’s singular values, which describe how much variation lies along each principal direction. At 100M, a matrix with random directions and Qwen’s singular values recovered 58% of the full graft’s BPB improvement over scratch. Correct token assignments still beat shuffling at every budget.

## Did the benefit last on Kestrel-50M?

At 300M positions, Qwen lowered BPB by **4.51%** on the original documents and **4.12%** on a separate set. Both models ran the full schedule on seed 1730. PrOntoQA accounted for about three quarters of the gain. Prose and code together improved 1.57% on the original set.

**Better prediction did not guarantee better Lua execution.** The graft solved 71 of 600 pairs against 82 for scratch. The 95% interval for the accuracy change ran from -4.33 to +0.83 percentage points. A meaningful decline remains possible.

## The best width depended on the donor

On Kestrel-25M, Qwen did best with 128 of 512 columns. Gemma 4 E2B base did best when we replaced all 512 columns of each matched row. Moving from 128 to 512 helped prose and Lua prediction with both donors. The results diverged on PrOntoQA, where the score measures text prediction. Reasoning accuracy would require a separate test.

| Donor and width | Overall BPB | Overall gain | Prose + Lua gain | PrOntoQA gain |
|---|---:|---:|---:|---:|
| Qwen 128 | **1.09153** | +3.80% | +2.36% | +9.70% |
| Qwen 512 | 1.11088 | +2.09% | +3.22% | -2.55% |
| Gemma 128 | 1.12599 | +0.76% | +2.37% | -5.89% |
| Gemma 512 | **1.10706** | +2.43% | +3.07% | -0.23% |

*Gains are reductions in BPB versus 100M scratch. Positive values mean better prediction. Gemma matched 6,702 rows and Qwen matched 6,850.*

**Gemma 512 is worth a shorter run.** At 100M, it cut weighted loss by 2.63% versus scratch. At the 80M checkpoint, it already edged past the final scratch BPB (1.13407 versus 1.13460), but weighted loss was still 1.17% higher. Only a finished 80M schedule can test the proposed 20% reduction.

## Where transfer fell short

None of 12 donor and recipient combinations improved prediction when we edited trained models. A three-donor Kestrel graft missed its early target. At six cycles, a correction helped Raptor solve 42 of 200 long-rule pairs, versus 40 for shuffled targets and 83 for nine cycles.

We cannot rank base and post-trained donors yet. Qwen and Gemma matched different token sets, and we tested only Gemma’s base version. A direct test would compare Gemma base with its instruction-tuned counterpart at the same width and on identical rows.

## What to run next

1. **Replicate Qwen 128 at 90M** on two fresh seeds with matched scratch and shuffled controls. Check both validation sets and Lua execution.
2. **Run Gemma 512 and scratch to 80M** with complete schedules and compare each against 100M scratch. Include graft preparation, compilation and identical evaluation work when measuring cost.

Replicate the 10% result before cutting the training budget. We have yet to show that a graft can match a billion-position run or replace most of its pretraining.

[Shorter schedules and controls](kestrel25_graft_bc.md) · [Qwen widths](kestrel25_qwen_width.md) · [Gemma base](kestrel25_gemma_base_width.md) · [Kestrel-50M](kestrel50_qwen_300m.md) · [Raptor and multi-donor tests](spectral_graft_results.md) · [Checkpoint edits](external_graft_screen.md)
