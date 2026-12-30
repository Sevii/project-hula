# Gemma 4 E2B base into Kestrel-25M

**Use 512 columns for the next Gemma test.** At 100M training positions, replacing all 512 columns on 6,702 matched rows lowered bits per byte (BPB) by 2.43% versus scratch and 1.68% versus the 128-column graft. Only 512 passed the [planned checks](../../plans/kestrel25_gemma_base_width.md#paired-test). Both models used the [pretrained Gemma checkpoint](https://huggingface.co/google/gemma-4-E2B/tree/433813a669639fd7eaa83155828e9000ed357d53).

![Gemma 512 improved overall BPB and prose and Lua BPB. PrOntoQA was close to scratch. Qwen 128 led overall because it scored well on PrOntoQA.](../figures/kestrel25_gemma_base_width.png)

## Results at 100M

Lower is better for all columns except solved Lua pairs. All prediction scores are in BPB except the trainer's weighted validation loss. The two Qwen rows come from the [previous screen](kestrel25_qwen_width.md).

| Initialization | Overall BPB | Weighted loss | Prose | Lua code | Prose + code | PrOntoQA | Lua pairs solved |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scratch | 1.13460 | 2.34069 | 1.34839 | 1.04822 | 1.23002 | 0.85957 | 5/600 |
| Gemma 128 | 1.12599 | 2.30424 | 1.32366 | 1.01222 | 1.20085 | 0.91018 | 4/600 |
| **Gemma 512** | **1.10706** | **2.27921** | **1.31377** | **1.00556** | **1.19223** | **0.86154** | 6/600 |
| Qwen 128 | 1.09153 | 2.28439 | 1.32429 | 1.01164 | 1.20100 | 0.77618 | 1/600 |
| Qwen 512 | 1.11088 | 2.27924 | 1.31450 | 0.99991 | 1.19045 | 0.88150 | 8/600 |

- **Gemma 512 versus scratch.** Overall BPB fell 2.43% (95% interval 1.99% to 2.94%), weighted loss fell 2.63% and pooled prose and code BPB fell 3.07%. PrOntoQA BPB rose 0.23%, within the 1% limit. Its interval spanned a 1.59% deterioration to a 1.13% improvement, so a larger regression remains possible.
- **Gemma 128 versus scratch.** BPB fell 0.76% (0.16% to 1.30%) and weighted loss fell 1.56%. PrOntoQA BPB rose 5.89%, failing the domain check.
- **512 versus 128 within Gemma.** BPB fell 1.68% (1.20% to 2.27%), weighted loss fell 1.09% and all three domain scores improved. The largest change was a 5.34% drop in PrOntoQA BPB. These scores measure prediction of the text. They do not directly measure reasoning accuracy.
- **Lua execution.** Gemma 512 gained five solved pairs and lost four versus scratch. The net gain of one pair was inconclusive. The paired 95% interval was −0.83 to +1.17 percentage points.

### Why the donor matters

Widening from 128 to 512 improved prose and code for both donors. PrOntoQA moved in opposite directions. That explains why Qwen favored 128 overall while Gemma favored 512. At 128 the two donors were nearly tied on prose and code (1.20085 versus 1.20100 BPB). At 512 the overall gap of 0.34% in Gemma's favor was inconclusive (−0.12% to +0.84%).

Qwen used 148 additional rows and its original FP32 scaling. These donor comparisons are descriptive. The experiment cannot isolate the effect of post-training because it used only the base variant of Gemma.

## Can we skip 20M positions?

At 80,019,456 positions, Gemma 512 reached **1.13407 BPB**, just below scratch's final **1.13460**. Its weighted loss was still **1.17% higher** (2.36819 versus 2.34069). This measurement came just before cooldown in a 100M schedule. Both Gemma runs consumed the full budget. A direct savings test would train Gemma 512 and scratch on complete 80M schedules with their own cooldowns, then compare each to 100M scratch.

## Verification and compute

The [completed Modal job](https://modal.com/apps/nicksledgian/main/ap-4GAZHFyU7dRLTezSMEincM) ran sequentially on one H100 for 27m 18s including preparation and scoring. An [earlier worker](https://modal.com/apps/nicksledgian/main/ap-tGDfoSHI0g3fqzI3HfbZd4) spent 4m 35s in preparation and exited before training. Two machines rounded the 128-column RMS scale one FP32 step apart. A [CPU diagnostic](https://modal.com/apps/nicksledgian/main/ap-TemClxwmnXCRgETfAyWses) reproduced both hashes. Computing the ratio in FP64 and rounding once gave identical initialization hashes across the [CPU check](https://modal.com/apps/nicksledgian/main/ap-r8Ypys7BCAuvaMO6ip4HVl) and H100 worker.

Each graft used one shared PCA basis and initialized 857,856 or 3,431,424 entries of the tied embedding table. The remaining 1,490 rows retained their seeded values. All 25,210,552 parameters trained from step zero with fresh optimizer state. We rescored the archived scratch checkpoint and verified seed 1729, 1,984 updates, 100,007,936 training positions, data cursors and depth at all 15 measurements.

We scored raw checkpoints at 12 cycles on the same 74,643 bytes across 135 documents. Intervals use 10,000 paired document resamples within domain, or paired examples within family for Lua execution. They describe evaluation sample variation at one seed. Training-seed variation remains unknown.

[Audit with measurements and hashes](../audits/kestrel25_gemma_base_width_v1.json) · [Token matching](../audits/kestrel25_gemma_base_overlap_v1.json) · [Reproduction commands](../../plans/kestrel25_gemma_base_width.md#reproduce-from-the-repository-root)
