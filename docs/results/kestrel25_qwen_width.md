# How much of Kestrel-25M’s embedding table should Qwen initialize?

**Keep 128 columns as the default.** At 100M training positions, it had the lowest overall bits per byte (BPB). Replacing all 512 columns on each matched row gave the lowest weighted validation loss and the best prose and Lua prediction scores. Its poorer prediction of PrOntoQA text outweighed those gains on the combined validation set.

![The lowest aggregate BPB came from 128 columns and the lowest weighted loss came from 512 columns.](../figures/kestrel25_qwen_width.png)

## Results at 100M

Lower is better for all columns except solved Lua pairs. The three domain columns and the pooled prose and code column are BPB. The trainer reports weighted validation loss separately.

| Grafted columns | Overall BPB | Weighted loss | Prose | Lua code | Prose + code | PrOntoQA | Lua pairs solved |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scratch | 1.13460 | 2.34069 | 1.34839 | 1.04822 | 1.23002 | 0.85957 | 5/600 |
| 64 | 1.10736 | 2.29752 | 1.32950 | 1.01373 | 1.20498 | 0.82596 | — |
| 128 | **1.09153** | 2.28439 | 1.32429 | 1.01164 | 1.20100 | **0.77618** | 1/600 |
| 256 | 1.11245 | 2.29380 | 1.32030 | 1.00834 | 1.19729 | 0.86787 | 7/600 |
| 512 | 1.11088 | **2.27924** | **1.31450** | **0.99991** | **1.19045** | 0.88150 | 8/600 |

Both new widths beat scratch on overall BPB. The improvement was 1.95% for 256 and 2.09% for 512, compared with 3.80% for 128. The ranking changed over training. At 30M, 512 led 128 by 1.26065 to 1.26745 BPB. At 80M, 128 led by 1.13805 to 1.15092.

## What changed when we widened the graft?

- **256 versus 128.** Overall BPB increased 1.92% (95% interval 1.39% to 2.54%) and weighted loss increased 0.41%. The 0.31% improvement on prose and code was inconclusive.
- **512 versus 128.** Overall BPB increased 1.77% (1.13% to 2.53%). Weighted loss fell 0.23% and pooled prose and code BPB fell 0.88% (0.33% to 1.51%). PrOntoQA BPB increased 13.57%. This measures prediction of the text and gives no direct measure of reasoning accuracy.
- **512 versus 256.** Overall BPB was 0.14% lower at 512. The interval spans a 0.34% deterioration to a 0.63% improvement.
- **Lua execution.** Relative to 128, the 512 model gained seven solved pairs and lost none. The 256 model gained seven and lost one. Even the best model solved only 8 of 600. We did not rescore the 64-column checkpoint.

Neither wider graft passed the [predefined rule](../../plans/kestrel25_graft_width.md#decision) for a longer run. A useful next test is whether [Gemma 4 E2B base](../../plans/kestrel25_gemma_base_width.md) shows the same split between general text and PrOntoQA at 128 and 512 columns.

## What we checked

The [Modal job](https://modal.com/apps/nicksledgian/main/ap-Dxry5vJe5ivZRaMUjBaF71) ran the two new models sequentially on one H100 in 27 minutes 35 seconds, including scoring. Each started at step zero with a fresh optimizer and all parameters trainable. The Qwen3.5-4B projection initialized 1,753,600 or 3,507,200 entries in the tied embedding table across the same 6,850 rows. All 1,342 unmatched rows kept their seeded values.

We reused the [starter](../audits/kestrel25_h100_graft_starter_v1.json) and [B/C](../audits/kestrel25_h100_bc_v1.json) controls, checked their initialization hashes and rescored the saved 128-column model. The new runs matched the archived seed (1729), training data, depth and cursors at all 15 measurements. Each ran 1,984 updates over 100,007,936 positions. We scored the raw checkpoints at 12 cycles.

The validation documents contained 33,565 bytes of prose (13 documents), 21,854 bytes of Lua (17) and 19,224 bytes of PrOntoQA (105). For the 95% intervals we resampled paired documents within each domain 10,000 times. The intervals reflect variation across documents. We used one training seed and equal budgets, so training variability and possible training savings remain open.

[Measurements, confidence intervals and artifact hashes](../audits/kestrel25_qwen_width_v1.json) · [Reproduction commands](../../plans/kestrel25_graft_width.md#reproduce-from-the-repository-root)
