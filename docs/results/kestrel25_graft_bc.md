# Kestrel-25M — can spectral initialization shorten pretraining?

**Advance Qwen at 90M to confirmation on seeds 1730 and 1731.** On seed 1729 it beat 100M scratch by 1.52% in raw bits per byte (BPB) after 9.96% fewer training positions. At 80M it fell short. Neither shorter scratch control reached the target. No other seeds have been scored for this comparison.

[Modal job](https://modal.com/apps/nicksledgian/main/ap-UW4FYphpyXGPLE7ePCRNE3) · [B/C measurements and hashes](../audits/kestrel25_h100_bc_v1.json) · [Original H100 curves](../audits/kestrel25_h100_graft_starter_v1.json) · [Protocol and runbook](../../plans/kestrel_graft_bc.md)

The batch completed ten runs on one H100 in about 88 minutes, totaling 910,327,808 new training positions. The three 100M controls came from the previous run.

## B — finished shorter schedules

Use raw BPB at 12 cycles on the same 74,643 scored bytes. Lower is better. Each cell below is a separate completed training run with its own warmup, curriculum transitions and cooldown. The first row comes from the earlier H100 batch. Each budget used identical data order, depth sequence and random complement across initializations.

| Training positions | Scratch | Qwen, 128 columns | Shuffled Qwen | Qwen vs 100M scratch |
|---:|---:|---:|---:|---:|
| 100,007,936 | 1.13460 | 1.09153 | 1.10235 | −3.80% |
| 90,046,464 | 1.13622 | **1.11739** | 1.13736 | **−1.52%** |
| 80,052,224 | 1.15600 | 1.14174 | 1.15247 | +0.63% |

At 90M, Qwen beat its same-budget scratch and shuffle by 1.66% and 1.76% respectively. It used **9,961,472 fewer positions** than full-budget scratch. Shorter scratch missed by only 0.14%, so replication is especially important. The EMA comparison points in the same direction (1.11823 vs 1.13538).

The earlier Qwen checkpoint at 80.02M had scored 1.13805 on its way to 100M. The finished 80M schedule entered cooldown at 64M and scored 1.14174. Both missed the target. The [stopping rule](../../plans/external_spectral_initialization.md#test-shorter-finished-runs) stopped the search before the 50M trial. The conditional 70M and 20M branches were never reached.

### Retention

| Raw model | Weighted loss | Prose BPB | Lua code BPB | PrOntoQA BPB | Lua pairs solved |
|---|---:|---:|---:|---:|---:|
| Scratch 100M | 2.34069 | 1.34839 | 1.04822 | 0.85957 | 5/600 |
| Qwen 90M | 2.32255 | 1.33720 | 1.03393 | 0.82850 | 6/600 |
| Qwen 80M | 2.35642 | 1.34831 | 1.05326 | 0.88165 | 2/600 |

At 90M, weighted loss fell 0.77% and each domain improved. On the execution test Qwen gained three complete pairs and lost two. The paired 95% interval for its accuracy difference was −0.50 to +0.83 percentage points. Very few pairs were solved, so this has limited power to detect a regression. At 80M, weighted loss rose 0.67% and PrOntoQA BPB rose 2.57%, exceeding the 0.5% and 1% limits. Its Lua interval was −1.33 to +0.17 points.

## C — which parts of Qwen's initialization matter?

All entries below trained for 100,007,936 positions. The new arms were checked against the saved scratch data cursor and depth at all 15 measurements. The Qwen inputs came from the same 6,850 shared pieces.

| Initialization | Raw BPB | Change vs scratch | Weighted loss |
|---|---:|---:|---:|
| Scratch | 1.13460 | — | 2.34069 |
| Gaussian, scale matched | 1.12482 | −0.86% | 2.34322 |
| Random directions, Qwen singular values | 1.10946 | −2.22% | 2.32761 |
| Qwen, 64 columns | 1.10736 | −2.40% | 2.29752 |
| Shuffled Qwen, 64 columns | 1.14745 | +1.13% | 2.33854 |
| Qwen, 128 columns | **1.09153** | **−3.80%** | **2.28439** |
| Shuffled Qwen, 128 columns | 1.10235 | −2.84% | 2.32363 |

**Spectrum.** Keeping the same random singular vectors and substituting Qwen's singular values improved BPB by 1.37% relative to Gaussian weights of the same overall scale. Weighted validation loss also improved by 0.67%. About 88% of the BPB improvement over scratch came from PrOntoQA, which accounts for about 26% of the scored bytes. Prose and code improved by just 0.26% and 0.49%. The control still uses donor statistics. A donor-free implementation would need its own test.

**Width and alignment.** The aligned 64-column graft beat its shuffle by 3.49% and scratch by 2.40%. The 64-column shuffle finished 1.13% worse than scratch, while the 128-column shuffle finished 2.84% better. The 128-column aligned graft remained best on both BPB and weighted loss. The rank-64 projection kept the leading 64 components and wrote them into the first 64 columns. Changing the width also changes how many seeded columns remain untouched. Both the number of components and the amount of overwritten initialization can affect this comparison.

## What to confirm

Repeat fresh 100M scratch and Qwen plus the 90M scratch, Qwen and shuffled trio for each of two new seeds. Require the candidate to clear the original cohort, the reserved documents and the retention checks on both seeds. A 90M spectrum-only arm would test whether the synthetic control can also save training positions.

Training positions are the measured saving. The scratch arms ran first and absorbed compilation, and the extra Lua scoring was selective. A fair net-cost estimate needs comparable cache conditions, equivalent evaluation and a charge for projection preparation. These trials do not establish dollar savings or the ability to train a 1B-position recipe in 200M positions.

## Reproducibility

The run used a single H100, seed 1729, the v3 shards and the original training source snapshot with the [B/C changes](../../scripts/stage_kestrel_bc.py). The initial S, Q and Qs tensor hashes exactly matched the original H100 run. The spectrum control differed from its Linux CPU preflight in four of 1,048,576 entries with a maximum absolute difference of 2.91 × 10⁻¹¹. Its relative singular-value error against the Qwen target was 3.07 × 10⁻¹⁰. The raw scores come from training logs. Domain scores are recomputed from each saved raw checkpoint, with an absolute tolerance of 0.0002 BPB on their byte-weighted aggregate.
