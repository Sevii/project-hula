# Qwen initialization improved Kestrel-50M prediction through 300M

**Completed on one H100, seed 1730.** The Qwen graft lowered bits per byte (BPB) by **4.51%** on the original validation set and **4.12%** on the separate reserved set. It led at every measured training milestone. The pair cleared the [planned screening criteria](../../plans/qwen_graft_recipients_300m.md#make-one-decision). Lua execution deserves caution. The grafted model solved 11 fewer pairs.

[Measurements, document losses and hashes](../audits/kestrel50_qwen_300m_v1.json) · [Modal run](https://modal.com/apps/nicksledgian/main/ap-Qsy0EK9von7aaNVX0lZOo4) · [Protocol and reproduction](../../plans/qwen_graft_recipients_300m.md)

## How long did the lead last?

![Both learning curves and the percentage reduction in BPB at each milestone](../figures/kestrel50_qwen_300m.png)

| Training positions | Scratch BPB | Qwen BPB | Qwen gain |
|---:|---:|---:|---:|
| 30M | 1.51346 | 1.33885 | 11.54% |
| 90M | 1.28343 | 1.18589 | 7.60% |
| 150M | 1.13709 | 1.07433 | 5.52% |
| 200M | 1.10143 | 1.06955 | 2.89% |
| 240M | 1.07987 | 1.04363 | 3.36% |
| 270M | 1.07122 | 1.03389 | 3.49% |
| 300M | 1.07626 | 1.02769 | 4.51% |

The lead shrank through 200M and grew again during cooldown. At 150M, Qwen edged past the final 300M scratch score on the original set. Scratch itself scored slightly better at 270M than at 300M. Keep the endpoint fixed. These intermediate observations came from full 300M schedules and cannot establish a 50% training saving.

## Final checks

| Metric at 12 cycles | Scratch | Qwen | Change favoring Qwen |
|---|---:|---:|---:|
| Original BPB, 135 documents | 1.07626 | 1.02769 | 4.51% (95% interval 3.83–5.36%) |
| Reserved BPB, 137 documents | 1.11274 | 1.06686 | 4.12% (95% interval 3.41–4.98%) |
| Weighted loss, raw | 2.10838 | 2.06851 | 1.89% |
| Weighted loss, EMA | 2.10836 | 2.06890 | 1.87% |
| Lua execution, complete pairs | 82/600 | 71/600 | −1.83 percentage points (95% interval −4.33 to +0.83) |

For BPB, resample whole documents in pairs within each domain and recompute the byte-weighted gain over scratch. Both 10,000-draw intervals were above zero. A separate 30,000-draw check gave similar bounds. These intervals describe variation across held-out documents for this pair of models. Training-seed variation remains unknown.

**Where the improvement came from.** PrOntoQA accounted for about 74% of the total reduction in prediction loss on each set. Excluding it, the combined prose and Lua code improvement was 1.57% on the original set and 1.40% on the reserved set.

| Domain | Original BPB reduction | Reserved BPB reduction |
|---|---:|---:|
| Prose | 1.58% | 1.10% |
| Lua code | 1.53% | 2.13% |
| PrOntoQA | 13.53% | 12.39% |

**Lua code prediction and execution gave different answers.** Qwen solved 27 pairs that scratch missed and lost 38 that scratch solved. The paired interval spans zero, so the planned regression flag did not fire. The results still allow a meaningful execution regression. The BPB gains alone do not establish better reasoning or program execution.

## Reproducibility and scope

Both runs used 50,461,840 parameters, 5,952 updates and 300,023,808 positions. Qwen3.5-4B supplied 128 projected embedding columns for 6,850 shared rows in the tied input and output table. All parameters trained from step zero. The implementation verified the untouched weights, matching data and depth traces, first-update checkpoint recovery, final row counts and raw checkpoint scores.

The worker completed training, evaluation and comparison in **1 h 48 min 36 s**. At [Modal's published rates](https://modal.com/pricing) for an H100, two CPU cores and 16 GiB, that is approximately **$8.17** of worker compute. This estimate excludes the separate CPU check and storage. Scratch paid for initial compilation, so the timing difference between arms is unsuitable for estimating savings.

Batch `8d1026cf970a4534b27e3338dfec5e70` is on volume `hula-kestrel50-graft`. Both arms retain raw and EMA checkpoints. The [plotting script](../../scripts/plot_kestrel50_graft.py) checks the paired curves, per-document totals and final scores before rendering.

The experiment supports a benefit from this initialization at the same training budget on one seed. A separate finished shorter schedule with its own matched scratch control would be needed to measure positions saved. No additional training was launched.
