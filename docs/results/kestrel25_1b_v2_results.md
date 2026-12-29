# Kestrel-25M v2 at one billion positions

**Kestrel reached the target 41 minutes sooner than Mantis-Turbo. Mantis retained lower validation loss and higher direct Lua execution accuracy.** Kestrel used its conditioning and multiple lanes, but the final checkpoint gained very little from running past eight recurrent steps.

The [v2 training job](../../queues/kestrel25_1b_v2.yaml) and both dependent evaluations finished successfully on popos (68–70). The raw and EMA checkpoints both loaded on CPU at update 19,837 and 1,000,013,824 positions. All model tensors were finite. The Math/Lua run used the saved EMA checkpoint, verified by SHA-256. There were no nonfinite logged training losses or backward step jumps.

## Cost and quality

| Measurement | Kestrel-25M | Mantis-Turbo |
| --- | ---: | ---: |
| Training job elapsed | 2h 34m 34s | 3h 15m 58s |
| End-to-end positions/s | 107.8k | 85.1k |
| Peak allocated memory | 6.63 GiB | 8.26 GiB |
| EMA loss, shallow (R8 / C6) | 1.94996 | 1.92138 |
| EMA loss, middle (R12 / C9) | 1.94947 | 1.91912 |
| EMA loss, deep (R16 / C12) | 1.94991 | 1.91920 |
| Lua execution, familiar (R12 / C9) | 113/200 | 138/200 |
| Lua execution, deeper held-out programs | 31/200 | 35/200 |
| Hard depth subset | 15/148 | 18/148 |

Elapsed time includes the training job's own evaluations and saves. The 21.1% time saving includes architecture and trainer differences. It cannot be attributed to the fused kernel alone. The two independent Kestrel evaluation jobs took another 102 and 281 seconds.

Loss comes from the final EMA records in each trainer's `evals.jsonl`. These used matching validation settings, while the standalone Mantis sweep sampled a different batch size. All nine periodic training loader states matched across the two runs. These are single-seed comparisons under the [actual v2 data allocation](../audits/kestrel25_1b_pretraining.md). The [v3 corrections](../../models/kestrel25/README.md#v3-pretraining) were prepared separately. Direct Lua uses strict exact match on family-stratified samples. The four-example held-out difference is small.

## What happened at depth growth

| Training positions | R8 loss | R12 loss | R16 loss |
| --- | ---: | ---: | ---: |
| 617M, training R8 | 2.04644 | 2.12345 | 2.23387 |
| 683M, training R16 | 2.36601 | 2.09840 | 2.04318 |
| 781M, training R16 | 2.29669 | 2.07248 | 2.03148 |
| 814M, mixed depths | 2.02712 | 2.02786 | 2.03528 |
| 1B, raw | 1.95029 | 1.94983 | 1.95028 |
| 1B, EMA | 1.94996 | 1.94947 | 1.94991 |

The model adapted to R16 after 650M. R8 recovered quickly when mixed-depth cooldown began at 800M. By the end, R12 had the lowest loss by less than 0.0005. The standalone EMA sweep measured 5.4604 at R0 and 2.3482 at R4, so the first eight steps still matter. Lua execution rose from 112/200 at R8 to 113/200 at R12 and 115/200 at R16. Median logged cooldown training rates were 137.6k, 113.2k and 95.6k positions/s respectively. Decode speed requires its own measurement.

## Which components mattered

The standalone EMA evaluation measured a baseline R12 loss of 1.94950. The changes below use that evaluation's own baseline.

| R12 intervention | Loss increase | Lua execution |
| --- | ---: | ---: |
| None | 0 | 56.5% |
| Freeze the first specialist mixture | +0.00440 | 54.0% |
| Use a uniform mixture | +0.24091 | 30.5% |
| Disable conditioning | +1.01239 | 4.5% |
| Collapse lanes | +1.58594 | Unmeasured |

Conditioning and lane structure are important in the trained network. Freezing also changes the FiLM implementation to Torch. A same-backend control is needed to isolate the small effect of refreshing the mixture.

## Frozen Math/Lua pilot

| Base EMA | Boolean | Logical deduction | Object tracking | GSM8K | MBPP-Lua | Domain average |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kestrel R12 | 45/100 | 0/100 | 0/100 | 0/100 | 1/100 | 5.33% |
| Mantis C9 | 6/100 | 0/100 | 0/100 | 0/100 | 0/100 | 0.67% |

The pilot averages logic, math and Lua equally. Ninety-six diagnostic items are separate. Kestrel produced valid Boolean answers 75% of the time versus 13% for Mantis, yet always answering True would have scored 56%. Both models failed to produce valid answers on the two other logic tasks. Kestrel hit the generation limit on every GSM8K item. The headline gain therefore provides limited evidence of broader reasoning.

The repository's result loader verified both sets of files and the same 596 ordered items. Prompt, grader, tokenizer and manifest hashes agreed. The full source hashes differed, so this is a descriptive comparison. A strict paired benchmark would require one code snapshot.

## Artifacts on popos

- Kestrel training, EMA and depth results are under `~/Projects/hula/runs/kestrel25/kestrel25_1B_v2/` in `metrics.jsonl`, `evals.jsonl`, `ckpt_final_ema.pt` and `eval_summary.json`.
- Kestrel pilot scores are in `math_lua_pilot_r12/latest_summary.json` in the same directory.
- Mantis comparison artifacts are under `~/Projects/hula/runs/mantis_turbo/mantis_turbo_1B_v2/`, with the pilot in `eval/19837/math_lua_v1/pilot/1798316564608686130/`.
