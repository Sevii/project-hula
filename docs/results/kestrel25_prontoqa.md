# What PrOntoQA changes in Kestrel graft selection

**For a prose and code model, I would take Q512 and the shuffled Gemma FFN control (GPSs) into confirmation.** The original BPB winners, Q128 and the aligned Gemma FFNs (GPS), predicted the PrOntoQA premises better. All four models answered about half the balanced questions correctly. The 90M Qwen result survives removing this domain.

This is a retrospective check of [B/C](kestrel25_graft_bc.md), [Qwen width](kestrel25_qwen_width.md), [Gemma width](kestrel25_gemma_base_width.md) and [Gemma FFNs](kestrel25_gemma_ffn.md). It leaves the original decisions and frozen evaluation files intact. All 19 Kestrel-25M runs checked here used seed 1729.

## The frozen sample has only one label

The [BPB sampler](../../shared/spectral_graft/cohorts.py) takes complete documents until it has at least 8,192 prediction targets per domain. For a paired domain it reads only `twin_a`. [PrOntoQA generation](../../scripts/generate_prontoqa_pretrain.py) deliberately puts the true answer on side A and the false answer on side B. I decoded and matched the archived tokens. **All 105 PrOntoQA documents end in `Answer: True`.** They contain 8,225 scored tokens and 19,224 scored bytes. Just 210 tokens and 525 bytes are the actual answers, including the leading space. The first token of each document supplies context.

The [trainer's validation loader](../../shared/data.py) uses both sides, with 588 pairs in 24 paired blocks. The question stays fixed as the facts change the answer. This set overlaps the BPB sample. It is useful for diagnosing the metric and cannot serve as independent confirmation.

## How much is text prediction worth?

Overall BPB divides total prediction bits by total scored bytes. Prose contributes 33,565 bytes, Lua 21,854 and PrOntoQA 19,224 of 74,643, or **25.755%** for PrOntoQA. A 0.10 shift in that domain moves overall BPB by 0.02575. Both observed overall gaps are smaller. The trainer's broader weighted validation loss assigns PrOntoQA 9% and uses token cross-entropy across more domains.

![Changing PrOntoQA weight flips both comparisons at roughly 10 percent. In the broader trainer validation set the PrOntoQA gaps are present from 20M onwards.](../figures/kestrel25_prontoqa.png)

Each row below compares the first model with the second. Negative values favor the first. The first two columns give **additive contributions to the overall BPB difference**. The last two columns remove PrOntoQA and renormalize each metric.

| Comparison | Prose + Lua contribution | PrOntoQA contribution | Prose + Lua BPB change | Broader loss change excluding PrOntoQA |
|---|---:|---:|---:|---:|
| Q512 vs Q128 | −0.00784 | +0.02712 | −0.88% | −1.00% |
| GPSs vs GPS | −0.00749 | +0.02152 | −0.84% | −0.66% |
| GPS vs Gemma embeddings (G512) | +0.00158 | −0.02058 | +0.18% | +0.36% |
| GPSs vs G512 | −0.00591 | +0.00094 | −0.67% | −0.30% |

Keeping the prose to Lua ratio fixed, the score is `(1 − w) × pooled prose/Lua BPB + w × PrOntoQA BPB`. The **pairwise** winners switch at 9.11% and 10.77%. These thresholds describe sensitivity to the mix. They use rescored domain values. Reconstructed overall scores match the training logs within 0.000066 BPB.

A few outliers cannot explain the two gaps. On the original set, Q128 wins 102 of 105 documents and GPS wins 93 of 105. No single document supplies more than 4% of either gap. Across 19 runs, PrOntoQA BPB and the trainer's PrOntoQA token loss have a descriptive correlation of 0.995. Both comparisons favor Q128 and GPS on that loss at 20M, 30M, 65M, 80M and 100M. **The observed spread across initializations and schedules cannot estimate training-seed variability.**

## What the four models actually answer

I rescored the raw 100M checkpoints at 12 cycles on all 588 validation pairs. An answer counts when both greedy tokens match the correct label. Each pair has one true and one false answer. Giving the same answer twice yields 50% accuracy and zero fully solved pairs.

| Model | Balanced text BPB | Correct answers out of 1,176 | Accuracy | Both right / 588 | Both wrong / 588 |
|---|---:|---:|---:|---:|---:|
| Q128 | 0.78765 | 590 | 50.17% | 8 | 6 |
| Q512 | 0.90078 | 587 | 49.91% | 3 | 4 |
| GPS | 0.79142 | 588 | 50.00% | 11 | 11 |
| GPSs | 0.87112 | 588 | 50.00% | 4 | 4 |

**Changing the facts rarely changed the response.** The models chose the same first answer token for 566 to 581 of 588 pairs. The 95% intervals for the differences in answer accuracy span −1.02 to +0.51 percentage points for Q512 versus Q128 and −0.94 to +0.94 for GPSs versus GPS. These estimates use 10,000 resamples of whole pairs, keeping models matched. They describe the sampled problems at one training seed.

**Where the bits went.** Across all 1,176 documents, Q128 saved 24,627 bits on the premises relative to Q512 and spent 285 more on the question and answer prefix. GPS saved 18,598 bits on the premises relative to GPSs and spent 1,451 more on the question and prefix. The differences on the answers themselves were **0.82 and 0.13 bits in total**. Each model spent about one bit per binary answer.

Balancing the answers therefore leaves the text gaps intact. On the 483 pairs with neither member in the original BPB sample, Q128 still leads Q512 by 0.1145 BPB and GPS leads GPSs by 0.0791. Merely enlarging the text sample would preserve the selection problem.

## Which earlier conclusions hold?

- **Shorter training.** Qwen-128 at 90M still beats 100M scratch by 1.01% on prose and Lua and 0.64% on broader loss excluding PrOntoQA. Qwen at 80M misses by 0.16% and 0.52%. These were separate schedules. Scratch at 90M beats 100M scratch on PrOntoQA (0.82795 versus 0.85957) while losing by 1.07% on prose and Lua. The 90M candidate warrants replication. Net cost savings remain open.
- **Random directions.** Spec narrowly beats Q128 on PrOntoQA (0.77386 versus 0.77618) while losing by 2.07% on prose and Lua. PrOntoQA explains 87.8% of Spec's gain over scratch. The reported 2.22% overall improvement becomes 0.34% on prose and Lua and 0.07% on broader loss excluding PrOntoQA. Spec recovers **58% of Q128's gain on overall BPB but only 14% on prose and Lua**.
- **Gemma alignment.** The aligned FFNs pass the original promotion test against embeddings alone. Removing PrOntoQA reverses that comparison on both measures. GPSs retains structure inside both FFNs, so its lead cannot show that arbitrary random weights work. Lua execution favors Q512 over Q128 (8 vs 1) and GPSs over GPS (14 vs 9), with few successes in 600 pairs. The second comparison's paired interval includes zero.

## Decision rule for the next experiment

For [Loop30 and Gemma48](../../plans/loop30_gemma48_100m.md), freeze the objective before training. For prose and code efficiency, use pooled prose/Lua BPB as primary and validation loss excluding PrOntoQA as a cross-check. Report legacy overall BPB, full weighted loss and PrOntoQA text BPB for continuity. Keep the prose and Lua regression checks. **Remove the automatic 1% PrOntoQA text veto for this objective.** It would independently reject Q512 against Q128 even after changing the primary score.

For reasoning, score both sides of each counterfactual pair, report per-answer accuracy and both-correct alongside both-wrong counts, and stratify by difficulty. Keep both sides together in resampling. Confirm finalists using new matched seeds and independent documents before promotion. The original general-language sample itself has only 13 prose and 17 Lua documents.

## Reproduction

[Machine-readable audit](../audits/kestrel25_prontoqa_v1.json) · [Checkpoint scorer](../../scripts/score_kestrel_prontoqa.py) · [Audit calculations](../../scripts/audit_kestrel_prontoqa.py)

Local FP32 scoring on separate documents reproduced the original packed H100 PrOntoQA scores within 0.00051 BPB. For speed the Gemma passes grouped tokens by expert on CPU. The standard CPU path in the script agreed within 0.000016 bits per scored section on 12 checked documents per Gemma arm. Direct generation from the prompt alone agreed with the label checks in all 32 model and prompt combinations tested.

Run from the repository root with access to the original Modal volumes and Hula tokenizer. The first command downloads missing archived files (about 1.3 GB), verifies the data and cohort hashes, and runs local CPU inference. Omit `--fetch` with a populated cache. Use `--rescore` to replace cached scores. The second command checks the 19 raw final validation losses and recomputes the audit. Neither command launches a training job.

```sh
.venv/bin/python -m scripts.score_kestrel_prontoqa --fetch
.venv/bin/python -m scripts.audit_kestrel_prontoqa
```
