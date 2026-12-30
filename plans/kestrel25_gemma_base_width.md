# Gemma 4 E2B base into Kestrel-25M

**Proposal only. Two runs, one question.** Does a partial embedding graft outperform full replacement when the donor is a pretrained base model? Use [google/gemma-4-E2B](https://huggingface.co/google/gemma-4-E2B), identified as a pretrained base checkpoint in [Google's continued-pretraining guide](https://gemma.ai/tuning/continued-pretraining/). Leave the instruction-tuned variant out of this screen.

| Run | Columns overwritten on matched rows | New training | Role |
|---|---:|---:|---|
| Scratch | 0 | None | Reuse [seed 1729](../docs/audits/kestrel25_h100_graft_starter_v1.json), 1.13460 BPB |
| Gemma 128 | 128 of 512 | 100M | Partial projection, 384 seeded columns remain |
| Gemma 512 | 512 of 512 | 100M | Full replacement on the same rows |

The [Qwen results](../docs/results/kestrel25_qwen_width.md) make these the most informative widths. At 512, prose and code BPB fell 0.88% versus 128, but PrOntoQA BPB rose 13.57% and overall BPB rose 1.77%. At 256, neither overall BPB nor weighted loss improved on 128. Skip the midpoint and test whether the same tradeoff appears with Gemma. No Gemma training has been launched.

## Compatibility checked on CPU

The [tokenizer audit](../docs/audits/kestrel25_gemma_base_overlap_v1.json) used the [pinned Gemma revision](https://huggingface.co/google/gemma-4-E2B/tree/433813a669639fd7eaa83155828e9000ed357d53). Of the 6,850 Qwen experiment rows, 6,702 (97.84%) decode to identical bytes and encode as one ordinary Gemma token. A further 133 require byte fallback and 15 have no single matching row.

Use those 6,702 direct matches for both arms. Decode Hula's byte-level alphabet, map Gemma's leading-space marker to a space and verify round trips. Keep the archived order and split, leaving 5,365 fit rows and 1,337 projection-check rows. Preserve the seeded values on every unmatched row. Check both ID hashes against the audit before projection. Check for nonfinite or near-zero vectors when the weights are available and document any mask change before training.

The checkpoint header identifies the text input table as `model.language_model.embed_tokens.weight` with 262,144 rows and 1,536 columns of BF16 values. A byte-range read of this tensor is 768 MiB. Check the revision, header digest, response range and length, then record the tensor digest. Only the tokenizer and header have been checked so far. Exclude the separate per-layer embeddings and multimodal towers.

## Paired test

1. Fit PCA once on the normalized fit rows. Use the leading 128 or 512 components and match RMS to the corresponding seeded Kestrel columns at each width. Save both patches and verify all untouched weights.
2. Reuse the [Qwen width protocol](kestrel25_graft_width.md) with seed 1729, the same 1,984 updates, fresh optimizers, identical data and depth traces, and fixed 12-cycle scoring. Run sequentially on one H100. Allow roughly 25–35 minutes including setup and Lua scoring.
3. Compare raw final BPB and weighted validation loss. Report paired 95% document intervals, each domain, prose and code combined, and 600 paired Lua examples. Favor 512 only if it beats both 128 and scratch on both primary measures, the paired BPB interval versus 128 favors 512, no domain regresses over 1% and no Lua interval is wholly negative against either control. Otherwise keep 128 only if it clears the equivalent checks versus scratch. Report inconclusive differences as such.

The two runs compare widths **within Gemma**. Existing Qwen scores provide context because their token mask differs by 148 rows. A causal donor comparison would require a matched-mask Qwen arm. A post-training comparison would require base and IT variants of the same Gemma model at fixed width. Neither follow-up is scheduled.
