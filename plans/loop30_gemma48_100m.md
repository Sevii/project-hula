# Can Gemma initialization help Loop30 and Gemma-48M at 100M tokens?

**Proposed experiment · 30 December 2026 · One Modal H100 · No runs launched**

Start with **four runs**. Train each architecture from scratch and from a Gemma initialization for the same 100M positions. The first question is how much each model improves over its own scratch run. If a model improves, add one embeddings-only run to find out whether transferring internal weights helped.

Loop30 compresses eight donor feed-forward networks (FFNs) into eight distinct blocks. Gemma-48M keeps the original width of one donor block and uses it four times. The comparison tests two practical ways to use the same donor. Architecture, capacity, attention and compute also differ, so a win cannot isolate the effect of width, recurrence or the fraction of weights transferred.

## Run order and budget

| Order | ID | Recipient | Initialization | Donor-derived weights | Positions |
|---|---|---|---|---:|---:|
| 1 | L-S | Loop30 | Fresh model | 0 | 100M |
| 2 | L-F | Loop30 | Projected embeddings and eight FFNs | 22,305,792 (75.95%) | 100M |
| 3 | G-S | Gemma-48M | Fresh model | 0 | 100M |
| 4 | G-F | Gemma-48M | Native embeddings and shared block | 45,690,368 (95.23%) | 100M |
| Conditional | L-E | Loop30 | L-F embeddings, L-S body | 3,431,424 (11.68%) | 100M |
| Conditional | G-E | Gemma-48M | G-F embeddings, G-S body | 10,294,272 (21.46%) | 100M |

Each run starts at step zero with a fresh optimizer and all trainable weights unfrozen. Cloning an initialization means copying its **step-zero** tensors. Never start from the end of another arm. Count tied and recurrent weights once. Existing Kestrel and Loop30 checkpoints used different architectures or training recipes and cannot substitute for these controls.

**Stage 1 costs 400,031,744 positions.** Stop after the two pairs and publish the comparison. Each qualifying architecture adds 100,007,936 positions in a separate follow-up, for at most 600,047,616. No extra widths, donors, shuffles or seed sweeps in the initial batch.

## Initialize both recipients from the same source

Pin [google/gemma-4-E2B base](https://huggingface.co/google/gemma-4-E2B/tree/433813a669639fd7eaa83155828e9000ed357d53) and the Hula 8,192-token vocabulary. Reproduce the [audited byte matches and ID hashes](../docs/audits/kestrel25_gemma_base_overlap_v1.json). Transfer the same 6,702 rows and leave the other 1,490 rows identical to the corresponding scratch model. Save the initial weights, source tensor hashes, row mask, changed tensor list and parameter counts. Keep donor inputs read-only.

### Loop30 — compress eight FFNs

Use [Loop30 Stage 1](../models/loop30/config.py) with **29,368,832 parameters**, a 512-wide residual stream, 1,536 FFN channels and one pass through all eight blocks. Disable the second pass. Keep the original attention, normalization and tied readout. Use 2,048-token sequences for this experiment.

1. Reproduce the [Gemma 512 projection](kestrel25_gemma_base_width.md). Fit one 1,536-to-512 PCA basis on the archived 5,365 fit rows. Reserve the other 1,337 for diagnostics. Match the projected embedding RMS to L-S on fit rows using double precision for the scale calculation.
2. Map Gemma text layers **0–1 → input 0–1**, **2–5 → core 0–3**, **6–7 → output 0–1**. This fixed mapping tests the first eight layers in order. The pinned header confirms all eight FFNs have 6,144 channels. Only FFNs transfer, including at layer 4 where donor attention differs.
3. Extend the [existing FFN projection](../scripts/stage_kestrel_ffn.py) to load layers 0–7 and set the retained width to **1,536**. Rank channels on fit rows, keep gate/up/down indices together, project through the same basis and fit the down-matrix correction for gated GELU to SwiGLU. Keep the existing ridge coefficient of 0.1. Match each installed matrix to its own seeded Loop30 RMS, including the smaller residual down projection.
4. Check finite values, selected-channel hashes and held-out output cosine before and after fitting versus a fixed coordinate shuffle. These are isolated FFN checks. They cannot establish that the eight blocks compose well. Verify exactly 24 FFN matrices plus the matched embedding rows changed. Leave attention and norm parameters untouched.

The eight BF16 FFNs total 432 MiB. Layers 0 and 1 are already cached locally. Fetch only the six missing FFNs (324 MiB) using verified header offsets when staging the experiment.

### Gemma-48M — copy one block at native width

Implement the [47,980,548-parameter concept](../docs/model_concepts/gemma48_concept.md). G-F copies the 6,702 raw 1,536-wide embedding rows, all 13 retained layer-0 parameter tensors and the fixed layer scalar 0.0185546875. Preserve the 6,144-channel gated GELU, local attention, Q/K/V normalization and donor attention scale. Omit the per-layer token input branch. Verify exact equality to the BF16 source before training.

Use the [initialization audit](../docs/audits/gemma48_initialization_probe_v1.json) for fresh G-S and G-E weights, including a block scalar of 1. All G arms use four passes, three learned repeat gates starting at 0.10, a fresh final RMSNorm and an output multiplier starting at 0.25 before the tanh cap of 30. The scale reduces initial input-copy saturation. Log copy probability, entropy, hidden RMS by pass, gate values and gradient norms. G-F versus G-E includes the copied scalar and norm gains in the treatment.

## Shared 100M protocol

| Setting | Freeze before the first scored run |
|---|---|
| Data | Seed 1729, [archived v3 manifest, domain pools and milestones](../docs/audits/kestrel25_gemma_base_width_v1.json), same Hula tokenizer, packed examples, target weights, EOS handling and data order. |
| Batch | 916 updates × 32,768 positions, then 1,068 × 65,536. **1,984 updates and 100,007,936 positions per run**. Adjust microbatch size through accumulation only. |
| Optimization | Proposed common BF16 autocast with FP32 master weights, AdamW, peak LR 0.0003, betas 0.9/0.95, epsilon 1e-8, global gradient clip 1.0. Apply 0.1 decay to hidden projection matrices only. Use one optimizer entry for the tied table. |
| Schedule | Warm up through 3M, hold through 80M, then use the [Hula decay schedule](../shared/optim.py) with `1-sqrt` and 1% minimum LR. Apply the archived easy-to-full data transition at 20M and cooldown mix at 80M. Fix depth throughout. |
| Scoring | Evaluate raw weights at all 15 archived milestones, including 0, 3M, 20M, 30M, 65M, 80M and 100M. Save restartable checkpoints at 30M, 80M and the end. The final raw checkpoint determines the outcome. |

Use the v3 data stream independently of Kestrel's depth schedule. Record data cursor and target-mask hashes at every milestone. All arms must see identical batches. Use one pass for Loop30 and four for Gemma-48M. Keep optimizer and schedule identical within each pair. If smoke tests require a change, record it before scored runs and reset the pair.

## Preflight and resources

- **CPU first.** Verify counts, hashes, untouched weights, tied parameters, masks and seed reproducibility. Check that Loop30's [causal attention](../models/loop30/model.py) also isolates packed documents. Add document masking for this experiment. For Gemma-48M test 511/512/513-token boundaries, prompt isolation, all four caches, gradients, first-pass reference agreement and cached versus full decoding.
- **Check the evaluator.** The [current BPB scorer](../shared/spectral_graft/cohorts.py) assumes Kestrel depth arguments and a plain linear head. Use each model's actual logits in both training and scoring. Test that the Gemma scale and cap survive. Compare packed and standalone document losses, and check exact restart on a saved update.
- **Profile on one H100.** Run a disposable warmup plus 50 timed updates at each batch size per architecture. Smoke-test both initializations, time one validation pass and sample Lua decoding. Reset the model, optimizer, RNG and data cursor afterward. Stop on nonfinite loss, missing gradients, divergent cursors or cache mismatches. Run each pair sequentially, preserve completed checkpoints and disable automatic retries.
- **Budget from measured rates.** Estimate training seconds per run as `30,015,488 / early_positions_per_second + 69,992,448 / late_positions_per_second`. For illustration, 200k positions/s for Loop30 and 100k for Gemma-48M would put the four training runs at **about 50 H100 minutes**. At half those rates, allow 100 minutes. Add measured compilation, evaluation, staging and checkpoint time plus 20% reserve. These rates are scenarios. The new model has no measured training throughput.

## Decide what worked

For each architecture calculate `100 × (1 − graft BPB / scratch BPB)`. Positive values favor the graft. Score the same **135 documents and 74,643 bytes** at every milestone. Report overall BPB, weighted validation loss, prose, Lua code, pooled prose and code, and PrOntoQA separately. At 100M also score the same 600 Lua execution pairs with matched greedy decoding. Estimate 95% intervals with 10,000 paired resamples within document domain or Lua family.

1. **Does the package help?** Compare L-F with L-S and G-F with G-S. Advance an architecture to its embeddings-only test if both aggregate scores improve, the paired BPB interval favors F, no domain's BPB rises by more than 1%, and the Lua interval is not wholly negative. Report inconclusive outcomes separately from regressions. A failed arm can be investigated later without expanding this batch.
2. **Do the internal weights help?** For each advancing architecture, compare F with E using the same criteria and show E versus S. If F only beats scratch, the added benefit of transferring internal weights remains unproven. If F and E tie, prefer the simpler initialization.
3. **Does recurrence help at inference?** Rescore the final G checkpoints at one and two passes alongside four. Record latency, BPB and per-pass gate values. These extra evaluations need no training runs.

Save one results note and a machine-readable audit with curves, paired intervals, checkpoint hashes, peak VRAM, throughput and H100 seconds by phase. Plot BPB versus positions and elapsed time. Report the best absolute model and the largest improvement over scratch separately.

**Interpretation.** One seed screens for a useful initialization. Equal 100M budgets measure quality at fixed data exposure. Replication and complete shorter schedules are needed before claiming that we can cut pretraining or its cost.
