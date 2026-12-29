# Experiment A — Can spectral initialization replace part of pretraining?

**Start with the [single-H100 screen](kestrel_graft_starter.md).** Allow 115 minutes for up to six Kestrel-25M pilots. Run scratch, Qwen and its shuffle first. Use the remaining time to separate Raptor's embeddings, front end and post-training effects.

**Full donor panel** · Nine matched Kestrel-25M pilots, seed 1729, 100M training positions each. Budget about three hours on `popos` including evaluation. The starter adds a post-trained Raptor arm and defers Nemotron, Inkling and their controls. Shorter runs and other recipients are separate follow-ups.

The decisive comparison is a **finished shorter run** against a finished scratch run. A useful result would be “90M positions with a graft matched 100M from scratch, and scratch at 90M fell short.” If scratch at 90M also matches, the shorter schedule deserves the credit.

| Question | Comparison | What we can conclude |
|---|---|---|
| How much pretraining can we skip? | Step zero, then complete 90M, 80M and optionally 50M schedules against scratch at 100M | Positions, GPU time and end-to-end time saved at matched quality |
| What makes a donor compatible? | Each real donor against its shuffled version, plus Raptor with and without a fitted front end | Whether token identity matters, and what fitting additional layers buys |
| Do some models receive grafts better? | Give the same external donors to fresh Kestrel-25M, Kestrel-50M and Raptor-50M models | How much each recipient improves over its own controls |

## What we know going in

In the [original Kestrel run](../docs/results/spectral_graft_results.md#experiment-2--kestrel-25m-spectral-initialization), Raptor embeddings plus the front end improved raw bits per byte (BPB, lower is better) by 11.1% at 20M positions. That lead disappeared at 65M. At 100M the graft scored **1.11001** against **1.11993** from scratch, a 0.89% advantage on one seed. The previous embeddings-only arm mixed three donors. It cannot tell us how much Raptor's front end contributed.

The [saved curves](../docs/audits/kestrel25_spectral_v1.json) show why the distinction matters. Take scratch's 80M score of 1.16300 and look for the first deep-phase check that stayed at or below it through 80M. Raptor reached it at 70.06M and scratch at 74.06M. That is a **5.4% earlier sustained match** on this grid. Neither run had completed cooldown at that point.

In our [external donor screen](../docs/results/external_graft_screen.md), all 12 donor–recipient combinations on trained checkpoints beat a shuffled edit. None improved aggregate next-token loss over the untouched checkpoint. For this experiment every recipient starts fresh and trains normally after initialization.

## 1. Freeze the nine arms

Construct one seeded Kestrel-25M and clone it before applying any changes. The three external donors enter **separately**. Keep the tied 8,192 × 512 token table and 25,210,552 parameters. Leave the whole model trainable.

| ID | Initial weights | Key comparison |
|---|---|---|
| S | Standard scratch initialization | Common reference |
| RE | Raptor's projected token table only | RE − S measures the internal embedding recipe |
| RF | Exactly RE's table plus fitted Prelude and shared Sync | RF − RE isolates the additional front-end fit |
| Q | Qwen3.5-4B embeddings | Q vs S and Qs |
| Qs | Qwen rows reassigned to other tokens | Qwen control |
| N | NVIDIA Nemotron 3 Nano 4B BF16 embeddings | N vs S and Ns |
| Ns | Nemotron rows reassigned to other tokens | Nemotron control |
| I | Thinking Machines Inkling-2-Mini embeddings | I vs S and Is |
| Is | Inkling rows reassigned to other tokens | Inkling control |

**Raptor.** Reproduce original arm C using the raw Raptor-50M checkpoint trained for 1B positions. Capture embeddings, Prelude and four Sync passes at 65,536 fit positions, with 8,192 independent check positions. Reduce to 128 principal components, retain 64 directions and match the initial root mean square (RMS) scale. Write all 8,192 rows in columns 0–63 for RE and RF. RF also fits the first 64 output rows of `wo` and `w_down` in Prelude and Sync with ridge multiplier 0.01. Reuse the same table artifact and assert identical hashes for RE and RF.

**External donors.** Read only the pinned BF16 input tables and tokenizers from the [weight audit](../docs/audits/external_graft_screen_v1.json). Reuse the exact byte-piece map, 13 excluded near-zero rows, 5,480 fit pieces and 1,370 check pieces. Normalize individual rows to unit length. Learn centering, scale and 128 principal components using only the fit pieces. Project all 6,850 usable shared pieces, apply one scalar to match scratch RMS over the fit rows, and write columns 0–127. Keep all other entries, including special tokens, at their seeded values. Do not regress onto a trained Hula table. That would introduce another trained donor.

**Shuffles.** Permute the finished projected rows within byte-length groups, pooling lengths of eight or more. Use a permutation with no fixed points, shared across donors within a seed, generated independently of the trainer. Keep the mask, rank, scales and collection of row vectors unchanged. Compare each real arm to both its shuffle and S. A poor shuffle can make an ineffective graft look good.

**Interpretation.** RE and RF preserve the historical 64-column recipe. The external arms use 128 columns on fewer rows. Compare them as practical recipes. Before attributing a difference to donor family or size, rerun Raptor and the leading external donor with the same embedding-only PCA, 6,850-row mask, rank, scaling and corresponding shuffles. RE alone has no Raptor shuffle in the nine arms.

## 2. Measure the training we can replace

### Run the 100M screen

Use the [Kestrel v3 pilot](../queues/kestrel25_pilot_100m_v3.yaml) and [previous spectral runner](../scripts/run_kestrel_graft.py). Pin the tokenizer, v3 shard manifest, source snapshot, CUDA stack and scorer hashes. Use the ordered depth schedule, Muon, BF16, custom kernels, 2,048-token sequences and microbatch four. Pair the data order, random complement, depth sequence, learning rates, optimizer and evaluation schedule across arms. Isolate fitting RNG. Use fresh optimizer and exponential moving average (EMA) state.

| Measurement | Purpose |
|---|---|
| Step zero, before any optimizer step | Compare to scratch at zero and trained scratch at 100M. Test whether an untrained graft matches finished scratch on BPB and retention. |
| 3M, 20M, 30M, 65M and every 2M from 66M to 80M | Track early benefits and losses at the depth change. Include updates 1,556 and 1,679 for the historical 72M and 80M comparison. |
| 85M, 90M, 95M and final update 1,984 | Track cooldown. The primary screen score is raw BPB at 100,007,936 positions. Report final EMA separately. |

Use [fixed-depth BPB](../shared/spectral_graft/cohorts.py) at 12 cycles on the original 74,643 scored bytes of prose, StarCoder Lua and PrOntoQA. Compute total next-token negative log likelihood divided by scored UTF-8 bytes and by ln(2). Report each domain, full weighted validation loss and complete-pair accuracy on the same 600 Lua pairs. Low Lua counts limit sensitivity. Reserve a second disjoint set of complete validation documents for final confirmation. Freeze both sets before fitting. Exclude calibration, student training and duplicate documents from scoring. Record known donor data overlap and mark unavailable external training histories as unknown.

For the learning curves, record the earliest measured point that stays at or below scratch's 80M BPB through 80M, requiring at least two observations within the deep phase. Apply the same rule to scratch. Mark a missing crossing explicitly. Keep this diagnostic separate from the final budget test.

### Test shorter finished runs

1. **Select on 1729.** Advance at most one external arm and one Raptor arm. Require lower 100M raw BPB than S and, for external donors, lower than the matching shuffle. Choose the lowest eligible BPB within each group. Report all nine arms even if none qualify. A null screen leaves shorter budgets unproven.
2. **Try 90M first.** Retrain each finalist, scratch and the matching external shuffle from step zero with the full schedule scaled to 90M. Include RE whenever testing RF. Scale warmup, batch ramp, domain transitions, growth and cooldown together using [the pilot scaler](../models/kestrel25/config.py). Pair loaders and schedules within each budget. An intermediate checkpoint from the 100M schedule has only partially cooled down.
3. **Find the smallest passing budget.** On the screening seed, try 80M only if 90M passes, then 50M only if 80M passes. Apply the quality and retention rules below on 1729 using the original cohort. Stop when the graft misses full-budget quality or fails a retention guardrail. If shortened scratch also matches, try the next smaller budget to see where they separate. Log actual positions after batch rounding. Lock one budget per finalist before confirmation.
4. **Confirm on 1730 and 1731.** Repeat the chosen shortened arms and controls, plus a fresh 100M S and 100M finalist for each seed. Use the same seed for each comparison. Report screening and confirmation results separately. Score the reserved documents only after locking the choices. If the effect reverses across seeds, report it as unresolved.

**Proposed pass rule to lock before launch.** On each confirmation seed, the shortened graft must equal or beat 100M S on raw BPB on both cohorts. It must beat same-budget S and its external shuffle where applicable. Only count replacement attributable to the graft when shortened S falls short of 100M S. If it also matches, credit the schedule for that budget reduction. Attribute the front-end benefit only when RF beats equal-budget RE. Flag a trade-off if full weighted validation loss rises by more than 0.5%, any domain BPB rises by more than 1%, or the paired 95% Lua interval is entirely below zero against 100M S. Use 10,000 paired Lua resamples within family. These are proposed guardrails. Report individual seed deltas and paired document or family-stratified pair intervals, keeping seed variation separate.

| Nominal Kestrel budget | Updates | Actual positions from the current schedule | Reduction vs 100M |
|---|---:|---:|---:|
| 100M | 1,984 | 100,007,936 | — |
| 90M | 1,786 | 90,046,464 | 9.96% |
| 80M | 1,588 | 80,052,224 | 19.95% |
| 50M | 992 | 50,003,968 | 50.00% |

The completed 80M recipe has 32,768 more positions than the 80M milestone of a 100M run because the ramp rounds differently. Derive milestones from the active configuration and verify them against the loader log.

Report **positions saved** as `1 − actual short positions / actual 100M scratch positions`. Report **time saved** using the same ratio for elapsed seconds, charging the graft for donor preparation, projection, fitting, training and equivalent evaluation. Show cold and cached costs, training-only GPU hours, peak memory and wall time separately. Treat donor pretraining as an existing investment. Claim a practical saving only with positive net time saved and no retention flag. If 90M fails, report no demonstrated saving at that budget. A win at 100M warrants a longer replication before extrapolating to 1B.

## 3. Test what compatibility predicts

| Donor | Input width | Shared Hula pieces | Held-out retrieval | Matched Lua byte ends |
|---|---:|---:|---:|---:|
| Qwen | 2,560 | 7,811 | 70.9% | 94.48% |
| Nemotron | 3,136 | 7,614 | 83.4% | 92.47% |
| Inkling | 2,304 | 7,044 | 83.5% | 95.21% |

These are [prior measurements](../docs/results/external_graft_screen.md) averaged across recipients where applicable. Token retrieval measures whether a projected donor vector identifies the correct trained Hula row. Its value as a predictor of training gains is still open.

- **Can the transfer be made?** We need accessible weights, unambiguous byte-piece mapping and enough independent directions for the chosen rank. Donor width, layer count and model size can differ. Never equate numeric token IDs. Preserve unmatched rows and the recipient's tied head.
- **Does the correspondence help?** Log donor-specific coverage and coverage after masking by domain. The shared mask holds transferred positions constant. Compare prior retrieval and cosine scores with early and final BPB gains over scratch and shuffle. Check whether Nemotron and Inkling's retrieval lead or Qwen's smaller frozen-edit penalty predicts training benefit. Three donors give a descriptive comparison with limited power to generalize.
- **Can deeper computation transfer?** External arms test embeddings only. A future front-end fit needs matched causal positions on training documents, aligned feature spaces and a mapping between donor stages and recipient passes. Compare that fit to the same donor's embeddings alone. This experiment cannot establish transfer of Inkling's repeated computation.

### Follow-up note — Gemma 4 E2B base versus instruction-tuned

**Preferred external pair for the donor-stage comparison.** Use [`google/gemma-4-E2B`](https://huggingface.co/google/gemma-4-E2B) as the pretrained donor and [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it) as the instruction-tuned donor. [Google's continued-pretraining guide](https://gemma.ai/tuning/continued-pretraining/) identifies the base checkpoint. This follow-up is outside the [single-H100 starter](kestrel_graft_starter.md).

| Release | Repository files | Published weight file |
|---|---|---|
| Base | [Base tree](https://huggingface.co/google/gemma-4-E2B/tree/main) | [model.safetensors](https://huggingface.co/google/gemma-4-E2B/resolve/main/model.safetensors) · about 10.2 GB |
| IT | [IT tree](https://huggingface.co/google/gemma-4-E2B-it/tree/main) | [model.safetensors](https://huggingface.co/google/gemma-4-E2B-it/resolve/main/model.safetensors) · about 10.2 GB |

Pin the revisions, configurations, tokenizers and tensor hashes before fitting. The repositories record different tokenizer repairs. Verify ordinary pieces by decoded bytes and compare only the shared Hula rows. Inspect the text embedding layout and keep any per-layer embeddings separate from the primary input-table test. For full activation capture, stage the corresponding processor and model files for each release.

Compare scratch, base, IT and a separate shuffle for each donor on fresh Kestrel-25M students. Hold mask, rank, scaling, random complement, examples, schedule and evaluation fixed. The primary contrast is IT minus base in raw BPB after 100M positions. Report time to equal quality and downstream performance after the identical student tuning budget separately. Repeat across seeds before attributing a difference to donor stage.

## 4. Test which recipients benefit

Run a separate crossed comparison even if Kestrel-25M shows no gain. Selecting donors only from Kestrel winners would hide donor–recipient interactions.

| Fresh recipient | Arms | Purpose |
|---|---|---|
| Kestrel-25M | Reuse S, Q, Qs, N, Ns, I, Is | Smaller reference |
| [Kestrel-50M](../queues/kestrel50_pilot_100m.yaml) | Same seven | Within-family comparison |
| [Raptor-50M](../queues/mantis_raptor_pretrain_v2_pilot_100m.yaml) | Same seven | Similar parameter count, different routing architecture |

Screen both additional recipients on seed 1729 at 100M positions. Use identical external projections, masks and permutations per seed. Scale to each recipient's seeded RMS. Pair the two 50M models on the progressive v2 recipe, token stream, training budget and fixed 12-cycle evaluation. Compare the 25M and 50M Kestrels as whole training recipes because both size and schedule change. Exclude Raptor as a donor in this panel to avoid self-transfer.

For each cell show `100 × (scratch BPB − graft BPB) / scratch BPB` and the analogous gain over its shuffle. Positive values indicate improvement. Compare the same donor's gains between recipients. A model with the best absolute loss can still have the smallest graft benefit. Require positive gains over both controls and a larger relative scratch gain on at least two of three donors on both confirmation seeds before calling a recipient more receptive. Otherwise report pair-specific results. Repeat all seven arms per compared recipient on those seeds for any ranking claim.

## 5. Implementation and resource plan

- [ ] Add a versioned runner in `scripts/` and queue in `queues/`. Write outputs to `runs/spectral_graft/v2/external/<recipient>/<seed>/<budget>/<arm>/`. Keep the [v1 queue](../queues/kestrel25_spectral_v1.yaml) and results reproducible. Generalize [patch validation](../shared/spectral_graft/pilot.py), [cohort measurements](../shared/spectral_graft/cohorts.py) and [comparisons](../shared/spectral_graft/comparison.py) beyond A–D, fixed step counts and the B reference.
- [ ] Prepare the three pinned tables with the [range downloader](../scripts/fetch_graft_embeddings.py) and [screen mapping](../scripts/probe_external_grafts.py). Check hashes, distinct data splits, fit-only statistics, row masks, special tokens, matched shuffles and unchanged tensors. Validate RE and RF table equality, finite step-zero loss and gradients, routing and a resume without double application.
- [ ] Verify loader and schedule hashes at each paired checkpoint. Reconcile S and RF with the historical A and C runs. Record any drift. Add a separate 50M initialization hook and scorer for the `cycles` interface before the recipient panel.
- [ ] Save one manifest per run, raw and EMA scores, paired learning curves, setup timings, a budget comparison and a donor-by-recipient results table. Preserve per-document and per-pair records for uncertainty estimates.

| Work on one RTX 5070 Ti | Estimated cost |
|---|---:|
| Nine Kestrel-25M arms, one seed | 2.70 GPU-hours plus preparation and scoring |
| Each additional 100M Kestrel-25M arm | About 18 minutes |
| First 90M test with S, RE, RF, one external donor and its shuffle | About 1.35 GPU-hours plus overhead |
| Two additional 50M recipients, seven arms each, one seed | About 11 h 40 min using the existing 45- and 55-minute queue estimates |

The [previous run](../docs/results/spectral_graft_results.md#reproduction-and-cost) peaked at 6.63 GiB per Kestrel-25M pilot. External input tables total 3.02 GB on disk and can be prepared on CPU. No full external model needs to fit in VRAM. Check free space for all retained checkpoints before queuing. Budget confirmations and larger recipients separately from the first nine runs.
