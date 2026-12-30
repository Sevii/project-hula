# How much of Kestrel-25M’s embedding table should come from Qwen?

**Completed on one Modal H100 in 27m 35s** · [Results](../docs/results/kestrel25_qwen_width.md) · [CPU check](https://modal.com/apps/nicksledgian/main/ap-xAc3gxvp20MxyL7LIMnLqn) · [Training batch](https://modal.com/apps/nicksledgian/main/ap-Dxry5vJe5ivZRaMUjBaF71)

Run 256 and 512 dimensions at 100M positions. The 256-column graft leaves half of each matched embedding randomly initialized. The 512-column graft replaces the entire matched embedding. The experiment asks whether adding more Qwen components continues to help when less of the student’s initial embedding remains.

## Five widths from two runs

The [starter](../docs/audits/kestrel25_h100_graft_starter_v1.json) and [B/C experiment](../docs/results/kestrel25_graft_bc.md) share seed 1729, the v3 training manifest, the Qwen input and the validation set. Use their completed scratch, 64 and 128 results as references.

| Columns per matched row | Share of row | Entries initialized from Qwen | Share of 25,210,552 parameters | Original BPB at 100M | Weighted loss |
|---:|---:|---:|---:|---:|---:|
| 0 | 0% | 0 | 0% | 1.13460 | 2.34069 |
| 64 | 12.5% | 438,400 | 1.74% | 1.10736 | 2.29752 |
| 128 | 25% | 876,800 | 3.48% | **1.09153** | 2.28439 |
| 256 | 50% | 1,753,600 | 6.96% | 1.11245 | 2.29380 |
| 512 | 100% | 3,507,200 | 13.91% | 1.11088 | **2.27924** |

The same 6,850 tokens participate at every nonzero width. Even at 512, the remaining 1,342 rows retain their seeded initialization. All weights are trainable from step zero.

## What the extra dimensions contain

A local CPU check used the [audited Qwen3.5-4B table and token IDs](../docs/audits/external_graft_screen_v1.json). Normalize each of the 2,560-dimensional donor rows to unit length, subtract the mean of the 5,480 fit rows and fit principal components on those rows. For each width, divide the squared length retained after projection by the original squared length, summed over the respective rows.

| Width | Variance captured on fit rows | Fraction of squared length retained on 1,370 held-out rows |
|---:|---:|---:|
| 64 | 16.7% | 13.8% |
| 128 | 23.8% | 17.9% |
| 256 | 35.3% | 24.4% |
| 512 | 53.0% | 35.9% |

This describes the geometry of the donor embeddings before rescaling. Only training can show whether preserving more of it helps Kestrel predict text.

## Keep the comparison fair

1. Rebuild the projection from the original donor table using the [width preparer](../scripts/stage_kestrel_width.py). Pin the row IDs, fit split, normalization and component order. Verify that the leading 128 and 64 components reproduce the archived initialization after the original per-width RMS scaling. Resolve any mismatch before combining results.
2. Support a width equal to the model dimension in [projection assembly](../scripts/kestrel_starter.py) and [patch installation](../shared/spectral_graft/pilot.py) for these embedding-only runs. Test that all other weights and unmatched rows are identical to scratch.
3. Run each arm from the same seeded student with fresh optimizer state and the original 1,984-update schedule (100,007,936 positions). Match the archived data cursors and depth at all 15 measurements. Compare final raw BPB at 12 cycles on the original 74,643 bytes. Use the same checkpoint scoring for every width.
4. Report BPB and weighted validation loss against 128. Show prose, Lua code and PrOntoQA separately, plus combined prose and code. The [50M study](../docs/results/kestrel50_qwen_300m.md) found that PrOntoQA drove most of the gain. Check the 600 Lua execution pairs on 128 and the two wider arms using saved checkpoints. Keep prediction and execution results separate.

## Decision

A wider graft earns a longer test if it improves both aggregate BPB and weighted loss over 128, with no domain more than 1% worse and no clearly negative paired Lua interval. If both qualify, prefer the lower BPB and keep the narrower option when results are indistinguishable. Otherwise keep 128 as the reference. A win at 256 followed by a loss at 512 would make an intermediate width interesting. A win at 512 would favor full replacement on matched rows.

This one-seed screen compares practical initialization recipes. Width changes both the donor information retained and the random initialization overwritten. It cannot identify which caused the effect or establish a percentage of pretraining saved.

Budget roughly 20–30 minutes on one H100 for the two runs and setup, based on the earlier 8-minute training arms. Full Lua rescoring or cold compilation can add time. The [launcher](../scripts/modal_kestrel_width.py) gives the H100 worker a 40-minute limit.

## Inspect the batch

The [worker](../scripts/kestrel_width.py) checks the seed-1729 scratch, Q64 and Q128 weight hashes and re-scores the original raw Q128 checkpoint from a read-only volume. The two new runs write separate directories under `100M/`. The final `comparison.json` contains document losses, the 15-point learning curves and the decision. Each uncertainty interval uses 10,000 paired resamples of whole documents within domain. Prefer 256 over 512 when both qualify and the direct BPB interval includes zero.

```sh
.venv/bin/modal app logs ap-Dxry5vJe5ivZRaMUjBaF71 --tail 12 --timestamps
.venv/bin/modal volume get hula-kestrel25-graft-width a6876e0c14d24904912931150199a635/status.json -
```

## Reproduce from the repository root

Use the archived starter bundle plus the verified donor cache containing the pinned Qwen tokenizer and BF16 embedding table. Set `QWEN_CACHE` to the parent of its `qwen/` directory. The CPU check must reproduce the original basis and initialized weight hashes. The last command launches another **billable** pair.

```sh
bin="$PWD/.venv/bin"
stage=$("$bin/python" -B -m scripts.stage_kestrel_width "$QWEN_CACHE")
cd "$stage"
"$bin/modal" run scripts/modal_kestrel_width.py --check-only
"$bin/modal" run --detach scripts/modal_kestrel_width.py
```
