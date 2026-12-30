# Kestrel-25M on one Modal H100 — Experiments B and C

**Completed.** All ten admitted runs finished. [Results](../docs/results/kestrel25_graft_bc.md) · [Measurements and hashes](../docs/audits/kestrel25_h100_bc_v1.json). Qwen at 90M cleared the screening criteria. At 80M it missed the target and two retention limits. The next confirmation budget is 90M.

The [two-seed confirmation and 300M runbook](kestrel_graft_300m.md) covers the direct replication, a 270M vs 300M test and full-length learning curves.

[Modal run](https://modal.com/apps/nicksledgian/main/ap-UW4FYphpyXGPLE7ePCRNE3) · Batch `3e28fb07f9cc42c387beced6a3c6a39e` on volume `hula-kestrel25-graft-bc` · 115 minutes from dispatch · one seed (1729)

## Comparisons

Use the [original H100 results](../docs/audits/kestrel25_h100_graft_starter_v1.json) and [pretraining criteria](external_spectral_initialization.md#test-shorter-finished-runs). The previous data and checkpoint volumes are mounted read-only. The new run re-scores the previous raw S100 checkpoint and checks against the recorded 1.1346034 BPB. All student optimizers start fresh.

| Stage | Arms | What decides the next step |
|---|---|---|
| B at 90M | S, Q, Qs | Advance to 80M if Q reaches S100 and clears the retention checks. |
| B at 80M | S, Q, Qs | A pass admits the 50M test. |
| C at 100M | RMS, Spec | Compare with the original S, Q and Qs on the same loader and depth sequence. This pair gets a time reservation even if B stops. |
| B at 50M | S, Q, Qs | A pass selects 20M for the next test. A miss selects 70M to narrow the interval. |
| C at 100M | Q64, Qs64 | Compare the aligned and shuffled 64-column projections against the 128-column controls. |
| B at 20M or 70M | S, Q, Qs | Start only if the entire trio is projected to fit. |

S is scratch, Q is the aligned Qwen3.5-4B table, and Qs uses the same projected rows with a length-matched permutation. Reuse the 6,850-token mask and original assignment for all budgets. For the two rank-64 arms, keep the 64 largest principal components, match the seeded scale on the fit tokens and overwrite the first 64 columns. The remaining columns keep their original initialization.

**C tests two explanations for the shuffle result.** RMS uses independent Gaussian values scaled to match the overall RMS of the projected Q rows. Spec uses those same random singular vectors with the singular values of the projected Q rows. Both keep the original support, 128-column width and random complement. Spec minus RMS measures the effect of the singular values with random directions. The difference between Q and Qs tests the token assignment. A lower BPB is better. A successful Spec arm would still require donor statistics.

## Guardrails

- Verify all model, tokenizer, manifest, source and control hashes. Recreate the original 74,643-byte BPB cohort. Reserve separate complete validation documents for confirmation. Check data cursors, training depth and row counts within each budget.
- Report raw BPB at 12 cycles, final EMA BPB, raw full weighted loss, per-domain BPB, training and wall seconds. Score 600 paired Lua examples on the original S100 checkpoint and the aligned Q candidates. Batch prompts of equal length, stop at the first EOS and bootstrap complete pairs by family.
- Stop reducing the budget if Q misses S100 or any retention flag fires. Flags are over 0.5% worse weighted loss, over 1% worse BPB in any of the three domains, or a paired Lua 95% interval entirely below zero. If shorter scratch passes too, the schedule alone suffices at this budget. A candidate for confirmation must beat the short scratch and shuffle, reach S100 and clear the flags while short scratch misses S100.
- The first arm pays for compilation. Compare equally warmed jobs and include initialization, data preparation and scoring when estimating real time savings. Keep percentages of positions saved separate from runtime reductions.

## Inspect this batch

```sh
.venv/bin/modal app logs ap-UW4FYphpyXGPLE7ePCRNE3 --tail 15 --timestamps
.venv/bin/modal volume get hula-kestrel25-graft-bc 3e28fb07f9cc42c387beced6a3c6a39e/status.json -
```

The status file contains metrics for completed arms, decisions by budget and any time-based skips. Under `1729/`, `init/manifest.json` records the recipes and hashes, `reference.json` records S100 and `controls100.json` preserves the original S, Q and Qs curves. Each budget and arm has its own directory with `curve.json`, `metrics.json`, checkpoints and telemetry. Each completed short trio writes `decision.json`.

## Reproduction

The [staging script](../scripts/stage_kestrel_bc.py) requires the original local Qwen projection, tokenizer and Lua validation data. It exports the training sources at commit `86eba67eae74be4b5e53a653eab65ac2a0662224` and overlays only the B/C changes listed in `stage.json`. It writes a new directory under `outputs/spectral_graft/kestrel_bc/`. The standalone launcher check is read-only.

```sh
bin="$PWD/.venv/bin"
stage=$("$bin/python" -B -m scripts.stage_kestrel_bc)
cd "$stage"
"$bin/python" -B -m scripts.modal_kestrel_bc
```

The following command starts another **billable** batch. Every launch uses a unique directory and rejects replay of an existing batch.

```sh
"$bin/modal" run --detach scripts/modal_kestrel_bc.py --minutes 115
```

The [launcher](../scripts/modal_kestrel_bc.py) also supports a separate confirmation session with `--confirm` followed by a selected budget in millions. It trains fresh S100 and Q100 plus the selected short trio on seeds 1730 and 1731 and checks the reserved documents. Lock a candidate first. The screening batch does not launch another session automatically.
