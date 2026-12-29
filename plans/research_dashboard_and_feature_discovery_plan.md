# Hula research dashboard and feature discovery

**Status** — The [implementation guide and pilot results](../docs/guides/research.md) cover the working release. This document preserves the original design and experiment targets for items 3 and 4. Items 5 and 6 are open.

**First deliverable** — Open a trained Mantis-Hive checkpoint in the dashboard, search for a Python prompt, select a token, rank the neurons responding to it, and inspect where else the same neuron activates. A colleague can reopen the exact view from a link without loading the model.

**Second deliverable** — Use the same token positions to inspect sparse autoencoder (SAE) features, compare two features and check a proposed explanation against examples the author has not seen.

## What we can reuse

- [X-Ray](../shared/dashboard/static/xray.html) already compares reports and embeds their standalone views. Keep it working. Add a sibling Research view at `/research` with links from Runs and X-Ray. Reuse the [HTTP server](../shared/dashboard/server.py), local static assets and SSH tunnel.
- The [inspection runner](../shared/inspection/runner.py) produces `inspect/<step>/<tier>/report.json`. [Dead-unit analysis](../shared/inspection/dead_units.py) summarizes MLP blocks and Taylor scores. Those summaries cannot reconstruct signed per-token activations. Leave old reports intact and offer a separate, opt-in capture job.
- The [inspection adapter](../shared/inspection/adapter.py) traces Loop30 and ProbeLoop-50M. The [checkpoint loader](../models/__init__.py) supports more architectures. Give each architecture a list of verified capture points so the UI only offers supported views.

### Feasibility check on local weights

I checked `runs/mantis_hive/mantis_hive_continue_1b_h100_v1/ckpt_final_ema.pt` against the run's SHA256SUMS. The hash of `data/lua_sft/tokenizer.json` matches the run configuration. On CPU, the first [diagnostic prompt](../shared/inspection/probes.py) produced 39 tokens at nine cycles. Both tensors below were finite. The final hidden states were bitwise identical with and without the two read-only hooks on that prompt.

| Input to module in [Mantis-Hive's inherited forward pass](../models/mantis_turbo/model.py) | Shape observed | Meaning |
| --- | --- | --- |
| `base.coda.w_down` | 1 × 39 × 1,792 | Signed SwiGLU channels before down-projection. Each channel is a neuron in the first explorer. |
| `base.final_norm` | 1 × 39 × 512 | Residual after the Coda addition, before final normalization. First SAE training site. |

This check establishes where to collect values. It does not establish feature quality or throughput. Coda runs once after the cycles. To study cycle effects here, compare separate captures with different evaluation depths. Never label Coda as a per-cycle measurement.

## 3. Interactive research dashboard

### Design around one investigation

Keep the checkpoint, capture, domain and sample count visible above every chart. Start with a searchable table on the left, a token heatmap in the middle and a detail pane on the right. On narrow screens open the detail pane below the selection. Make the same selection possible by keyboard and show numeric values outside the color scale.

| View | Research action | Expected result |
| --- | --- | --- |
| Model explorer | Filter by architecture, run, step, EMA, depth and available captures. | See model dimensions, covered sites, corpus, capture date and links to the run and any X-Ray report. Explain missing captures. |
| Neuron explorer | Pick a site and rank channels by signed value at the selected token, peak magnitude, mean absolute value or standard deviation. Pin a channel by ID. | See its position in the block, positive and negative examples with context, and the selected prompt with highlighted tokens. |
| Heatmaps | Brush a token range, then click a cell in a token × neuron grid. Switch to token × pass/round for a shared unit when available. | All panes select the same sample, token and unit. Use a zero-centered diverging scale for signed values, a sequential scale for nonnegative features and a distinct missing state. Show unclipped values on focus. |
| Activation distributions | Compare the selected domain with the full capture using shared bin edges. Select a bin. | Show counts, mean, standard deviation, quantiles, zero mass and matching contexts. Keep the full distribution visible during a drill-down. |
| Search and filters | Search prompt text, token ID, unit ID or feature label. Combine domain, block, pass, branch, activation range and split. | Display active filters, matching count and reset. Preserve the selection in the URL. Export the filtered table and chart with capture ID and scale. |

**Scope of a filter.** Text search selects samples. A token filter selects positions within them. The unit table and plots use those positions. A selected unit's histogram brush narrows its examples only, avoiding a histogram that changes its own denominator. Show the actual token count, including zero activations. Never interpret a missing tensor as a zero.

### Capture once, inspect many times

1. Add `shared/inspection/research/` with `sites.py`, `capture.py` and `artifacts.py`. Run trusted checkpoints in evaluation and inference mode with the torch backend. Attach scoped hooks, detach values immediately and remove hooks even on failure. Assert expected shape and invocation count. Start with the two Hive sites above and the 12 frozen prompts, encoding prompt text alone. Label this sample **diagnostic**.
2. Extend to Hive Prelude and Sync, then Loop30 and ProbeLoop-50M using the [tiny model fixtures](../tests/test_inspection.py). Record physical block and logical invocation separately. Loop30 reuses weights between passes. [ProbeLoop](../models/probeloop50/model.py) packs positive and negative probes along the batch axis. Split them before assigning token IDs and retain the branch. Ordinary recurrence has no paired branch. Defer routed experts until their routing masks are represented.
3. Add a seeded sample of up to 8,192 valid tokens from held-out documents for exploration. Record source, split and inclusion policy. Exclude padding and distinguish special tokens. Compute every displayed statistic from that sample and label it accordingly. Keep full-corpus training data outside the browser API.

Proposed first command after implementation

```bash
uv run python -m shared.inspection.research.capture \
  --ckpt runs/mantis_hive/mantis_hive_continue_1b_h100_v1/ckpt_final_ema.pt \
  --tokenizer data/lua_sft/tokenizer.json --device cpu --cycles 9 \
  --sites coda.mlp_hidden,coda.resid_post --probes diagnostic
```

Write each immutable capture under `<run>/research/<step>/<capture_id>/`. Derive its ID from the model, inputs, execution settings, site definitions and capture version. Write to a temporary directory, validate checksums and publish by atomic rename. Index completed manifests only.

| Artifact | Contents |
| --- | --- |
| `manifest.json` | Schema, code revision, checkpoint and tokenizer hashes, architecture, EMA, step, depth, dtype, seed, corpus fingerprint, masking, sites, shapes, checksums and optional X-Ray report ID. |
| `tokens.parquet` | Stable sample ID, document/window, domain, split, token position, token ID, display text and offsets. Preserve whitespace and multi-token characters. |
| `sites/<site_id>/values.npy` | Numeric matrix of valid positions × channels in token-table order for one invocation and branch. Memory-map read-only with pickle disabled. Store FP32 for the first release. |
| `units.parquet` | Per-site channel summaries for fast default rankings. Recompute filtered results in chunks from the selected rows. |

At 8,192 positions the two Hive matrices need **72 MiB** combined in FP32. Estimate bytes before capture and require explicit site selection for larger jobs. Keep a separate disk budget for training shards. The browser only receives selected tiles, summaries and examples.

### Serving and acceptance

Add `shared/dashboard/research_api.py` and local `static/research.{html,js,css}`. Use Canvas for the grid and SVG for the histogram. Keep Node, CDNs and model runtimes out of the Research page's serving requirements.

- Under `/api/research`, provide a catalog, capture metadata, paginated units, a heatmap tile, a distribution and examples. Resolve opaque IDs through a catalog rooted under the runs directory. Reject traversal, invalid indices and oversized requests. Render corpus and label text as text. Offer a text-free capture mode for restricted datasets.
- Start with 128 tokens × 64 units per tile and 50 results per page. Cancel stale requests. Cache by capture ID and normalized filters. Target a warm p95 under 300 ms for a tile and under one second for filtered rankings on the 8,192-token sample. Measure locally and over the tunnel separately.
- **Release test** — With the model process stopped, find `code_py`, select a token, pin a neuron, inspect a negative or positive tail, filter by domain and reload a copied link. Verify cell values, histogram totals and example order against direct tensor calculations. Check empty filters, all-zero channels, unavailable sites, old reports, missing files and a corrupt capture. Existing X-Ray, Runs and Queue tests must still pass.

## 4. Feature discovery

### Integrate SAELens behind a small adapter

Keep `shared/inspection/sae/` optional. First resolve and pin a tested `sae-lens` version against Hula's Python 3.12, PyTorch and tokenizer constraints. If the dependencies conflict, use a separately locked worker environment reading the same artifacts. The dashboard and capture command must still run without SAELens.

| Operation | Proposed behavior |
| --- | --- |
| Import pretrained weights | Support a local directory through `SAE.load_from_disk` and a named release plus SAE ID through `SAE.from_pretrained`. Record the resolved revision and weight checksum. Test offline reload. See the [SAELens loading guide](https://decoderesearch.github.io/SAELens/v6.53.0/). |
| Validate compatibility | Check base model and revision, tokenizer, hook semantics, execution depth, branch, input width and normalization. Require a provenance record for local weights. If details are unknown or incompatible, allow metadata inspection and block encoding with the exact reason. Equal width alone is insufficient. |
| Train on Hula | Feed batches of valid activation rows shaped `[batch, d_in]` to `SAETrainer` via a custom iterator using the [SAELens extension guide](https://decoderesearch.github.io/SAELens/v6.51.4/extending_saelens/). Reuse Hula's forward pass. Verify the selected release's save, reload and normalization behavior in a small integration test. |
| Index features | Run the accepted SAE on the exploration capture. Save sparse position/feature/value triples, feature summaries, decoder directions and provenance separately under `<run>/features/<capture_id>/<sae_id>/`. Identify each feature by SAE weight hash and feature index. Account for implicit zeros in every distribution. |

Use a published SAE with its declared source model for the external loading smoke test. For Hive, start with a locally trained dictionary and reload it as a pretrained artifact in a clean process. No compatible public Hive dictionary is assumed.

### First training experiment

1. Freeze the verified Hive EMA checkpoint and nine-cycle configuration. Use `coda.resid_post` only. Check that actual training shards and their tokenizer match before scheduling. Split by source document before windowing, with disjoint training, validation, explanation discovery and final test sets. Keep diagnostic probes out of fitting.
2. Pilot a [TopK SAE](https://decoderesearch.github.io/SAELens/v6.56.8/training_saes/) with input width 512, 4,096 features, `k=32`, seed 17, 1,024 rows per optimizer step and 1,024 steps. These are starting values for a pipeline check. Measure throughput, memory and loss before increasing the token budget. Shuffle with a bounded buffer, fit any scaling on training data only and apply it exactly once.
3. Run capture, training, evaluation and indexing as dependent [hula-q jobs](../docs/guides/queue.md) on the existing lanes. For this pilot, caching 1,048,576 × 512 FP32 training values takes 2 GiB before metadata. Use sharded files with split and token provenance, then unload the base model during SAE training. Checkpoint weights, optimizer, RNG, data cursor and shuffle state. Require resume and clean-reload tests. Keep model weights frozen and remote logging off by default.
4. On validation, report reconstruction MSE, variance explained against the training-mean predictor, active features per token, fraction never active and next-token loss change after replacing the residual with its reconstruction. Compare original, reconstructed and mean-replaced residuals on identical tokens. Include sample counts and a PASS/FAIL table. Require finite metrics, improvement over the mean baseline on MSE and language-model loss, and matching reloaded outputs before promoting a pilot. A failed pilot remains visible with its failure reason.
5. Once the pipeline passes, compare `k=16` and `k=32` at the same token budget. Choose on validation using reconstruction loss and sparsity, then report once on untouched test documents. Treat short-run inactivity as sample-specific.

### Explain and compare

**Feature detail** shows a proposed label, firing rate, magnitude distribution, highlighted contexts, diverse top examples, medium activations, matched inactive examples and counterexamples. Start with a local annotation file imported by CLI. Store author, explanation version, evidence IDs and review status. Make labels searchable. A reviewer predicts firing on blinded held-out contexts using a threshold fixed on discovery data. Show precision, recall, support and the sampling baseline. With insufficient support, show “unverified.” Activation patterns alone do not establish a causal role.

**Compare** pins two features on a common set of token positions. Show aligned heatmaps, shared and unique top examples, firing overlap and activation correlation including zeros. Return “undefined” for constant vectors. Compare decoder cosine only in the same residual coordinate system with compatible scaling. Across dictionaries, match candidates by evidence on shared inputs and display both IDs. Never pair by index alone. If alignment fails, show separate profiles and explain which comparison is unavailable.

**Release test** — Load a pretrained SAE, reject a same-width wrong-model fixture, resume a tiny training job and reload its output. Reproduce encoded values on fixed inputs. Check sparse statistics against dense calculations, including a never-active feature. Open two features in the browser, review an explanation against unseen examples and reproduce the comparison from its URL.

## Build order and decision points

| Order | Reviewable change | Exit condition |
| --- | --- | --- |
| 3A | Hive capture, versioned fixtures and numeric tests | The diagnostic command writes a reproducible bundle. A direct forward pass agrees with saved cells. |
| 3B | Catalog, neuron table, heatmap, histogram, filters and links | Complete the offline investigation end to end. Ship this usable dashboard independently. |
| 3C | Held-out sampling, repeated-block adapters and performance tests | Confirm pass and branch identity, filter correctness and measured latency. |
| 4A | Optional SAELens worker, import and compatibility tests | Load a matching fixture offline and explain every rejected mismatch. Can start after 3A. |
| 4B | Training, resume, held-out evaluation and sparse indexing | A reloaded Hive SAE passes the pilot gates or produces a documented failure for tuning. |
| 4C | Feature detail, explanation review and comparisons | Complete the feature release test on a passing dictionary. |

**Start with 3A and 3B.** They answer a useful research question on weights already available locally. The first new resource needed for the training pilot is a verified, split corpus. The diagnostic prompts suffice for the dashboard demo.
