# Versioning & Provenance Standard (`v1`)

Lightweight, git-native versioning for Project Hula models, checkpoints, tokenizers, and data generations. Implementation lives in [shared/provenance.py](../shared/provenance.py).

## Four Versioning Axes

Never conflate these four identifiers:

| Axis | Format | When to bump | Cryptographic anchor |
|---|---|---|---|
| **Tokenizer** | `tok_v1`, `tok_v2` | Any vocabulary, merge, pre-tokenizer, or special-ID change | `tokenizer.json` SHA-256 |
| **Data generation** | `<dataset>_v1`, `pretrain_v2`, `maze_rollouts_v3` | Any row change, filter/exclusion update, renderer change, or tokenizer re-pack | `<dir>/manifest.json` SHA-256 |
| **Checkpoint schema** | `ckpt_schema_version` (`1` = legacy, `2` = standardized) | Breaking changes to `.pt` payload keys or restore semantics | Embedded in every `.pt` checkpoint |
| **Model lineage** | `<arch>/<stage>_v{N}/<profile>/<run_id>` | Every new stage, curriculum arm, or training seed | `provenance.parent` + `provenance.lineage` in `.pt` |

## Checkpoint Provenance Contract

Every checkpoint saved through [save_checkpoint](../shared/optim.py) (and the Raptor successor save helpers) writes:
- `ckpt_schema_version: 2` (legacy checkpoints without this key are read as schema `v1`).
- `provenance`:
  - `arch`, `stage`, `recipe`, `run_id`, `created_utc`
  - `git_sha`, `git_dirty` (recorded when running inside a git checkout)
  - `queue_batch_id`, `queue_job_uid` (injected automatically by [shared/queue/runner.py](../shared/queue/runner.py))
  - `tokenizer_id`, `tokenizer_sha256`
  - `data_manifests` (dataset IDs and manifest SHA-256s)
  - `parent` (`path`, `sha256`, `arch`, `stage`, `step`, `tokens_seen`, `is_ema`, `tokenizer_sha256`)
  - `lineage` (ordered list of ancestor checkpoints inherited automatically across continuation, Path A, SFT, and RL)

### Schema Evolution Rules
1. Adding an optional config field whose default preserves prior behavior is **non-breaking** (`ckpt_schema_version` unchanged). [models/kestrel25/recovery.py](../models/kestrel25/recovery.py) allows missing keys on older checkpoints **only** when the resumed config keeps that field's legacy default.
2. Changing model math, weight shapes, or incompatible resume semantics must bump `arch` or `ckpt_schema_version`.
3. Every post-training script that loads a parent checkpoint must call `verify_parent_tokenizer()` so tokenizer mismatches fail before step 0.

## Data Generation Contract

New data builders write an immutable manifest via `build_data_manifest()` + `write_data_manifest()` (which refuses to overwrite an existing `manifest.json`):
- `manifest_schema_version: 1`
- `dataset_id`, `version`, `created_utc`, `git_sha`, `generator_sha256`, `seed`
- `tokenizer_id`, `tokenizer_sha256` (or `null` for untokenized text)
- `renderer_version` (when prompt formatting affects parsing or tokenization)
- `parent_datasets`, `excluded_rosters`
- `files`: `{relpath: {sha256, bytes, rows?}}`

`verify_data_manifest()` validates both `manifest_schema_version: 1` and all legacy Hula manifest formats (`files: {name: sha}`, pretraining `sha256: {path: sha}`, and `train_rollouts_sha256`).

## Queue Registry (`runs/registry.jsonl`)

When a `hula-q` job finishes cleanly (`rc == 0`) with a verified artifact, [shared/queue/runner.py](../shared/queue/runner.py) computes `artifact_sha256`, saves it in the job metadata sidecar, and appends an immutable record to `runs/registry.jsonl` under an exclusive file lock.

## CLI Usage

```sh
# Inspect a checkpoint's schema, tokenizer, and full ancestry tree
.venv/bin/python -m shared.provenance inspect runs/mantis_raptor/.../ckpt_final_ema.pt

# Diff two checkpoints (configs, tokenizer, git SHA, lineage)
.venv/bin/python -m shared.provenance diff ckpt_a.pt ckpt_b.pt

# Verify a data manifest (every file SHA-256 + optional tokenizer pin)
.venv/bin/python -m shared.provenance verify data/loop_fuel/choices_v1/manifest.json

# Audit all pinned local hashes in the curriculum catalog
.venv/bin/python -m shared.provenance audit-catalog plans/training_curriculum_v1.yaml
```
