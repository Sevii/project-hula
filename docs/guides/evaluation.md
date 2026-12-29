# Running Quick and Mid

For GSM8K, BBH, executable Lua and the 96 easier diagnostics, use the separate [math and Lua evaluation](math_lua.md).

For sequential decisions with feedback after each move, run [Tiny MazeEval](maze_eval.md).

Use a completed native Hula checkpoint in its own evaluation process. Evaluation never starts automatically from training. A CUDA run occupies the GPU, so wait for the training run to finish or use a separate machine.

The two suites share a frozen manifest. **Quick** uses 438 base items and **Mid** uses 4,464, including the Quick subset. Two-pass models add 80 and 3,000 pointer replays respectively. Each bAbI item includes a question without its story, and each edited graph includes three generations. See the [sampling plan](../../EVALUATION_PLAN.md) for the breakdown.

## 1. Export public data once

The Mac workspace already has the export in `data/eval/sources/`. These ignored files stay outside Git. To rebuild from the pinned checkouts, run the following from the Hula root with access to the public datasets. This uses a separate uv environment.

```bash
uv run --no-project --python 3.12 --with ../llms/reasoning-gym --with 'datasets==5.2.0' --with pyyaml \
  python scripts/prepare_eval_sources.py --harness ../llms/lm-evaluation-harness --out data/eval/sources
```

The exporter uses the English 1k bAbI test files by default. To use existing files, add `--babi /path/to/en`. The directory can also contain the Lua generator's `task_1.txt`, `task_2.txt`, `task_3.txt` and `task_6.txt`. Keep regenerated data in its own export directory. Gym questions use seeded generation. The harness supplies dataset definitions and HellaSwag preprocessing. The exporter pins the three Hugging Face dataset revisions.

## 2. Freeze the examples

On the machine with the validation data, point `SYNTH` at the original `hula-synth` output directory containing `train/` and `eval/`. Use the exact tokenizer fitted for the checkpoint. These commands build the Shrew16 suite. For the historical Loop30 suite, omit `--context-length 2048` and use `data/eval/manifest.json` as the output.

```bash
DATA="$HOME/Projects/trainingdata"
SYNTH="$DATA/loop30_synth"
MANIFEST=data/eval/quick_mid_2048_v1.json
uv run python -m shared.evaluation.manifest --context-length 2048 \
  --tokenizer "$DATA/loop30_tokenizer/tokenizer.json" \
  --data-dir "$DATA/loop30_shards" \
  --synth-eval-dir "$SYNTH/eval" --synth-train "$SYNTH/train" \
  --holdout "$DATA/hula_custom/holdout_native/holdout_000.jsonl.zst" \
  --sources data/eval/sources --out "$MANIFEST"
```

| Manifest | Context | IDs per shifted loss block | Selection |
|---|---:|---:|---|
| `hula-1` | 4,096 | 4,097 | Default, including historical files without an explicit context field |
| `hula-2` | 2,048 | 2,049 | `--context-length 2048` |

Each of `prose/val`, `code/val` and `synth/val` needs a packed manifest and at least 33 complete blocks plus one next-token label. One block per domain is reserved for gate calibration. The builder samples the other 32 without replacement. With `hula-2`, it also records calibration offsets and checks that no loss target overlaps calibration. It checks prompt lengths against generation limits and reference-scoring inputs, including all choices and alternate prompts. Oversize candidates are counted before selection. Insufficient coverage stops the build.

Passing `--synth-train` checks exact synthetic prompt overlap. Omitting it marks that overlap unverified. Other corpus overlap is recorded as unverified. The builder refuses to overwrite a manifest. For a reproducibility check, rerun the same build with a fresh output name, then compare the printed SHA-256 digests. Reuse the original frozen file for every checkpoint in the experiment.

The manifest contains the tokenizer, validation tokens, private code excerpts and hidden tests. Keep it and item-level results private. Once built, only the manifest, a trusted checkpoint, the project and its regular dependencies are needed for offline scoring.

## 3. Evaluate

For Shrew16, run the frozen base twice from the Hula root. Each command prints a new result directory as its last line. The default device is CUDA.

```bash
CKPT=runs/shrew16/shrew16_1B/ckpt_final.pt
MANIFEST=data/eval/quick_mid_2048_v1.json
uv run python -m hula.eval --suite quick --ckpt "$CKPT" --manifest "$MANIFEST"
uv run python -m hula.eval --suite quick --ckpt "$CKPT" --manifest "$MANIFEST"
uv run python -m hula.eval --suite mid --ckpt "$CKPT" --manifest "$MANIFEST"
```

Shrew16 uses six passes and per-loop KV for suite profiling, greedy generation, continuation scoring and validation loss. The one-pass dense control keeps one pass. Every summary records the manifest version, context length and inference settings. A 2,048-position model rejects a 4,096-token suite. To evaluate a larger model on the same items, pass the same 2,048-token manifest explicitly.

For Loop30 with the historical default manifest, use the original commands.

```bash
CKPT=runs/stage2a_loop30/ckpt_final.pt
uv run python -m hula.eval --suite quick --ckpt "$CKPT"
uv run python -m hula.eval --suite mid --ckpt "$CKPT"
```

Use `--device cpu` for CPU checks, `--manifest PATH` to select another manifest, or `--output runs/my_eval` for a separate results directory. A supplied `--tokenizer` must match the embedded one. The default is CUDA. The runner checks vocabulary size and context capacity, and verifies the training tokenizer when the checkpoint's recorded file exists. With older checkpoints that only saved a path, the original tokenizer identity cannot be proven from the checkpoint alone.

The model generates greedily from each prompt with a fresh KV cache. Reference-conditioned likelihood is a separate diagnostic. BLiMP and HellaSwag compare alternatives. The generated token IDs, raw output, usable completion, stop reason and timings are saved. Hitting the cap fails exact match. Private code lines retain their whitespace. LAMBADA uses the generated next word, so treat it as a Hula variant.

### Executable Python checks

By default, Python tasks report parse rates and mark execution unavailable. For pass@1, make a trusted Python 3.12 slim image available to local Docker in advance and append `--sandbox-image python:3.12-slim` to each evaluation command. Prefer the same immutable image ID on all checkpoints. The evaluator never pulls an image or executes a submission on the host.

A probe checks the local Unix socket and image. Each submission runs in a disposable container without networking, host mounts or privileges. The worker uses a read-only filesystem, limited built-ins, no imports or private attributes, one CPU, a 128 MiB memory cap, process and file limits, and a wall timeout. Only test counts return. A missing sandbox leaves execution scores unavailable. A timeout or an exception counts as a failed attempt. The CLI prints the execution status.

## 4. Compare checkpoints

The runner prints a unique result directory under `runs/<run>/eval/<step>/<suite>/<timestamp>/`. Each directory contains `items.jsonl` and `summary.json`. Only completed summaries are appended to `evals.jsonl`. The dashboard's Evaluation selector filters Quick or Mid and uses the latest matching baseline manifest.

Set `QUICK_A` and `QUICK_B` to the two distinct result directories printed for the frozen Shrew16 checkpoint. Check repeatability before using the first run as a baseline.

```bash
uv run python -m shared.evaluation.report --verify-repeat "$QUICK_A" "$QUICK_B" > runs/shrew16_repeat.json
```

Expect `repeat_verified` to equal 438 for Quick. This checks the checkpoint hash, item IDs, generated tokens, nested variants and individual scores for every base item. Timing fields are ignored. Floating-point comparisons use relative and absolute tolerances of 1e-6. A mismatch exits with an error.

For different checkpoints, pass the two printed directories, primary first, without the repeat flag. Context, inference settings, suite, manifest hash, tokenizer and item IDs must match.

```bash
uv run python -m shared.evaluation.report "$LOOP_RESULT" "$CONTROL_RESULT" > runs/comparison.json
```

Compare Stage 2A to the FLOP-matched Stage 2B after checking the recorded token and compute budgets. The report rejects different suites, manifest hashes, tokenizers or item IDs. It reports primary minus baseline and 95% intervals from 2,000 paired resamples. Negative loss deltas are improvements. `depth_interaction_pp` is the deep-hop accuracy gain minus the shallow-hop gain in percentage points. Read the blinded prose pairs before checking `sample_key`. An unavailable Python result has no pass@1 field. Per-section timings and aggregate elapsed times include local overhead. Runtime targets still require calibration on the intended hardware.
