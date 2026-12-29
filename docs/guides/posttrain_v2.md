# SFT and Lua RL v2

## Starting a run

Use a fresh directory for each job. Set `PARENT` to a local Hula checkpoint. Use its tokenizer and the matching reviewed bundles. Both trainers check the vocabulary and available checkpoint tokenizer hashes. Run the SFT dry run before allocating training time.

```sh
uv run --no-sync python -m shared.posttrain sft \
  --ckpt "$PARENT" --tokenizer data/lua_sft/tokenizer.json \
  --data-root data/sft_reviewed_v9 --run-dir runs/sft_v2 --dry-run

uv run --no-sync python -m shared.posttrain rloo --task lua_sft \
  --ckpt "$PARENT" --tokenizer data/lua_sft/tokenizer.json \
  --data-path data/sft_reviewed_v9 --run-dir runs/lua_sft_v2_probe \
  --probe-only --probe-prompts 64 --group-size 8
```

For execution, use `--task lua_exec` and point `--data-path` at the generated `train_full` directory. The loader checks top-level and nested splits and rejects D4. Legacy single shards can omit the split when their metadata identifies a training family and a D1–D3 bucket. Probes and training record the selected pool hash, settings and seed. Use a separate run directory when removing `--probe-only`.

## What the scores mean

- **Lua execution** uses `lua-exec-strict-v2`. The entire answer must match on a single line and end with EOS within 12 tokens by default. Horizontal padding is allowed. The diagnostic `first_line_accuracy` ignores trailing lines and missing EOS.
- **Lua instructions** use `instructions-v2`. Prediction preserves every whitespace character. Each fresh-state check runs independently. Implementations expose named entry points to separately compiled tests. Test-writing must run assertions on both correct implementations and trigger a real assertion failure on every supplied mutant. Missing verifier infrastructure stops RL and leaves evaluation undecided.
- **RLOO** defaults to binary correctness. Format, syntax, EOS and semantic pass rates are logged separately. Use `--format-reward` and `--syntax-reward` only for deliberate shaping experiments. Check `mixed_pass_groups` before scaling. A training run with zero optimizer updates reports `no_updates` and exits with code 2.
- **Sampling** defaults to temperature 1 and top-p 1. Training permits positive temperatures with matching rescoring. Truncated sampling is probe-only. The policy loss sums log probabilities through EOS or the cap and averages across the full batch. Wholly uniform batches skip AdamW. On update steps the reference penalty includes every group. With a reference and probes enabled, `probe_first_token_kl` tracks exact next-token KL on up to eight fixed training prompts.

Regrade saved generations under one version before comparing scores. Keep the blind instruction panel sealed. Rubric-pending items require a separate decision.

## SFT data and restarts

The reviewed files and their token audits remain unchanged. SFT and RL render the same explicit output request for 350 Lua fix and edit tasks. This adds 6,122 prompt tokens. Reviewed v9 now renders 387,963 tokens including 169,068 supervised tokens. The [Smol mix](../reviews/smol_sft.md) retains 2,082,082 supervised tokens. The default Lua instruction caps are 640 new tokens for code and 64 for prediction, including EOS. All 850 verifiable targets fit a 1,024-token context.

Use `--resume` with an intermediate `hula-sft-v2` checkpoint and the same parent, dataset order, optimizer settings and schedule. The trainer verifies the manifests, ordered IDs, shuffle order, cursor, optimizer groups and effective precision. In-place resume also requires the original run ID and matching last metrics row. If logs advanced past the checkpoint, resume into an empty directory. To change hyperparameters or start from a v1 checkpoint, pass the saved weights as `--ckpt` for a fresh run with a new optimizer.

## Lua generator and verification

New `hula-synth --mode lua-exec` evaluation rows carry `depth_version=2`. The built-ins generator counts string updates, table mutations and accumulator iterations. D4 uses 9–14 operations. `d4_depth_exact_match` excludes legacy built-ins and any rows outside that range. The overall and per-family scores still include them. Use `--legacy-lua-builtins` with the original seed and sizes to reproduce the v1 generator stream. Keep frozen evaluation files separate from new outputs.

```sh
cargo test --offline -p hula-synth
uv run --no-sync python -m pytest tests/test_*sft*.py tests/test_rloo_trainer.py \
  tests/test_posttrain*.py tests/test_instructions_eval.py tests/test_model_api.py
```

The Lua grading tests require Node and the pinned `data/lua_sft/lua.wasm`. The reviewed-data controls check all 850 caps and prefixes, then replay selected reference and negative cases. Passing reference answers verifies the grader. Model quality requires a separate checkpoint evaluation.
