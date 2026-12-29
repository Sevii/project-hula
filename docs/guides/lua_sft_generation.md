# Generating the Lua SFT pilot

Run [the generator](../../scripts/generate_lua_sft.py) from the Hula root. It uses the [100 briefs](../reviews/lua_sft_pilot.md) in the [SFT plan](../../LUA_SFT_PLAN.md), starting with the ten calibration IDs. It sends each brief, its grading focus and authoring instructions to [OpenCode](https://opencode.ai/docs/console/models/) using model ID `deepseek-v4.1-flash` (DeepSeek V4.1 Flash 1214). It reads `OPENCODE_API_KEY` from the root `secrets.env`, falling back to the environment. The key goes in the authorization header. No repository source files are uploaded.

## Run or resume

```sh
uv run python scripts/generate_lua_sft.py --dry-run
uv run python scripts/generate_lua_sft.py --limit 10
uv run python scripts/generate_lua_sft.py
```

The first command counts missing IDs without opening the key. The next two can incur OpenCode charges for missing examples and retries. Each successful result is saved immediately. The default is four workers and up to three attempts per missing ID. Use `--workers 1 --attempts 1` for a single attempt per ID. HTTP authentication and credit errors stop the run. Rerunning a completed directory needs no API calls.

`--limit` controls which IDs can trigger generation. All cached rows appear in the exports. Use a different `--out` directory for a fresh run. To regenerate one rejected example, move its cached JSON out of the cache before resuming. A changed brief or model requires a separate cache. For repeatable offline verification of the saved results, run

```sh
uv run python scripts/generate_lua_sft.py --offline
uv run python -m pytest -q tests/test_lua_sft.py
```

## Local verification

The current workspace already has both files in `data/lua_sft/`. On a new checkout, use the matching training tokenizer and Node.js (tested with Node 22) with this pinned Lua WebAssembly binary.

```sh
mkdir -p data/lua_sft
scp popos:Projects/trainingdata/loop30_tokenizer/tokenizer.json data/lua_sft/tokenizer.json
npm pack wasmoon@1.16.0 --ignore-scripts --pack-destination data/lua_sft
tar -xOf data/lua_sft/wasmoon-1.16.0.tgz package/dist/glue.wasm > data/lua_sft/lua.wasm
```

Override the paths with `--tokenizer` and `--lua-wasm`. Without those files the generator warns and leaves the corresponding checks unverified. With the tokenizer, the maximum length is 1,024 tokens including the role labels and final EOS. The [worker](../../scripts/lua_worker.mjs) checks the binary hash, creates a fresh Lua 5.4 instance for each run, limits execution to two seconds through the parent process and provides no filesystem, network, environment or JavaScript access to Lua. This is an offline WebAssembly check. It does not use Docker.

- Implementations and edits must pass the generated assertions. The assertions must fail without the answer.
- Repairs must also fail those assertions or raise a runtime error on the original function.
- Generated tests must run against two reference implementations and catch a deliberately faulty one.
- Predictions must match the printed lines, omitting the final line terminator.
- Explanations and clarifications have a private rubric and need semantic review.

## Output

The default directory is `data/lua_sft/pilot/`, ignored by Git. Preserve its `cache/` when moving the dataset. Rebuilding overwrites the exports, so make any reviewed corrections in the per-ID cache and record their reason in the entry's `edits` list.

| File | Use |
|---|---|
| `candidates.jsonl` | One ID and two messages per row. Start here to inspect the conversations. |
| `records.jsonl` | Intent, topic, runtime, model, token counts, execution status, review notes and messages |
| `checks.jsonl` | Private test fixtures and grading rubrics. Exclude these from training. |
| `manifest.json` | Counts, token totals and hashes of inputs and exports |

The same model drafts answers and checks. A passing result can still share a mistaken assumption with the test. Verify contracts, edge cases, prose and data overlap before promoting candidates to a training release. API token usage in each record covers the saved response only. Consult OpenCode for billing including retries.
