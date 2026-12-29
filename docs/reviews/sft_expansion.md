# The first 1,000 Lua and 1,000 assistant conversations

Each cumulative file contains its reviewed pilot followed by nine batches of 100 new examples. Each batch follows the category quotas in the [Lua plan](../../LUA_SFT_PLAN.md) or [assistant plan](../../ASSISTANT_SFT_PLAN.md). The two pilots remain unchanged. All outputs under `data/` are local and Git-ignored.

| Candidate pool | New rows | Cumulative rows | Prompt tokens | Final answer tokens with EOS | Longest sequence |
|---|---:|---:|---:|---:|---:|
| Lua | [900](../../data/lua_sft/expansion_900/candidates.jsonl) | [1,000](../../data/lua_sft/candidates_1000/candidates.jsonl) | 118,774 | 97,860 | 652 |
| General assistant | [900](../../data/assistant_sft/expansion_900/candidates.jsonl) | [1,000](../../data/assistant_sft/candidates_1000/candidates.jsonl) | 95,027 | 72,826 | 925 |
| Total | 1,800 | 2,000 | 213,801 | 170,686 | 925 |

Token counts use the cumulative files and Hula's 8,192-token vocabulary. The 100 two-turn assistant examples include a previous answer in the masked context. Each conversation has one supervised final reply. The combined pool contains 2,100 assistant turns. Sample by supervised tokens when comparing mixtures. One pass gives approximately 57.3% Lua and 42.7% assistant targets.

## How the new rows were checked

OpenCode served DeepSeek V4.1 Flash 1214 under `deepseek-v4.1-flash`. The same model screened the new conversations in separate calls. Screening can miss errors. Treat the 1,800 new rows as candidates pending full content review. The original 200 retain their reviewed status.

- **Lua** produced functions with private checks, code edits, repairs, tests, output predictions, explanations and clarifications. All 765 new executable examples passed the isolated Lua 5.4 worker. The other 135 are explanations or clarification questions. For 87 prediction prompts the exporter simplifies the instruction to ask for stdout and keeps the generated program and output unchanged. The generator labeled 984 of the combined 1,000 Lua rows easy. Difficulty is a model estimate.
- **General assistant** used separate request and reply calls, with the request, any conversation history and general formatting guidance sent to the reply model. Private criteria were excluded. Clarified prompts and regenerated replies addressed ambiguous inputs and formatting issues. There are 90 new exact extraction checks, 90 new JSON comparisons, and 90 new follow-up conversations.
- **Both** passed checks for unique normalized first requests, message round trips, the 1,024-token cap, secret patterns and category counts. Spot checks also prompted replacements for issues such as undefined Lua iteration order and requests that already supplied the information the assistant asked for. No new evaluation set, training run or pretraining-overlap audit is included.

The [Lua manifest](../../data/lua_sft/candidates_1000/manifest.json) and [assistant manifest](../../data/assistant_sft/candidates_1000/manifest.json) include category counts and file hashes. Use only the messages from `candidates.jsonl` for model inputs after review. Keep `checks.jsonl` private. Use `records.jsonl` for provenance, token counts and task family grouping. Keep variants of the same objective together when designing future evaluation splits.

## Rebuild locally

Run from the repository root with the local pilot snapshots, expansion caches, screening results, decisions, tokenizer and Lua worker present. These checks make no API calls.

```sh
uv run python scripts/expand_sft.py lua --dry-run
uv run python scripts/expand_sft.py assistant --dry-run
uv run python scripts/export_sft.py lua
uv run python scripts/export_sft.py assistant
uv run python -m pytest tests/test_lua_sft.py tests/test_assistant_sft.py tests/test_sft_expansion.py
```

To resume missing rows, run the corresponding generation and screening commands before exporting. These use the OpenCode balance via `OPENCODE_API_KEY` in `secrets.env`. Run one dataset at a time to limit throttling.

```sh
uv run python scripts/expand_sft.py lua --workers 5
uv run python scripts/sft_screen.py lua --workers 5
uv run python scripts/expand_sft.py assistant --workers 5
uv run python scripts/sft_screen.py assistant --workers 5
```

The cache preserves accepted model outputs and revised request briefs. Fresh generations can differ. The exporter verifies pilot hashes, matches by ID, reruns the checks and rejects stale or unresolved model flags. Inspect flagged messages before recording a decision or regenerating. Usage fields describe retained generations and exclude authoring calls, screening and rejected attempts.
