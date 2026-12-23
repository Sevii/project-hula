# General assistant SFT for Hula

The first [100 reviewed conversations](data/assistant_sft/reviewed_v1/train.jsonl) teach everyday English instruction following. The goal is to answer a clear request directly, follow its format, use earlier turns correctly and ask for essential missing information. Keep this dataset separate from [Lua SFT](LUA_SFT_PLAN.md) so we can measure the effect of mixing them.

## Coverage and milestones

Count a conversation once under its primary intent. A follow-up that edits JSON counts under multi-turn. Milestone sizes are cumulative training counts. Evaluation examples are additional.

| Primary intent | 100 | 1,000 | 20,000 | What earns a pass |
|---|---:|---:|---:|---|
| General instructions | 20 | 200 | 4,000 | Complete the requested task, including any ordering, arithmetic or selection rule. |
| Questions and explanations | 15 | 150 | 3,000 | Give an accurate conclusion and a short explanation that supports it. |
| Summarization | 10 | 100 | 2,000 | Preserve decisions, quantities and uncertainty. Drop irrelevant details. |
| Rewriting and editing | 10 | 100 | 2,000 | Change the requested feature while preserving meaning, names and deadlines. |
| Extraction | 10 | 100 | 2,000 | Select only the requested data. Preserve exact identifiers and missing-value conventions. |
| JSON output | 10 | 100 | 2,000 | Parse as raw JSON with the specified keys, types, values and array order. |
| Multi-turn conversations | 10 | 100 | 2,000 | Apply the latest edit and carry forward all unaffected details. |
| Clarification | 5 | 50 | 1,000 | Ask one focused question that obtains the missing inputs. |
| Uncertainty and corrections | 5 | 50 | 1,000 | Correct false premises, identify limits and avoid inventing evidence. |
| Multiple constraints | 5 | 50 | 1,000 | Satisfy every content, length and format requirement together. |
| **Total** | **100** | **1,000** | **20,000** | |

### 100 conversations · validate the pipeline

The pilot contains 90 single-turn and 10 two-turn conversations. I wrote the user requests and criteria separately from the model replies. [OpenCode](https://opencode.ai/docs/console/models/) served DeepSeek V4.1 Flash 1214 as `deepseek-v4.1-flash`. Each follow-up included the actual first reply. The model received no answer key. All 110 retained replies came from the API, with surrounding whitespace trimmed.

Codex reviewed both turns against the requests. Numeric checks alone missed contradictions. One answer said the library errands would exceed 25 minutes even though it calculated 22 minutes and three to spare. Another asked for only one of two missing time zones. The affected prompts were clarified and the replies regenerated. Every follow-up now has checks on its first answer too.

| Pilot measure | Result |
|---|---:|
| Unique user messages | 110 |
| Assistant replies | 110 |
| Final replies used as targets | 100 |
| Prompt and history tokens | 5,934 |
| Target tokens including EOS | 3,390 |
| Longest conversation including EOS | 218 |
| Total tokens before padding | 9,324 |

All conversations round-tripped through Hula's 8,192-token vocabulary. Hula's secret scanner found no matches in the messages. No user message duplicated a reviewed Lua prompt after normalizing whitespace and case. A whitespace-normalized search for all 110 user messages and 38 replies of at least 80 characters found no full matches in 134 local Track A and 9,402 Track B documents. This check excludes short replies, paraphrases and other corpora.

The pilot is training material. It has no independent human sign-off, held-out score or training result. Before a model comparison, freeze 50 separate development and 100 test conversations, balanced across intents. Use development data for iteration and reserve test data for the selected run.

### 1,000 conversations · add 900

1. Draft nine batches of 100 using the same quotas. Vary audience, style and task structure. Include informal requests, typos, pasted notes, distractors, longer source text and changes of mind. Add similar requests where enough context is supplied to answer directly so the model learns when clarification is necessary.
2. Assign a family ID before generation. Group a source passage, its rewrites, numerical variants and follow-ups in one split. Reserve evaluation families before creating training variants. Compare against both Lua and assistant evaluation data.
3. Write expected results and rubrics independently. Compute exact answers where possible. Check each reply, review all conversations for meaning and recheck corrected rows. Have a second reviewer inspect at least ten examples per batch and every disputed case.
4. Track token counts, repeated phrasing and rejection reasons by category. Explanations occupy 15% of pilot rows and about 40% of supervised tokens. Vary answer length where the request allows it. Investigate any category that dominates the training loss.
5. Advance after all required checks pass, no family crosses splits, and a held-out comparison shows a general-assistant gain without an unacceptable Lua regression. Set the acceptable regression and scoring rules before training.

### 20,000 conversations · add 19,000

Build nineteen versioned batches of 1,000. Expand to longer dialogues, partial corrections, multiple source passages, nested records, exact output contracts and questions with several plausible interpretations. Use original or permissioned source material, record provenance and exclude sensitive details. Keep tasks self-contained. Avoid requests that would require live access or simulated tool results.

- Run structural, token, duplicate, leakage and applicable deterministic checks on every row. Inspect all uncertain cases and a stratified sample of at least 100 rows per batch. Review the entire affected task family if an audit finds a substantive error.
- Keep a manifest for each release with counts by intent, difficulty, turns and supervised tokens, plus model, tokenizer and file hashes. Quarantine failed rows and refill their quotas before release.
- Expand the independent evaluation sets to 500 development and 1,000 test conversations using fresh families. Retain the original evaluation panel for longitudinal comparisons. Report exact-task accuracy, JSON validity and correctness, factual fidelity, clarification quality and follow-up consistency separately. Include sample sizes and Lua execution accuracy.

## Training and comparison

Use only `messages` from [train.jsonl](data/assistant_sft/reviewed_v1/train.jsonl). Each line also has an ID for joining audit files. Keep [metadata](data/assistant_sft/reviewed_v1/records.jsonl), [criteria](data/assistant_sft/reviewed_v1/checks.jsonl), provider instructions and API usage outside the model input.

Use the same plain-text role lines as the Lua pilot. Render earlier messages in order, followed by the last user request and the final assistant label. For example, the last two lines of context for GA-M02 follow its earlier exchange.

```text
User
I have 12 jars. Each holds 8 buttons. How many buttons fit?
Assistant
12 × 8 = 96 buttons.
User
I gave three empty jars away. How many buttons can I fit now?
Assistant
```

Encode the prefix through the newline after the last assistant label, then the target `9 jars × 8 = 72 buttons.` and one EOS. Mask prefix, prior replies, role labels and padding. Compute mean loss over supervised targets after the next-token shift. Verify the mask and EOS on a small batch before training. Rewrite overlength rows instead of truncating them. The pilot cap is 1,024 tokens.

Compare the base checkpoint and three SFT runs at the same supervised-token budget, tokenizer, optimizer settings and evaluation prompts. Try Lua/general ratios of 100/0, 70/30 and 50/50. One pass through both reviewed pilots gives 9,394 Lua and 3,390 general targets, about 73.5/26.5. For a 70/30 target mix, sample roughly 54% of conversations from general at the current average lengths. Recalculate from each release and log the actual token mix. Check both held-out suites before picking a ratio.

## Reproduce or extend the pilot

The [100 briefs](data_build/assistant_sft/pilot.json) contain the user requests, topic labels and private checks. The [generator](scripts/generate_assistant_sft.py) reads the same `OPENCODE_API_KEY` in the repository's `secrets.env` as the Lua generator. It also accepts the environment variable. Only online generation needs credentials. The default tokenizer is `data/lua_sft/tokenizer.json`. Supply `--tokenizer PATH` for a different checkpoint.

From the repository root, inspect coverage and rebuild from the local cache without calling the API.

```sh
uv run python scripts/generate_assistant_sft.py --dry-run
uv run python scripts/generate_assistant_sft.py --offline
uv run python -m pytest tests/test_assistant_sft.py tests/test_lua_sft.py
```

To generate a fresh pilot, use a new directory. These commands bill OpenCode for missing replies. The first ten requests cover one conversation per category. The second command resumes the same cache.

```sh
uv run python scripts/generate_assistant_sft.py --out data/assistant_sft/new_pilot --limit 10
uv run python scripts/generate_assistant_sft.py --out data/assistant_sft/new_pilot
```

The generator caches each accepted turn with a hash of the model and full request history. Changed inputs require a fresh cache. Usage metadata counts retained completions only. The generator writes pending candidates and exports every complete cached conversation, even when the requested generation limit is smaller. Fresh API replies can vary.

The [reviewed snapshot](data/assistant_sft/reviewed_v1/manifest.json) is separate from the [generation cache](data/assistant_sft/pilot/manifest.json). Both are local and Git-ignored. For this release, the reviewed training file is byte-identical to the final `pilot/candidates.jsonl`. Verify its SHA-256 before reusing a rebuilt file.

```text
8b89ff605a7de63a7384ef1459a19fbc15767cde6e2395861931802abc2cbdcd
```

Keep future reviews in new versioned directories. The current generator enforces the 100 pilot IDs. Add batch-specific ID ranges, family assignments and split checks before generating the next 900.
