# Batch validation for Lua and general assistant SFT

Run the [validator](../scripts/validate_sft.py) from the Hula root before reviewing conversations. It reads local exports, runs offline and writes separate reports. It never calls OpenCode, changes training messages or marks rows approved.

| Run | Command | Local report |
|---|---|---|
| Recheck the 120 sampled rows | `uv run python scripts/validate_sft.py --scope sample` | [Sample](../data/sft_validation/sample/report.md) |
| Check the two 900-row expansions | `uv run python scripts/validate_sft.py` | [Expansions](../data/sft_validation/expansion/report.md) |
| Check both 1,000-row cumulative exports | `uv run python scripts/validate_sft.py --scope all` | [Cumulative](../data/sft_validation/all/report.md) |

Use the same Node runtime, pinned Lua 5.4 WASM file and Hula tokenizer as the [expansion generator](sft_expansion.md). The command checks the export hashes before it runs. After editing source data, rebuild the relevant candidate bundle and its manifest before validating it. The expansion and cumulative exports are separate snapshots.

## How to use the reports

1. Open the report and pick a rule. IDs link directly to the relevant conversations in the [expansion review queue](../data/sft_validation/expansion/queue.md). A single row can have several findings. The counts table assigns each row its highest priority only.
2. Start with **fail**. A declared test failed, data leaked into a message, or the record failed an integrity check. Check the evidence before correcting a record. A schema or file integrity error can stop the run before it writes a new report.
3. For **review**, inspect the request alongside the reply. Look first at failed independent probes, resumed iterators, Lua explanation errors and broken format constraints. Some snippets intentionally raise errors. For a copy operation, decide whether the contract covers additional fields.
4. For **grader**, inspect the grading material before changing any answer. For example, a test that accepts the original function might need an input exercising the requested new behavior. If an injected comparison change passes, verify whether the original and changed implementations can actually produce different results on valid inputs. Changing a tie rule on indistinguishable values may have no observable effect.
5. Continue to sample **unflagged** rows for meaning and factual correctness. A passing execution or a well-formed JSON value cannot establish that a prompt is clear, an answer is helpful or a factual claim is true.

The validator writes `report.md`, `queue.md`, `summary.json`, `results.jsonl` and `queue.jsonl` under `data/sft_validation/<scope>/`. The JSONL files include the dataset, source line, intent, checks attempted and evidence. Join on ID to get original messages. The Markdown queue contains private grading material and should stay out of training.

Use `--workers 4` to lower concurrency, `--data-root PATH` for another set of export directories using the same local tokenizer and worker, and `--out PATH` for a separate report directory. By default, a hard failure or incomplete run exits nonzero. Add `--strict` to exit nonzero on any queued row. No action is taken on the source files in either mode.

## What runs

- Shared checks verify manifest hashes, row and category counts, matching candidate and metadata messages, roles, unique IDs and normalized prompts, secret patterns, control text, token counts, tokenizer round trips and the 1,024-token cap.
- [Lua checks](../scripts/sft_lua_checks.py) replay the existing private tests, traces and test-writing fixtures. They execute explanation snippets, try unchanged starting code for edits, and change one eligible comparison boundary in a solution or reference. The original passes separately before the comparison change is tried. A timeout in that synthetic variant is tracked separately. Sample-specific probes from the [previous review](sft_sample_review.md) run where available. Generated code runs only inside the pinned, time-limited Lua worker.
- [Assistant checks](../scripts/sft_assistant_checks.py) run declared rules, including exact extraction and typed JSON, then look for common word, line, bullet, phrase and tone constraints. They inspect both turns, simple arithmetic equalities, possible invented years and times, and whether a grading note addresses the follow-up. The text rules recognize common English phrasing and can both miss violations and flag valid alternatives.
- The `automatic` field records the outcome before prior review notes are joined. When available, the [sample ledger](../data/sft_sample_review/review.jsonl) contributes prior decisions only for matching IDs and identical messages. The combined outcome is `status`. The sample comparison includes known regression cases, so it cannot measure accuracy on unseen examples.

Run the offline tests with `uv run python -m pytest tests/test_sft_validation.py tests/test_sft_expansion.py tests/test_lua_sft.py tests/test_assistant_sft.py`.

## First expansion run

| Dataset | Failed required checks | Review content | Grader only | Unflagged |
|---|---:|---:|---:|---:|
| Lua | 0 | 26 | 80 | 794 |
| General assistant | 0 | 13 | 51 | 836 |
| Total | 0 | 39 | 131 | 1,630 |

The automated checks flagged 162 rows. Joining earlier decisions added eight rows and raised the priority of any prior content issue. Among the 21 known content revisions, 14 generated an automatic signal. The remaining seven include factual errors, weak analogies and incorrect premises. See the [sample comparison](../data/sft_validation/sample/report.md) for their IDs.

The best places to start are the [Lua explanation failures](../data/sft_validation/expansion/queue.md#x144) and the [edits whose original code still passes](../data/sft_validation/expansion/queue.md#e138). X144 claims that a Lua pattern removes leading zeros, but it copies the entire digit capture. The assertion for `BK-0042` fails. Across both datasets, the largest groups are 82 changes to Lua comparisons that went undetected and 48 possible gaps in follow-up grading. These groups are leads for review, not counts of incorrect answers.

## Reviewed expansion v2

Run `uv run python scripts/apply_sft_review.py` to rebuild the corrected candidates from the original local exports. The [review ledger](../data_build/sft_review/expansion_v2.json) pins all four input manifests and records changes by ID. The [replay script](../scripts/apply_sft_review.py) checks the inputs, applies the edits, recomputes tokens, runs the full offline validator and verifies the exported files. It stops on any failed check or difference from the recorded findings. The raw validator still exposes every signal, including the reviewed ones.

| Original queue | Lua | General assistant | Total |
|---|---:|---:|---:|
| Content reviewed and revised | 26 | 13 | 39 |
| Grading review with conversation changes | 11 | 16 | 27 |
| Grading changes only | 69 | 35 | 104 |

The local [decision report](../data/sft_reviewed_v2/review.md) covers all 170 rows. The [Lua candidates](../data/sft_reviewed_v2/lua_sft/candidates_1000/candidates.jsonl) and [general assistant candidates](../data/sft_reviewed_v2/assistant_sft/candidates_1000/candidates.jsonl) each have 1,000 conversations. These files contain only IDs and messages. Keep private checks, reports and the ledger out of training. The original pilots and 1,630 expansion rows outside the queue are unchanged.

The [expansion validation](../data/sft_reviewed_v2/sft_validation/expansion/report.md) has zero failed checks and 68 reviewed Lua signals.

- **62 comparison changes** survived the generic probe. For example, replacing a strict comparison with an inclusive one cannot affect the result inside a branch that already excludes equal keys. We kept the generic probe and verified that assertions reject a different, observable fault in each case. Two are test-writing tasks and 60 use a targeted substitution.
- **Four explanation questions** contain failing code. The answers identify the errors. Separate private snippets verify the corrections under Lua 5.4.
- **Two structural edits** explicitly handle empty lists. The original loop already produces the same output. The new tests cover empty lists and inclusive boundaries. The early returns were checked by inspection.

The [cumulative run](../data/sft_reviewed_v2/sft_validation/all/report.md) also shows 12 pre-existing Lua pilot grading flags. These remain outside the expansion review. One injected pilot loop variant reached the worker timeout. The original implementation passed.

The assistant changes cover 48 follow-up rubrics, two exact extractions and one parcel-count rubric. Each revised multi-turn grader rejects an unchanged first reply. The checks cover selected facts and format constraints. Use the written criteria to judge semantic correctness and alternative phrasings.

Run `uv run python -m pytest tests/test_*sft*.py` for regression coverage, including alignment with the original queue when available, rejection of stale replies, and comparison of the corrected scheduling solution with exhaustive subset search.
