# Batch validation for Lua and general assistant SFT

Run the [validator](../../scripts/validate_sft.py) from the Hula root before reviewing conversations. It reads local exports, runs offline and writes separate reports. It never calls OpenCode, changes training messages or marks rows approved.

| Run | Command | Local report |
|---|---|---|
| Recheck the 120 sampled rows | `uv run python scripts/validate_sft.py --scope sample` | [Sample](../../data/sft_validation/sample/report.md) |
| Check the two 900-row expansions | `uv run python scripts/validate_sft.py` | [Expansions](../../data/sft_validation/expansion/report.md) |
| Check both 1,000-row cumulative exports | `uv run python scripts/validate_sft.py --scope all` | [Cumulative](../../data/sft_validation/all/report.md) |

Use the same Node runtime, pinned Lua 5.4 WASM file and Hula tokenizer as the [expansion generator](sft_expansion.md). The command checks the export hashes before it runs. After editing source data, rebuild the relevant candidate bundle and its manifest before validating it. The expansion and cumulative exports are separate snapshots.

## How to use the reports

1. Open the report and pick a rule. IDs link directly to the relevant conversations in the [expansion review queue](../../data/sft_validation/expansion/queue.md). A single row can have several findings. The counts table assigns each row its highest priority only.
2. Start with **fail**. A declared test failed, data leaked into a message, or the record failed an integrity check. Check the evidence before correcting a record. A schema or file integrity error can stop the run before it writes a new report.
3. For **review**, inspect the request alongside the reply. Look first at failed independent probes, resumed iterators, Lua explanation errors and broken format constraints. Some snippets intentionally raise errors. For a copy operation, decide whether the contract covers additional fields.
4. For **grader**, inspect the grading material before changing any answer. For example, a test that accepts the original function might need an input exercising the requested new behavior. If an injected comparison change passes, verify whether the original and changed implementations can actually produce different results on valid inputs. Changing a tie rule on indistinguishable values may have no observable effect.
5. Continue to sample **unflagged** rows for meaning and factual correctness. A passing execution or a well-formed JSON value cannot establish that a prompt is clear, an answer is helpful or a factual claim is true.

The validator writes `report.md`, `queue.md`, `summary.json`, `results.jsonl` and `queue.jsonl` under `data/sft_validation/<scope>/`. The JSONL files include the dataset, source line, intent, checks attempted and evidence. Join on ID to get original messages. The Markdown queue contains private grading material and should stay out of training.

Use `--workers 4` to lower concurrency, `--data-root PATH` for another set of export directories using the same local tokenizer and worker, and `--out PATH` for a separate report directory. By default, a hard failure or incomplete run exits nonzero. Add `--strict` to exit nonzero on any queued row. No action is taken on the source files in either mode.

## What runs

- Shared checks verify manifest hashes, row and category counts, matching candidate and metadata messages, roles, unique IDs and normalized prompts, secret patterns, control text, token counts, tokenizer round trips and the 1,024-token cap.
- [Lua checks](../../scripts/sft_lua_checks.py) replay the existing private tests, traces and test-writing fixtures. They execute explanation snippets, try unchanged starting code for edits, and change one eligible comparison boundary in a solution or reference. The original passes separately before the comparison change is tried. A timeout in that synthetic variant is tracked separately. Sample-specific probes from the [previous review](sft_sample_review.md) run where available. Generated code runs only inside the pinned, time-limited Lua worker.
- [Assistant checks](../../scripts/sft_assistant_checks.py) run declared rules, including exact extraction and typed JSON, then look for common word, line, bullet, phrase and tone constraints. They inspect both turns, simple arithmetic equalities, possible invented years and times, and whether a grading note addresses the follow-up. The text rules recognize common English phrasing and can both miss violations and flag valid alternatives.
- The `automatic` field records the outcome before prior review notes are joined. When available, the [sample ledger](../../data/sft_sample_review/review.jsonl) contributes prior decisions only for matching IDs and identical messages. The combined outcome is `status`. The sample comparison includes known regression cases, so it cannot measure accuracy on unseen examples.

Run the offline tests with `uv run python -m pytest tests/test_sft_validation.py tests/test_sft_expansion.py tests/test_lua_sft.py tests/test_assistant_sft.py`.

## First expansion run

| Dataset | Failed required checks | Review content | Grader only | Unflagged |
|---|---:|---:|---:|---:|
| Lua | 0 | 26 | 80 | 794 |
| General assistant | 0 | 13 | 51 | 836 |
| Total | 0 | 39 | 131 | 1,630 |

The automated checks flagged 162 rows. Joining earlier decisions added eight rows and raised the priority of any prior content issue. Among the 21 known content revisions, 14 generated an automatic signal. The remaining seven include factual errors, weak analogies and incorrect premises. See the [sample comparison](../../data/sft_validation/sample/report.md) for their IDs.

The best places to start are the [Lua explanation failures](../../data/sft_validation/expansion/queue.md#x144) and the [edits whose original code still passes](../../data/sft_validation/expansion/queue.md#e138). X144 claims that a Lua pattern removes leading zeros, but it copies the entire digit capture. The assertion for `BK-0042` fails. Across both datasets, the largest groups are 82 changes to Lua comparisons that went undetected and 48 possible gaps in follow-up grading. These groups are leads for review, not counts of incorrect answers.

## Reviewed expansion v2

Run `uv run python scripts/apply_sft_review.py` to rebuild the corrected candidates from the original local exports. The [review ledger](../../data_build/sft_review/expansion_v2.json) pins all four input manifests and records changes by ID. The [replay script](../../scripts/apply_sft_review.py) checks the inputs, applies the edits, recomputes tokens, runs the full offline validator and verifies the exported files. It stops on any failed check or difference from the recorded findings. The raw validator still exposes every signal, including the reviewed ones.

| Original queue | Lua | General assistant | Total |
|---|---:|---:|---:|
| Content reviewed and revised | 26 | 13 | 39 |
| Grading review with conversation changes | 11 | 16 | 27 |
| Grading changes only | 69 | 35 | 104 |

The local [decision report](../../data/sft_reviewed_v2/review.md) covers all 170 rows. The [Lua candidates](../../data/sft_reviewed_v2/lua_sft/candidates_1000/candidates.jsonl) and [general assistant candidates](../../data/sft_reviewed_v2/assistant_sft/candidates_1000/candidates.jsonl) each have 1,000 conversations. These files contain only IDs and messages. Keep private checks, reports and the ledger out of training. The original pilots and 1,630 expansion rows outside the queue are unchanged.

The [expansion validation](../../data/sft_reviewed_v2/sft_validation/expansion/report.md) has zero failed checks and 68 reviewed Lua signals.

- **62 comparison changes** survived the generic probe. For example, replacing a strict comparison with an inclusive one cannot affect the result inside a branch that already excludes equal keys. We kept the generic probe and verified that assertions reject a different, observable fault in each case. Two are test-writing tasks and 60 use a targeted substitution.
- **Four explanation questions** contain failing code. The answers identify the errors. Separate private snippets verify the corrections under Lua 5.4.
- **Two structural edits** explicitly handle empty lists. The original loop already produces the same output. The new tests cover empty lists and inclusive boundaries. The early returns were checked by inspection.

The [cumulative run](../../data/sft_reviewed_v2/sft_validation/all/report.md) also shows 12 pre-existing Lua pilot grading flags. These remain outside the expansion review. One injected pilot loop variant reached the worker timeout. The original implementation passed.

The assistant changes cover 48 follow-up rubrics, two exact extractions and one parcel-count rubric. Each revised multi-turn grader rejects an unchanged first reply. The checks cover selected facts and format constraints. Use the written criteria to judge semantic correctness and alternative phrasings.

Run `uv run python -m pytest tests/test_*sft*.py` for regression coverage, including alignment with the original queue when available, rejection of stale replies, and comparison of the corrected scheduling solution with exhaustive subset search.

## Reviewed expansion v3

The [second review report](../../data/sft_reviewed_v3/review.md) links each decision to its check. The corrected [Lua](../../data/sft_reviewed_v3/lua_sft/candidates_1000/candidates.jsonl) and [assistant](../../data/sft_reviewed_v3/assistant_sft/candidates_1000/candidates.jsonl) exports each contain 1,000 conversations. Keep reports and private grading material outside training.

From the project root, run these commands with the local Python environment, tokenizer, Node runtime and pinned Lua worker.

```sh
# Build v3 from the unchanged v2 bundles and the original sample ledger.
.venv/bin/python scripts/apply_sft_review_v3.py

# Rerun the current checks on v3 without rebuilding.
.venv/bin/python scripts/validate_sft.py --scope all --data-root data/sft_reviewed_v3

# Test the rules and replay the 50-row sample when the local exports are available.
.venv/bin/python -m pytest tests/test_*sft*.py
```

The [replay script](../../scripts/apply_sft_review_v3.py) verifies the [source hashes and patches](../../data_build/sft_review/expansion_v3.json) and checks the original 50 rows before editing them. It requires a detection for every queued ID, keeps the other 35 as controls, and requires zero findings across all 50 after editing. A failed mandatory check anywhere in the 2,000 conversations stops the build. It also checks the earlier recorded signals and reads back every output bundle. It leaves the pilots and the v2 files alone. The historical v2 build and sampling scripts use the earlier rule set to reproduce their baseline.

[Contract checks](../../scripts/sft_contract_checks.py) run by default in the validator. They use task text, code, fixtures and Lua execution without matching sample IDs.

- Lua checks compare field types and callback arguments, examine protected-call errors, and test sparse columns, keyed copies and interleaved totals. Faulty functions test whether assertions reject dropped trailing nils, strict boolean comparisons and reused input tables.
- Assistant checks look for rounding in whole-item splits, unsupported promises, extra meeting details and inaccurate date differences. Budget checks compare stated limits, unit prices, quantities and changes in the consumption rate across turns.

The [before](../../data/sft_reviewed_v3/sample_before.jsonl) and [after](../../data/sft_reviewed_v3/sample_after.jsonl) reports use different line numbering. Join on ID. These are regression checks built from reviewed examples. They cannot establish the error rate on unseen data. Text patterns recognize only some phrasings. For instance, a numeric row copy may be correct when callers always supply dense arrays.

The [new findings](../../data/sft_reviewed_v3/new_findings.jsonl) include 11 Lua rows and one assistant row outside the 50. Review them separately. The [full report](../../data/sft_reviewed_v3/sft_validation/all/report.md) includes those 12 plus the earlier 68 expansion signals and 12 pilot grading notes.

## Reviewed expansion v4 and third sample

The [v4 correction report](../../data/sft_reviewed_v4/review.md) covers the 12 additional v3 findings. The [Lua candidates](../../data/sft_reviewed_v4/lua_sft/candidates_1000/candidates.jsonl) and [assistant candidates](../../data/sft_reviewed_v4/assistant_sft/candidates_1000/candidates.jsonl) each contain 1,000 conversations. The [patch ledger](../../data_build/sft_review/expansion_v4.json) pins the source manifests. Rebuild and review locally with the original sample ledgers, the v2 and v3 bundles, the tokenizer and the Lua worker available.

```sh
.venv/bin/python scripts/apply_sft_review_v4.py
.venv/bin/python scripts/review_sft_sample_v3.py
.venv/bin/python -m pytest tests/test_*sft*.py
```

The v4 build reproduces all 12 findings before applying corrections, verifies that every other row is unchanged and checks all 2,000 rows against the earlier baseline. Four protected-call examples have pinned traces for the local Lua worker. Their grading notes allow other source names and line offsets. The three row copies preserve sparse keys and named fields by shallow copying. The terrain lookup uses the largest populated column for the width of a sparse row. The new test assertions cover input mutation, result identity and Lua truthiness. The assistant announcement preserves the uncertainty about pickup without promising another update.

The [third quality sample](../../data/sft_sample_review_v3/sample.md) includes 25 fresh rows per dataset, covering all 17 categories. After excluding the pilots and 325 previously sampled, checked or edited expansion IDs, 1,475 rows were eligible. All 50 passed standard checks. Independent review recommends 33 unchanged, six prompt revisions, nine answer or test revisions and two grading-only changes. The [17 proposed changes](../../data/sft_sample_review_v3/queue.jsonl) remain separate from the v4 exports. The reports include private grading material and should stay out of training.

## Reviewed expansion v5

The [v5 review](../../data/sft_reviewed_v5/review.md) records all 17 corrections from the third sample. The [Lua](../../data/sft_reviewed_v5/lua_sft/candidates_1000/candidates.jsonl) and [assistant](../../data/sft_reviewed_v5/assistant_sft/candidates_1000/candidates.jsonl) exports each contain 1,000 conversations. Eight Lua conversations and seven assistant conversations changed. E199 and P102 changed only in private grading data. The original v4 exports and sample queue remain available for comparison.

Rebuild offline with the v4 bundles, original sample queue, [v5 ledger](../../data_build/sft_review/expansion_v5.json), tokenizer and Lua worker in place.

```sh
.venv/bin/python scripts/apply_sft_review_v5.py --workers 8
.venv/bin/python -m pytest tests/test_*sft*.py
```

The build checks that the other 1,983 rows and graders match v4. It [rechecks all 50 sampled rows](../../data/sft_reviewed_v5/sample_after.jsonl), including the histogram iteration order and the loan search that clears a matched code. A sentence-count rule checks the short reception notes and pawn explanation. This rule handles common titles and times but cannot judge meaning. The [full validation report](../../data/sft_reviewed_v5/sft_validation/all/report.md) retains the 68 earlier expansion signals and 12 pilot grading notes. No required check failed.

## Luna review of the remaining v5 examples

The [review report](../../data/sft_luna_v5/review.md) covers 684 Lua and 741 general assistant examples. The [review script](../../scripts/review_sft_luna.py) excludes the 200 pilots and 375 expansion IDs from previous reviews, targeted checks and correction ledgers. Each of the three reviewers received 475 unique IDs. A second pass checked the findings and looked for recurring issues, including missing follow-up criteria.

The [full ledger](../../data/sft_luna_v5/review.jsonl) and [action queue](../../data/sft_luna_v5/queue.jsonl) contain messages and private grading data. Line numbers refer to the v5 cumulative exports. The decisions are recommendations. The review does not edit or approve the training data.

To rebuild the reports from the local reviewer decisions, run `.venv/bin/python scripts/review_sft_luna.py`. The script checks the numbered inputs against v5, requires exactly one decision per assigned ID, applies the second-pass notes from `rechecks.tsv` and replays the Lua checks. The `--prepare` option only writes the numbered inputs. Neither command calls a model.

## Reviewed expansion v6

The [v6 report](../../data/sft_reviewed_v6/review.md) covers all 124 IDs in the Luna queue. The [Lua candidates](../../data/sft_reviewed_v6/lua_sft/candidates_1000/candidates.jsonl) have 47 revised conversations. The [assistant candidates](../../data/sft_reviewed_v6/assistant_sft/candidates_1000/candidates.jsonl) have 32 revised conversations and 45 private grading changes. Each cumulative export includes 1,000 rows. Its last 900 rows also appear in the corresponding expansion export. Use the candidate messages for training and keep private checks and reports separate.

The [correction ledger](../../data_build/sft_review/expansion_v6.json) pins the original queue and all four v5 manifests. Rebuild locally with the v5 bundles, queue, tokenizer and Lua worker available.

```sh
.venv/bin/python scripts/apply_sft_review_v6.py --workers 8
.venv/bin/python -m pytest tests/test_*sft*.py -o addopts='' -q
```

The [replay script](../../scripts/apply_sft_review_v6.py) verifies every targeted record against the original queue and checks that all other records stay unchanged. It replays 17 Lua counterexamples and four explanation traces. On all 39 multi-turn examples, the follow-up checks must reject the first answer even with the duplicate-reply guard disabled. The [full validation](../../data/sft_reviewed_v6/sft_validation/all/report.md) retains 68 earlier expansion findings and 12 pilot notes. These are reviewed candidates, and passing automated checks does not guarantee semantic correctness.

## Reviewed exports v7

The [v7 review](../../data/sft_reviewed_v7/review.md) addresses the 80 remaining Lua findings. The [Lua](../../data/sft_reviewed_v7/lua_sft/candidates_1000/candidates.jsonl) and [general assistant](../../data/sft_reviewed_v7/assistant_sft/candidates_1000/candidates.jsonl) training files and record metadata are byte-identical to v6. Private Lua checks changed for 12 pilot and 68 expansion examples. No assistant checks changed.

The [ledger](../../data_build/sft_review/expansion_v7.json) pins the source manifests, original queue and reviewed fixtures. The [rebuild](../../scripts/apply_sft_review_v7.py) reproduces the original findings, validates all 2,000 rows, verifies the saved files and records [before and after results](../../data/sft_reviewed_v7/reviewed.jsonl).

- Seven primary tests exercise missed boundaries. Six sorting tests check that an element never sorts before itself.
- Two empty-input tests use a Lua metatable to detect the first attempted element read. This distinguishes the requested early return from a loop over an empty list.
- Four explanation prompts intentionally fail. The pinned Lua worker must produce the reviewed runtime error and run the corrected snippet successfully with the expected output.
- In 61 cases, switching between a strict and inclusive comparison preserves the specified result. For example, when two keys must already differ, changing `<` to `<=` has no effect. The original variant still runs. A separate reversal at the same comparison must fail an assertion. Changes to reviewed messages or fixtures invalidate the review. Unreviewed survivors still enter the queue.

Run locally with the original v6 bundles and validation queue, tokenizer and Lua worker. Use a separate output directory to compare a fresh strict run with the saved report.

```sh
.venv/bin/python scripts/apply_sft_review_v7.py --workers 8
.venv/bin/python scripts/validate_sft.py --data-root data/sft_reviewed_v7 --scope all --strict --out data/sft_reviewed_v7/strict
.venv/bin/python -m pytest tests/test_*sft*.py -o addopts='' -q
```

The [cumulative](../../data/sft_reviewed_v7/sft_validation/all/report.md) and [expansion](../../data/sft_reviewed_v7/sft_validation/expansion/report.md) queues have no open findings. The checks cover specific examples and failure modes. They cannot guarantee the correctness of every response.

## Diversity audit

Run the [offline audit](../../scripts/audit_sft_diversity.py) from the project root. The default input is v7. Supply `--root` for another reviewed export with both `candidates_1000` bundles, or `--out` to write the reports elsewhere.

```sh
.venv/bin/python scripts/audit_sft_diversity.py
.venv/bin/python -m pytest tests/test_sft_diversity.py
```

The script checks both manifests, checksums, tokenizer, Lua worker and row alignment through the validation loader. It compares every unordered pair, including pairs across datasets. Only conversation text contributes to similarity scores. Family and intent metadata describe the matches. No text leaves the machine. The dense matrices are sized for the current 2,000 rows. Use a blocked or sparse implementation before scaling to 40,000.

Start with the [report](../../data/sft_reviewed_v7/diversity/report.md) and [groups](../../data/sft_reviewed_v7/diversity/groups.csv). Filter groups by `solution_shape` to review one set of related implementations at a time. For `family` groups, `family_pairs` counts matches within that family. The [pair queue](../../data/sft_reviewed_v7/diversity/pairs.csv) lists each pair once, with stronger structural evidence first and cross-family matches first within each priority. Join either ID to the [row index](../../data/sft_reviewed_v7/diversity/rows.csv) to locate the one-based line in the corresponding candidates file. The [summary](../../data/sft_reviewed_v7/diversity/summary.json) includes source hashes. Exclude these files from training.

### Interpreting the signals

- **Inspect** covers exact context matches including earlier assistant turns, and Lua solutions of at least 16 tokens with equal normalized sequences. The Lua scanner drops comments, numbers identifiers by first appearance and retains operators, keywords and common library calls. `renamed_solution` preserves literal values. `changed_literals` also abstracts numbers and strings. Field names, scope, quotation style and test data can change behavior even when sequences look alike.
- **Compare** covers weaker signals. Lua solution and pasted code scores use cosine similarity on counts of four consecutive normalized tokens, with masked literals and a 16-token minimum. The thresholds are 0.90 for solutions and 0.92 for pasted code. A sentence preceding a fenced solution is excluded from the code comparison.
- **Text** uses cosine similarity on TF-IDF weighted words and adjacent word pairs. User turns are combined, with fenced Lua removed. The prompt and non-code final-answer thresholds are 0.62 with minimum lengths of eight and twelve words respectively. For prompts with pasted Lua, a wording or topic match also needs input code similarity of at least 0.55. Groups separately track five-word openings and endings seen at least five times, plus identical answers including short outputs.
- **Shared themes** use latent semantic analysis on the prompt matrix. The audit omits the first component and uses the next 128. A match needs cosine of at least 0.88 in that space and 0.20 in the original space, with the same prompt length and pasted-code safeguards. This corpus-based method can miss paraphrases and overrate boilerplate. Scores depend on the input population.

Thresholds are review heuristics. A matched pair can teach two different bugs, and one example can occur in many pairs. Review each group for differences in the requested behavior, edge cases and solution strategy before deciding which examples to retain.

### V7 spot checks

- Seven adjacent-difference implementations including I115 and I145 share one normalized solution. These are strong candidates for diversification. The nine literal replacement test prompts in lua-T-4 also match in all 36 pairings. Compare the edge cases before consolidating them.
- F01 and F217 share a solution but diagnose different failures. One loses a stored false value and the other adjusts a score incorrectly. E07 and E153 start with similar sorting code but request different edits. Preserve useful contrasts like these.
- GA-E135 and GA-E165 both ask for a Friday deadline at 5 PM with nearly identical instructions. GA-E125 adds a conflicting earlier time. Prefer variants with a meaningful distractor when reducing repetition.

## Lua diversity review v8

Three Luna reviewers each inspected 16 of the 48 repeated solution groups in v7. The [decision ledger](../../data_build/sft_review/expansion_v8.json) covers all 130 affected IDs. It records the reasons for retaining or replacing examples, the new prompts and answers, and their private checks. Codex reviewed the combined batches and supplied additional replacement tasks where drafts still overlapped. The [review report](../../data/sft_reviewed_v8/review.md) lists decisions by group.

| Batch | Groups | Replaced |
|---|---:|---:|
| A | 16 | 25 |
| B | 16 | 24 |
| C | 16 | 24 |

The [replay script](../../scripts/apply_sft_review_v8.py) checks v7 source hashes, recomputes the original groups, and rejects edits outside the review or any replacement that still shares a normalized Lua solution shape. It retains IDs, positions, intents and response formats. For each new task it rebuilds metadata and checks, links the old conversation by digest and assigns a new family. Related operations such as encoding and decoding the same framing format share a family. Seven reused IDs require a new independent Lua probe tied to the replacement by digest. Earlier versions continue to run the original probes.

Run from the project root with the v7 bundles, tokenizer and pinned Lua worker available locally.

```sh
.venv/bin/python scripts/apply_sft_review_v8.py --workers 6
.venv/bin/python -m pytest tests/test_*sft*.py -o addopts='' -q
```

The script validates each batch separately and checks all 2,000 conversations before exporting. It reads both export scopes back, verifies that assistant files are byte-identical to v7 and runs a fresh [diversity audit](../../data/sft_reviewed_v8/diversity/report.md). Use the [Lua](../../data/sft_reviewed_v8/lua_sft/candidates_1000/candidates.jsonl) and [assistant](../../data/sft_reviewed_v8/assistant_sft/candidates_1000/candidates.jsonl) message files for training. Keep records, private checks and review decisions separate. The new rows replace old IDs, so combining v7 and v8 as additional data would double-count most of the corpus.

## Lua and assistant diversity review v9

The [v9 replay](../../scripts/apply_sft_review_v9.py) selects the 90 Lua pairs marked `similar_solution` and the 77 assistant pairs marked `shared_theme` in the [v8 audit](../../data/sft_reviewed_v8/diversity/pairs.csv). It groups pairs that share an ID so each conversation receives a single decision. Three Luna reviewers examined the original requests, responses and grading material. Codex checked the combined drafts against the source contracts and other examples, revised the drafts and supplied additional tasks where needed.

| V8 selection | Pairs | Groups | Unique rows | Replaced | Retained |
|---|---:|---:|---:|---:|---:|
| Lua solutions | 90 | 37 | 95 | 34 | 61 |
| Assistant themes | 77 | 23 | 71 | 40 | 31 |

The [ledger](../../data_build/sft_review/expansion_v9.json) binds the decisions to the v8 audit and source manifests. It includes private grading material. The [review report](../../data/sft_reviewed_v9/review.md) summarizes each group and [decisions.csv](../../data/sft_reviewed_v9/decisions.csv) maps all 167 pairs to review decisions. Related implementation and test-writing examples for rotation and interleaving share family IDs.

Run the following with the local v8 bundles, audit, tokenizer and pinned Lua worker.

```sh
.venv/bin/python scripts/apply_sft_review_v9.py --workers 6
.venv/bin/python -m pytest tests/test_*sft*.py -o addopts='' -q
```

The three batches contain 16 Lua examples from the test-focused groups, 18 other Lua examples and 40 assistant examples. Each batch runs separately before [full validation](../../data/sft_reviewed_v9/sft_validation/all/report.md) and a new [diversity audit](../../data/sft_reviewed_v9/diversity/report.md). Topic scores use the entire corpus and may change for untouched pairs. Retained pairs can teach different requirements, including handling a false value versus a missing value, or diagnosing a bug versus implementing the requested behavior from scratch.

Use the [Lua](../../data/sft_reviewed_v9/lua_sft/candidates_1000/candidates.jsonl) and [assistant](../../data/sft_reviewed_v9/assistant_sft/candidates_1000/candidates.jsonl) message files together as the v9 pool. They supersede v8 under the same IDs. Exclude checks, ledgers and reports from training.
