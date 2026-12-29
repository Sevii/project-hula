# Loop-Fuel 10k pilot review

25 December 2026 · [Pilot plan](../../LOOP_FUEL_DATA_PLAN.md#61-five-family-pilot) · **V2 passed local review. Training awaits Quick/Mid.**

## V2 verification

Three GPT-6 Luna reviewers independently checked **10,000 training rows and 131 reserve rows** in `data/loop_fuel/pilot_10k_v2/`. The train SHA-256 is `26ffa6233acf22585d5aa78a53e64191a9e4e1162253856363f7075d3adffa84`. Rebuilding from the pinned original files produced identical training data, reserve, change ledger and manifest.

The [builder](../../scripts/generate_loop_fuel.py) changed all 154 flagged training records. Their 205 rows account for every action in the original review. The remaining 9,795 rows are byte-for-byte unchanged. Each record kept its position, family, template, depth and pairing status.

| V1 finding | Training rows changed | V2 result |
|---|---:|---|
| 29 Boolean rows matched 41 BBH questions | 39 | No expression tree matches among 250 questions |
| 62 Lua rows matched held-out programs under renaming | 78 | No matches among 6,000 ID, 6,000 OOD and 5,120 paired evaluation sides |
| Ambiguous orchard divisions | 80 | Rephrased as “Only one out of every N trees remains.” All traces and answers preserved |
| Four pairs differed by three tokens after partial dropping | 8 | Three syllogism pairs and one Lua pair replaced. Maximum gap of two tokens across all drop counts |

The replacements include both sides of each affected pair. The same checks caught three more Lua matches in the reserve. Four reserve Lua rows including one partner were regenerated, and two reserve orchard rows were reworded.

### Independent checks

- **Math and syllogisms.** Replayed 2,045 arithmetic stories and 2,026 signed logic graphs, including the answer flips and edits in 415 math pairs and 1,013 syllogism pairs. The first review script assumed that only starting facts could be swapped. Two corrected checks agreed on every pair. Luna verified 545 swaps of starting facts and 468 swaps of rule conclusions, all on an active proof path.
- **Pointers and Boolean expressions.** Walked 2,003 pointer paths and evaluated 2,003 expression trees, including 501 pairs in each family. Compared the trees with the held-out questions after stripping the prompt wrappers.
- **Lua.** A separate interpreter reproduced the answers and updates in all 2,054 programs. The 418 pairs contained 349 literal edits and 69 table swaps. The [WASM replay](../../scripts/loop_fuel/lua.py) also passed. The training and reserve sets together contain 2,036 distinct Lua programs after identifier renaming. The 18 repeated forms are internal variants. No such form matched an evaluation program.
- **Rendering.** Verified all 40,899 training trace steps and all 50,899 possible renderings with the pinned tokenizer. All 2,800 training pairs flipped the answer. The longest sequence used 473 tokens including EOS.

The [audit](../../scripts/audit_loop_fuel.py) now reports full and short-circuit Boolean work separately. Short-circuiting reduces 13,477 operations to 9,562 and visits a shallower tree on 473 rows. The report also gives the maximum target length with EOS for each family. A 40-token limit would cut off at least 901 full targets. Use the [per-family budgets](../../LOOP_FUEL_DATA_PLAN.md#61-five-family-pilot) for trace evaluation.

**Training clearance remains pending.** The expanded [contamination checks](../../scripts/loop_fuel/overlap.py) found no matches in the available frozen inputs. They check specific structural transformations and cannot rule out arbitrary equivalent rewrites. The frozen Quick/Mid file was missing locally and `popos` was unreachable. The strict audit stopped and the local report records `training_cleared: false`.

### Reproducing the review

The ignored `data/loop_fuel/pilot_10k_v2/` folder holds `changes.jsonl` with the one-based line, old and new IDs, and reason for each change. Its sibling `pilot_10k_v2_review/` holds the independent scripts and outputs, `reconciliation.json` and `row_ledger.jsonl`. From the repository root, run `bash data/loop_fuel/pilot_10k_v2_review/recheck.sh` with both pilot versions, the original action list, project Python environment, release Rust binary and Node. For training clearance run `python scripts/audit_loop_fuel.py --root data/loop_fuel/pilot_10k_v2` with the pinned Quick/Mid file present.

---

## Original v1 findings

The following sections document the original pilot and the actions that led to v2.

Three GPT-6 Luna reviewers independently checked the five families. Their programs reproduced all **10,000 answers and 40,883 trace steps**. Every one of the **2,800 twin pairs** flipped its answer. A separate comparison found **91 training rows with the same underlying problem as a held-out example**. Replacing the 84 affected JSONL records as whole units required regenerating **117 rows**, including 26 otherwise unaffected twins.

The review used `data/loop_fuel/pilot_10k/train.jsonl` with SHA-256 `c699cbd738f499be90124af34867d96c29f81be0f30700095a73a006332ad89a`. The original files are unchanged. The reviewers wrote independent checks for every row and inspected representative examples. The counts below come from programmatic checks.

### V1 evaluation overlap

The original audit passed against the available bundles using its exact, normalized, 12-word and proof-family checks. Those checks missed some short expressions and renamed programs.

| Family | Direct matches | Single records | Paired records | Rows to replace |
|---|---:|---:|---:|---:|
| Boolean expressions | 29 | 11 | 14 | 39 |
| Lua execution | 62 | 40 | 19 | 78 |
| Total | 91 | 51 | 33 | 117 |

**Boolean expressions.** We removed the prompt wrappers and compared parsed expression trees, preserving the literals, order, operators and grouping. The 29 matching trees also appear in **41 of 250 held-out BBH Boolean questions (16.4%)**. Some expressions recur in the benchmark. Both independent comparisons agreed. The matching answers agree as well. For example, pilot row `ac2a42ebb66ea4f7ba990b41873dc8d7` belongs to a matched pair.

**Lua.** We stripped the three prompt wrappers and consistently renamed local identifiers in order of first use. We confirmed a reversible name mapping and the same returned value for each match. Of the 62 unique matching training rows, 47 match `val_id`, 40 match `val_pairs`, and 25 match both. **None match D4 `test_ood`** under this comparison. The matched subfamilies are 39 numeric loops, 12 table walks, seven local functions, three truthiness examples and one local-state example. Pilot row `afe5ea552dde931314514078ecede3c2` is one example.

Simple synthetic tasks can coincide by chance. The concern is whether the benchmark tests unseen problems. V2 excludes these forms during candidate selection and audit while preserving the original quotas and sealed evaluations.

**Remaining audit gap.** The frozen Quick/Mid manifest was unavailable locally and `popos` was unreachable. The strict audit stopped as expected. Run the full audit on the replacement build with that manifest present. The overlap counts above cover only the available evaluation data.

### V1 independent verification

| Family | Rows | Pairs | Checks |
|---|---:|---:|---|
| Word math | 2,000 | 400 | Parsed story events, exact integer divisions, arithmetic after each event and single-quantity edits |
| Syllogisms | 2,000 | 1,000 | Reconstructed signed graphs, traversed the query path, checked negation, template assignments and the two-clause swaps |
| Pointers | 2,000 | 500 | Walked every hop, checked the terminal node and verified each redirect changed one active edge |
| Boolean expressions | 2,000 | 500 | Evaluated the tree bottom-up and checked reductions, depth and one-literal flips |
| Lua execution | 2,000 | 400 | Ran a separate Python interpreter for the generated subset and checked 334 literal changes and 66 table swaps |

Replaying the Rust seeds matched all 2,000 Lua rows to D1–D3 candidates (656 D1, 916 D2, 428 D3). The first matching candidate's operation count differs from trace length on 660 rows. The helper-call and builtins conventions account for the distinction. Keep source bucket and trace length separate in future exports.

The frozen tokenizer round-tripped every rendering at all **50,883** possible drop positions, including full and zero traces. All step lengths were 2–6 tokens. All prompts were unique after tokenization. No reserve prompt repeated a training prompt. The longest sequence was 473 tokens including EOS.

### V1 smaller findings

- **Wording.** In 80 orchard rows across 66 records the phrase “One tree in 2 remains” or a similar variant makes division awkward to read. Use “Only 1 out of every 2 trees remains” with the appropriate divisor. Recheck both twins after editing. The current arithmetic is correct.
- **Intermediate lengths.** All pairs meet the two-token tolerance at the full and direct endpoints. Four pairs reach a three-token difference during partial dropping. The one-based JSONL lines are 1167 (Lua) and 1348, 1999 and 5907 (syllogisms). Size each batch for the longer twin at the chosen drop count. If the tolerance must hold throughout the schedule, resample these four pairs.
- **Depth.** Standard left-to-right short-circuit evaluation can skip some reductions on 1,148 Boolean rows. It can answer 94 with one operator, including 12 labeled depth six. The complete reductions are correct. Report structural depth and actual work separately in depth experiments.
- **Trace generation limits.** Full targets, excluding EOS, reach 165 tokens on Boolean tasks, 48 on Lua, 38 on math, 29 on pointers and 22 on syllogisms. A blanket 40-token generation cap would truncate 900 correct targets. Set the evaluation budget by family and leave space for EOS.

### V1 local review files

The private working files are under `data/loop_fuel/pilot_10k_review/`. The directory is ignored by Git. No held-out question text is included in the action lists.

- `decisions.jsonl` contains all 10,000 row IDs, one-based group lines, twin sides, measured lengths and recommendations.
- `replace_groups.jsonl` contains 84 whole records. It identifies each matched row and any partner that needs to stay with it.
- `actions.jsonl` also includes wording and length advisories. The 154 records cover 205 rows in total. The remaining 9,795 rows have no individual action.
- `summary.json`, `structure.json`, `rendering.json` and `lua_candidates.jsonl` contain the counts and supporting details.

These files document the original baseline. Use the v2 commands above for current checks.
