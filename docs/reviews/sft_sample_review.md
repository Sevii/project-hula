# Sample review of the two 900-example expansions

**I would keep 99 of the 120 sampled conversations as written and revise 21 before training.** Seven of those 99 need changes to the private grading notes. These are review recommendations. Both candidate pools and the original pilots are unchanged.

| Dataset | Keep as is | Grading note only | Revise prompt | Revise answer or test | Total |
|---|---:|---:|---:|---:|---:|
| Lua | 48 | 0 | 6 | 6 | 60 |
| Assistant | 44 | 7 | 2 | 7 | 60 |
| **Total** | **92** | **7** | **8** | **13** | **120** |

[Read all 120 conversations with decisions](../../data/sft_sample_review/sample.md) or [open the machine-readable ledger](../../data/sft_sample_review/review.jsonl). Each row has one primary decision. A prompt revision can require updating its answer and grader as well.

## How I sampled

I used only the new [Lua](../../data/lua_sft/expansion_900/candidates.jsonl) and [assistant](../../data/assistant_sft/expansion_900/candidates.jsonl) rows. Within each primary intent I sorted the IDs by SHA-256 of `hula-review-v1:` followed by the ID and selected the lowest one in 15. This covers all 17 categories, including six two-turn conversations. The 120 conversations contain 126 assistant replies. I read each request and answer, checked the relevant criteria, and ran the tests below. The earlier model screen marked all 120 as acceptable. The sample includes related task variants, so these counts should not be extrapolated to all 1,800 new rows.

All 51 executable Lua examples passed their original checks. I added one probe per implementation, fix and edit. Three of the 39 failed. Five of the six test-writing replies caught a new faulty implementation. All six output predictions matched execution. I also ran the six explanation snippets and checked their behavior against the prose. In the assistant sample, all six extraction targets and six JSON values passed their machine checks. The history-array task below still needs clearer wording.

## Lua decisions

| ID | Decision | Evidence and recommended change |
|---|---|---|
| I227 | Answer | With loans A, STOP, B, successive calls yield A, nil, B. The original test puts the marker last. Retain a stopped flag and test repeated calls with a loan after the marker. |
| E111 | Answer | A custom key returning false falls through to the track name. Branch on whether the callback exists before calling it. Test a false key and a name that must no longer match. |
| E150 | Answer | Moving an event with a title drops its title. Shallow-copy all fields, then update room and minute. Add a fixture with an extra field. |
| T178 | Answer | The tests accept a faulty function that passes through every non-boolean argument except nil. Add `assert(sensorEnabled(-1, "yes") == false)` to exercise the promised fallback. |
| X130 | Answer | The snippet prints 2 followed by 1 on the same line. Correct the premise and explain that only a call in the final list position can expand to all results. |
| C143 | Answer | The user already requested a stable sort. Preserve original order for equal z-index values, using the original index as a tie-breaker. For a clarification example, remove the stability requirement and ask for a tie policy. |
| I201 | Prompt | Only the hidden fixture specifies that the offset field is `minute` while the duration is `minutes`. Show the record shape. |
| F217 | Prompt | The original already returns the fallback for absent teams. It incorrectly adds one to an existing score. Correct the bug description. |
| F170 | Prompt | The request puts the replacement before the explanation, while the example explains first. Ask for a one-sentence explanation followed by one code block. |
| F228 | Prompt | The original copies key-value pairs unchanged. It does not map each key to itself. Specify distinct input values or define collision behavior. |
| F260 | Prompt | The user never names the record fields. Specify string device IDs and integer readings using `device` and `value`, or revise the answer to avoid collisions from concatenating arbitrary strings. |
| T127 | Prompt | The opening asks for an implementation and the ending requires assertions only. Start with “Write tests for tile_totals(entries)” and keep the contract. |

**Targeted follow-up outside the sample.** I checked the eight remaining iterator tasks after seeing I227. I257 explicitly forbids advancing past the stopping point but yields 2 after stopping on 4 in the sequence 1, 4, 2 with a limit of 3. Hold I257 too. I167 and I317 also yielded a later item after nil. Clarify whether they promise permanent exhaustion on subsequent direct calls. I107, I137, I197, I287 and I347 passed the follow-up checks. I197 correctly skips ineligible records before returning a later match. These eight rows do not enter the counts above.

## General assistant decisions

| ID | Decision | Evidence and recommended change |
|---|---|---|
| GA-W163 | Answer | The requested active-voice rewrite still ends with “the deadline was missed.” A neutral version is “The design review ran late, and no one flagged the delay. We missed the deadline.” |
| GA-U144 | Answer | The answer correctly treats 1,020 pounds as conditional, then invents a 2025 goal. Use “At 85 pounds per monthly cleanup, we could remove 1,020 pounds in a year.” |
| GA-C120 | Answer | A short sign-up note is possible without a deadline. The criterion also overlooks that the destination is the sheet. Draft the note directly, or change the prompt to require an unspecified deadline. |
| GA-U120 | Answer | The opening correctly says the evidence is insufficient. The final “only if” limits overcharges to two possibilities without support. Stop after recommending a comparison of the agreed booking and actual bill. |
| GA-Q221 | Answer | The definition is useful, but temperature close to dew point indicates high relative humidity. It cannot alone tell us how muggy it feels. See the [National Weather Service explanation](https://www.weather.gov/arx/why_dewpoint_vs_humidity). |
| GA-Q225 | Answer | The answer groups sand and small shells together as food for shorebirds. Explain that sifting can disturb habitat and remove the invertebrates birds eat. See [UC Santa Barbara on shorebird food sources](https://explorebeaches.msi.ucsb.edu/sandy-beach-life/birds-beach). |
| GA-Q228 | Answer | Tossing fruit together does not necessarily make mush. Use a toolbox analogy where sorting makes the right piece easier to find. |
| GA-S124 | Prompt | The reply follows the supplied labels, but the history quiz calls Norse presence in North America around 1000 CE tentative. [Parks Canada documents an authenticated settlement](https://parks.canada.ca/culture/designation/lieu-site/anse-aux-meadows). Use a genuinely uncertain claim or frame this explicitly as reproducing the source's labels. |
| GA-J173 | Prompt | “List the document versions” could mean version numbers alone. The exact target requires descriptions too. Ask for each complete history entry and remove the instruction about object keys. |
| GA-E159 | Grader | The text permits either soup or crackers. Only soup is in the first list and absent from the second. The exact check and answer already agree. |
| GA-Q174 | Grader | The user gives each slot's starting count. The reply correctly computes 8, 2 and 3. Remove the requirement to flag an inconsistency, since more parcels can arrive. |
| GA-M107 | Grader | Check that the second reply removes the group sequence and retains the other four activities in order. |
| GA-M142 | Grader | Require a shorter second message retaining the corner shop, code 4821 and deadline before 6 p.m. today. |
| GA-M146 | Grader | Require the follow-up to identify Bramble and the four-setting difference. |
| GA-M153 | Grader | Require the revised totals of 32 pantry items and two perishables after adding cereal. |
| GA-M156 | Grader | Check the follow-up announcement for Riverbend Festival, June 14 and an online sign-up instruction. |

## Reproduction

Run `uv run python scripts/review_sft_sample.py` with the local expansion files and the pinned Lua worker. The [script](../../scripts/review_sft_sample.py) verifies the input hashes, selects the sample, runs the probes and joins the decisions above to the conversations. The report and script can be tracked in Git. The two files in `data/sft_sample_review/` are local review artifacts and contain private review notes. Keep them separate from training inputs.
