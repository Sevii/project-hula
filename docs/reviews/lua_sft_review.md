# Review of the 100 Lua SFT examples

**Use the reviewed copy for the pilot.** It preserves all 100 IDs and the [planned task counts](../../LUA_SFT_PLAN.md). The original generator marked 85 rows as passing execution. Independent checks still found arithmetic errors, compatibility issues and tests that accepted faulty implementations.

The [reviewed conversations](../../data/lua_sft/reviewed_v1/candidates.jsonl), [private checks](../../data/lua_sft/reviewed_v1/checks.jsonl), [per-ID decisions](../../data/lua_sft/reviewed_v1/reviews.jsonl) and [manifest](../../data/lua_sft/reviewed_v1/manifest.json) are local, Git-ignored files. The original [pilot](../../data/lua_sft/pilot/candidates.jsonl) and its cache are unchanged. The review folder is a separate snapshot. Re-running the generator on the pilot will reproduce the original candidates.

| Decision | Rows | Meaning |
|---|---:|---|
| Keep | 70 | Original conversation and grading material retained |
| Check | 5 | Only the private checks changed |
| Prompt | 14 | Clarified the user request while retaining the answer |
| Answer | 11 | Updated the answer and, where necessary, the prompt or checks |

## Findings that affected answers

| IDs | Evidence from the original | Decision |
|---|---|---|
| I18, I29, I30 | The median of two maximum integers was −1. The largest gap in `{math.mininteger, 0, 1}` was reported as 1 at position 2. Converting 2 × 10¹⁸ degrees produced negative temperatures. | Changed the order or type of arithmetic and added boundary tests. These are extreme numeric inputs. |
| E11, E13 | The replacement subscription function returned one value where the original returned zero. Calling the revised timer with no arguments raised an arithmetic error. | Interpreted compatibility as preserving existing calls and their return counts. Made that requirement explicit in both prompts. |
| T06, T07, T08 | The tests accepted a cache that ignored reads, a function that rounded the float immediately below 0.5 up to 1 and a tokenizer that missed vertical tabs and form feeds. | Added cases that distinguish these behaviors. Corrected two rounding references and one tokenizer reference. |
| F02, P09, X02 | The user gave away the diagnosis. The loop produced the same trace under a pre-test interpretation. The string-building explanation overgeneralized the cost and left the trailing comma implicit. | Improved how the three examples teach the requested behavior. |

**The grader needs its own tests.** E13 originally ran the proposed timer with unit steps only. Its other checks defined new timers inside the test itself, so the unchanged starting solution passed. The revised checks exercise the actual function with zero, fractional and overshooting steps. For E02 and E08, correct behavior alone cannot establish that the implementation uses a stack or a dispatch table. Both structural requirements were inspected directly.

## Verification and limits

- Replayed all 85 executable examples in the [isolated Lua 5.4 worker](../../scripts/lua_worker.mjs) before and after review. Added fresh checks for 65 implementations, fixes and edits. Five original answers failed those checks. All 65 revisions or retained answers passed.
- Tested each of the ten test-writing answers against an additional faulty implementation. Seven original answers caught it. All ten reviewed answers did. Checked all ten traces against explicit expected strings, preserving tabs and blank lines. Read all ten explanations and five clarifications against their rubrics.
- The reviewed set has 100 distinct user prompts. P02 and P03 correctly produce the same two lines for unrelated programs. Keep both. The Hula tokenizer round-tripped all messages. Totals are 10,435 prompt tokens and 9,394 answer tokens including EOS. The longest conversation has 630 tokens.
- For each version, searched all 100 prompts and the 83 answers of at least 80 characters after whitespace normalization against 134 local Track A and 9,402 Track B documents. Found no complete matching passage. Hula's secret patterns had no hits. Short answers, paraphrases and other pretraining sources remain outside that overlap check.
- The generator labeled 98 examples easy and two medium. In 61 original prompts the user explicitly mentions Markdown or fences. Before the 1,000-example milestone, add more natural requests, multi-step edits and contrasting constraints. Keep these training tasks out of evaluation. No held-out score or training result is implied by this content review.

## Decisions by example

Each row names the highest level of change. The JSONL decisions list all changed fields and the corresponding line of the original conversation file. A kept row can still have a new independent probe in the separate review material.

### Implement

| ID | Decision | Evidence or change |
|---|---|---|
| I01 | Keep | Equal keys stay in the upper partition. Empty outputs are distinct tables. |
| I02 | Prompt | The check expected an error on an empty separator. Made that visible in the request and checked overlapping literal delimiters. |
| I03 | Keep | Interleaving two counters starting at the same value showed independent state. |
| I04 | Keep | Totals stayed integral and opposite quantities cancelled for representable amounts. |
| I05 | Prompt | The tests skipped a nil value before a later value. Specified first non-nil value while retaining false. |
| I06 | Keep | An insertion after tied references preserved the original array and its objects. |
| I07 | Prompt | The tests called M.new() without naming the constructor in the request. Specified it and checked isolation across queues. |
| I08 | Keep | A pair beginning with false was yielded, and an exhausted iterator stopped. |
| I09 | Keep | The first differing UTF-8 byte and the first missing byte both use one-based offsets. |
| I10 | Keep | Durations beyond 999 hours retain their full width and valid minute and second fields. |
| I11 | Check | Both invalid returns must be present. Added an arity check because assignment alone pads missing results with nil. |
| I12 | Keep | A chain of touching intervals collapsed without changing the input pairs. |
| I13 | Keep | Mixed case, a zero byte and non-ASCII input contributed only the expected ASCII letters. |
| I14 | Keep | A shared prefix containing a zero byte survived intact. |
| I15 | Keep | Empty labels, case changes and separated repeated runs stayed distinct. |
| I16 | Keep | Interleaved stacks preserved false and zero using the promised dot-call interface. |
| I17 | Prompt | The grader expected zero size to throw. Specified that rejection rule and checked independent one-element batches. |
| I18 | Answer | Adding two maximum integers wrapped to −2 and the median became −1. Revised the midpoint calculation and checked opposite extremes and large floats. |
| I19 | Keep | Checked 2,400 positive index and width combinations by reconstructing each original index. |
| I20 | Prompt | The grader supplied non-booleans. Specified arbitrary feature values and exact true matching, then checked mixed ASCII names. |
| I21 | Keep | Eleven repeated coin, coin, push sequences granted exactly eleven entries. |
| I22 | Keep | Negative zero used the error path and negative fractional division succeeded. |
| I23 | Keep | Confirmed zero is emitted once when reached and repeated calls remain exhausted. |
| I24 | Keep | A thin cross had positive overlap. Contact along a horizontal edge did not. |
| I25 | Keep | Flattening retained false, zero and the identity of a nested object. |
| I26 | Keep | Duplicate tags collapse within a record, including empty-string tags and ID zero. |
| I27 | Keep | Editing the returned snapshot left the original log intact. |
| I28 | Prompt | A Unicode character can take multiple bytes. Made the one-byte pad and byte-width requirement explicit. |
| I29 | Answer | The gap from the smallest integer to zero wrapped negative, incorrectly choosing the next pair. Compared integer differences as unsigned and handled unrepresentable positive gaps. |
| I30 | Answer | Both conversions wrapped for large positive integer input. Moved division or floating-point promotion ahead of multiplication and checked global state. |

### Debug and fix

| ID | Decision | Evidence or change |
|---|---|---|
| F01 | Check | Added table identity, input preservation and a one-result nil fallback check. |
| F02 | Answer | The user supplied the diagnosis and the answer mostly gave advice. Moved the cause into the requested explanation and checked adjacent removals. |
| F03 | Keep | The wrapper kept exactly one result even with empty input and embedded zero bytes. |
| F04 | Keep | Interleaved saved callbacks retained the correct receivers with zero, negative and omitted steps. |
| F05 | Keep | A literal percent sign matched and misses still returned one nil. |
| F06 | Keep | Separate bags did not share mutations, including named fields on their item tables. |
| F07 | Prompt | The starting code could raise an arithmetic error as well as miss later values. Corrected the symptom and checked sparse entries beyond the requested limit. |
| F08 | Keep | Repeated zero-valued group keys accumulated independently and cancellation preserved the key. |
| F09 | Prompt | The checks assumed a zero limit was allowed. Made zero explicit and tested success on the last allowed attempt. |
| F10 | Keep | A four-byte character and a combining sequence confirmed the requested code-point boundary. |
| F11 | Keep | Equal keys never precede themselves. Negative scores with name ties sorted correctly. |
| F12 | Keep | Separate memoized predicates cached false independently for the same input. |
| F13 | Keep | Unknown casing, numbers and tables yielded nil rather than a truthy flag. |
| F14 | Keep | Multiple handlers registered during one dispatch waited until the next dispatch. |
| F15 | Prompt | Specified a matching value count for nonempty substitutions. Checked escaped percent signs, literal replacement text and false. |
| F16 | Keep | A failing first field followed by a passing field still returned false. |
| F17 | Keep | An injected fetch returning false ran once across repeated calls. |
| F18 | Keep | Distinct tables with equal signed coordinates matched, while swapped coordinates differed. |
| F19 | Check | Added arity and identity checks for a successful nil result and a thrown false value. |
| F20 | Prompt | Specified empty input and interior blank records. Verified a leading blank and an unterminated last record. |

### Change and refactor

| ID | Decision | Evidence or change |
|---|---|---|
| E01 | Keep | Mixed booleans and numbers retained conversion behavior with a custom separator. |
| E02 | Keep | The original recursion also passed the behavior tests. Inspected the replacement for an explicit stack and reverse pushes, then checked mixed leaves. |
| E03 | Keep | Returned exactly one string with a final newline. The worker observed no printed output. |
| E04 | Keep | A predicate rejecting equal inputs took precedence over equality and received arguments in order. |
| E05 | Prompt | The grader required the name new_stopwatch. Added it to the prompt and checked repeated start, stop and restart. |
| E06 | Check | Added exact counts for one success value and three error values. |
| E07 | Check | The single-record fixture was a map with no array entries. Replaced it with a one-element list and checked record identity. |
| E08 | Keep | The old conditional also passed the behavior tests. Inspected the new dispatch table and checked case-sensitive unknown commands. |
| E09 | Keep | The string replacement path retained captures and one return value. The callback contract covers patterns without captures. |
| E10 | Prompt | Defined the limit as optional argument three with an unlimited default. Checked a false match with no extra iterator reads. |
| E11 | Answer | The original subscribe returned no values. The answer added a result. Preserved its arity and made only unsubscribe return the list. |
| E12 | Keep | The packed result retained a leading false, interior nils and a trailing nil with the exact count. |
| E13 | Answer | The answer broke tick() and the grader tested two substitute functions. Preserved the one-unit default and tested real zero, fractional, threshold and overshoot calls. |
| E14 | Keep | Repeated iterator calls remained exhausted and internal tabs survived literal space tokenization. |
| E15 | Keep | Strict mode accepted a known field with value false and did not mutate the base. |

### Write tests

| ID | Decision | Evidence or change |
|---|---|---|
| T01 | Keep | The assertions caught an implementation rejecting all negative positions as well as incorrect wrapping at zero. |
| T02 | Keep | Detected both an exclusive lower bound and an inclusive upper bound. |
| T03 | Keep | Detected a dropped empty child table and a shallow alias. Mutations were checked in both directions. |
| T04 | Keep | Detected a missed literal percent as well as accidental double escaping. |
| T05 | Keep | Detected both stopping on false and silently skipping false. |
| T06 | Answer | The original assertions missed a cache that refreshed on writes alone. Added an eviction immediately after a read that must change recency. |
| T07 | Answer | Both supplied references rounded the float immediately below 0.5 to 1. Fixed both references and added boundary assertions for both signs. |
| T08 | Answer | The two references disagreed on vertical tabs and form feeds. Aligned whitespace handling and added both separators to the answer. |
| T09 | Keep | Repeated finishes triggered only the first result. A callback firing again with the original value was detected. |
| T10 | Keep | Detected minute 60 in addition to trailing junk, incorrect widths and invalid input types. |

### Predict output

| ID | Decision | Evidence or change |
|---|---|---|
| P01 | Prompt | Specified the final newline rule explicitly. Leading and trailing blank lines are significant and must survive serialization. |
| P02 | Keep | Rebinding the first variable left the mutation visible through its alias. The two printed numbers are correct. |
| P03 | Keep | Only the final call expanded. Sharing the same two-number output as P02 is valid for a different question. |
| P04 | Keep | The closure printed the updated binding rather than a snapshot from construction. |
| P05 | Keep | The fallback supplied missing fields and reappeared after the override was removed. |
| P06 | Keep | Both resume results contained a success flag and a value separated by a tab. The final state was dead. |
| P07 | Keep | Both captures were printed separately and the surrounding log text was excluded. |
| P08 | Keep | Floor division and a positive remainder reconstructed the negative dividend. |
| P09 | Answer | Initially the trace could not distinguish pre-test and post-test loops. Started at the threshold so the single printed line demonstrates execution before the condition. |
| P10 | Keep | The local initializer read the outer value and the inner binding left it unchanged. |

### Explain and review

| ID | Decision | Evidence or change |
|---|---|---|
| X01 | Keep | Correctly distinguishes local declaration scope from assignment and allows an existing outer binding. |
| X02 | Answer | Qualified the quadratic cost for similarly sized fragments and retained the trailing commas in the suggested join. |
| X03 | Keep | The distinct sentinel is storable and comparable after deleting a field with nil. |
| X04 | Keep | Correctly recommends sorting the supplied string keys before reading values in order. |
| X05 | Keep | The returned table shares the module counter through require. A factory isolates state for callers. |
| X06 | Keep | Correctly separates raw lookup from the fallback and gives both observed values. |
| X07 | Keep | Accurately explains how retaining references to a reused result changes earlier observations. |
| X08 | Keep | The vertical bar is literal in Lua patterns. The proposed separate matches handle these two words. |
| X09 | Keep | Correctly limits multiple-value expansion to the last expression and explains the parenthesized call. |
| X10 | Keep | The example has five bytes and four code points. The answer distinguishes these from displayed characters. |

### Clarify

| ID | Decision | Evidence or change |
|---|---|---|
| C01 | Keep | The question isolates which record should win for an overlapping customer ID. |
| C02 | Keep | The question identifies the unit needed to interpret the timestamp. |
| C03 | Prompt | The request referred to a missing script. Supplied a short example using a host-dependent library so the runtime question is actionable. |
| C04 | Keep | Movement rules and diagonal cost change the appropriate grid metric. |
| C05 | Keep | The question resolves month and day order for an ambiguous date. |
