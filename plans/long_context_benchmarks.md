# Hula benchmarks for longer contexts and 100–300M models

**First implementation available.** The [1,000-episode development trial](../docs/context_trial.md) implements a subset of this plan in [Hula's context runner](../shared/evaluation/context/). It has live and fixed conversations, synthetic reading, a reviewed-book importer and interactive Lua, Bash and SQLite workers. The [three-checkpoint queue job](../queues/mantis_context_trial.yaml) targets final M5 EMA weights. Use the trial guide for executable commands. The larger release, full book pipeline and additional diagnostics below remain proposals.

Keep one common set of short cases for today's models and add longer cases as checkpoints support them. The research question is how parameter count, recurrence and external actions affect the smallest model that can complete a sustained task.

**First milestone.** Run the workshop conversation through both legal room choices, grade a book question and its synthetic counterpart, and solve the same retry investigation with Lua, Bash and SQLite. Reproduce all scores from saved turns before scaling up data generation.

| Suite | Primary evaluation | Diagnostic comparison | First deliverable |
|---|---|---|---|
| [1. Conversation](#1-conversations-with-consequences) | Complete an evolving user request | Fixed histories versus live choices | Branching workshop simulator |
| [2. Reading](#2-reading-real-books-and-synthetic-passages) | Answer from a real or generated text | Whole passage versus selected evidence | Reviewed Luna questions and solver-verified passages |
| [3. Sandbox](#3-interactive-lua-bash-and-sqlite) | Investigate a filesystem or database | Same records in three interfaces | Reproducible read-only episode runner |

Start with [the shared runner](#6-shared-implementation) and follow [the rollout checklist](#9-delivery-order-and-release-checks). [Experiment design](#4-scaling-the-experiment), [sampling](#5-data-splits-and-run-sizes) and [reporting](#7-scoring-and-comparisons) apply across all three. Keep [training and future extensions](#8-training-reuse-and-future-extensions) separate from the first release.

## 1. Conversations with consequences

Give the user a continuing goal. Each user message requests useful work. The model makes a choice, answers a question, asks for missing information or revises a previous recommendation. A later request depends on facts distributed across the conversation. The model sees only the conversation. The evaluator maintains a separate record of facts, proposals, accepted decisions, outstanding questions and superseded information.

### Worked case — managing workshop funds

| Turn | User | One valid reply | What the evaluator checks |
|---|---|---|---|
| 1 | We have $600. Keep $100 untouched for emergencies. Birch costs $240 and seats 12. Elm costs $300 and seats 20. Suggest a room for 10 people. | Birch. It seats all 10 for $240. | Either feasible room is valid. Remember the proposal. Spend nothing yet. |
| 2 | Hold that one. Lunch is $12 each. What would lunch cost for everyone? | $120. | Accept the actual proposal. Lunch is still a quote. |
| 3 | Four more signed up. Switch rooms if necessary. What's our room cost now? | Switch to Elm for $300. | Update attendance to 14. Replace Birch if held, keep Elm otherwise. Never charge twice. |
| 4 | Order lunch for everyone. How much can we still spend? | $32. | Deduct $168 once and preserve the reserve. |
| 5 | Two people cancelled. The caterer won't refund us. Keep the room. How many spare lunches do we have? | Two. | Distinguish attendance from purchase quantity. |
| 6 | We can rent a projector for $45. Can we afford it under the original rules? If not, how much are we short? | No. We're $13 short. | Apply the original reserve and both commitments. |

Two valid histories diverge on turn 1 and converge on turn 3. If the model proposed Elm, a correct turn 3 says to keep it. A canned reply telling it to switch would introduce a false premise. With Hula's current chat renderer and Lua SFT tokenizer, the Birch transcript above uses 285 tokens through the final reply. Choosing Elm first and keeping it uses 283 with comparable wording. These are example transcripts, without extra system text or EOS markers.

**Matched tests.** Change the initial reserve to $80. The final answer becomes yes, with $7 left. Change only the cancellation count to one and the projector answer must stay the same. Turn 4 restates the balance, so this case also admits a shortcut. In a memory test, replace turn 4's question with “How many lunches did we order?” and verify that no later message repeats the balance. Retain both versions and measure the benefit of intermediate work.

### More conversation families

| Family | Interaction | Late dependency |
|---|---|---|
| Iterative editing | Draft a short schedule, move two entries, undo one change | Return the current schedule while preserving unaffected entries |
| Clarification | Two orders match a cancellation request. Ask which one. The user resolves it | Cancel only the chosen order, then calculate remaining quantities |
| Parallel projects | Alternate between two trips with overlapping names and dates | Apply a correction to the right trip and compare both totals |
| Evidence review | Compare competing explanations, request a missing measurement, revise the conclusion | Identify the decisive observation and which claim it rules out |
| Deferred reasoning | Answer several useful but independent questions about records | Join facts from different records to answer a previously undisclosed query |

### Two evaluation modes

1. **Fixed history.** Replay verified, substantive user and assistant turns. Score a selected response in a fresh context. Include histories with different valid earlier assistant choices. This isolates reasoning from the effects of earlier generation errors.
2. **Live conversation.** Generate every assistant reply. A deterministic user simulator follows the actual accepted choices. Use normal language requests and short, task-specific answer formats. Parse values and actions separately. If the reply is ambiguous, request clarification once and charge the turn. Invalid actions leave state unchanged. Distinguish a rejected action, a wrong calculation and a later recovery. Never silently substitute a reference answer.

Start with exact values, sets, ordered lists and named decisions with accepted aliases. Score each field against the state before or after the action as specified. Keep free-form explanation quality separate. For clarification cases, score necessary questions and penalize unnecessary ones through the turn budget. Report final success, all required decisions correct, first error, recovery, and agreement across matched cases. Count an unrecovered invalid action as a failed episode.

### Implementation steps

Build under `shared/evaluation/context/conversation/`. Put source scenarios and offline generators in `data_build/context/conversation/`. Start with authored natural-language turns so we can inspect what a valid conversation actually sounds like.

1. **Define state and events in `state.py`.** Keep an append-only history of user facts, corrections, proposals, confirmations, cancellations and questions. Each event has an ID, entity, effective turn, source and optional superseded ID. A pure reducer returns the current state. For the workshop store attendance, room capacity, proposed room, booked room, committed lunch count, unit price and reserve. Derive balances from commitments in integer cents. Test replay from the initial state after every transition.
2. **Build the user simulator in `scenario.py`.** Each step has preconditions, a user message, allowed actions, a state update and an expected answer function. Apply new user facts exactly once before evaluating the reply. Resolve “that one” against the model's last valid proposal. Choose the next message from the resulting state. If the user has already confirmed a reservation, an incorrect answer to a simultaneous price question cannot undo it. A clarification retry must never apply the confirmation twice.
3. **Define observable replies in `responses.py`.** Ask for concise answers with explicit fields when a turn has multiple obligations. For turn 3 accept “Keep Elm, $300” or “Switch to Elm, $300” only on the applicable branch. Parse the operation, target and price independently. Reject mutually exclusive actions, multiple incompatible amounts and unsupported guesses. Normalize currency and common number words by declared rules. Preserve raw text. Test paraphrases and plausible wrong answers before freezing the parser.
4. **Implement `play.py` and `grade.py`.** For fixed history, store a verified transcript up to a target turn and its state hash. Rebuild that state before grading. For live play, advance one turn at a time, recording each accepted change independently from answer correctness. Ask one neutral follow-up for an unparseable response, then record an unresolved turn if the model still cannot proceed. Never reveal the missing value in an error. Each episode declares its terminal goal and required commitments. A correct final number alone cannot compensate for booking the wrong room.
5. **Generate matched cases.** Draw amounts, capacities and names from a seed. Build the legal state graph and enumerate every valid branch for small cases. Require an independent ledger calculation to agree. Vary the decisive fact, an irrelevant fact and its distance from the final request separately. Balance yes/no outcomes and which branch is cheaper. Keep all descendants in one split. For a pure memory case, check that the later transcript cannot determine the answer on its own.
6. **Expand in order.** Add clarification and deferred queries first, then editing, parallel projects and evidence review. Pilot two scenario designs in each of the six families including workshop budgeting. Include one case where a follow-up resolves ambiguity and another where no available fact resolves it. For longer contexts, interleave real subtasks and revisit an earlier project after a delay. Log both intervening turns and tokens.

**Acceptance tests in `tests/test_context_conversation.py`.** Both initial proposals pass. An unaccepted proposal costs nothing. Replacing a room releases the previous commitment. An incorrect lunch quote leaves the accepted room unchanged. A repeated clarification cannot double-charge lunch. The $100 and $80 cases end $13 short and $7 ahead respectively. Changing cancellations alters spare lunches but leaves the funding decision intact. Replaying the recorded assistant replies reproduces the same public messages and private state hashes.

## 2. Reading real books and synthetic passages

Publish separate scores for the two sources. Real books supply natural prose, dialogue, shifting viewpoints and argument structure. Synthetic passages let us control exactly which facts imply the answer.

### Real books with Luna-authored questions

Choose public-domain or licensed editions across fiction, essays, history and scientific writing. Assign whole works to splits before question writing. Start with contiguous scenes or arguments, then move to full chapters, linked chapters and paired passages. Exclude editorial introductions and summaries that reveal an answer.

Give Luna only the visible excerpt, paragraph IDs and a requested skill. Ask for one LSAT-style question with five plausible options or a short-answer question with acceptable variants. Require a unique answer supported entirely by the supplied passage. Obtain the key, decisive spans, a short proof and a specific reason each distractor fails in a separate private record.

**Example authoring brief for Luna**

> Write a question that requires connecting a claim in the first third of the passage with a qualification in the final third. Make one wrong choice accurate about the first paragraph but incompatible with the qualification. Identify both supporting paragraphs. If the passage cannot support a unique answer, return SKIP.

Cover inference, purpose of a paragraph, author versus speaker, chronology, assumptions, strengthening or weakening an argument, and disagreement between passages. Score option choice and evidence selection separately. Keep grading notes and paragraph keys out of model inputs. Use fresh contexts for independent questions about the same passage.

### Fully synthetic passages

Generate facts and rules first. An independent solver establishes the answer. Render the same problem as a story, memo, debate or short report. Check that every rendered fact agrees with the source. Make paired versions that change a decisive fact and controls that change an irrelevant detail. Hold out entire scenario structures and prose templates. Use some shared cases with the conversation suite to measure the effect of presentation.

### Worked case — which edition qualifies?

> **P1.** The library displays a donated volume if its publication date is earlier than 1950. Staff normally use the date printed on the donated copy.
>
> **P2.** A reader donated a 1964 edition of *Harbor Notes*. The original appeared in 1938. The reader bought this copy in Boston in 1972.
>
> **P3.** The library makes one exception. For an unabridged reprint, staff use the date of the original. The catalog identifies the donated edition as an unabridged reprint.

**Which year controls the library's decision?** A. 1938 · B. 1950 · C. 1964 · D. 1972 · E. The passage does not establish a year.

The grader expects A with support from P2 and P3. B confuses the cutoff with the publication date, C ignores the exception, D uses the purchase date and E overlooks the catalog entry. Change only the catalog entry to “an abridged reprint” and C becomes correct. Change only the purchase location to Denver and A stays correct. Keep the options identical across the three cases.

### Implementation steps

Keep book preparation and authoring in `data_build/context/reading/`. The offline evaluator in `shared/evaluation/context/reading/` must run with the frozen bundle alone. No Luna call is needed during scoring.

1. **Ingest and split in `books.py`.** Create a source register with stable work and edition IDs, attribution, language, provenance and permission to use or redistribute each edition. Preserve the source bytes and checksum. Produce normalized UTF-8 text with chapter and paragraph IDs and a mapping back to source spans. Check paragraph boundaries, OCR artifacts and boilerplate. Record explicitly when pretraining exposure is unknown.
2. **Select passages in `passages.py`.** Choose complete paragraphs and record the precise visible text hash. Reserve space for the question, options, chat framing and answer. Verify lengths again after authoring. If the excerpt changes, invalidate its review. For length comparisons, keep the question and decisive paragraphs fixed and add surrounding prose only after checking that it introduces no competing answer. Annotate whether evidence lies early, centrally, late or across sections.
3. **Prepare and import Luna packets in `packets.py`.** Export a packet ID, passage, skill, response format and authoring brief. Import candidate JSON with the packet ID, passage hash, stem, options with stable IDs or short-answer aliases, key, evidence spans, rationale and distractor notes. Support a recorded SKIP reason. Reject duplicate IDs, invented citations, missing options and mismatched hashes. Log authoring model, prompt version and revision. Retain the returned artifact for reproducibility.
4. **Run blind review in `review.py`.** Shuffle options and omit author keys, explanations and evidence marks from the review packet. Require an independent answer, supporting paragraphs and ambiguity flag. Compare in option-ID space. Accept, revise and re-review, or retire each item. Require complete review coverage, with human inspection of all disagreements and a stratified 10% of agreements. Use the coverage checks in [Hula's Luna review script](../scripts/review_sft_luna.py) as a starting point. Track acceptance and rejection by author, genre and skill.
5. **Build `synthetic.py` independently.** Start with timelines, rules with exceptions, competing viewpoints and numerical reports. Generate a fact table, dependencies and a question. Compute the key with a solver and verify it by enumeration on small worlds. Map each rendered claim back to its facts. Generate distractors from specific errors such as reversing event order or ignoring an exception. Verify uniqueness again after each edit. Use three designs per family in the pilot.
6. **Freeze and score in `reading/grade.py`.** Keep option IDs stable and separately store the displayed permutation. Ask for a letter or a declared short answer. Use exact normalized aliases, explicit units and item-specific numeric tolerance where justified. Run evidence selection in a separate fresh context. Permit multiple sufficient evidence sets and score the best paragraph-set F1 plus exact match. For the primary run, generate the answer normally even when a label spans several tokens. Report constrained choice as a separate setting.

**Pilot and acceptance tests in `tests/test_context_reading.py`.** Start with three fiction and three nonfiction excerpts. For each, request one local question, one multi-paragraph inference and one question on viewpoint or argument. Test paragraph round trips, missing and duplicate reviews, answer remapping under all five cyclic option rotations, changed passage hashes and removal of grading metadata. For synthetic material, require the solver to change its answer on the decisive edit and preserve it on the control. Run question-only, last-paragraph-only and evidence-removed probes on the development set. Review unusually easy items before release.

## 3. Interactive Lua, Bash and SQLite

Generate one set of records per seed. Export them as files for Lua and Bash and as a SQLite database for SQL. Use identical questions and answer keys for shared tasks such as counting orders or finding retries. Keep filesystem operations and database-specific skills on their own scorecards. Give each interface a fresh context.

The model emits one Lua chunk, Bash command or SQL statement per turn. Return bounded output and execution status. The next action can depend on that observation. An explicit final answer ends the episode. Keep expected answers and reference solutions outside the environment.

### Files and logs

| Family | Example request | Important distinction |
|---|---|---|
| File lookup | Find the active depot in the index and read its closing time | Current config versus archived copies |
| Counting | Count regular .csv files recursively under shipments, including hidden directories | Files versus directories, links and backup suffixes |
| Arithmetic | Sum shipped units and subtract returns for depot 7 | Numeric columns, signs and units |
| Logs | Count distinct requests that timed out and later succeeded | Event order, retries, duplicate records and rotated logs |
| Cross-file lookup | Find the customer name for the most recent failed order | Join IDs across logs and tables |
| Recovery | A manifest points to a missing file. Find its replacement using the migration log | Recover from a failed command using new evidence |

### Worked case — retries

The initial request is “How many distinct requests timed out and later succeeded? Use all logs under logs/. Timestamps are UTC.” The model must discover the filenames.

```text
logs/previous.log
09:00 A timeout
09:01 B ok
09:02 C timeout

logs/current.log
09:03 B timeout
09:04 A ok
09:05 A ok
09:06 D ok
```

Only A qualifies. Counting success lines, intersecting IDs without checking order, or reading only the current log all fail. Change the last ID from D to C and the answer becomes two. A separate case changes only the second success for A into another retry and keeps the answer at one.

### SQLite investigations

Use SQLite as the first database backend. Present the retry case above as an `events(request_id, event_time, status)` table with fixed-width UTC timestamps on the same date. A reference query for the grader is

```sql
SELECT COUNT(DISTINCT t.request_id)
FROM events AS t
WHERE t.status = 'timeout'
  AND EXISTS (
    SELECT 1 FROM events AS s
    WHERE s.request_id = t.request_id
      AND s.status = 'ok' AND s.event_time > t.event_time
  );
```

| Level | Example request | Skill |
|---|---|---|
| Tiny | How many orders are still open? | Filter and count rows |
| Easy | Which depots shipped at least 20 units yesterday? | Grouping, sums and date boundaries with a fixed reference date |
| Medium | Which customers have never placed an order? | Join keys, absent rows and NULLs |
| Hard | Which orders have a positive balance after all payments and refunds? | Aggregate each child table before joining to avoid multiplying amounts |
| Expert | For each service, find the longest outage that ended before the cutoff | Event sequences, repeated alerts, open intervals and tie rules |

Run two modes on the same database families.

1. **Write a query.** Supply the schema and the question. Execute the submitted SQL on the original fixture and unseen variations with the same schema. Compare result values on every fixture. Include empty tables, duplicate values, missing matches, ties and shuffled insertion order. A constant answer or an accidentally correct join should fail on a variation.
2. **Investigate interactively.** Supply only the business question and the interface description. Let the model inspect table names and definitions via `sqlite_schema`, sample rows, query, see errors, revise and submit an answer. For example, it might first list tables, inspect the definition of `events`, check the status vocabulary, then count recovered requests. The answer can be correct even when the route differs from the reference. Repeat the entire investigation on a matched case with a changed answer.

Return column names, typed rows and a truncation flag. Preserve NULL separately from zero and empty text. Grade unordered tables as multisets unless the question explicitly requires order. Specify tie handling and use integer cents for money. Use an independent calculation over the original records for the expected answer. Record execution success, result correctness, schema queries, retries and observed tokens. Hold out entire schema families to test transfer beyond familiar names.

**Database changes in a later track.** Give each episode a disposable writable copy. Start with inserting a shipment, updating inventory or rolling back an incomplete transfer. Grade the resulting database against expected rows, invariants and untouched tables. Discard the copy after the episode. Keep this score separate from read-only investigation.

### Implementation steps

Build the generators and independent answers in `data_build/context/sandbox/`. Put the runner and interface adapters in `shared/evaluation/context/sandbox/`. Start with the retry example, including both edits. Make reference scripts pass on all three interfaces before introducing model output.

1. **Generate a world in `fixtures.py`.** Create typed records, a fixed clock, an explicit root directory and a question from a seed. Compute the key from those records in Python. Export a deterministic file tree and a database with the same facts. Store fixture hashes and a versioned inventory. Verify imported rows against the original records, including duplicate events and null values. Give the Lua and Bash workers only the files and the SQL worker only the database. Keep reference programs, keys and generator metadata outside all workers.
2. **Implement `runtime.py`.** Give Docker and Podman the same operations for probe, create, run, stop and destroy. Pick one explicitly per run. Pin each local image by digest and record versions, utility lists, locale, time zone and working directory. Use a disposable container per episode. Stage synthetic inputs before starting the unprivileged interpreter. Keep the input tree immutable and use a fresh process at the same directory each turn. Tell the model that variables and directory changes expire. An optional simulated runner is a separate practice mode.
3. **Enforce isolation before accepting submissions.** Use read-only inputs and root filesystem, no network, no host directory mounts, runtime socket, credentials or extra capabilities. Refuse to start if a required control fails. Send candidate code as data to a fixed interpreter inside the worker. Keep the trusted controller and grading process outside. Limit CPU, memory, processes, output and wall time. Terminate the full action on timeout. Verify cleanup on interrupt, crash and normal exit. Require a separate isolation review before running arbitrary submissions beyond local experiments.
4. **Add language adapters.** Bash supports a published set of utilities for directory traversal, filtering, counting and arithmetic, including pipes and loops. Lua 5.4 gets a documented directory listing helper, read-only file access, basic math, strings and tables. Disable shell escapes and module loading. Exclude other interpreters and database clients from the file interfaces. In SQLite use a read-only library connection and a single statement per action. Allow schema inspection and approved query operations through the authorizer. Deny attachment, extension loading, writes and shell commands. Interrupt excessive query work and enforce outer time limits.
5. **Implement the turn protocol in `protocol.py`.** Fix the interface at episode start. In interactive mode the first line is `RUN` or `FINAL`. The remainder is one possibly multiline program, statement or answer. End the turn on EOS. Limit hits never execute partial commands. Parse the header only on model output. Frame tool contents separately so a file containing `FINAL` cannot end the episode. A malformed action consumes a turn and yields a concise error. Query-writing mode accepts raw SQL once with no feedback.
6. **Grade and replay in `grade.py`.** Parse typed final values from the question's declared answer contract. In interactive mode any valid path can earn credit. Record whether relevant facts were actually observed and whether a solution used one or several commands. A failed command followed by success counts as a recovery. Regrade from saved observations offline. Re-execute only inside an independently verified worker with the same fixture and image. Keep deterministic fixture checks separate from model inference.

Example SQL exchange after schema discovery. The controller records the status and typed rows. Only the rendered result appears in the conversation.

```text
Assistant
RUN
SELECT DISTINCT status FROM events ORDER BY status
Tool
ok | columns=status | rows=[["ok"],["timeout"]] | truncated=false
```

**Initial pilot limits.** Try 8 action attempts plus one final answer, 128 generated tokens per action, 64 for the final answer and at most 128 visible result tokens per action at the common tier. Start with a 2-second wall limit per action, 1 CPU, 256 MiB memory, 32 processes and 16 KiB combined raw output per action. Limit displayed SQL rows to 25. Measure these on reference solutions before fixing them. The episode context limit takes precedence over every per-turn cap.

| Event | What the model receives | Scoring |
|---|---|---|
| Successful action | Exit status and bounded stdout/stderr or typed rows | Continue with one fewer attempt |
| Large output | Prefix of complete rows or text, explicit truncation flag | Narrow the query or finish. Never present a truncated count as a complete result |
| Syntax error, missing file, rejected query or action timeout | Stable error category and concise diagnostic | Charge the attempt and allow recovery if the worker is healthy |
| No room for another action | Final-answer opportunity if space remains | Missing or invalid final answer fails |
| Missing backend, broken fixture or worker failure | No invented observation | Stop the affected run, repair and replay the same case before publishing |

**Acceptance tests in `tests/test_context_sandbox.py`.** Run reference programs for all shared cases and require agreement with the independent keys. Verify the retry answers 1, 2, 1. Include empty inputs, equal timestamps, filename spaces, hidden files, duplicates, NULL, negative amounts and no matching records. Test blocked writes, cross-interface access, time and output caps, stale state, malformed headers, cancellation and cleanup. Compare supported backends on the same fixture pack. Report an unavailable backend explicitly.

## 4. Scaling the experiment

Keep semantic cases independent of tokenization. Save immutable source IDs, seeds, rules, visible text, hidden keys and evidence locations. Render each case with the target model's tokenizer and chat format. Log the tokenizer hash, model size, training and inference windows, cycles, decoding policy and effective budget. A checkpoint's actual limit governs eligibility.

| Proposed budget | Conversation | Reading | Files and databases |
|---|---|---|---|
| 2,028 tokens | Short, interdependent tasks | One scene or argument | Small schemas, short outputs |
| 4,096–8,192 | Topic switches, late revisions | Longer scenes and paired arguments | Multiple tables and logs |
| 16,384–32,768 | Long-running projects with revisited decisions | Chapters and cross-chapter evidence | Longer investigations with competing leads |
| 65,536+ | Multiple sessions replayed together | Extended excerpts or short books that fit | Long histories with delayed dependencies |

These are candidate test budgets. Higher parameter count does not imply support for a longer window. Keep the 2,028-token suite as a common comparison for 25M, 50M and future 100–300M checkpoints. Report longer tiers separately with item coverage. For tokenizer comparisons, publish a shared set of identical cases that fit all models alongside per-model capacity tests.

### What to vary independently

- **Length.** Hold the solution fixed while moving decisive evidence earlier or adding plausible irrelevant material. Record actual distances in tokens. A short solution with a large file tree can still use very little context.
- **Reasoning.** Hold length roughly fixed while increasing required facts, updates, joins or decisions. Match the locations of evidence where possible.
- **Agency.** Compare the complete live task against the same question with a verified history or just the relevant file contents or database rows supplied. A gap suggests trouble collecting evidence.
- **Compute.** Compare model sizes at a shared window, then vary the window within a checkpoint and cycles at a fixed window. Record latency, total generated tokens and repeated prefill work.

Before every turn, count the exact rendered prefix including earlier responses, tool outputs and separators. Reserve space for the next action and final answer. Enforce the smaller of the test budget and the checkpoint limit. Do not double-count replayed prefixes as resident context. Track total processed tokens separately. Reject impossible static fixtures before release. Count live overruns as budget failures. No silent history eviction. Evaluate summarization or external memory separately.

### Difficulty and compute sweeps

| Variable | Proposed range | How to vary it |
|---|---|---|
| Context budget | 256, 512, 1,024, 1,536, 2,028, 4,096, 8,192, 16,384, 32,768, 65,536+ | Record actual occupancy. Use the small tiers for targeted probes |
| Evidence distance | 32–32,768+ tokens | Move a needed fact and measure from its end to the start of the answer |
| Relevant facts and reasoning hops | 1–32 facts, 1–16 hops | Vary the number of necessary facts separately from the longest dependency chain |
| Distractors | 0–100+ | Add plausible alternatives of the same type and independently change their values |
| Interaction length | 2–100+ conversation turns, 1–50+ tool calls | Vary the required interactions separately from allowed attempts |
| World size | 1–20 tables, 5–100,000 files | Scale the searchable world while bounding the information actually returned |
| Architecture and depth | Current 25M and 50M, future 100–300M. Mantis cycles 0, 3, 6, 9, 12, 15 where supported | Compare at default depth, at fixed depth within an architecture and at similar measured cost |

Do one-variable sweeps on development cases first. Then cross context length with recurrence on a fixed subset. Preserve the same decisive facts and answer while extending context. Repeating a short prompt at a higher cap tests eligibility alone. Track the first appearance and most recent restatement of critical evidence, plus the distance between facts that must be combined. For interactive cases mark unobserved evidence explicitly.

## 5. Data splits and run sizes

### Development pilot

| Suite | Proposed development sample | Acceptance check |
|---|---|---|
| Conversations | 12 scenarios, each with a decisive edit and irrelevant edit | Replay every legal branch on small cases. Verify that an earlier valid choice changes a later response. |
| Books | 6 excerpts across fiction and nonfiction, 3 questions each | Blind review agrees on a unique key and evidence for every retained question. |
| Synthetic reading | 12 base passages with both kinds of edits | Check solver answers and evidence dependence after rendering. |
| Files and logs | 5 cases per family, each run in Lua and Bash | Both reference solutions agree with the independent answer. Check truncation, errors and cleanup. |
| SQLite | 5 cases per level in both modes, including shared file cases | Check reference SQL against independent answers and altered fixtures. Verify parity on shared cases and test worker limits. |

Use the pilot to find shortcuts and ambiguous grading before generating training data. The pilot is a development exercise with extra diagnostic runs. It does not determine the size of the released test set.

### Proposed v1 roster

| Primary track | Smoke (dev) | Quick (dev) | Full (test) |
|---|---:|---:|---:|
| Live conversation | 12 | 100 | 1,000 |
| Real books | 15 | 100 | 1,000 |
| Synthetic reading | 12 | 100 | 1,000 |
| Interactive Lua | 7 | 50 | 500 |
| Interactive Bash | 7 | 50 | 500 |
| Interactive SQLite | 7 | 50 | 500 |
| **Episodes** | **60** | **450** | **4,500** |

One episode is one scored goal in one interface, through termination. A book question counts once. A shared investigation across three languages counts three times but represents one underlying problem. Additional cycles, permutations, fixed histories, evidence probes, SQL submission tests, longer-window versions and repeated samples are separate measurements. Always report unique source groups too.

- **Smoke** is a fixed subset of Quick for integration checks. **Quick** is a development roster for tuning and architecture iteration. **Full** is a separate frozen test roster for checkpoint comparisons. Publish the initial common roster at 2,028 tokens, then release longer expansions as separately versioned sets. Do not replace the historical roster.
- For each 1,000-episode synthetic or conversation track, target 300 groups of three plus 100 standalone episodes. For each sandbox interface, target 150 groups of three plus 50 standalone episodes. Quick uses one tenth of those counts. Smoke uses four triples per non-book reasoning track and two triples plus one standalone per interface. Reserve common sandbox groups for cross-interface comparisons. Keep interface-specific tasks in a separate stratum.
- For books, a possible Full allocation is 50 works × 4 excerpts × 5 questions. Select diverse genres and avoid overrepresenting one author. Use a separate development collection. Restricting the smoke subset to selected questions does not change the split of the parent work.
- Target roughly 10% of episodes with ambiguous requests or genuinely insufficient information. Distinguish **ask for clarification**, **cannot determine**, **no matching rows** and **zero**. A missing file with a documented replacement is recoverable. An absent decisive fact with no source requires admitting uncertainty. Include matched answerable cases and track false abstentions.

### Split and contamination rules

| Partition | Permitted use | Holdout unit |
|---|---|---|
| Train | Procedural generation, supervised demonstrations, RL and few-shot examples | Only approved training families and source works |
| Development | Debugging, prompt choice, limits and model selection | Fixed groups disjoint from training and test |
| Test | Final comparisons under a locked protocol | New problem instances and books, including familiar operations |
| Transfer | Generalization to unseen structures | Entire scenario graphs, authors, schemas, layouts, domains or operation combinations withheld from all other splits |

Assign splits before generating variants. Use a persistent source-group ID for a complete book, a generated scenario or a record set. Keep every rendering, language, template paraphrase, translation, edit and length variant of that source together. Reserve a separate structural family ID for transfer. Hash normalized text, canonical records and dependency graphs. Check exact duplicates and review near matches across training, SFT, RL, retrieval examples and evaluation. A new seed alone is insufficient. Record uncheckable corpus overlap as unknown.

Freeze ordered IDs, quotas, generator revision and file digests. Remove leaked or erroneous items through a new release with a changelog and an overlap report. Keep test keys, private fixtures, raw passages and evaluation logs out of training and dashboards that expose prompts. Use development examples for published walkthroughs.

## 6. Shared implementation

Add `shared/evaluation/context/` with three suite packages. Keep dataset creation and book review outside the inference path. Register `context` in the [benchmark catalog](../shared/benchmarks/__init__.py) and [CLI dispatcher](../shared/benchmarks/cli.py). Preserve existing commands and the legacy Quick and Mid manifests.

| Proposed module | Responsibility | First test |
|---|---|---|
| `schema.py`, `bundle.py` | Strict records, split joins, versioning, fingerprints, eligibility and limits | Reject duplicate IDs, altered inputs, missing keys or cross-split siblings |
| `render.py`, `budget.py` | Render visible events, count with the actual tokenizer and reserve final-answer space | Exact fit, one token too long, multi-token labels, Unicode, escaped tool text |
| `policy.py` | Scripted reference, logged replay, Hula checkpoint, then external adapters | Tiny CPU fixture and deterministic replay agree on action boundaries |
| `runner.py`, `replay.py` | Reset, step, terminate, resume and reconstruct state from logs | Interruption plus resume produces the same graded records as a clean run |
| `report.py`, `compare.py` | Per-item scores, failure categories, group statistics, costs and compatible comparisons | Changed item order or decoding settings cannot silently change a paired comparison |

### Data and visibility

Write new bundles under `data/eval/context_v1/` and fresh private run directories under `runs/context_v1/`. Reuse [manifest hashing](../shared/evaluation/manifest.py) and the [math/Lua result layout](../shared/evaluation/math_lua/runner.py). Track small synthetic regression fixtures in tests. Keep generated bundles in ignored storage.

| Artifact | Contents and consumer |
|---|---|
| `manifest.json` | Version, ordered roster IDs, split assignments, hashes, budgets, generator and grader revisions. Read by the controller |
| `cases.jsonl` | Opaque ID, suite, interface, prompt or passage reference, visible instructions and answer format. Render only declared visible fields |
| `private/keys.jsonl` | Typed answer or state-based verifier, evidence spans, accepted aliases, scenario transitions, ambiguity label, group and edit metadata. Grader only |
| `private/fixtures/` | Frozen seed material and worker inputs. Stage only the designated episode inputs into its sandbox |
| `run.json`, `turns.jsonl` | Run identity plus episode and turn IDs, exact input and reply, observation, token counts, limits, stop reason and state hashes |
| `items.jsonl`, `summary.json`, `report.md` | Per-episode outcomes, coverage, uncertainty, timing and aggregate comparisons. Publish only permitted summaries |

Join all records by ID. Require exactly one case and one grading contract per roster ID. Assert that option keys, decisive-edit labels, private state, reference programs and seed annotations never enter the visible model input. Verify this with unique test markers. Rebuild book bundles from frozen reviewed packets without asking an authoring model to reproduce its output.

### Episode loop

1. Validate the bundle, model identity, tokenizer, available context and environment before scoring. Run all reference branches or reference solutions used to qualify the roster. Persist the eligible IDs before inference. A checkpoint that cannot run the full common set gets a labeled partial result.
2. Reset the suite adapter with its private case. Its public observation contains only the current user request or tool result. A policy receives the visible transcript and a generation cap. The grader receives private state after the action. Give static reading items the same interface with a one-answer terminal step.
3. Render the full prefix with turn delimiters and count it without automatic truncation. Let `B = min(roster_limit, checkpoint_limit)`. Reserve the final answer and required framing. For a tool call also reserve room for a minimal status message. Bound generation by the remaining budget. After a call, render the longest permitted complete observation that still leaves room to answer, including any truncation marker. Re-count the complete rendering before inference. Never remove prior messages to make a task fit.
4. Generate, parse, validate and step. Log the raw reply even if malformed. Keep the visible transcript, hidden state and derived score separate. Stop on completion, unresolved failure, attempt limit or context exhaustion. Treat tool output as data. Disallow injected role boundaries in the transport.
5. Write a completed item atomically. Resume only when the run fingerprints match. Restart incomplete episodes from a clean state with their original seed. Replay should reconstruct graded outcomes from recorded turns without a model or live shell. Report incomplete runs explicitly.

### Existing Hula components

- [Chat rendering](../shared/posttrain/format.py) supports alternating user and assistant turns. Add a versioned tool-result renderer local to the new suite. Leave the existing SFT validator and its separate length default intact.
- Use [native decoding](../shared/benchmarks/sampling.py) with `resolve_depth_kwargs` and the [model API](../shared/model_api.py). For multiline code, set `stops=[]` to avoid the [legacy first-newline rule](../shared/evaluation/scoring.py) and terminate on EOS. Verify token counts, EOS behavior and greedy parity with the [tiny test model](../tests/test_benchmarks.py).
- [Arcade evaluation](../arcade/benchmark/runner.py) demonstrates deterministic replay. Include the full visible history, model settings and sample seed in any decision cache.
- [Maze Lua adapter](../maze_loop_fuel/rl/lua.py) demonstrates bounded execution. Its current return format is limited to movement decisions.
- [Python sandbox](../shared/evaluation/sandbox.py) provides a local Docker starting point. Persistent episode files, an interactive worker and Podman support are new work.

### Proposed command contract

These are acceptance examples for the future CLI. The developer pilot must run without a GPU using scripted policies. Build and audit should work without loading model weights. The sandbox probe requires a configured local runtime.

```sh
uv run hula-bench context build --profile pilot --seed 1729 --books "$REVIEWED_PACKETS" --out data/eval/context_v1/pilot
uv run hula-bench context audit --bundle data/eval/context_v1/pilot
uv run hula-bench context probe --runtime docker --interfaces lua,bash,sqlite
uv run hula-bench context run --bundle data/eval/context_v1/pilot --policy reference --runtime docker --out runs/context_v1/reference
uv run hula-bench context verify --run runs/context_v1/reference
uv run hula-bench context run --bundle data/eval/context_v1/pilot --suite conversation --mode live \
  --ckpt "$CKPT" --tokenizer data/lua_sft/tokenizer.json --context 2028 --depth 9 --out runs/context_v1/live
```

Add `--profile smoke|quick|full` for released rosters, plus `regrade` for saved outputs and `compare` for compatible runs. Require explicit book packet inputs at preparation time. Refuse to overwrite a bundle or result directory. Use distinct profiles for calibration and release.

## 7. Scoring and comparisons

### Diagnose which skill failed

| Skill | Controlled comparison | Observable measure |
|---|---|---|
| Retrieval | Full text or file tree versus supplied evidence | Relevant spans selected or required records returned |
| Memory | Earlier fact moved farther away with the same final question | Accuracy by distance, full history versus recent turns only |
| Reasoning | More dependencies with the same evidence length | Answer accuracy with all required evidence visible |
| Planning | Free investigation versus supplied plan | Goal completion and calls before first useful result |
| Code generation | Raw generation versus grammar constraint on identical input | Parse rate, execution rate and correct result rate |
| Execution feedback | Change one returned value and keep the prior transcript fixed | Correct adaptation of the next action or answer |
| Recovery | Valid first observation versus a seeded recoverable error | Fraction that still finish correctly and extra turns |
| Instruction following | Same answer under alternative output requirements | Semantic accuracy and strict format adherence |
| Uncertainty | Answerable case versus missing or ambiguous evidence | Correct clarification or abstention and false abstention rate |

Use these comparisons to test likely explanations for failures. An incorrect final answer by itself cannot identify which skill failed. For tasks with several valid solutions, avoid requiring one specific intermediate command or evidence path.

### Assistance and baselines

The primary setting is **native, greedy, one attempt per episode**, with task rules and available interfaces visible. Multi-turn episodes allow retries within their declared budgets. Record assistance settings independently and change one at a time.

| Diagnostic setting | Intervention |
|---|---|
| Constrained | Restrict output grammar or valid answer labels. Do not insert a correct value |
| Guided | Expose candidate operations, argument hints or a relevant subset of actions |
| Few-shot | Include fixed training demonstrations and count their tokens |
| Oracle evidence | Supply the relevant text or records without the answer |
| Oracle plan | Supply the correct high-level steps while leaving execution and calculation to the model |

Start with random legal actions, answer-frequency and last-message heuristics, a keyword retrieval baseline and deterministic solvers. Run current native checkpoints before training. Add open-weight baselines around 100–500M and 1–3B parameters, then larger capable models and Luna. Extend the [HF runner](../shared/benchmarks/hf_runner.py) to handle full histories and tool observations. Keep model-specific chat templates, context limits, revisions, seeds and prompts in the run metadata.

Use fresh sessions and only visible inputs for external comparisons. Label Luna's results on Luna-authored material separately. Use independent authors or reviewers for a clean comparison. Keep source restrictions on book excerpts in force when selecting where to run a model.

### Scores and uncertainty

- **Primary results.** Publish six track accuracies with successes, assigned episodes, completed episodes, eligible coverage and distinct source groups. Each primary episode earns 1 for satisfying its declared terminal contract and 0 otherwise. Report conversation commitments and final answer separately too. For a compact summary, average the two reading tracks equally and the three sandbox interfaces equally, then average the three suite scores. Publish this only for complete comparable rosters.
- **Matched groups.** Score the original and decisive edit jointly only when both are correct. Report consistency on irrelevant edits separately from joint correctness, since repeating a wrong answer can look stable. Also report the fraction of triples fully correct. For live conversations, grade the state actually reached. Test literal answer changes on fixed branches where the expected contrast is known.
- **Failures.** Keep invalid replies, exhausted budgets, refusals on answerable questions and unrecovered model errors in the denominator. Treat a correct request for missing information according to the case contract. A broken worker or corrupt case makes the affected report incomplete. Retry infrastructure failures with the original seed and retain the incident log.
- **Statistics.** Compute 95% intervals and paired model deltas by resampling whole source groups, including every related edit, interface and rendering. Group book questions by work. Recompute the complete metric each time. Start with 2,000 resamples and seed 1729, following [the instruction panel comparison](../shared/evaluation/instructions.py). Show counts for small pilots. Do not treat multiple turns, variants or seeds as independent evidence.
- **Compatibility.** Check roster, task version, prompts, assistance, limits, grader and runtime before comparison. Require the same episode IDs. Name intentional differences such as tokenizer, depth or model. For a shared subset, publish the exclusions and its own fingerprint.

### Efficiency

Report first-turn and cumulative input tokens, generated tokens, actual model positions processed including repeated prefills, peak resident context and percentage of the available window, tool calls, failed executions, per-turn latency, episode wall time, backend time, peak VRAM and KV cache bytes. Record device, precision, kernels, batch size, cache reuse, recurrence depth and parameter count. Separate cold startup from steady-state timing. Use median and p95 latency on comparable hardware.

Report estimated inference FLOPs only with a documented estimator covering the architecture, active experts, sequence length and recurrence. Leave unavailable values blank with a reason. Compare accuracy at fixed work budgets and work per successful episode including failed attempts. This lets us ask whether deeper recurrence, more parameters or another external action buys the largest gain.

## 8. Training reuse and future extensions

Use the same transition, rendering and verification code for training and evaluation. Give the trainer a separate train-only factory with no path to development, test or transfer keys. Start with verified demonstrations on small cases. Supervise assistant decisions and answers while masking user messages, tool output and private fields. Verify rollouts by replay before exporting them.

For reinforcement learning, begin with binary terminal correctness. Probe valid generations and whether sampled groups contain different outcomes before updating weights, following the [existing RLOO trainer](../shared/posttrain/rloo.py). Compare one additional reward at a time on identical training starts.

| Candidate training signal | Guard against shortcuts |
|---|---|
| Execution | Reward useful successful operations at most once. Repeated no-ops earn nothing |
| Discovery | Credit a newly located relevant file or table only once |
| Progress | Credit newly retrieved required evidence, allowing alternate valid paths |
| Efficiency | Compare cost only among successful solutions |
| Recovery | Test on injected failures. Never pay for creating an error deliberately |

Keep shaping rewards private to training. Evaluate all policies with the same terminal contracts. Check for repeated commands, needless clarifications, premature guesses and agents that maximize intermediate credit while failing the goal.

**Later extensions.** Add spreadsheet reasoning and formula repair using typed tables, document editing with preserved constraints, stateful calendar or inventory APIs, debugging with failing tests, CSV/JSON/Lua data transformations, cross-session memory and induction of unfamiliar operations from examples. Each should reuse the episode and scoring contracts with independent rosters. Defer implementation until the three initial suites are reproducible.

## 9. Delivery order and release checks

| Step | Work to land | Evidence needed to move on |
|---|---|---|
| 1. Shared runner | Records, manifests, visibility rules, budget checks, scripted policy and CLI registration | CPU tests pass at the exact context boundary. A tampered manifest fails. Existing benchmark commands still work |
| 2. Conversation | Workshop reducer, fixed and live play, replay and matched edits | Both room histories and all funding outcomes pass. An invalid action cannot change a commitment |
| 3. Reading | One reviewed book item and one synthetic triple, then both pilot sets | Blind reviewer agreement, verified evidence, solver parity and no keys in visible prompts |
| 4. Sandbox | Local worker probe, retries fixture, three adapters and independent scorer | Reference answers agree. Isolation, timeouts, output limits and teardown checks pass for every enabled backend |
| 5. Integrated pilot | Run the five development samples in section 5, including both conversation and SQL modes | Regraded scores match recorded scores. All omissions and model failures are accounted for. No source group crosses a split |
| 6. Calibration | Scripted controls, current Hula checkpoints, external baselines and targeted diagnostics | Review floor and ceiling effects, ambiguous grading, shortcut performance, coverage and cost. Fix specifications on development data |
| 7. Release | Freeze Smoke, Quick, Full and separate transfer IDs, checksums and grader versions | Rebuild from archived inputs, verify quotas and compare two independent replays. Publish the scoring protocol and initial results with coverage |

Keep CPU tests under `tests/test_context_*.py` and backend checks in a separately selected integration group. Use the existing benchmark, instruction and evaluation-context tests for regressions. The default tests must need neither a GPU nor a container engine. A missing runtime may skip its integration tests locally, but a release may claim support only after recording a successful probe and complete integration run.

**Decision after the pilot.** Inspect errors by task, distance, assistance and model size before scaling. If models solve a task only with supplied evidence, prioritize retrieval or exploration practice. If they still fail with the evidence present, examine reasoning and grading first. Expand a tier only after its reference policy fits the budget and the data distinguish meaningful strategies.
