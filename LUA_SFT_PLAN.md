# General Lua instruction following with supervised fine-tuning

Build **100 reviewed training conversations**, then grow the same set to **1,000** and **20,000**. The first experiment asks whether a Hula checkpoint can respond to a user's request in the requested form. A good model should know when to fix a function, when to explain its behavior, and when to ask a question.

Start with the [100 authoring briefs](docs/reviews/lua_sft_pilot.md). Each brief gives a task and a way to catch a plausible wrong answer. Only accepted conversations count toward the supervised fine-tuning (SFT) milestones. Keep evaluation prompts separate.

## What to build

Use English requests and standard Lua 5.4 for the pilot. Include all relevant code and assumptions in the conversation. Use ordinary names, short snippets and realistic requests. Some users want only a replacement function. Others want a diagnosis, an explanation for a beginner, or a test that reproduces a bug. The requested response form is part of correctness.

| Primary user request | 100 | 1,000 | 20,000 | What earns a pass |
|---|---:|---:|---:|---|
| Implement a behavior | 30 | 300 | 6,000 | Matches the contract on unseen inputs |
| Diagnose and fix a bug | 20 | 200 | 4,000 | Reproduces the failure, fixes it and preserves working cases |
| Change or refactor code | 15 | 150 | 3,000 | Makes the requested change and preserves stated invariants |
| Write tests | 10 | 100 | 2,000 | Passes on the reference and catches specified faulty implementations |
| Predict output or return values | 10 | 100 | 2,000 | Matches the runtime result and requested representation |
| Explain or review code | 10 | 100 | 2,000 | Correct mechanism, consequence and requested level of detail |
| Clarify an incomplete request | 5 | 50 | 1,000 | Identifies a decision that changes the answer and asks one focused question |
| **Total training conversations** | **100** | **1,000** | **20,000** | **One primary request per conversation** |

These are proposed quotas. Count repeated turns once. Track topic, difficulty, response form, source and length separately. Balance the number of examples **and** inspect each category's share of supervised tokens. A few long functions can dominate the loss.

### Where the examples come from

The expanded local collection at `../Reference_Repositories/lua` has 28 repositories, 15,716 regular `.lua` files and 57,982,012 source tokens with the trained Hula 8,192-token BPE. Applying [Hula's file filters](data_build/build_corpus.py), exact deduplication and checks against the local Track A holdout and Track B files leaves 11,903 files and 41,079,897 tokens, before headers. **LuatOS contributes 72.6% of those tokens.** Sampling by file size would turn this into an embedded development course.

A static scan found 37,644 distinct candidate function bodies. It counted named top-level declarations in parseable files outside common test paths, with at least 16 continuation tokens and a signature plus continuation that fit Hula's context. These are leads for authors. A signature alone rarely tells us which behavior the user wanted.

| Local sources to inspect | Turn these into self-contained requests |
|---|---|
| `Lua/src` and `Lua/.spec` (TheAlgorithms), `Penlight/lua/pl`, `lua-stdlib` | Queues, ordered insertion, table transforms, iterators and edge cases. Inspect hidden spec directories separately from the pretraining filter. |
| `inspect.lua`, `json.lua/test`, `luautf8`, `lite/data/core` | Quoting, nested values, byte offsets, text edits and deterministic display |
| `knife/knife`, `bump.lua/spec`, `busted/spec` | Closures, callback lifetimes, rectangle boundaries and regression tests |
| `xmake/xmake/core/base`, `luarocks`, `kong`, `apisix` | Option precedence, version parsing and data validation with explicit inputs |
| `LuatOS`, `skynet`, `luvit`, `hammerspoon`, Neovim projects | Pure state transitions given a list of events. Supply fake clocks or callbacks. Leave device, editor and network APIs out of the pilot. |

Write fresh examples from the behavior. For repository-derived work, record the repository, commit, path, symbol or test, license and any required notices. Check the actual file and exclude unclear provenance, vendored code, generated files and secrets. Preserve dialect information. Port the idea and verify it under the target runtime before labeling it Lua 5.4. Keep at least half the set independently authored and cap any one repository at 10% of all conversations. Group forks and copied modules together for that cap.

## First 100 · establish the standard

1. **Start with ten.** Draft I01–I03, F01–F02, E01, T01, P01, X01 and C01 from the [pilot list](docs/reviews/lua_sft_pilot.md). Cover every request type. Have the reviewer solve each prompt without seeing its target. Revise any prompt that admits two materially different interpretations unless the question itself is the task.
2. **Write the checks before the reference answer.** State the public contract, one ordinary case, an edge case and a tempting mistake. Keep hidden cases consistent with everything the user was told. For a code task, demonstrate that a plausible wrong implementation fails. For prose, list required facts and a disqualifying misconception.
3. **Calibrate the format and grader on those ten.** Validate the records, render training text, inspect the first and last supervised tokens and run the checks. Intentionally submit a correct answer with the wrong format to test instruction compliance. Fix the process before drafting the other 90.
4. **Finish in three batches of 30.** Vary prompt length and style. Include tersely reported bugs, snippets with incomplete context for clarification, and explicit restrictions such as preserving inputs or returning two values. Review all 100, replace rejects within their category, freeze the release and publish the counts.
5. **Run a small learning check.** Compare the starting checkpoint and the fine-tuned checkpoint on the same separate development prompts. Inspect errors by type. Correct training mechanics if the model cannot learn ten examples. If it memorizes them yet ignores the requested format on new tasks, add varied requests and contrasting formats at 1,000.

Keep the pilot single-turn. Aim for at most 512 total tokens for most records, with a pilot ceiling of 1,024 including the answer and EOS. Rewrite long examples instead of truncating. These are starting choices for Loop30 and ProbeLoop50, both of which currently support 4,096 positions.

### Worked example F01

**User**

> Fix this Lua function. For a plain options table, use the fallback only when the key is absent. Return the original value without changing the table. Keep the signature. Return only the function, with no Markdown.
>
>     function option(t, key, fallback)
>       return t[key] or fallback
>     end

**Assistant** (the fence is for display only)

```lua
function option(t, key, fallback)
  local value = t[key]
  if value == nil then
    return fallback
  end
  return value
end
```

**Private checks** include a missing key with a string fallback, a missing key with a false fallback, and present values of `false`, `0`, `""` and a table. Check table identity, input preservation, one return value and no extra prose. The original must fail the present-false case. A different implementation that satisfies the contract passes.

## At 1,000 · test whether the behavior transfers

Add **900 accepted conversations in nine batches of 100**. Retain the pilot IDs. Use development errors to choose topics inside the quotas. Keep the final test prompts sealed.

- Include **100 two-turn conversations** in the cumulative set. Give a real follow-up such as “Keep the old return type, but let me pass a custom separator.” Include the first answer in context and grade the final revision against both turns.
- Include **50 pairs** of closely related requests where one condition changes the correct answer. For example, ask for an in-place edit versus a copy, or an explanation versus a patch. Count the 100 conversations inside the quotas. Put both members in the same split. Reject pairs whose answers are interchangeable.
- Add new scenarios from library tests, short faulty programs and original tasks. Vary the data structure, interface or failure mode. Identifier swaps, restatements and new constants alone do not add examples.
- Review every conversation. Track rejections by cause and source. Recheck the first 100 with the updated verifier. Freeze v1 only when the entire set passes and every evaluation family is disjoint.
- Compare 100 versus 1,000 from the same base. Run a control that repeats the smaller set to match supervised tokens. Before scaling, look for improved held-out task success beyond formatting and repetition. If the larger set only improves syntax, investigate missing Lua knowledge, weak tests and ambiguous instructions before commissioning more data.

## At 20,000 · scale verified tasks

Add **19 batches of 1,000**. At 5,000 and 10,000, repeat the development comparison and check for concentration by source, task and template. Keep 2,000 multi-turn conversations and 1,000 contrasting pairs in the cumulative 20,000. These are overlapping attributes, never extra rows.

- Build reusable task specifications with independently written reference checks. Generate candidate requests from new combinations of behaviors and constraints, then verify each one. For a repair, seed a specific defect into a known working program and require a failing case. For a test-writing request, save an unseen faulty implementation.
- Keep at most four accepted conversations per underlying problem, including variants. Plan for **at least 5,000 distinct problem families**. Estimate authoring volume from observed acceptance by category at 1,000. At a 60% acceptance rate, the next 19,000 would take about 31,667 drafts.
- Run automatic checks on every item. Review every explanation, clarification, mixed prose answer, new generator and flagged record. Independently audit at least 100 of the remaining machine-graded items per batch, stratified by source and user intent. If fewer remain, inspect all. Any critical failure or more than two substantive errors in a 100-item audit holds the batch for repair, a full affected-family review and a fresh audit.
- Release a reproducible manifest with accepted and rejected counts, coverage, unique families, source shares, token distributions, overlap report, runtime and tokenizer identities. Keep the last passing version if a batch fails. Report the final comparison against the base, 100 and 1,000 on one common, untouched test set.

## Data and grading contract

**Storage.** Keep the build separate from the [pretraining manifest](data_build/manifest.json). Proposed paths are `data_build/lua_sft/` for versioned authoring and validation tools, `data/lua_sft/<version>/` for private records and checks, and `shared/` for the model-independent SFT reader. The repository ignores `data/` and JSONL files. Archive versioned data and its hashes alongside the training data on `popos` before relying on a release.

| File | Contents |
|---|---|
| `records.jsonl` | Stable ID, split, family ID, primary intent, topic, difficulty, runtime, output format, ordered user and assistant messages, provenance, review status and check ID |
| `checks.jsonl` | Private fixtures, typed expected returns, faulty implementations or prose rubric, keyed by check ID |
| `train.jsonl` | Accepted training IDs and messages only. Render only message content and role delimiters. |
| `dev.jsonl`, `test.jsonl` | Frozen evaluation IDs and visible context without the target answer. Keep evaluation keys separate. |
| `manifest.json` | Version, parent, hashes, split membership, generator revisions, counts, sources, rejection reasons and token statistics |

**Execution.** Add a Lua worker following [Hula's existing Python sandbox](shared/evaluation/sandbox.py). Pin a local Lua 5.4 image by digest. Run each submission in a disposable, unprivileged, read-only container with no network, host mounts or secrets, with CPU, memory, output and time limits. Keep expected results outside the submission's environment. Use a fresh state for independent cases and an explicit sequence for stateful ones. Verify the worker with known passes, failures and a timeout. If execution is unavailable, leave the affected rows pending. [Loop30's earlier evaluation](docs/loop30_results.md) encountered a Docker socket issue, so check this before bulk authoring.

**Scoring.** Require the requested format and all semantic checks. Run code on at least three cases where applicable. Check return count as well as values, including trailing nils, booleans, aliasing and mutations. For edits, compare old and new behavior on unaffected cases. For test-writing, require the tests to pass on correct implementations and fail on the targeted defects. For traces, compare deterministic output including line breaks. Avoid unspecified iteration order, ambiguous table lengths and machine-specific error strings. For prose, a reviewer checks every required fact and rejects contradictions, unsolicited code or a needless clarification. Accept equivalent wording.

**Training.** Use the checkpoint tokenizer. Render `User\n<request>\nAssistant\n<answer>` with one EOS after the final answer. Repeat the role lines for earlier turns. Encode each segment consistently at training and inference. Supervise only the final answer tokens and EOS. Mask roles, preceding turns, user text and padding after the next-token shift. Start with one conversation per sequence and right padding. Keep fixtures and metadata out of model inputs. Test that changing padding does not change loss. The [chunked loss](shared/kernels/torch_ops.py) currently divides by all positions, so normalize by the count of supervised targets for SFT and compare against a direct masked loss.

## Evaluation and release decisions

Reserve independent evaluation families **before** expanding training. Group a source function, its tests, related bugs, solutions, paraphrases and contrasting variants under one family ID. Assign the whole family to one split. Remove exact duplicates and review similar prompts and normalized code across splits. Compare with Track A, the [existing Python tasks](shared/evaluation/python_tasks.py) and available pretraining data. Keep evaluation solutions out of future Lua pretraining. Record any unknown prior exposure.

| Train milestone | Extra dev prompts | Extra blind test prompts | Decision |
|---|---:|---:|---|
| 100 | 14 | 28 | Can the pipeline learn all seven response types? Inspect individual failures. |
| 1,000 | 70 | 140 | Do varied examples improve success over matched repetition? |
| 20,000 | 350 | 700 | Does the improvement hold across topics, instructions and follow-ups? |

Allocate each evaluation panel equally across the seven intents. Grow dev cumulatively. Use a **fresh** blind panel per milestone and evaluate earlier checkpoints on it too. Never use test failures as training seeds. Freeze prompts, grading rules and generation limits before comparing checkpoints. Include some tasks authored independently of any repository and some from modules withheld from training.

Use one greedy response per prompt. Report **fully correct and instruction-compliant answers** as counts by intent and the mean success rate across intents. Also report format compliance, executable pass rate, trace accuracy, rubric scores, timeouts and truncations separately. For contrasting pairs, report how often both requests succeed. Compare on identical IDs and estimate uncertainty by resampling whole families at the larger milestones. Treat four blind tasks per intent in the pilot as a diagnostic.

A release needs the planned counts, complete provenance and checks, no unresolved split overlaps, no secrets, successful reference grading and a reproducible rendering of every training record. Keep dataset acceptance separate from model performance. A weak checkpoint can fail a well-formed task.
