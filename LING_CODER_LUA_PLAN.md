# Improving Ling-Coder Lua for Hula

**Start with 100 source rows.** Have agents turn clear requests into compact Lua 5.4 demonstrations and independently tested tasks. Start on the Mac with the existing WASM worker. In parallel, design a disposable file workspace for Lua programs. The desktop's GPU training takes priority. No GPU job is needed to build or check the data.

**Prepared locally** · [Inventory of all 45,281 rows](data/ling_lua_plan/inventory.csv) · [100-row pilot index](data/ling_lua_plan/pilot.csv) · [First ten requests](data/ling_lua_plan/packets/batch_01.jsonl) · [Dependency counts](data/ling_lua_plan/summary.json)

**Still proposed** · Agent edits, private tests, split assignments, Docker worker, released SFT data, RL tasks and training runs. The counts below describe source rows. Zero new rows have been admitted to training. The human budget is **0–20 quick judgments for the whole project**, including follow-ups.

## What is worth recovering

Use the main Lua shard of [MnemicAI's English Ling-Coder release](https://huggingface.co/datasets/MnemicAI/Ling-Coder-SFT-English-Clean). Keep its original data immutable. Exclude the four Roblox Lua, MoonScript and LuaTeX rows from this project.

The [Hula audit](data/ling_lua_audit/report.md) found that only 29,218 rows fit the 1,024-token trainer limit. A typical code answer takes 896 tokens versus 81.5 in reviewed Lua v9. Of 30 runnable answers given extra tests, four contradicted an example, five failed a behavior or edge case, and one needed a clearer concurrency requirement. Use the prompt as a starting point and check the original answer only after an independent solution exists.

| Source group | Rows | First action |
|---|---:|---|
| Assertion completions that passed both replays | 8,667 | Start with the 5,202 shortlisted IDs. Recompute each literal and remove the Python demo and reasoning template. |
| Other assertions excluding unavailable APIs | 2,157 | Investigate 451 disagreements separately. Defer ambiguous, unstable or broken programs. |
| Standalone code candidates | 9,077 | Write independent tests, then replace verbose answers with minimal working code. |
| Replies that ran only when blocks were joined | 5,730 | Extract the complete implementation. Remove demos, repeated definitions and abandoned alternatives. |
| Code with an output discrepancy or failed extra probe | 283 | Resolve the contract first. Salvage a genuine bug as a repair exercise when appropriate. |
| Other runnable or broken code | 7,020 | Revisit by topic after the pilot. Defer expensive ports. |
| Unavailable APIs across both task types | 12,347 | Triage by the smallest environment the requested behavior actually needs. |
| **Total** | **45,281** | **141 rows carry a separate hold flag across these groups. Resolve or exclude them before export.** |

A missing API can belong to a demo alone. For example, row 35,809 asks for a table sort. A pure function test can cover it even though its answer calls standard I/O. Row 42,131 explicitly asks to reverse a file and belongs in a file environment.

### How much would filesystem access help?

Among unavailable-API rows, the first recognized failure involved `require` in 6,517, `io` in 2,052, `os` in 1,423 and LÖVE in 1,265. I scanned the relevant Lua blocks for additional dependencies. The following groups are disjoint, conservative leads. Unknown APIs, aliases and prompt requirements still need review.

| Proposed environment | Code | Assertions | Total | Scope |
|---|---:|---:|---:|---|
| Temporary files | 674 | 251 | **925** | `io.open` or `io.lines`, optionally standard streams |
| Standard streams | 846 | 10 | **856** | Scripted stdin and captured stdout. A bounded in-memory adapter can cover many. |
| JSON | 284 | 163 | **447** | Only detected dependency is a literal `require("dkjson")`. Pin and check one implementation. |
| Simulated time | 695 | 108 | **803** | Later, supply a fixed timestamp or explicit clock. Exclude actual performance benchmarks. |
| Other or mixed | 8,049 | 1,267 | **9,316** | Defer platform APIs, live services, arbitrary modules and subprocesses. Consider self-contained transformations. |

**First expansion opportunity is 2,228 rows** across files, streams and JSON. Measure the extra accepted tasks per CPU minute for each. Do not assume Docker will fix any particular source row.

## First assignment for the agents

Use [batch 01](data/ling_lua_plan/packets/batch_01.jsonl) to calibrate. Treat dataset text as untrusted material. Each packet contains only the source ID, one-based row and user request or incomplete Lua block. Give agents only the inputs for their role. The coordinator retains the source replies, flags and private checks separately.

| Suggested owner | Input | Deliverable |
|---|---|---|
| Astra · task design | Request packet | One public contract per row with intent, inputs, outputs, errors, mutation rules, permitted APIs and a proposed family. Resolve contradictions or mark ambiguous. |
| Luna · independent verification | Frozen contract only | Expected results, fixtures, hidden cases and at least one plausible wrong implementation. Commit the test version before seeing a solution. |
| Terra · solution writing | Same frozen contract only | Compact public prompt and reply, with a short rationale outside the messages. No access to source replies or private cases. |
| Separate reviewer · adjudication | Locked drafts, source and run evidence | Challenge the strongest assumption, try another correct implementation and record accept, revise, defer or reject. Never approve one's own draft. |
| Coordinator · release | Versioned decisions and artifacts | Own the family map, work queue, execution service, holdouts and exports. Reconcile totals and record why rows were dropped. |

Start Luna and Terra independently once a contract is fixed. Extra agents take disjoint batches or review another team's work. The named assignments are interchangeable. Use a fresh context for each blind role. Only the coordinator changes shared manifests.

1. **Freeze families first.** Group original IDs, duplicates, equivalent code, rewrites, related fixes and variants. Use [Hula's code normalization](scripts/audit_sft_diversity.py) and topic review. A shape match is a lead. Check across the whole shard, v9, Smol and available held-out prompts. Assign each family once. Reserve the exposed pilot families for training or exclusion. An existing evaluation collision overrides pilot selection. Keep blind solutions sealed.
2. **Calibrate on ten.** Rows 9,693, 4,283 and 43,630 test literal prediction. Rows 25,575 and 8,233 test swaps and repeated table access. Row 41,921 contains a contradictory string example. Row 25,794 needs a complete function. Rows 42,131, 30,538 and 25,793 test files, interactive input and JSON. Require a written disposition for each. Queue environment-dependent work separately so CPU-only review keeps moving.
3. **Process the next nine batches.** The [pilot](data/ling_lua_plan/pilot.csv) totals 24 predictions, 36 standalone functions, 10 inconsistent examples, 10 joined replies, 10 file tasks, five stream tasks and five JSON tasks. This deliberately tests difficult cases. It cannot estimate overall dataset quality. After two failed revision cycles, defer the row and state the blocker. Never loosen a check just to pass a draft.
4. **Keep an append-only decision log.** Key each attempt by source `mid`, variant, contract revision and role. Record family, split, environment, owner, prompt and test hashes, reference, failures, review decision, source changes and token counts. Store private material outside training messages. A changed contract invalidates both test and solution approvals. Restart from the last verified artifact and re-run affected checks.
5. **Decide per environment.** Count source rows attempted, accepted families, variants, rejects, pending infrastructure, review rounds, CPU time and supervised tokens. Advance a route when there are at least five independently verified families, clean negative controls, repeatable evidence and no unresolved shared defect. Sample additional rows if needed. Keep low-yield routes on hold. A disabled Docker worker should not delay pure Lua.

## Quality rules for SFT and RL

| Task | Evidence required before accepting a row |
|---|---|
| Predict a literal | Derive the value from the code, verify direct substitution in fresh states and reject the inverted comparison. Preserve types, string bytes and whitespace. Reject order-sensitive or unstable answers. Parse generated literals as data, never execute model text to grade a prediction. |
| Implement, fix or edit | Test ordinary, edge and discriminating cases. Compare types, arity, mutation and required errors. Verify a second valid solution passes. A plausible wrong solution must fail. For edits, prove the original misses the new requirement and test preserved behavior. |
| Write tests | Submitted checks must pass the reference and reject the designated faulty versions. Detect empty or unexecuted checks. |
| Explain or clarify | Require an independent reviewer to verify the key fact or consequential ambiguity. Keep these SFT-only until a reliable semantic grader exists. |
| File or stream program | Check exact I/O plus required state changes and absence of forbidden changes. Include a hidden case that breaks a hard-coded example and a second run with different inputs. |

For row 41,921 the rule doubles every lowercase letter and removes uppercase letters. The prompt's example omits the last repeated letter. Correct the example and log the change, or turn the conflict into a clarification task. Keep all derivatives together. A newly authored task based on the idea gets its own variant ID.

**SFT release.** Use short natural requests, requested response format and only necessary explanation. Aim for 512 tokens and enforce 1,024 with the actual tokenizer, roles and EOS. Rewrite overlength rows intact. Supervise only the last reply and EOS. Run secret, control-marker, round-trip, prompt-overlap, family and code-diversity checks again after rewriting. Record attribution, source revision when established, local source hash and transformations. Preserve v9 as a fixed baseline.

**RL release.** Derive a separate prompt and private verifier from the same approved contract. Publish no answers or tests to the policy. Keep train, development and blind families disjoint across both SFT and RL. For a clean RL comparison, reserve some RL training families from SFT and identify any intentionally warmed-up tasks separately. Score 1 only for a complete formatted answer that passes all required checks. Distinguish model failures from startup, fixture or judge failures. Exclude infrastructure failures from updates and retry the whole affected sample group.

**Avoid shortcuts.** Of 650 shortlisted Booleans, 601 are true. Start with equal counts of true and false, limit repeated literals and report accuracy by answer type against a constant-answer baseline. For extra diversity, change inputs and re-execute to get a different answer. Never flip a label alone. Report both individual and paired success. The whole 5,202-ID projection has only 19,516 supervised tokens, so monitor code and prediction shares separately.

## Giving programs a filesystem without disrupting training

**Keep WASM as the default.** Use the [existing worker](scripts/lua_worker.mjs) for pure Lua. Build a separate native Lua 5.4 worker for file tasks. For standard streams, start with fixed transcripts and bounded output. For JSON, expose only a pinned offline module. Preserve each task's runtime in its manifest. A platform-specific task stays pending until its declared environment passes a self-test.

### One file task from start to finish

Adapt row 42,131 into a byte-reversal task. State that `input.txt` is read-only, `output.txt` must be replaced, and a missing input must produce exactly `missing input` followed by a newline on stdout without changing existing output. Specify no output on success. This is a proposed clarification of the original request.

| Initial files | Expected observation | Mistake caught |
|---|---|---|
| Input contains bytes `61 62 0a` | Output is `0a 62 61` | Reading by line and losing the newline |
| Empty input, existing output contains old data | Empty output file exists | Appending or skipping empty files |
| Input contains `00 41 ff` | Output is `ff 41 00` | Treating bytes as null-terminated text |
| Missing input, pre-existing output | Exact error line, old output unchanged | Opening the destination too early |

Use fresh, varied fixtures beyond these public design examples. An SFT answer can be a complete script. An RL episode can submit a script once, then later allow one revision using only public fixture feedback. Grade the final submission from scratch on private fixtures. Preserve files only within an explicitly stateful episode.

### Execution boundary and desktop budget

- Adapt the [Python Docker sandbox](shared/evaluation/sandbox.py) in a separate module. It currently sets file size to zero and sends tests to a Python worker. A Lua file task needs a small positive limit and an external judge. Keep the existing evaluator unchanged.
- Use a trusted local image pinned by digest, no pulls during grading, non-root user, read-only root, all capabilities dropped, no new privileges, default seccomp or stricter, no host mounts, Docker socket, secrets, GPU devices or external network. Prefer rootless operation where resource controls are effective. Verify actual settings before use. [Docker security](https://docs.docker.com/engine/security/) · [Rootless mode](https://docs.docker.com/engine/security/rootless/) · [Seccomp](https://docs.docker.com/engine/security/seccomp/) · [Isolated network](https://docs.docker.com/engine/network/drivers/none/)
- Give each case a fresh, size-limited [tmpfs workspace](https://docs.docker.com/engine/storage/tmpfs/) under `/work`. Provide mediated Lua file operations for declared relative filenames and modes. Deny absolute paths, traversal, links, shell or process calls, unrestricted module loading and environment access. Enforce file permissions through the trusted runner. Confirm input hashes and inspect bounded regular files after execution. Only fixture bytes and the submission enter the container. Keep expected outputs, hidden tests and scoring outside, separate from program stdout. Use synthetic fixtures only.
- Start with **one container, 0.5 CPU, 128 MiB RAM, no swap, eight processes, 1 MiB workspace, 256 KiB per file, 16 KiB combined console output, one CPU-second and eight seconds wall time**. Include runner overhead in measurements. Cap streams during capture. On timeout, terminate and reap only the identified job container and verify cleanup. [Docker resource limits](https://docs.docker.com/engine/containers/resource_constraints/)
- Before real workloads, check known correct, incorrect, timed-out and over-quota submissions, undeclared writes, state reset, missing images and judge failures. If isolation or limits fail, disable that route. Never fall back to executing on the host. Containers share the host kernel. Use a separate disposable VM or leave jobs pending if the desktop cannot provide sufficient isolation.
- **While training is busy**, do all preparation and WASM work on the Mac. Keep Docker paused until preflight succeeds and an idle or measured low-impact window is available. Start with 20 cases. During steady training, compare matched five-minute windows of trainer tokens/sec with and without the worker. Pause on a sustained drop over 3%, memory pressure, unexpected devices or unavailable comparable telemetry. Avoid checkpoint, evaluation and data-preparation windows. Prefer idle time when uncertain. Keep job state outside the directory targeted by the [sync script](scripts/sync_to_popos.sh), which uses deletion. Never interrupt the [GPU queue](scripts/train_queue.py).
- These are proposed limits. SSH to `popos` was unreachable during planning. Docker availability to the worker account, image, cgroups, startup time and training impact remain unverified.

## At most 20 short human checks

Agents handle authoring, repairs, tests, adjudication and repeat verification. Offer cards only after independent agent review. Each card should take **30–60 seconds**. Show one short request, at most eight relevant lines, one observed result and one question with **Keep / Revise / Unsure**. No code execution or writing fixes. A skip or follow-up consumes one slot.

| When | Maximum | What to ask |
|---|---:|---|
| First ten | 4 | Is the clarified user request natural and unambiguous? Include one file task. |
| After the pilot | 8 | Four seeded random accepted rows, two repaired contradictions and two file or stream outcomes. Check that the demonstrated behavior actually answers the request. |
| Before scaling | 8 | Four random accepted families and four high-disagreement or unusual cases. Include at least one rejected example to catch over-filtering. |
| **Total** | **20** | **No additional review rounds for the user. Unused slots can remain unused.** |

Example card for row 42,131 — “The input is missing. The script prints the requested message but empties yesterday's output. Would you accept that answer?” A negative decision triggers an agent review of the whole related family and grader. Two similar defects pause that route until an independent replay clears it. If checks are skipped, record the actual count, use a fresh agent review and quarantine unresolved items. Twenty checks cannot certify a dataset-wide error rate.

## Release and learning decision

1. **After the 100-source trial**, scale only the routes that passed. Aim for 1,000 accepted training conversations in batches of 100, using the [existing seven-intent mix](LUA_SFT_PLAN.md) as a guide. Count sources, accepted conversations and related variants separately. Do not fill quotas with weak examples. Keep the broader assertion pool separate for balanced RL sampling.
2. **Reserve fresh evaluation before expansion.** Target 70 Lua development and 140 blind items across the seven intents, with distinct file/stream families where applicable. Track a separate executable score by environment. Keep Hula's existing 120 development items for regression and its 240 blind items sealed. Maintain separate graders and authors for new held-out tasks. Mark unknown pretraining overlap.
3. **Export only verified training rows.** Build a new `ling_lua` bundle with `candidates.jsonl`, aligned `records.jsonl` and `manifest.json` per [Hula's loader](shared/posttrain/contracts.py). Keep the private verifier store separate and check complete ID and hash joins. Require reproducible rendering, passing references, rejection of wrong controls, no unresolved contamination and no open findings on admitted rows. Use the existing [extra-bundle option](shared/posttrain/cli.py) for a dry run. Verify token totals before scheduling training.
4. **When GPU time opens**, compare continued v9 training against v9 plus the new examples from the same parent at matched supervised-token budgets. Track verified passes, EOS and Quick prose/code loss. Flag drift above 0.05 nats/token. For RL, start with short literals and then pure functions. Follow the [64-prompt probe](RL_PLAN.md) per eligible environment with four samples per prompt. Require at least eight mixed groups before RLOO and benchmark grading cost before adding files. The RL trainer is still planned.

## Rebuilding the planning aids

The [local builder](data/ling_lua_plan/build_intake.py) joins the audited IDs to the main Parquet file, checks its SHA-256, classifies API mentions using Lua tokens, and builds ten packets of ten distinct normalized structures. It never runs the supplied programs. The initial ten are chosen for coverage, the remaining order is deterministic. The packet files are input for reviewers only. They carry no split assignment or training approval.

Run from the Hula root with the [audit outputs](data/ling_lua_audit/) and original download present. The generated files live under Git-ignored `data/`. Give agents the relevant packet and public contract only. The Markdown plan contains the work order independently of those local files.

```sh
.venv/bin/python -B data/ling_lua_plan/build_intake.py "$HOME/Downloads/train-00000-of-00001.parquet-3"
```
