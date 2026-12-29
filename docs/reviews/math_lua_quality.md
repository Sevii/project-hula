# Shrew16 pilot question audit

**Use the 468-question reviewed score alongside the frozen 500-question pilot.** The two scores agree on every domain for all three checkpoints with both prompt formats. The review found real source problems, but those questions do not explain the low scores in these runs.

This is a retrospective development check. The original prompts, keys, strict graders, run records and confirmation split are unchanged. No additional training was performed.

## What was checked

| Task | Pilot | Kept | Evidence |
|---|---:|---:|---|
| GSM8K | 100 | 93 | All questions and keys matched the pinned source. Independent calculations agreed on 97. Three discrepancies and four additional wording concerns were set aside. |
| BBH Boolean expressions | 100 | 100 | Evaluated the syntax trees directly. All keys matched. |
| BBH ordering | 100 | 100 | Enumerated the six possible orders of each set of objects. Every question had one solution and one matching option. |
| BBH tracking | 100 | 100 | Replayed the swaps from the initial state. All final objects matched their keys. |
| MBPP-Lua | 100 | 75 | All 308 translated assertions reproduced the Python inputs and expected values. Independent Lua implementations passed 85 tasks. Fifteen disagreements and ten additional contract or coverage concerns were set aside. |

The 96 easier diagnostics remain separate. Recomputing the sums, tracing swaps backwards and running the Lua literals and expressions verified all 96 keys. The 100 BBH ordering questions use 71 different sets of premises. Some ask about different positions in the same scenario. Treat these as related observations when interpreting small differences.

### Why exclude an item?

- **Math.** One reference counts different daily quantities for two people despite the question giving them the same quantity. Another compares a relative percentage with a percentage-point difference. A third is ambiguous about how much stock is divided between two periods. Four more depend on assumptions about package allowances, dates, a multiplier or the scope of a percentage.
- **Lua.** The original tests include incorrect uppercase counts, a purported maximum smaller than an achievable product and a case that violates its stated input shape. Other failures depend on conventions such as indexing, numeric precision or which elements to return. Ten further tasks passed the reference probe but had issues such as an undocumented error value, a mismatch in the input type or missing coverage of the requested behavior.
- **Controls.** Each retained Lua problem accepted a working function body in the same pinned WASM grader, within the token budget and stop rules. All 100 Lua problems rejected a constant function that returned the expected value of their first case. Passing a few assertions cannot establish general correctness. The review does not certify that every retained question has only one possible interpretation.

The [exclusion list and reasons](../../scripts/review_math_lua_pilot.py) are fixed for this manifest. They apply identically to every checkpoint. Dropping a question removes it from the denominator. No alternative answer gets credited.

## Does the answer order change the result?

For the 200 three-option items I ran **all six permutations** of the displayed options on each checkpoint with plain prompts. The question stem stayed fixed. Each correct answer occupied A, B and C twice. Independent solvers verified all 1,200 mappings. All 600 repeats with the original order reproduced the pilot tokens, stops, completions and choice log probabilities.

| Shrew16 | Ranked correct, original /200 | Ranked correct, all orders /1,200 | Same top letter in all six /200 | Correct / interpretable generated answers |
|---|---:|---:|---:|---:|
| Base | 70 | 399 (33.25%) | 191 | 190/578 |
| v9 | 57 | 386 (32.17%) | 119 | 166/483 |
| v9 + Smol 20k | 65 | 393 (32.75%) | 171 | 166/475 |

A fixed letter scores exactly 400/1,200. **No checkpoint ranked the same answer content first across all six permutations on any question.** This shows a strong dependence on the mapping. The permutations reuse questions, so there are still only 200 questions per checkpoint.

Strict generation produced zero valid A/B/C labels in 3,600 attempts. The last column uses the [pilot's separate option-text check](../results/math_lua_pilot.md). It excludes unparseable responses, so it measures correctness conditional on producing an interpretable answer. In the earlier plain and chat pilot the 306 additional selections broke down as A 228 (74.5%), B 49 (16.0%) and C 29 (9.5%).

For small models, read label validity, option-text matches and position-balanced ranking together. The strict score alone cannot distinguish failure to emit a letter from failure to choose correctly. The original-order and balanced rankings here are both close to chance.

## Reuse the review

From the Hula root, pass a completed pilot directory to the [review script](../../scripts/review_math_lua_pilot.py). It reads the saved grades, checks the frozen manifest and item identities, and prints JSON. It requires no new inference. Missing grades on retained tasks suppress the affected scores.

```bash
.venv/bin/python scripts/review_math_lua_pilot.py \
  runs/shrew16/shrew16_sft_v9_ep3_lr5e5/eval/375/math_lua_v1/pilot/1798134871504625000
```

The following evidence lives in the private, Git-ignored runs directory. Keep it separate from training.

- [Reviewed scores for all six runs](../../runs/math_lua_quality/reviewed.json) and [original pilot report](../results/math_lua_pilot.md)
- [Source and key checks](../../runs/math_lua_quality/verification.json), [math comparison](../../runs/math_lua_quality/math.json), [Lua probes](../../runs/math_lua_quality/lua_review.json) and [constant controls](../../runs/math_lua_quality/constant_controls.json)
- [Mapping results](../../runs/math_lua_quality/orders.json) and [per-question CSV](../../runs/math_lua_quality/orders.csv)
