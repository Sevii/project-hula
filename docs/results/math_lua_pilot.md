# Shrew16 pilot with plain prompts and SFT chat

The [follow-up question audit](../reviews/math_lua_quality.md) covers independent key checks, a reviewed 468-item score and all six mappings of the three-choice options.

**Keep the plain prompt for the benchmark.** Switching to Hula's SFT chat format gained zero correct core answers and lost nine. The plain runs scored 9/1,500 and chat scored 0/1,500. All nine successes were the answer `False`. The same 500 questions were used for each checkpoint, so these are counts of attempts.

**The strict parser missed some correct selections.** A separate check recovered 109 of 2,991 strict misses (3.6%). All came from matching the text of a multiple-choice option. Always picking the first option on those same responses would have scored 110. The pilot gives little evidence that formatting hides reliable reasoning.

## What changed with chat

Each row covers 100 GSM8K questions, 300 BIG-Bench Hard (BBH) questions and 100 MBPP-Lua functions. All six runs scored 0/100 on math, 0/100 on Lua and 0/96 on the separate easier diagnostics. The two three-option BBH tasks also scored zero under strict generation.

| Shrew16 | Prompt | Strict hits /500 | Parsed text /400 | Lua valid /100 | Hit cap /500 | EOS /500 | BBH ranked /300 |
|---|---|---:|---:|---:|---:|---:|---:|
| Base | Plain | 0 | 2 | 23 | 183 | 0 | 112 |
| Base | Chat | 0 | 0 | 0 | 156 | 0 | 113 |
| v9, 3 epochs | Plain | 8 | 16 | 7 | 142 | 109 | 107 |
| v9, 3 epochs | Chat | 0 | 0 | 0 | 42 | 170 | 113 |
| v9 + Smol 20k | Plain | 1 | 1 | 13 | 149 | 113 | 113 |
| v9 + Smol 20k | Chat | 0 | 0 | 0 | 174 | 136 | 115 |

Parsed text requires a final number or a permitted label. All 19 parsed responses were `False`. Lua validity includes programs that failed an assertion or raised a runtime error. Other stops include newlines and task delimiters. For v9, chat reduced cap hits by 100, yet produced no valid core responses. Chat often produced just a turn marker. The base returned only `A:` on 294/300 BBH items, v9 returned only `B:` on all 100 tracking items, and Smol returned only `A:` on all 100 Boolean items.

**Choice ranking** scores the most likely canonical answer string even when the model generated something else. Every run fell below the fixed True, B, B baseline of 116/300. A uniform guesser expects 116.7/300. Smol chat ranked A first on all 200 three-option questions. Its 115/300 overall illustrates how label preferences can produce a near-chance score.

| Chat minus plain | Core wins / losses / ties | BBH accuracy change, pp (95% interval) | Equal-domain change, pp (95% interval) |
|---|---:|---:|---:|
| Base | 0 / 0 / 500 | 0, no changed outcomes | 0, no changed outcomes |
| v9 | 0 / 8 / 492 | −2.67 [−4.67, −1.00] | −0.89 [−1.56, −0.33] |
| v9 + Smol | 0 / 1 / 499 | −0.33 [−1.00, 0.00] | −0.11 [−0.33, 0.00] |

The suite's overall score weights math, logic and Lua equally. Intervals use 2,000 paired bootstrap draws by group within each task. Zero changes cannot establish equivalence. For scale, 0/100 independent questions gives a one-sided 95% upper bound of about 3%. The 100 Lua items have 99 description groups.

## How many misses were recoverable?

Before inspecting the completions, I defined a separate [format check](../../runs/math_lua_prompt_pilot/format_check.py) for short answer prefixes, punctuation, markup, exact option text, complete Lua fences and repeated signatures. It leaves empty and capped responses as misses. It never supplies missing code or chooses between answers using the key. The original grades remain unchanged.

| Checkpoint | Plain additional hits / matched options | Always A on those items | Chat additional hits / matched options | Always A on those items |
|---|---:|---:|---:|---:|
| Base | 35/96 | 35 | 1/2 | 1 |
| v9 | 27/81 | 27 | 5/18 | 6 |
| v9 + Smol | 24/73 | 26 | 17/36 | 15 |
| **Total** | **86/250** | **88** | **23/56** | **22** |

Of these 306 selections, 228 were A. Relative to always choosing A, the models gained 24 correct answers and lost 25. With this check, totals would rise to 95/1,500 plain and 23/1,500 chat. These are exploratory counts. They measure what specific changes to grading can recover. They cannot assign a causal percentage of all errors to formatting.

### Additional checks on the saved responses

- **Boolean turn markers.** After seeing v9 chat emit `B: False`, I checked for a letter and colon followed by a complete Boolean label. This found 65 further responses, all from v9 chat. Of those, 62 said False and three said True. They scored 32/65, compared with 31/65 for always False. Bare `A:` and `B:` received no credit.
- **Math.** Taking the last number produced only two matches in 600 attempts, both from v9. One repeated a quantity in the question and one repeated a dollar amount without answering the requested comparison. Neither met the final-answer rule.
- **Lua.** The benchmark supplies an open function signature. v9 chat began a new declaration on 99/100 items. Across all six runs, 158 responses began with a matching function name and stopped within budget. I ran those completions alone, unchanged, against the original tests in WASM. **0/158 passed**, including 0/87 from v9 chat. There were 87 assertion failures, 38 runtime errors, 28 syntax errors and five timeouts. Smol chat also opened 61 responses with a Python code fence.
- **Easier diagnostics.** Of the 80 integer or label questions per run, only Smol plain produced any valid responses, three wrong Lua literal predictions. No Lua expression passed all five tests. The format check recovered zero diagnostic hits.

**Interpretation.** The strict protocol measures compliance with the answer format as well as correctness. Use the separate option-text and position-balanced results to assess how much the model follows the answer content.

## Reproduction and local records

The [protocol](../guides/math_lua.md) used `math_lua_v1` with frozen manifest `28ae86529cf0`, source `a15cd58ebb8f` and tokenizer `de37056106f0`. Each checkpoint ran twice with `--split pilot --device cpu --lua wasm`, once with `--chat`. The [SFT renderer](../../shared/posttrain/format.py) wrapped each unchanged prompt as `User\n{prompt}\nAssistant\n`. No extra instruction was added. Both conditions used greedy FP32 decoding, six passes, per-loop KV, identical caps and stops, and the Lua 5.4 WASM worker with LuaUnit 3.4. Jobs overlapped on the Mac, so elapsed times do not measure relative speed.

| Checkpoint and SHA-256 prefix | Plain summary | Chat summary |
|---|---|---|
| Base, 1B training tokens `9fea1dda3ff9` | [Plain](../../runs/shrew16/shrew16_1B/eval/15259/math_lua_v1/pilot/1798134869962945000/summary.json) | [Chat](../../runs/shrew16/shrew16_1B/eval/15259/math_lua_v1/pilot/1798134870890355000/summary.json) |
| v9, three epochs at 5e-5 `83e1e02a1675` | [Plain](../../runs/shrew16/shrew16_sft_v9_ep3_lr5e5/eval/375/math_lua_v1/pilot/1798134871504625000/summary.json) | [Chat](../../runs/shrew16/shrew16_sft_v9_ep3_lr5e5/eval/375/math_lua_v1/pilot/1798134873024110000/summary.json) |
| v9 + Smol 20k, one epoch `5d89143a5976` | [Plain](../../runs/shrew16/shrew16_sft_v9_smol20k_ep1/eval/1375/math_lua_v1/pilot/1798134873698653000/summary.json) | [Chat](../../runs/shrew16/shrew16_sft_v9_smol20k_ep1/eval/1375/math_lua_v1/pilot/1798134875314685000/summary.json) |

The [offline analysis](../../runs/math_lua_prompt_pilot/analyze.py) matched 1,788 pairs by checkpoint and item, checked file hashes, prompt lengths, generation tokens, stops and grading settings, and found no missing grades. Plain runs reproduced all 363 overlapping [smoke and diagnostic](math_lua_smoke.md) outputs and grades. Only the prompt experiment compares different wrappers. The standard checkpoint comparison still requires a single prompt format.

[Aggregate analysis](../../runs/math_lua_prompt_pilot/analysis.json) · [Per-item pairs](../../runs/math_lua_prompt_pilot/pairs.csv) · [Extra scoring script](../../runs/math_lua_prompt_pilot/replay.py) · [Replay outcomes](../../runs/math_lua_prompt_pilot/replay.json)

Run records, scripts and per-item data are private local artifacts under the Git-ignored `runs/` directory. The 1,966-item confirmation split was not evaluated.
