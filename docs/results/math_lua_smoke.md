# Shrew16 smoke and diagnostic results

**All three checkpoints scored 0/25 on strict generation.** This small run verifies the evaluator and identifies failure modes. Five examples per public task are insufficient to rank the checkpoints. The 500-item development pilot, 1,966-item confirmation run and additional HumanEval pass were left for separate experiments.

[Protocol and commands](../guides/math_lua.md) · [Local frozen manifest](../../data/eval/math_lua_v1/manifest.json)

## Public smoke test

| Shrew16 checkpoint | GSM8K | BBH generated | MBPP-Lua | BBH choice ranking | EOS stops | Cap hits |
|---|---:|---:|---:|---:|---:|---:|
| Base, 1B tokens | 0/5 | 0/15 | 0/5 | 3/15 | 0/25 | 8/25 |
| v9, three epochs at 5e-5 | 0/5 | 0/15 | 0/5 | 8/15 | 7/25 | 7/25 |
| v9 + Smol 20k, one epoch | 0/5 | 0/15 | 0/5 | 3/15 | 8/25 | 6/25 |

- **Math.** The base hit the cap on all five questions. Both tuned models stopped earlier on most items, yet neither produced a valid strict final number.
- **Logic.** The three-epoch v9 model produced one valid Boolean label and it was wrong. All other generated answers across the models were invalid, empty or truncated. When asked to rank the canonical strings by likelihood, the base preferred False, A and A on every item in the respective tasks. The v9 model varied its choices but its 8/15 only matched the fixed True, B, B baseline on these items.
- **Lua.** The base had two syntax errors, one runtime error, one timeout and one truncation. The v9 model had two syntax errors, a runtime error and two truncations. Two v9 + Smol programs reached the tests and failed an assertion. Its other three attempts were syntax errors or truncated.

## Easier diagnostics

**Each checkpoint scored 0/96.** Every checkpoint missed all 16 items in each of the six groups. The absence of correct generations makes it particularly useful to check the failure categories.

| Checkpoint | Valid integer or option answers out of 80 | Lua expression failures out of 16 | Two-term sum NLL | Lua literal NLL | Lua expression NLL |
|---|---:|---|---:|---:|---:|
| Base | 0 | 16 assertions | 4.270 | 3.209 | 3.178 |
| v9, three epochs | 0 | 14 assertions, 2 runtime errors | 3.768 | 3.199 | 2.957 |
| v9 + Smol | 3 | 16 assertions | 3.800 | 2.687 | 2.623 |

NLL is the negative log likelihood of the reference answer in nats per token under the same tokenizer. Lower is better. The Smol variant assigned more probability to the expected Lua answers. Its three valid literal predictions were all wrong. The base filled every expression with a constant, returning zero on 15 of the 16 tasks. Every expression had five hidden inputs.

**Next experiment.** On development items, compare the same weights with the plain prompt and the optional Hula chat wrapper. Track valid answer count alongside verified hits. The missing labels and numbers make it hard to isolate reasoning from answer format. Leave the confirmation set untouched during that comparison.

## Run records

The local CPU runs used plain prompts, FP32, greedy decoding, six passes, per-loop KV, tokenizer `de37056106f0`, manifest `28ae86529cf0`, source hash `a15cd58ebb8f` and LuaUnit 3.4 in the Lua 5.4 WASM worker. **No grades were unavailable.** All three independent repeats matched 25/25 token sequences, stops and grades. An earlier base run with a different source hash was excluded. CPU work overlapped during verification, so these runs do not establish comparative speed.

| Checkpoint hash prefix | Smoke | Repeat | Diagnostics |
|---|---|---|---|
| Base `9fea1dda3ff9` | [Summary](../../runs/shrew16/shrew16_1B/eval/15259/math_lua_v1/smoke/1798134353115649000/summary.json) | [Check](../../runs/shrew16/shrew16_1B/eval/15259/math_lua_v1/smoke/1798134422067005000/repeat.json) | [Summary](../../runs/shrew16/shrew16_1B/eval/15259/math_lua_v1/diagnostics/1798134516277127000/summary.json) |
| v9 `83e1e02a1675` | [Summary](../../runs/shrew16/shrew16_sft_v9_ep3_lr5e5/eval/375/math_lua_v1/smoke/1798134470229292000/summary.json) | [Check](../../runs/shrew16/shrew16_sft_v9_ep3_lr5e5/eval/375/math_lua_v1/smoke/1798134557087280000/repeat.json) | [Summary](../../runs/shrew16/shrew16_sft_v9_ep3_lr5e5/eval/375/math_lua_v1/diagnostics/1798134563608282000/summary.json) |
| v9 + Smol `5d89143a5976` | [Summary](../../runs/shrew16/shrew16_sft_v9_smol20k_ep1/eval/1375/math_lua_v1/smoke/1798134486402895000/summary.json) | [Check](../../runs/shrew16/shrew16_sft_v9_smol20k_ep1/eval/1375/math_lua_v1/smoke/1798134586991037000/repeat.json) | [Summary](../../runs/shrew16/shrew16_sft_v9_smol20k_ep1/eval/1375/math_lua_v1/diagnostics/1798134602593661000/summary.json) |

The artifact links point to private, Git-ignored local files. The planned v9-only one-epoch child and trained Gecko50 were unavailable on this machine. SSH to `popos` returned “No route to host”. The Docker execution path remains unverified here.

## Grader checks

Two independent builds produced the same manifest. All 2,069 reference math and logic answers passed their strict parsers in canonical format. All 558 translated Lua programs rejected a nil-returning stub by assertion in WASM. The positive and negative upstream fixtures and the fourth-assertion, premature exit and timeout controls passed. These controls test the runner. They cannot establish semantic equivalence of every translated problem.
