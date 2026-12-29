# Prime and Hive after one billion training positions

**Prime leads on paired Lua execution. Hive leads on the math, logic and programming pilot.** At the nine-cycle default, Prime solved 42 more Lua pairs out of 600. Hive’s pilot advantage came mostly from answering Boolean questions in the expected format. Validation loss was nearly tied. Neither model showed reliable multi-hop reasoning or maze solving.

For the next Loop Fuel experiment I would start with Prime if the priority is tracking program state. Keep Hive as the comparison for Boolean answers and code generation. Both models need stronger evidence of reasoning gains before choosing one for a longer pretraining run.

## What is comparable

The raw checkpoints each completed 15,717 updates and 1,000,013,824 training positions. Prime has 50,068,592 parameters and Hive has 50,331,312. Their summaries agree on the data manifest, row counts for every pool, tokenizer, seed, batch sizes, optimizer, peak learning rates and mixture weights. Prime trained on the RTX 5070 Ti and Hive trained on an H100. Both evaluations ran on the same Pop!_OS RTX 5070 Ti using BF16, custom kernels and the same graders. These are single training runs. Small gaps may change with another seed.

## Shared validation

| Cycles | Prime loss | Hive loss | Lower by |
| ---: | ---: | ---: | --- |
| 6 | 1.910933 | 1.913767 | Prime by 0.002834 |
| 9 | 1.905398 | 1.904945 | Hive by 0.000453 |
| 12 | 1.905164 | 1.904592 | Hive by 0.000572 |

At nine cycles Hive had lower loss on eight of twelve domains, including prose, code and Lua source. Prime had lower loss on PrOntoQA, synthetic examples, Lua execution and Loop Fuel. PrOntoQA showed the largest difference, 1.22559 for Prime against 1.32773 for Hive. The two models reached nearly identical aggregate losses with different strengths.

The replay used 48 fixed rows per domain at 2,048 positions per row. OpenFrontier carries zero weight in the aggregate. Hive's original nine-cycle H100 loss was 1.904967. Its largest absolute difference across all 39 loss entries in the RTX replay was 0.000167 or less.

## Paired Lua execution

The fixed sample has 100 pairs per family. The correct output changes between the two programs in a pair. The model has to generate both values exactly, each on one line ending with EOS within 12 tokens.

| Complete pairs correct | Prime | Hive |
| --- | ---: | ---: |
| Table pointers | 47 | 18 |
| Local functions | 18 | 6 |
| Lua truthiness | 81 | 77 |
| Numeric loops | 72 | 72 |
| Built-ins | 44 | 44 |
| Local state | 4 | 7 |
| **Total /600** | **266 (44.3%)** | **224 (37.3%)** |

Prime got 654 of the 1,200 individual outputs right and Hive got 588. Table pointers and local functions account for 41 of the net 42 additional pairs Prime solved. Local state remains a weakness for both.

## Cycle sweep

| Model | Cycles | Familiar Lua | Deeper Lua | 1–3 hop pairs | 4–5 hop pairs | Prefill (ms) | Decode (tokens/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prime | 6 | 51.0% | 15.5% | 1.0% | 0.0% | 10.35 | 212 |
| Prime | 9 | 56.5% | 15.5% | 1.0% | 0.0% | 14.15 | 168 |
| Prime | 12 | 54.0% | 14.0% | 1.0% | 0.0% | 18.00 | 140 |
| Hive | 6 | 54.5% | 15.0% | 1.0% | 0.0% | 10.72 | 203 |
| Hive | 9 | 54.5% | 15.0% | 0.5% | 0.0% | 14.52 | 162 |
| Hive | 12 | 54.5% | 15.0% | 0.5% | 0.5% | 18.24 | 135 |

Each model saw the same 200 programs per Lua split and the same 200 PrOntoQA pairs per reasoning split. The Lua results measure exact return values with EOS on D1–D3 and D4. PrOntoQA requires both answers to a premise change.

Timings use batch one, a 512-token full-depth prefill and 64 timed decode steps after a 1,024-token prefix. Each figure is a median after warmup. At a 2,048-token context, the KV cache takes 12 MiB for Prime and 14 MiB for Hive.

## Maze navigation

| Model | Cycles | Fixed /20 | Fresh /36 | Legal only /20 | Wall rate | Recovery /16 | Both recoveries /8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prime | 6 | 0 | 0 | 4 | 84.5% | 8 | 0 |
| Prime | 9 | 0 | 0 | 4 | 84.5% | 8 | 0 |
| Prime | 12 | 0 | 0 | 4 | 84.5% | 8 | 0 |
| Hive | 6 | 0 | 0 | 5 | 83.1% | 8 | 0 |
| Hive | 9 | 1 | 1 | 6 | 71.7% | 8 | 1 |
| Hive | 12 | 1 | 0 | 6 | 78.5% | 9 | 1 |

Fixed and fresh scores count unassisted solves. Legal-only masks blocked directions on the fixed boards. The wall rate counts unassisted attempts to move into a wall on those boards. Recovery probes test a return to a fork after a wrong turn.

At nine cycles, Prime chose east on all 71 moves on the fixed boards. Hive chose east 44 times and south 48 times. Its two unassisted solves across the 56 boards give little evidence of general navigation.

## Math, logic and Lua programming

| Task | Prime /100 | Hive /100 | Prime ranked /100 | Hive ranked /100 |
| --- | ---: | ---: | ---: | ---: |
| GSM8K | 0 | 0 | — | — |
| Boolean expressions | 12 | 58 | 51 | 62 |
| Logical deduction | 0 | 0 | 36 | 36 |
| Tracking shuffled objects | 0 | 0 | 33 | 32 |
| MBPP-Lua | 1 | 3 | — | — |

The nine-cycle pilot uses 500 core questions and 96 separate diagnostics. Ranking selects the highest-probability answer from a fixed list. Only freely generated answers count toward the score. MBPP-Lua requires a function that passes every assertion in the Lua 5.4 WASM grader.

The pilot gives equal weight to math, logic and Lua. Prime scored 1.67% and Hive scored 7.44%. The Prime-minus-Hive difference was -5.78 percentage points. Its 95% interval was -7.33 to -4.33 points using 2,000 paired bootstrap draws grouped within tasks. The [reviewed 468-item subset](../reviews/math_lua_quality.md) gave Prime 1.78% and Hive 7.78%.

**Most of Hive’s lead came from Boolean expressions.** Hive gave a valid answer on 92/100 prompts and Prime on 25/100. Hive got 58 right, compared with 56 for always choosing “True”. When we ranked the two allowed answers by probability, the gap narrowed from 46 to 11 correct responses.

Neither model produced a valid answer on the 200 three-choice problems. Ranking the choices yielded 69/200 for Prime and 68/200 for Hive. Both results are close to the 67 expected from uniform guessing. Hive passed three MBPP-Lua programming tasks to Prime’s one. The paired interval for that task alone includes zero.

## Evidence

- [Prime evaluation and methods](mantis_prime_1b_benchmarks.md) and [Prime scores](../audits/mantis_prime_1b_benchmarks_v1.json)
- [Hive scores and paired comparison](../audits/mantis_hive_1b_benchmarks_v1.json)
- [Cycle sweep](../../scripts/eval_mantis_depth.py), [paired Lua scoring](../../scripts/eval_mantis_lua_pairs.py), [validation replay](../../scripts/eval_mantis_validation.py) and [pilot protocol](../guides/math_lua.md)

The Hive runs used `runs/mantis_hive/mantis_hive_continue_1b_h100_v1/ckpt_final.pt`. Results are under `benchmarks_v1/` next to the checkpoint on Pop!_OS. The comparison checks the raw checkpoint hashes, sample identities, inference settings, prompt order and grader versions. The pilot interval describes variation across questions. Estimating variation across training seeds would require more runs.
