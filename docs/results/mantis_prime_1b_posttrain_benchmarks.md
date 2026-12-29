# Mantis-Prime after Loop Fuel and M5 SFT

**Use M5 at nine cycles for short rule questions. Keep the Loop Fuel checkpoint for Lua execution.** M5 answered 163 of 200 short rule pairs correctly, up from 141 after Loop Fuel and two at the 1B base. On Lua, M5 solved 51 fewer complete pairs than Loop Fuel and finished 24 below the base. The base still has the lowest loss on the original mixture.

The [training sequence](../../queues/mantis_prime_1b_stage2_m5.yaml) starts with the raw 50,068,592-parameter [1B checkpoint](mantis_prime_1b_benchmarks.md). Path A trained on Loop Fuel release v1 with replay for 10,000 steps. M5 then trained on 6,600 plain-prompt examples for one epoch, starting from the Path A exponential moving average (EMA). The two new evaluations use the final EMA weights at steps 10,000 and 413. The base numbers come from the previous benchmark run. These results compare checkpoints along one training run. Training data, optimization and averaging all affect the comparison.

## What changed at nine cycles

| Measure | 1B base | Loop Fuel | M5 SFT |
| --- | ---: | ---: | ---: |
| PrOntoQA, 1–3 hops, both correct /200 | 2 | 141 | 163 |
| PrOntoQA, 4–5 hops, both correct /200 | 0 | 21 | 33 |
| Lua execution, familiar /200 | 113 | 119 | 108 |
| Lua execution, deeper /200 | 31 | 33 | 31 |
| Lua execution, both correct /600 | 266 | 293 | 242 |
| Fixed mazes /20 | 0 | 0 | 2 |
| Fixed mazes, legal moves only /20 | 4 | 4 | 5 |
| Fresh mazes /36 | 0 | 0 | 0 |
| Recovery, both correct /8 | 0 | 0 | 0 |
| Validation loss ↓ | 1.9054 | 2.2117 | 2.4288 |

[PrOntoQA](../../models/mantis_turbo/eval.py) changes a premise so the correct answer flips. Both questions must be correct. Loop Fuel accounts for 139 of the 161 additional short pairs answered correctly. M5 added another 22 short pairs and 12 long pairs. **Long chains remain weak.** M5 got 24/104 four-hop pairs and 9/96 five-hop pairs right. Scoring individual long questions gives 217/400 (54.25%).

On the [maze task](../guides/maze_eval.md), M5 solved two fixed boards and looped on the other 18. It solved none of the 36 fresh layouts at any depth. Allowing only legal moves helped on the fixed boards. Neither post-training checkpoint solved both questions in any recovery pair at nine cycles.

## Math, logic and Lua generation

The [development pilot](../guides/math_lua.md) uses 596 plain prompts, greedy decoding, and a Lua 5.4 WASM grader. The overall score gives equal weight to GSM8K, the mean of three logic tasks and MBPP-Lua. Diagnostics are excluded. The [reviewed score](../reviews/math_lua_quality.md) applies a separate 468-item core filter to the same generations. These runs used only the development split.

| Measure | 1B base | Loop Fuel | M5 SFT |
| --- | ---: | ---: | ---: |
| Pilot overall | 1.67% | 8.33% | 16.11% |
| Logic average | 4.0% | 25.0% | 45.3% |
| Boolean expressions /100 | 12 | 72 | 76 |
| Order three objects /100 | 0 | 1 | 29 |
| Track three objects /100 | 0 | 2 | 31 |
| GSM8K /100 | 0 | 0 | 0 |
| MBPP-Lua /100 | 1 | 0 | 3 |
| Diagnostics /96 | 1 | 18 | 33 |
| Reviewed pilot overall | 1.78% | 8.33% | 16.44% |

| Overall change | Percentage points | 95% interval |
| --- | ---: | ---: |
| Loop Fuel vs. base | +6.67 | +5.22 to +8.00 |
| SFT vs. Loop Fuel | +7.78 | +5.89 to +9.80 |
| SFT vs. base | +14.44 | +12.22 to +16.79 |

Ordering and tracking account for 6.33 of the 7.78 percentage points gained from Loop Fuel to M5. A constant answer explains that part of the gain. The [comparison](../../shared/evaluation/math_lua/report.py) matches prompts and grading across all three checkpoints and resamples whole question groups within tasks 2,000 times. The intervals describe uncertainty across these questions. They exclude training-seed variation.

- **Boolean expressions** improved to 76/100. Always answering True scores 56/100.
- **Ordering and tracking** show a strong answer bias. Loop Fuel produced only six valid answers across these 200 prompts. M5 produced 198 valid answers, all B. Always answering B scores the same 60/200. Ranking choices by log probability also picked B on 197/200 prompts. This scoring method gave Loop Fuel 67/200 and M5 60/200. B accounts for 381 of 1,200 labels in the corresponding M5 training categories.
- **GSM8K** shows better formatting. M5 produced 94 parseable numbers, including 60 distinct predictions. All 94 were wrong. Neither the base nor Loop Fuel produced a parseable answer.
- **MBPP-Lua** requires writing a function. M5 passed 16 of 308 individual assertions across eight programs. Only three programs passed every assertion. Compared with the base it gained three passes and lost one, a net change of +2 points (95% interval −1.98 to +6.06).

For context, the archived Turbo M5 pilot scored 15.11% overall, one point below Prime M5. The grader matched, but the code hash and training history differed. The comparison is descriptive. The [Prime and Hive comparison](mantis_prime_vs_hive_1b.md) covers their two base checkpoints.

## Reading Lua programs

The [execution benchmark](../../scripts/eval_mantis_depth.py) grades an exact output line followed by EOS within 12 tokens. Familiar programs span D1–D3 and the deeper sample uses D4. On the stricter D4 subset defined by the evaluator (9–14 operations and version 2 for built-ins), the base, Loop Fuel and M5 got 14, 16 and 15 of 148 correct. The separate [paired test](../../scripts/eval_mantis_lua_pairs.py) requires both outputs to be correct after a change to the program. The table counts complete pairs out of 100 per family.

| Measure | 1B base | Loop Fuel | M5 SFT |
| --- | ---: | ---: | ---: |
| Lua truthiness | 81 | 85 | 62 |
| Numeric loops | 72 | 75 | 59 |
| Local functions | 18 | 23 | 15 |
| Table pointers | 47 | 54 | 52 |
| Built-ins | 44 | 45 | 44 |
| Local state | 4 | 11 | 10 |

M5 dropped 23 pairs on truthiness and 16 on numeric loops. Those two families account for 39 of the 51 lost pairs. Local state is the weakest family across all three stages.

## Choosing a cycle count

| M5 cycles | Short pairs | Long pairs | Familiar Lua | Deeper Lua | Prefill ms | Decode tokens/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 81.0% | 6.0% | 53.5% | 16.0% | 10.48 | 215 |
| 9 | 81.5% | 16.5% | 54.0% | 15.5% | 14.04 | 170 |
| 12 | 82.5% | 16.5% | 54.5% | 15.5% | 17.93 | 141 |

Moving from six to nine cycles added 21 correct long pairs. Twelve cycles added only two short pairs and one familiar Lua answer, with no further improvement on the deeper tests. The [profiler](../../shared/bench.py) measured batch size one on the Pop!_OS RTX 5070 Ti, with a 512-token prefill and cached decoding after a 1,024-token prefix.

## Retention

The pretraining loss uses 48 fixed sequences of 2,048 positions from each of 12 domains with identical masking and mixture weights. OpenFrontier carries zero weight. Lower is better. These selected domains show the cost of specialization even where direct answers improved.

| Measure | 1B base | Loop Fuel | M5 SFT |
| --- | ---: | ---: | ---: |
| DCLM prose | 2.8089 | 3.0077 | 3.2646 |
| Other prose | 3.0191 | 3.1815 | 3.4263 |
| FineMath | 1.9924 | 2.2169 | 2.5082 |
| Code | 1.3263 | 1.4298 | 1.6341 |
| Lua execution | 0.3982 | 0.3931 | 0.4229 |
| PrOntoQA | 1.2256 | 4.0268 | 4.2821 |
| Loop Fuel | 0.6528 | 2.0432 | 2.2257 |

The [training probes](../../scripts/eval_mantis_posttrain_retention.py) use 40 validation groups per Loop Fuel family. The table counts fully correct PrOntoQA pairs and correct individual Loop Fuel answers. The last row regrades the same word math prompts with a longer allowance for intermediate work.

| Probe | Loop Fuel | M5 SFT |
| --- | ---: | ---: |
| Strict PrOntoQA dev | 98/100 | 99/100 |
| Strict PrOntoQA, 1–3 hops | 141/200 | 163/200 |
| Strict PrOntoQA, 4–5 hops | 21/200 | 33/200 |
| Boolean trees | 49/59 | 48/59 |
| Code trace to output | 14/40 | 14/40 |
| Entity tracking | 39/61 | 38/61 |
| Lua execution trace | 25/59 | 23/59 |
| Lua plan to code | 9/40 | 1/40 |
| Order constraints | 35/62 | 31/62 |
| Pointer chasing | 17/59 | 13/59 |
| State machines | 32/40 | 28/40 |
| Syllogisms | 77/80 | 77/80 |
| Word math | 0/59 | 0/59 |
| All direct answers | 297/559 | 273/559 |
| Word math with trace allowed | 59/59 | 58/59 |

M5 answered 24 fewer direct questions correctly, including eight fewer Lua plan-to-code questions. Both checkpoints scored zero on word math under the direct-answer rule, which rejects traces. Allowing intermediate steps gave M5 **58/59** on this narrow synthetic task. That success did not carry over to the GSM8K prompts.

The stricter PrOntoQA grader allows four generated tokens and rejects trace markers. Both test scores match the six-token first-word grader for each checkpoint. The Loop Fuel EMA also reproduced the original training log on development pairs, every direct family and word math with traces allowed.

## Next experiment

Start from the Loop Fuel EMA. In a short M5 rerun, mix in paired Lua truthiness and loop examples, and rotate answer positions for the same ordering and tracking questions. Compare with the current M5 on untouched layouts and question groups. Check whether answers follow the correct object after the choices move, and track short rule accuracy, paired Lua execution and prose loss together.

## Reproduction

The [six-job queue](../../queues/mantis_prime_1b_posttrain_benchmarks.yaml) covers both checkpoints. Use fresh output and artifact paths for a rerun. For a paired pilot comparison, keep the evaluator snapshot fixed across all three checkpoints.

```sh
.venv/bin/hula-q submit queues/mantis_prime_1b_posttrain_benchmarks.yaml --dry-run --json
.venv/bin/hula-q submit queues/mantis_prime_1b_posttrain_benchmarks.yaml --json
```

The [aggregate audit](../audits/mantis_prime_1b_posttrain_benchmarks_v1.json) contains checkpoint and dataset hashes, full sweeps, pilot task results and paired intervals. The model arrays list M5 first and Path A second. The [base audit](../audits/mantis_prime_1b_benchmarks_v1.json) supplies the raw comparison. Per-item pilot outputs stay on Pop!_OS under `runs/mantis_prime/mantis_prime_1b_m5_align_sft_v1/benchmarks_v1/` for the two new checkpoints.
