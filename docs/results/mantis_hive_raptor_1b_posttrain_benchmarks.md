# Hive and Raptor after Loop Fuel and M5

28 December 2026 · Pop!_OS · RTX 5070 Ti · Matched against Mantis-Prime

**Use Raptor at nine cycles for short rule chains. Keep Prime Path A for paired Lua execution.** Raptor answered both versions of 195/200 short rule pairs and 83/200 longer pairs after M5. Prime Path A solved 293/600 Lua pairs. Hive M5 had the highest numerical pilot score, but the paired intervals overlap zero for every comparison among the three M5 models.

The next training experiment I would prioritize is Lua replay during SFT. Evaluate it against the current M5 checkpoints on changed program inputs and check that Raptor keeps its rule accuracy. Test the ordering and tracking gains with reordered answers before treating those gains as reasoning improvements.

## What finished

| GPU job | Stage | Completed (MST) | Updates | Last logged training loss |
| --- | --- | --- | ---: | ---: |
| 115 | Hive Loop Fuel Path A | 00:21 | 10,000 | 0.3158 |
| 116 | Hive M5 SFT | 00:22 | 413 | 0.0932 |
| 117 | Raptor Loop Fuel Path A | 01:52 | 10,000 | 0.3174 |
| 118 | Raptor M5 SFT | 01:53 | 413 | 0.0872 |

All four training jobs succeeded. Both models started from their own raw 1B checkpoint and processed 128,523,520 padded input positions during Path A, including replay. M5 trained for one epoch on the same 6,600 plain-prompt examples starting from the corresponding Path A exponential moving average (EMA). Training losses are individual log samples from different objectives. Use the shared validation loss below to compare checkpoints.

The [Hive](../../queues/mantis_hive_1b_stage2_m5.yaml) and [Raptor](../../queues/mantis_raptor_1b_stage2_m5.yaml) runs shared the curriculum and batch size. Raptor split long batches at 4,096 padded positions per backward pass, compared with 6,144 for Hive and Prime. The [training code](../../models/trapdoor24/icot.py) normalizes over the full logical batch. Each model has one training run, so these are checkpoint comparisons.

## Nine-cycle results

| Checkpoint | Pilot | 1–3 hops /200 | 4–5 hops /200 | Lua pairs /600 | MBPP-Lua /100 | GSM8K /100 | Loss ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hive Path A | 8.89% | 76 | 13 | 251 | 0 | 0 | 2.1939 |
| Hive M5 | 17.44% | 73 | 17 | 192 | 1 | 0 | 2.4756 |
| Raptor Path A | 8.33% | 194 | 81 | 258 | 1 | 0 | 2.1589 |
| Raptor M5 | 16.56% | 195 | 83 | 212 | 0 | 3 | 2.3197 |
| Prime Path A | 8.33% | 141 | 21 | 293 | 0 | 0 | 2.2117 |
| Prime M5 | 16.11% | 163 | 33 | 242 | 3 | 0 | 2.4288 |

The pilot combines math, logic and writing Lua functions. The rule tests and Lua execution tests are separate. Each pair requires two correct answers after an input change. A lower loss is better. All rows use final EMA weights. The Prime results come from the [previous matched suite](mantis_prime_1b_posttrain_benchmarks.md).

## Following rules

| Checkpoint | Dev /100 | 1 hop /66 | 2 hops /72 | 3 hops /62 | 4 hops /104 | 5 hops /96 | Long single /400 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hive Path A | 52 | 46 | 21 | 9 | 6 | 7 | 198 |
| Hive M5 | 50 | 49 | 18 | 6 | 10 | 7 | 204 |
| Raptor Path A | 98 | 66 | 68 | 60 | 59 | 22 | 269 |
| Raptor M5 | 95 | 66 | 69 | 60 | 65 | 18 | 274 |
| Prime Path A | 98 | 56 | 56 | 29 | 15 | 6 | 211 |
| Prime M5 | 99 | 59 | 63 | 41 | 24 | 9 | 217 |

The development column and each numbered hop count complete pairs. The last column counts the 400 individual answers on the four- and five-hop split. The [standard grader](../../models/mantis_turbo/eval.py) checks the first word in up to six generated tokens. The [strict check](../../scripts/eval_mantis_posttrain_retention.py) allows four tokens and rejects intermediate trace markers.

Raptor already solved nearly all the short chains before SFT. At nine cycles it moved from 194 to 195 short pairs and from 81 to 83 long pairs. The long-chain total conceals a tradeoff. M5 got six more four-hop pairs right (59 → 65) and four fewer five-hop pairs right (22 → 18). Prime M5 got 24 and 9 respectively. Five hops remains hard even for the strongest checkpoint.

Hive M5 solved 49/66 one-hop pairs but just 6/62 three-hop pairs. Its 51% individual accuracy on the long split was close to a constant-answer baseline. The pilot advantage on Boolean expressions did not extend to long rule chains.

The strict grader reproduced the paired test scores at nine cycles for all four Hive and Raptor checkpoints. The two Path A EMA replays also matched their training logs on all ten direct families, the development rule pairs and compact word math.

## Math, logic and programming pilot

Every checkpoint saw the same 596 plain prompts with greedy decoding. The [pilot](../guides/math_lua.md) gives equal weight to GSM8K, the mean of three logic tasks, and MBPP-Lua. It excludes 96 diagnostics. The [reviewed pilot](../reviews/math_lua_quality.md) retains 468 of the 500 core items.

| Checkpoint | Boolean /100 | Order /100 | Track /100 | Logic mean | Diagnostics /96 | Reviewed pilot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hive Path A | 79 | 1 | 0 | 26.7% | 11 | 8.89% |
| Hive M5 | 82 | 33 | 39 | 51.3% | 31 | 17.56% |
| Raptor Path A | 72 | 0 | 0 | 24.0% | 8 | 8.44% |
| Raptor M5 | 69 | 36 | 35 | 46.7% | 25 | 16.27% |
| Prime Path A | 72 | 1 | 2 | 25.0% | 18 | 8.33% |
| Prime M5 | 76 | 29 | 31 | 45.3% | 33 | 16.44% |

| Pilot difference | Points | Paired 95% interval |
| --- | ---: | ---: |
| Hive M5 minus Prime M5 | +1.33 | -1.11 to +3.67 |
| Raptor M5 minus Prime M5 | +0.44 | -2.11 to +3.00 |
| Raptor M5 minus Hive M5 | -0.89 | -3.57 to +2.00 |
| Hive M5 minus Hive Path A | +8.56 | +6.67 to +10.46 |
| Raptor M5 minus Raptor Path A | +8.22 | +6.00 to +10.56 |
| Prime M5 minus Prime Path A | +7.78 | +5.89 to +9.80 |

The [paired comparison](../../shared/evaluation/math_lua/report.py) resamples whole question groups within each task 2,000 times. Every pairwise M5 interval includes zero. The data show a clear gain in pilot score after SFT within each model. The intervals measure variation across questions. They do not measure variation across training seeds.

### Answer format and choice bias

| Model | Valid choices /200, Path A → M5 | Correct choices /200, Path A → M5 | Correct by ranking /200, Path A → M5 | Most common M5 output |
| --- | ---: | ---: | ---: | --- |
| Hive | 4 → 194 | 1 → 72 | 68 → 67 | A on 119 prompts |
| Raptor | 5 → 199 | 0 → 71 | 63 → 63 | B on 134 prompts |
| Prime | 6 → 198 | 3 → 60 | 67 → 60 | B on 198 prompts |

On ordering and tracking, M5 turned many invalid generations into readable labels. Ranking the three choices by probability removed the formatting requirement. No model improved under that scoring method. Uniform guessing gives about 67 correct answers in expectation. Always choosing B gives 60 on these exact questions.

### What the math and Lua passes mean

- **GSM8K.** Both Hive and Raptor produced readable numbers for 92/100 problems after M5. Raptor matched three answers. At least two included false arithmetic along the way, so the final-answer score overstates the evidence for correct reasoning. Two matches remained on the reviewed set of 93 math problems. Hive and Prime had zero matches.
- **MBPP-Lua.** A function passes only if it satisfies every test in the Lua 5.4 WASM grader. After M5, Hive passed 9 of 308 individual assertions across six programs and solved one program completely. Raptor passed three assertions in one program and solved none. Prime passed 16 assertions across eight programs and solved three.

## Reading Lua programs

| Checkpoint | Familiar /200 | Deeper /200 | Truthiness | Loops | Functions | Tables | Built-ins | State |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hive Path A | 117 | 31 | 83 | 81 | 13 | 19 | 45 | 10 |
| Hive M5 | 102 | 30 | 65 | 54 | 4 | 20 | 43 | 6 |
| Raptor Path A | 115 | 29 | 72 | 73 | 20 | 42 | 45 | 6 |
| Raptor M5 | 101 | 35 | 53 | 56 | 16 | 38 | 44 | 5 |
| Prime Path A | 119 | 33 | 85 | 75 | 23 | 54 | 45 | 11 |
| Prime M5 | 108 | 31 | 62 | 59 | 15 | 52 | 44 | 10 |

The first two columns each use 200 programs. Familiar programs span D1–D3. Deeper programs are D4. Each of the six family columns counts complete pairs out of 100 on a separate [paired evaluation](../../scripts/eval_mantis_lua_pairs.py). Each side must generate the exact output on a single line followed by an end token within 12 tokens.

All three models solved fewer Lua pairs after M5. Hive fell **251 → 192** (−59), Raptor **258 → 212** (−46), and Prime **293 → 242** (−51). Truthiness and numeric loops account for 45, 36 and 39 of those net declines, respectively. Prime had the highest paired score both before and after M5. Raptor M5 led on the separate D4 sample with 35/200, four answers ahead of Prime and five ahead of Hive.

## Maze navigation

| Checkpoint | Fixed /20 | Legal /20 | Fresh /36 | Walls | Recovery /16 | Both /8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hive Path A | 0 | 3 | 0 | 84.5% | 8 | 0 |
| Hive M5 | 0 | 4 | 0 | 84.5% | 8 | 0 |
| Raptor Path A | 0 | 4 | 0 | 84.5% | 8 | 0 |
| Raptor M5 | 0 | 4 | 0 | 84.5% | 8 | 0 |
| Prime Path A | 0 | 4 | 0 | 84.5% | 8 | 0 |
| Prime M5 | 2 | 5 | 0 | 70.2% | 8 | 0 |

Fixed and fresh columns count unassisted solves. The legal condition masks blocked moves on the fixed boards. Wall rate measures the share of unassisted actions that hit a wall. The paired recovery probe asks whether the model can recover from two different wrong turns.

After SFT, Hive and Raptor each chose east on **all 71 unassisted actions** at nine cycles. A fixed ordering of compass directions reproduced every decision across their fixed, legal and recovery probes. Neither solved a fixed or fresh maze at any tested depth. Prime solved two fixed boards after M5, with no fresh solves.

## Loop Fuel retention

| Measure | Hive Path A | Hive M5 | Raptor Path A | Raptor M5 | Prime Path A | Prime M5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Boolean trees /59 | 48 | 50 | 49 | 46 | 49 | 48 |
| Code trace to output /40 | 16 | 18 | 19 | 16 | 14 | 14 |
| Entity swaps /61 | 41 | 42 | 41 | 39 | 39 | 38 |
| Lua output trace /59 | 29 | 19 | 26 | 24 | 25 | 23 |
| Lua plan to code /40 | 8 | 3 | 7 | 5 | 9 | 1 |
| Ordering /62 | 38 | 37 | 35 | 31 | 35 | 31 |
| Pointer chasing /59 | 9 | 11 | 14 | 12 | 17 | 13 |
| State machines /40 | 28 | 25 | 32 | 31 | 32 | 28 |
| Syllogisms /80 | 57 | 55 | 77 | 76 | 77 | 77 |
| Word math /59 | 0 | 0 | 0 | 0 | 0 | 0 |
| Direct total /559 | 274 | 260 | 300 | 280 | 297 | 273 |
| Word math with steps /59 | 59 | 59 | 59 | 58 | 59 | 58 |

These are correct answers on the first 40 validation groups in each family. The last row repeats the same word math prompts, with a longer budget and intermediate work allowed. The direct grader rejects trace markers. Its score measures adherence to that format as well as correctness.

Hive went from 274 to 260 direct answers, and Raptor went from 300 to 280. Hive lost ten answers on Lua execution traces alone. For both models, allowing intermediate steps gave near-perfect scores on the narrow synthetic word math task. That result did not generalize to GSM8K.

## Depth, speed and validation loss

| Checkpoint · cycles | Short pairs | Long pairs | Familiar Lua | Deeper Lua | Loss ↓ | Prefill ms | Tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hive Path A · 6 | 32.5% | 6.0% | 58.5% | 16.0% | 2.2053 | 10.70 | 199 |
| Hive Path A · 9 | 38.0% | 6.5% | 58.5% | 15.5% | 2.1939 | 14.60 | 160 |
| Hive Path A · 12 | 37.0% | 5.0% | 59.0% | 17.5% | 2.1959 | 18.33 | 133 |
| Hive M5 · 6 | 30.0% | 8.0% | 52.5% | 14.0% | 2.4686 | 10.74 | 201 |
| Hive M5 · 9 | 36.5% | 8.5% | 51.0% | 15.0% | 2.4756 | 14.62 | 160 |
| Hive M5 · 12 | 37.0% | 5.5% | 48.5% | 14.5% | 2.4797 | 18.39 | 134 |
| Raptor Path A · 6 | 97.5% | 20.5% | 55.5% | 12.5% | 2.1643 | 12.23 | 164 |
| Raptor Path A · 9 | 97.0% | 40.5% | 57.5% | 14.5% | 2.1589 | 16.97 | 124 |
| Raptor Path A · 12 | 97.0% | 40.0% | 57.0% | 14.5% | 2.1588 | 21.96 | 98 |
| Raptor M5 · 6 | 97.0% | 17.0% | 52.5% | 16.0% | 2.3341 | 12.35 | 165 |
| Raptor M5 · 9 | 97.5% | 41.5% | 50.5% | 17.5% | 2.3197 | 17.22 | 123 |
| Raptor M5 · 12 | 97.0% | 39.5% | 52.5% | 17.5% | 2.3235 | 21.78 | 101 |
| Prime Path A · 6 | 71.0% | 4.5% | 58.5% | 19.0% | 2.2291 | 10.19 | 213 |
| Prime Path A · 9 | 70.5% | 10.5% | 59.5% | 16.5% | 2.2117 | 14.16 | 168 |
| Prime Path A · 12 | 70.5% | 9.5% | 60.0% | 17.5% | 2.2118 | 17.99 | 139 |
| Prime M5 · 6 | 81.0% | 6.0% | 53.5% | 16.0% | 2.4687 | 10.48 | 215 |
| Prime M5 · 9 | 81.5% | 16.5% | 54.0% | 15.5% | 2.4288 | 14.04 | 170 |
| Prime M5 · 12 | 82.5% | 16.5% | 54.5% | 15.5% | 2.4286 | 17.93 | 141 |

Each row uses the same 200 rule pairs per split, 200 Lua programs per split and 48 sequences of 2,048 positions per validation domain. The mixture spans 12 domains, with zero weight for OpenFrontier. The [profiler](../../shared/bench.py) measures batch-one prefill of 512 tokens and cached decoding after a 1,024-token prefix. These timings can vary with device load.

Raptor had the lowest weighted validation loss in both stages at nine cycles. After M5, validation loss increased for each model, by 0.161 for Raptor, 0.217 for Prime and 0.282 for Hive. All three lost ground on prose, FineMath and code.

Nine cycles gave the best measured result for long rules on Raptor M5. It solved 34, 83 and 79 long pairs at six, nine and twelve cycles. Its decode rates were 165, 123 and 101 tokens/s. Six cycles gave nearly the same short-rule result as nine and is a faster option for that narrow task. At nine cycles, Hive M5 reached 160 tokens/s and Prime M5 reached 170.

## Verification and reruns

- Jobs 119–122 ran the [four pilots](../../queues/mantis_hive_raptor_1b_posttrain_pilots.yaml) in Prime’s frozen evaluator snapshot, `20261227_123012_mantis_prime_continue_1b_v1`. Pass its directory to `hula-q --remote-root` and use `submit --no-sync` to reproduce the code hash. The code, prompts, item order, tokenizer, graders, decoding settings and environment matched Prime.
- Jobs 123–130 ran the [depth, paired execution, validation and retention checks](../../queues/mantis_hive_raptor_1b_posttrain_benchmarks.yaml) in a separate snapshot with Hive support in the retention grader. The input hashes, pair selection and validation settings matched Prime. The local regression suite passed all 122 tests.
- The [aggregate audit](../audits/mantis_hive_raptor_1b_posttrain_benchmarks_v1.json) includes training records, all benchmark job IDs and times, checkpoint hashes, domain scores, diagnostic counts and paired intervals. Arrays list M5 first and Path A second. [Prime’s audit](../audits/mantis_prime_1b_posttrain_benchmarks_v1.json) supplies its reference data.
- Per-item results stay on Pop!_OS in `runs/mantis_hive/mantis_hive_1b_m5_align_sft_v1/benchmarks_v1/` and `runs/mantis_raptor/mantis_raptor_1b_m5_align_sft_v1/benchmarks_v1/`. These runs used development prompts and the specified test samples. The sealed confirmation set was not run.
