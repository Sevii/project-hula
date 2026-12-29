# Kestrel-25M v2 after Loop Fuel and M5

**M5 lifted the Math/Lua pilot from 8.11% to 17.00%.** The clearest improvement was getting Kestrel to return answers in the expected format. On both three-choice logic tasks, its score matched always selecting A.

These are the December 27, 2026 results on the `popos` RTX 5070 Ti. The [v2 base](kestrel25_1b_v2_results.md) trained on 1.00 billion positions. [Stage 2 and M5](../../queues/kestrel25_stage2_m5.yaml) added 10,000 Loop Fuel updates and one alignment epoch on 6,600 examples, respectively. Each stage started from the preceding EMA checkpoint. All Kestrel results below use EMA weights.

## Math/Lua pilot

The frozen `math_lua_v1` pilot uses plain prompts and greedy decoding at R12. The score gives equal weight to GSM8K, the mean of three BBH tasks and MBPP-Lua pass@1 in WebAssembly. The 96 diagnostics are separate. Each of the first five rows reports hits out of 100.

| Task | Base | Stage 2 | M5 |
|---|---:|---:|---:|
| GSM8K | 0 | 0 | 3 |
| Boolean expressions | 45 | 73 | 68 |
| Three-object deduction | 0 | 0 | 36 |
| Shuffled object tracking | 0 | 0 | 34 |
| MBPP-Lua | 1 | 0 | 2 |
| **Domain average** | **5.33%** | **8.11%** | **17.00%** |
| Diagnostics | 1/96 | 9/96 | 24/96 |

Jobs 80 and 81 used one snapshot. The project comparison tool verified the saved generations, grades, checkpoint settings and ordered IDs. The M5 gain was **8.89 percentage points**, with a 95% paired bootstrap interval of **6.56 to 11.23 points** across 2,000 resamples of item groups. The interval reflects pilot sampling only. Each checkpoint comes from a single training run.

- **Logic.** Stage 2 produced no valid choices on deduction or tracking. M5 produced 100 valid choices on each, selecting A 94 times in both tasks. The answer keys contain 36 and 34 A labels, respectively. Scoring the likelihood of each answer choice separately gave 141/300 correct across BBH for Stage 2 and 138/300 for M5.
- **Math and code.** M5 returned 87 valid GSM8K answers, with only three correct. On MBPP-Lua, it hit the generation cap zero times, down from 92. Of the 100 M5 programs, two passed, 51 failed assertions, 46 raised runtime errors and one failed to parse.
- **Historical comparison.** [Mantis-Turbo with maze training and RLOO](math_lua_model_comparison.md) scored 16.67% on the same pilot. The models tied on math and aggregate logic. One more passing Lua program gave Kestrel a 0.33-point edge. The paired interval for that difference spans −2.89 to +3.33 points. The archived Mantis and base runs used different source snapshots, so treat those comparisons as descriptive.

## Generalization and retention

**The PrOntoQA gap was already present before alignment.** Each result requires both sides of a pair to be correct. Jobs 82 and 83 scored the same 200 pairs per split, using direct answers. The [in-range test](../../PRONTOQA_100K_DATA_PLAN.md) uses held-out families at one to three hops. The depth test requires four or five hops.

| PrOntoQA split | Stage 2 R12 | M5 R12 | Stage 2 R16 | M5 R16 | Stage 2 R20 | M5 R20 |
|---|---:|---:|---:|---:|---:|---:|
| Development | 189 | 189 | 189 | 189 | 189 | 189 |
| In-range test | 43 | 36 | 43 | 37 | 44 | 37 |
| Depth test | 5 | 5 | 3 | 4 | 4 | 5 |

Increasing depth from 12 to 20 recovered one in-range pair for M5 and no additional longer-chain pairs. At R12, M5 solved none of the three-hop in-range pairs and none of the five-hop depth pairs.

### Loop Fuel validation at R12

The release scorer covered all 2,800 rows across ten families. Training telemetry sampled only 40 groups per family. This explains why some earlier percentages differ. The table uses direct-answer accuracy except where indicated.

| Task | Stage 2 | M5 |
|---|---:|---:|
| Boolean expression trees | 225/300 | 222/300 |
| Code trace to output | 93/200 | 86/200 |
| Entity swaps | 192/300 | 190/300 |
| Lua execution traces | 121/300 | 115/300 |
| Lua plan to code, exact text | 35/200 | 28/200 |
| Order constraints | 174/300 | 182/300 |
| Pointer chasing | 63/300 | 61/300 |
| State automata | 140/200 | 137/200 |
| Syllogisms | 388/400 | 379/400 |
| Word math, direct | 0/300 | 0/300 |
| Word math, compact trace allowed | 298/300 | 290/300 |
| **Lua plan to code, WASM tests** | **200/200** | **176/200** |

M5 lost 24 passing Lua programs on the synthetic planning tasks. Exact source text understates performance for both models because different implementations can pass the same tests. The word math training recipe retained compact traces. Both checkpoints relied on that format.

On the separate Lua execution suite, Stage 2 scored 143/240 on familiar programs and 40/240 on deeper held-out programs at R12. M5 scored 140/240 and 35/240. At R16 the M5 scores rose to 141/240 and 39/240.

## Depth and validation loss

Jobs 85 and 86 used the base checkpoint’s original v2 validation mix, seed, and 12 batches of four sequences per domain. The [evaluator](../../models/kestrel25/eval.py) reads those settings with `--pretrain-ckpt` and takes model weights from `--ckpt`. Lower loss is better. The archived base sweep supplies the first row. The [v2 data audit](../audits/kestrel25_1b_pretraining.md) documents repeated validation rows and the limits of this comparison.

| Checkpoint | R0 | R4 | R8 | R12 | R16 |
|---|---:|---:|---:|---:|---:|
| Base | 5.46037 | 2.34818 | 1.95001 | 1.94950 | 1.94992 |
| Stage 2 | 5.74935 | 2.94829 | 2.37351 | 2.37182 | 2.37444 |
| M5 | 5.82549 | 3.03710 | 2.53119 | 2.53339 | 2.53524 |

M5 increased R12 loss in all 11 domains relative to Stage 2. Moving from R8 to R16 changed aggregate M5 loss by only 0.0041. M5 got 112, 115 and 117 familiar Lua programs right at R8, R12 and R16, respectively. This depth sweep uses 200 programs per split, fewer than the release suite’s 240. At R12, M5 solved 28/200 deeper held-out programs, against 30 for Stage 2 and 31 for the base.

| R12 intervention | Stage 2 loss increase | M5 loss increase | M5 familiar Lua hits |
|---|---:|---:|---:|
| No intervention | 0 | 0 | 115/200 |
| Freeze the first specialist mixture | 0.0043 | 0.0049 | 103/200 |
| Use a uniform mixture | 0.1735 | 0.2050 | 67/200 |
| Disable conditioning | 0.8981 | 0.9695 | 22/200 |
| Collapse lanes | 1.8928 | 1.8846 | Unmeasured |

Collapsing the lanes caused the largest loss increase. The frozen-mixture run also switches FiLM implementations, so it cannot isolate the effect of refreshing the mixture.

## Additional M5 benchmarks

### Quick and Tiny MazeEval

Job 88 evaluated 438 items on the frozen 2,048-token Quick suite. The runner used the Torch backend at R12. Median prefill took 12.18 ms for 512 tokens. Median single-token decode took 11.08 ms at a 1,024-token prefix. The KV cache used 12 MiB. These timings describe batch-one inference on the 5070 Ti.

| Quick task | Correct |
|---|---:|
| BLiMP | 54/64 |
| Synthetic, familiar | 12/50 |
| Synthetic, held out | 5/50 |
| Pointer grid | 9/80 |
| bAbI | 11/48 |
| Reasoning Gym | 8/48 |
| LAMBADA | 0/64 |
| Private code | 0/16 |
| Python pass@1 | 0/8 |

The queue’s Docker probe failed, so Quick recorded static Python scores only. All eight completions parsed. A separate pass using the same saved completions, manifest and pinned offline Docker image returned five test failures and three exceptions. The regrade is in `python_regrade.json` beside the original Quick summary.

On [Tiny MazeEval](../guides/maze_eval.md), M5 chose north on all 71 unrestricted moves and solved 0/20 mazes. Restricting it to legal moves yielded 4/20 solves. It answered 8/16 recovery questions correctly but solved both sides of 0/8 recovery pairs.

### Instruction following and MATH-500

M5 passed **0/120 instruction development prompts**. The automatic grader rejected 115 answers. I reviewed the other five against the panel rubrics with model labels hidden, mixing each with two archived responses to the same prompt. All five missed the required content. This was a single AI review. The reviewed summary and decisions are stored separately from the automatic grades.

| Development panel | Passed | Reached EOS | Hit length cap | Reference loss per token |
|---|---:|---:|---:|---:|
| Assistant | 0/50 | 26 | 24 | 3.1302 |
| Lua | 0/70 | 17 | 53 | 2.1733 |
| Total | 0/120 | 43 | 77 | 2.3990 |

On the stratified 100-question MATH-500 pilot, M5 solved **0/100** with greedy decoding at R12. The grader extracted 17 answers, all incorrect. Another 81 responses lacked a usable answer and two reached the length cap. The Math/Lua confirmation split and instruction test panel remain sealed.

## Reproduction and outputs

The ten evaluation jobs took 31 minutes 17 seconds of combined queue time on `popos`. Both [pilot and release scoring](../../queues/kestrel25_stage2_m5_eval.yaml) and the [depth sweeps and M5 benchmarks](../../queues/kestrel25_v2_benchmarks.yaml) use existing checkpoints and skip completed artifacts. The two supplemental grading passes were separate from the queue.

| Jobs | Output relative to each run on `popos` |
|---|---|
| 80–81 | `math_lua_pilot_r12/latest_summary.json` |
| 82–83 | `release_v1_eval.json` |
| 85–86 | `eval_summary.json` |
| 87 | `maze_r12/latest_summary.json` |
| 88 | `core_quick/eval/413/quick/1798393644633784440/{summary,python_regrade}.json` |
| 89 | `instructions_dev/reviewed/summary.json` |
| 90 | `math500_pilot_r12/summary.json` |

The two run directories under `~/Projects/hula/runs/kestrel25/` are `kestrel25_1B_v2_stage2_pathA_static` and `kestrel25_1B_v2_m5_align_sft`. Jobs 87–90 used only M5. The local score bundle is `runs/kestrel25/v2_posttraining_scores.json`. It contains aggregate scores, checkpoint hashes and the paired pilot comparison. Item-level results remain on the evaluation host.
