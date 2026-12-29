# Mantis-Prime at one billion positions

**Prime improved validation loss, while Turbo was stronger at executing Lua.** Use nine cycles for the next evaluation. Prime answered 113 of 200 familiar Lua programs correctly at nine cycles, compared with 102 at six and 108 at twelve. Moving from nine to twelve reduced cached decoding from 168 to 140 tokens per second. The extra cycles produced no gain on the deeper Lua split, either PrOntoQA split or either unassisted maze set.

The [design decision](../model_concepts/mantis_prime_concept.md#the-experiment-that-decides-the-design) calls for stronger execution and rule following before scaling Prime to 2B. These checkpoints do not establish that gain. At nine cycles, Turbo answered 23 more familiar programs correctly and three more deep programs. Both models got only two of the 200 short reasoning pairs fully right.

## What we compared

Both raw final checkpoints saw 1,000,013,824 training positions. Prime has 50,068,592 parameters and completed 15,717 updates, including its 100M pilot. Turbo has 25,652,976 parameters and completed 19,837 updates. The models used different training mixtures, schedules and batch sizes. This compares the two trained models. Isolating the effect of the architecture would require a matched training run. No EMA, supervised fine-tuning or maze-specific post-training was used for these evaluations.

The [aggregate results](../audits/mantis_prime_1b_benchmarks_v1.json) include checkpoint and dataset hashes, per-family scores, paired comparisons and timings. All tests ran on the same RTX 5070 Ti using BF16 and custom kernels. The primary comparison uses nine cycles, as specified in the design.

## Depth sweep

| Model | Cycles | Familiar Lua | Deeper Lua | 1–3 hop pairs | 4–5 hop pairs | Prefill (ms) | Decode (tokens/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prime | 6 | 51.0% | 15.5% | 1.0% | 0% | 10.35 | 212 |
| **Prime** | **9** | **56.5%** | **15.5%** | **1.0%** | **0%** | **14.15** | **168** |
| Prime | 12 | 54.0% | 14.0% | 1.0% | 0% | 18.00 | 140 |
| Turbo | 6 | 65.5% | 17.0% | 1.0% | 0% | 8.71 | 215 |
| **Turbo** | **9** | **68.0%** | **17.0%** | **1.0%** | **0%** | **12.07** | **168** |
| Turbo | 12 | 68.0% | 16.5% | 0.5% | 0.5% | 15.26 | 140 |

- **Lua execution.** The [standard evaluator](../../models/mantis_turbo/eval.py) selected 200 programs per split by cycling through six families. Both models saw the same sample at every depth. Familiar programs come from D1–D3 `val_id` and deeper ones from D4 `test_ood`. A correct answer must return the exact value on a single line followed by EOS within 12 tokens. Small differences on this sample warrant a larger test.
- **PrOntoQA.** Each column uses the first 200 pairs in the respective test file, ordered by pair ID. The changed premise flips the correct answer. Both answers must be right. At nine cycles Prime got 202/400 short questions and 200/400 deeper questions right individually, yet only 2/200 and 0/200 complete pairs. The [standard grader](../../models/mantis_turbo/eval.py) takes the first generated word within six tokens.
- **Speed.** The [profiler](../../shared/bench.py) measures batch one, full-depth prefill of 512 tokens and cached single-token steps after a 1,024-token prefix. It discards the first measurement and takes the median of five prefills and 64 decode steps. Both models use a 12 MiB KV cache at 2,048 positions. End-to-end generation time also depends on the prompt and stopping rule.

## Paired Lua execution at nine cycles

Prime solved both programs in **266/600 pairs (44.3%)**. Turbo solved **332/600 (55.3%)** and led in every family. The [paired evaluator](../../scripts/eval_mantis_lua_pairs.py) selected 100 pairs per family by a fixed hash of the pair ID. Each side has a different correct answer. Both must pass the same strict output grader. The samples include 82 D1, 255 D2 and 263 D3 pairs.

| Family | Prime familiar | Turbo familiar | Prime both /100 | Turbo both /100 |
| --- | ---: | ---: | ---: | ---: |
| Local state | 4/34 | 16/34 | 4 | 16 |
| Numeric loops | 25/33 | 32/33 | 72 | 91 |
| Table pointers | 24/33 | 25/33 | 47 | 63 |
| Lua truthiness | 29/33 | 31/33 | 81 | 93 |
| Local functions | 10/34 | 12/34 | 18 | 21 |
| Built-ins | 21/33 | 20/33 | 44 | 48 |

Local state and numeric loops account for 19 of the 23 additional misses on the familiar sample. In the separate paired test, numeric loops and table pointers explain 35 of the 66 missing pairs. Local state is Prime's weakest family in both tests.

## Navigation

| Model | Cycles | Four moves /20 | Legal moves only /20 | Fresh /36 | Recovery /16 | Both recoveries /8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prime | 6, 9, 12 each | 0 | 4 | 0 | 8 | 0 |
| Turbo | 6 | 0 | 5 | 1 | 8 | 1 |
| Turbo | 9, 12 each | 0 | 5 | 0 | 7 | 0 |

On the [20 fixed boards](../guides/maze_eval.md), both models chose east on all 71 unassisted moves at each depth. At each depth, Prime hit a wall 60 times. Allowing only legal moves gave Prime four solves. A fixed priority order of east, south, west, north reproduced **all 219 Prime decisions** across the unassisted, legal and recovery tests at each depth. This explains its apparent recovery score without requiring it to remember a route. The 36 additional boards use the repository's seeded generator for sizes 4–6, excluding the frozen, demo and pilot layouts.

## Math, logic and Lua programming at nine cycles

Both raw checkpoints ran the [frozen pilot](../guides/math_lua.md) with the same code, tokenizer, plain prompts, greedy decoding, stopping rules and Lua 5.4 WASM grader. Generating a correct function for MBPP-Lua requires passing all test assertions. The execution task above asks for the output of an existing program.

| Core task | Prime correct /100 | Turbo correct /100 | Prime ranked /100 | Turbo ranked /100 |
| --- | ---: | ---: | ---: | ---: |
| GSM8K | 0 | 0 | — | — |
| Boolean expressions | 12 | 8 | 51 | 55 |
| Logical deduction | 0 | 0 | 36 | 33 |
| Tracking shuffled objects | 0 | 0 | 33 | 36 |
| MBPP-Lua | 1 | 0 | — | — |

The pilot averages the three logic tasks, then weights logic, math and Lua equally. Prime scored **1.67%** and Turbo **0.89%**. The difference of +0.78 percentage points has a 95% interval of **−0.44 to +2.01 points** from 2,000 paired bootstrap draws grouped within tasks. The observed lead is inconclusive. The [prespecified review](../reviews/math_lua_quality.md) retained 468 core items, including Prime's single Lua pass. Its corresponding scores were 1.78% and 0.89%.

- On GSM8K, 97 Prime and 99 Turbo generations hit the 256-token limit. Neither model produced a valid final answer.
- Neither model generated a valid label on the 200 three-choice problems. Ranking the candidate strings by log probability gave each model 69/200. Prime ranked A first 193 times and Turbo did so 178 times. Uniform guessing would average about 67 correct.
- On MBPP-Lua, 74 Prime and 68 Turbo completions reached a pass, assertion failure or runtime error. Prime had 60 assertion failures, 13 runtime errors, 23 length limits, two timeouts and one syntax error in addition to its single pass.
- The 96 separate diagnostics gave Prime one correct Lua literal and Turbo one correct five-number sum. Neither solved a complete swap pair. Diagnostics are excluded from the aggregate.

## Shared validation loss

Both checkpoints used the [same Mantis-50M loader](../../scripts/eval_mantis_validation.py), with 48 fixed 2,048-position rows per domain, identical masks and the same domain weights. The replay reproduced all 39 Prime loss values saved at the end of training exactly. Lower is better.

| Cycles | Prime | Turbo | Prime minus Turbo |
| ---: | ---: | ---: | ---: |
| 6 | 1.91093 | 1.95022 | −0.03929 |
| 9 | 1.90540 | 1.94755 | −0.04215 |
| 12 | 1.90516 | 1.94766 | −0.04250 |

Prime had lower loss on 10 of 12 domains at nine cycles. Its improvements included prose (3.0191 vs 3.0512), code (1.3263 vs 1.3644) and Lua source from StarCoder (1.4185 vs 1.4915). Turbo had lower loss on Lua execution (0.3946 vs 0.3982) and OpenFrontier (1.6108 vs 1.7061). OpenFrontier is reported separately with zero weight in the aggregate.

The distinction matters for model selection. PrOntoQA loss improved from 1.3052 to 1.2256, yet the two models solved the same number of complete pairs at nine cycles. Predicting the text of a reasoning example more accurately can leave the final answer unchanged.

## Recommended next experiment

Keep the raw checkpoints as baselines. Give Prime and Turbo the same short [Loop Fuel Path A curriculum](loop_fuel_release_v1_exp6a_results.md) at equal training positions. Track local state, loops and table pointers on the paired validation set, along with unseen rule wording and prose loss. Compare the resulting checkpoints at nine cycles before investing in a longer Prime run. Reserve a separate confirmation set for any final model choice.

## Reproduction

From the Hula repository on the Mac, the [queue manifest](../../queues/mantis_prime_1b_benchmarks.yaml) runs the five jobs on Pop!_OS. The queue skips existing artifacts. For a new measurement, choose a fresh output directory in the manifest, including the artifact paths.

```sh
.venv/bin/hula-q submit queues/mantis_prime_1b_benchmarks.yaml --dry-run --json
.venv/bin/hula-q submit queues/mantis_prime_1b_benchmarks.yaml --json
```

The original per-run files are in `runs/mantis_prime/mantis_prime_continue_1b_v1/benchmarks_v1/` on Pop!_OS. The [audit JSON](../audits/mantis_prime_1b_benchmarks_v1.json) includes both pilot result directories under `prime_minus_turbo`. The comparison used the repository's `math_lua compare` command in `architecture` mode. It checks hashes, item order and grader compatibility. The audit retains aggregate results only. The generations and item records stay on the training machine.
