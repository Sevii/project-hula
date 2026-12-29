# M0.5 · 220k Loop-Fuel bridge evaluation

25 Dec 2026 · [Execution plan](../../LOOP_FUEL_NEXT_STEPS_PLAN.md) · [Release targets](../../LOOP_FUEL_DATA_PLAN.md#7-success-criteria-zero-cot-target-scorecard-on-trapdoor24)

**Keep scaling on hold.** At 12 loops, the bridge solved 19 more PrOntoQA pairs and six fewer Lua D4 programs than Stage 2 v2 on identical inputs. Extra loops recovered at most two more proof pairs or one more Lua program. On word math the bridge can usually perform a final operation with the previous result in view. It struggles to compute that result from the question.

M0.5 used the saved step-4,000 EMA on `popos` with no training. Its SHA-256 remained `278fa8f70141f1fdec7a21075f8e67c4cd72016a571f6e0a0595dea2735f7ca2`. The M0 decision remains **2 of 5 passed**. PrOntoQA dev and unseen syntax passed at 99.5% and 96% paired. Boolean pairs (56%), word math (9%) and Lua ID (57.5%) missed 60%, 25% and 60% respectively.

## What changes with Burrow depth?

The [sweep](../../scripts/eval_loop_fuel_bridge.py) used strict direct answers, the first 200 sorted `test_depth` pairs, 40 D4 programs per Lua family and all 300 validation word problems. A PrOntoQA pair requires both counterfactual answers to be correct. Each row uses the same inputs. The reference setting is 12 loops.

| Loops | 4-hop pairs / 104 | 5-hop pairs / 96 | Paired / 200 | Lua D4 / 240 | Word math / 300 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 (0%) | 1 (0.42%) | 0 (0%) |
| 4 | 3 | 3 | 6 (3%) | 33 (13.75%) | 12 (4%) |
| 8 | 35 | 15 | 50 (25%) | 33 (13.75%) | 30 (10%) |
| **12** | **46** | **15** | **61 (30.5%)** | **33 (13.75%)** | **27 (9%)** |
| 16 | 46 | 14 | 60 (30%) | 33 (13.75%) | 27 (9%) |
| 20 | 48 | 15 | 63 (31.5%) | 33 (13.75%) | 24 (8%) |
| 24 | 48 | 14 | 62 (31%) | 34 (14.17%) | 23 (7.67%) |
| 32 | 48 | 14 | 62 (31%) | 34 (14.17%) | 24 (8%) |

At 12 loops, four-hop accuracy was 44.2% and five-hop accuracy was 15.6%. The five-hop score never exceeded 15 correct pairs. No depth met the release targets of 35% paired, 50% four-hop, 20% five-hop or 30% D4. The sweep maxima are descriptive. Selecting a new default on these test items would require independent validation.

Earlier [SFT results](trapdoor24_sft_v9_results.md) and the [data plan](../../LOOP_FUEL_DATA_PLAN.md) list 20.5% and 21.5% for Stage 2 v2. We rescored that EMA with the same programs, pair export, scorer and kernels as the bridge. It scored 42/200 (37 four-hop, 5 five-hop) at 12 loops and 44/200 (36 and 8) at 16. Lua D4 was 39/240 at both depths. All deltas above use the fresh comparison.

| Lua family at 12 loops | Bridge ID / 40 | Stage 2 v2 D4 / 40 | Bridge D4 / 40 |
|---|---:|---:|---:|
| Local functions | 14 | 2 | 1 |
| Local state | 10 | 4 | 0 |
| Built-ins | 23 | 19 | 19 |
| Truthiness | 33 | 2 | 0 |
| Numeric loops | 33 | 2 | 1 |
| Table pointers | 25 | 10 | 12 |

Built-ins and table pointers account for 31 of 33 D4 successes. The four other families contributed 2/160 combined. Truthiness and numeric loops each scored 33/40 in distribution and together scored 1/80 at D4.

## Why word math fell

The reported 60% was **final-answer accuracy with a trace allowed** on the first 40 groups (60 rows). The teacher produced the exact steps on 34 of those 60 rows. The 9% was direct accuracy on all 200 groups (300 rows). The [checkpoint replay](../../scripts/diagnose_loop_fuel_math.py) reproduced both numbers and measured the same questions at every saved stage.

| Checkpoint at 12 loops | Correct on first 60, traces allowed | Correct on all 300, traces allowed | Direct / 300 | Both twins correct / 100, traces allowed |
|---|---:|---:|---:|---:|
| Step 1,000 teacher | 36 | 194 (64.7%) | 0 | 51 |
| Step 3,000, end of 2B | 1 | 11 (3.7%) | 11 | 1 |
| Step 4,000, raw | 1 | 27 (9%) | 27 | 1 |
| Step 4,000, EMA | 2 | 27 (9%) | 27 | 1 |

The teacher wrote steps on all 300 problems. The strict direct scorer rejects visible work. Of 194 teacher successes, the final EMA kept 21 and lost 173, gaining six on the other 106. All 300 EMA outputs were bare numbers even with a 48-token budget. The EMA gave identical answers to 45 of 100 pairs whose correct answers differed. Even on two-operation questions it got only 5/86 right. The sample change, answer parser, token limit and EMA averaging do not explain the drop.

The original 60-row monitor fell to 6/60 with traces allowed by step 2,000. At steps 1,000, 2,000, 3,000 and 4,000, the logged word-math fraction of trace steps removed averaged 0%, 43%, 91% and 97% in the respective reporting windows. Row share stayed near 18%. The timing implicates the transition to direct answers, though these checkpoints cannot isolate its cause.

### What information helps?

All controls below use the same 300 questions at 12 loops. They supply information unavailable during direct scoring. Their scores measure conditional behavior and do not count toward M0.

| Cue to the final EMA | Correct | What was scored |
|---|---:|---|
| First operator sign only | 37/300 (12.3%) | Final answer after generating the remaining work |
| First operator and operand through `=` | 51/300 (17.0%) | Final answer after generating all values |
| Last operation through `=` alone | 16/300 (5.3%) | Next number |
| Correct preceding steps plus the same last operation | 274/300 (91.3%) | Next number |
| Preceding result changed, last operation unchanged | 268/300 (89.3%) | Next number implied by the edit |
| Complete correct trace including the result | 300/300 (100%) | Copy control |

The edit adds one to the previous result, or one divisor before division to preserve integrality. Only one edited continuation matched the original answer. This shows the model uses the supplied value. Final-step arithmetic is still imperfect, but providing the previous work accounts for a 258-answer gain over giving the last operation alone.

With the **same first operation supplied**, the model became less accurate at the first calculation and more likely to stop there as training progressed. A correct first calculation receives credit even if the model immediately returns it as the answer. All 300 questions require at least two operations.

| Checkpoint | Correct first calculation | Stopped after first | All steps exact | Correct final answer |
|---|---:|---:|---:|---:|
| Step 1,000 teacher | 263 | 0 | 183 | 194 |
| Step 3,000 | 196 | 32 | 75 | 82 |
| Step 4,000 EMA | 131 | 48 | 42 | 51 |

Giving the first operation elicited a trace delimiter on 299/300 EMA problems. The 51 correct final answers show that prompting it to write steps recovered only part of the teacher's performance.

An additional diagnostic restated the starting quantity from the question as a synthetic `+0` step before the first operation. First-step accuracy rose from 131/300 to 276/300. The model then ended the trace after that operation in all 300 cases and got only five final answers right. The inserted step changes the trace layout. This is evidence that an explicit current value helps arithmetic, with a separate sensitivity to where the trace starts and stops. It cannot establish how the model represents the value internally.

## Quick retention at 12 loops

All 438 items completed on the frozen Quick manifest. Comparisons use saved base and Stage 2 v2 EMA runs with matching items, tokenizer and inference settings. Lower loss is better.

| Metric | Base | Stage 2 v2 | Bridge |
|---|---:|---:|---:|
| Synthetic ID / 50 | 14 | 16 | 14 |
| Synthetic OOD / 50 | 5 | 7 | 5 |
| Pointer grid / 80 | 4 | 3 | 4 |
| Gym / 48 | 3 | 3 | 7 |
| BLiMP / 64 | 57 | 58 | 58 |
| bAbI answer loss | 5.241 | 3.802 | 4.782 |
| LAMBADA word NLL | 5.318 | 5.684 | 5.590 |
| Python test fraction | 10.7% | 17.9% | 0% |
| Prose loss | 3.590 | 3.679 | 3.694 |
| Code loss | 2.153 | 2.258 | 2.282 |
| Synthetic loss | 1.482 | 1.741 | 1.771 |

All eight Python completions parsed and none passed a test in Docker. All seven Gym successes were letter counting. The bridge got 0/48 bAbI and 0/64 LAMBADA exact answers. Each loss domain has just two blocks, so the changes from base (+0.104 prose and +0.129 code) are preliminary.

## Math, logic and Lua at 12 loops

Following the [suite protocol](../guides/math_lua.md), we used the 596-item development pilot (500 core, 96 diagnostics) and the separate 161-item HumanEval-Lua split. The confirmation split remained sealed. Runs used plain prompts, greedy decoding and Lua 5.4 WASM. We reran the base EMA because the archived scores used a different code hash.

| Metric | Base | Bridge |
|---|---:|---:|
| GSM8K strict / 100 | 0 | 0 |
| BBH Boolean strict / 100 | 1 | 77 |
| BBH deduction strict / 100 | 0 | 0 |
| BBH object tracking strict / 100 | 0 | 0 |
| BBH total strict / 300 | 1 (0.3%) | 77 (25.7%) |
| BBH ranked / 300 | 128 (42.7%) | 140 (46.7%) |
| MBPP-Lua pass@1 / 100 | 0 | 0 |
| MBPP-Lua valid / 100 | 33 | 10 |
| Diagnostics / 96 | 0 | 3 |
| HumanEval-Lua pass@1 / 161 | 0 | 0 |
| HumanEval-Lua valid / 161 | 69 | 42 |

The bridge cleared the 25% BBH strict target entirely through Boolean expressions. Its gain over base was 25.3 percentage points (95% paired bootstrap interval 22.7 to 28.0). It emitted no valid direct labels on deduction or tracking. Ranking the allowed choices by likelihood gave 63, 46 and 31 correct on Boolean, deduction and tracking respectively, below the combined 48% target. A fixed label per task scores 38.7% on this pilot. The suite's equally weighted mean across math, logic and Lua was 8.56%.

Of 100 GSM8K answers, 23 parsed and none were correct. The looser last-number check found one match. On MBPP-Lua, 82 attempts had syntax errors and eight hit the token limit. On HumanEval-Lua, syntax errors rose from 15 to 94 while token-limit stops fell from 62 to 15. Each of the three diagnostic successes came from a different task (`sum2`, `sum5`, `lua_expression`).

## Next experiment

Keep 12 loops for comparisons. A useful follow-up would hold the data mix and compute fixed and compare the original schedule with one that keeps some complete word-math traces visible longer. Measure first-step accuracy, premature stops, direct answers and both-twin accuracy at each stage. Recheck all five M0 thresholds and Lua D4 before deciding whether to scale. This experiment has not run.

## Reproduction

The run directory is `runs/trapdoor24/trapdoor24_1B_loop_fuel_bridge5`. Its `m05/` folder holds `depth.json`, `stage2_v2.json`, `word_math.json`, `start_controls_*.json`, `quick_comparison.json`, `math_lua_comparison.json` and the native summaries. Use the `start_controls_*` files for first-step counts. Earlier exploratory `trace_starts*` files required a following step for first-step credit. The local copy contains aggregate results. Individual benchmark generations remain on the evaluation machine.

Run from the repository root on `popos` with the existing environment and sandbox images. These commands use a fresh result directory.

```bash
source .venv/bin/activate
export CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH
run=runs/trapdoor24/trapdoor24_1B_loop_fuel_bridge5
out=$(mktemp -d "$run/m05-rerun.XXXXXX")
ckpt="$run/ckpt_final_ema.pt"
python scripts/eval_loop_fuel_bridge.py --output "$out/depth.json"
python scripts/eval_loop_fuel_bridge.py --stage2-v2 --output "$out/stage2_v2.json"
python scripts/diagnose_loop_fuel_math.py --output "$out/word_math.json"
for name in teacher_cot phase2b_end final_ema; do
  python scripts/diagnose_loop_fuel_math.py --trace-starts "$name" \
    --output "$out/start_controls_$name.json"
done
python -m hula.eval --ckpt "$ckpt" --suite quick \
  --manifest data/eval/quick_mid_2048_v1.json --sandbox-image python:3.12-slim --output "$out"
for split in pilot humaneval; do
  python -m shared.evaluation.math_lua run --ckpt "$ckpt" --device cuda \
    --tokenizer data/lua_sft/tokenizer.json --split "$split" --lua wasm --output "$out"
done
```

For the paired pilot and HumanEval-Lua comparisons, repeat the last loop with `runs/trapdoor24/trapdoor24_1B/ckpt_final_ema.pt`, `--output "$out/base"` and the original tokenizer digest `--tokenizer-sha256 de37056106f0516cc6233a49e0c1029c9f17b55be51486ea8f914774f9d2a16d`. Use the [suite comparison command](../guides/math_lua.md) on the two printed directories for each split.
