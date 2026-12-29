# Kestrel-50M at 1B training positions

29 December 2026 · [Model overview](README.md) · [Training runbook](MODAL.md) · [Post-training jobs](../../queues/kestrel50_1b_posttrain_v2.yaml)

**Hold the [2B extension](../../plans/kestrel50_2b_plan.md).** Kestrel’s dense loop delivered faster nine-cycle decoding than Raptor and Prime top-4. Both models still solved more short rules, long rules and Lua pairs after the same post-training curriculum. At six cycles, Raptor reached 164 tokens/s and solved 41/200 long pairs. Nine-cycle Kestrel reached 154 tokens/s and solved 14/200.

For the current checkpoints, use **Path A for Lua execution** and **M5 SFT at six cycles for fast rule answering**. The strongest maze result came from a separate experiment in which Kestrel configured a supplied Lua policy.

## What changed during post-training

At nine cycles, a rule or Lua pair counts only when the model answers **both** versions correctly after an input changes. The base, Path A and M5 evaluations use exponential moving average (EMA) weights. Lua reinforcement learning used the final step-60 weights.

| Evaluation | 1B base | Path A | M5 SFT | M5 + Lua RLOO |
| --- | ---: | ---: | ---: | ---: |
| PrOntoQA 1–3 hops /200 | 0 | 114 | 165 | 167 |
| PrOntoQA 4–5 hops /200 | 0 | 14 | 24 | 21 |
| Lua execution pairs /600 | 209 | 245 | 223 | 222 |
| Loop Fuel direct answers /559 | — | 304 | 301 | 300 |
| Math/Lua pilot | 1.78% | 8.56% | 17.00% | 17.22% |
| Shared validation loss ↓ | 1.9274 | 2.2055 | 2.3612 | — |

An em dash marks an evaluation omitted from the batch. The [shared validation set](../../scripts/eval_mantis_validation.py) measures retention of the original training mix. Loss rose as the model specialized.

**Rules.** Path A solved 98/100 development pairs, yet only 17/62 three-hop test pairs. M5 raised the latter to 41/62. The gain tapered off on longer chains, where M5 solved 14/104 four-hop pairs and 10/96 five-hop pairs. On those 400 individual questions, it got 209 right (52.25%).

**Lua execution.** Path A gained 36 pairs over the base. M5 then lost 22 net pairs, mostly on truthiness (82 → 65) and numeric loops (73 → 67). Local functions and local state remained difficult even at Path A, with 10/100 and 3/100 pairs solved respectively.

## How Kestrel compared at Path A

All rows use nine cycles on the RTX 5070 Ti. Each row represents one trained checkpoint. The models share evaluations, while pretraining schedules differ. These measurements cannot isolate the effect of routing alone.

| Model | Short /200 | Long /200 | Lua /600 | Loss ↓ | Prefill ms ↓ | Decode tokens/s ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kestrel-50M | 114 | 14 | 245 | 2.2055 | **7.89** | 154 |
| Mantis-Raptor | **194** | **81** | 258 | **2.1589** | 16.97 | 124 |
| Mantis-Prime top-4 | 178 | 29 | 287 | 2.1827 | 12.26 | 136 |
| Mantis-Prime top-2 | 141 | 21 | **293** | 2.2117 | 14.16 | **168** |
| Mantis-Hive | 76 | 13 | 251 | 2.1939 | 14.60 | 160 |

Kestrel had the fastest prompt prefill in this group. Its cached decode rate was about 24% higher than Raptor’s and 13% higher than Prime top-4’s. [Profiling](../../shared/bench.py) used batch size one, BF16, a 512-token prefill and a 1,024-token cached prefix for decode. Rates are rounded from median per-token latency.

The [earlier Mantis comparison](../../docs/results/mantis_hive_raptor_1b_posttrain_benchmarks.md) covers Raptor, Prime top-2 and Hive. The [Prime top-4 run](../../queues/mantis_prime_top4_1b_pathA_v2.yaml) used the same rule files, Lua pair IDs and validation manifest as Kestrel.

## What extra cycles bought

The [depth sweep](../../scripts/eval_mantis_depth.py) grades each Lua program individually. Its two 200-item samples are separate from the 600-pair test above.

| Checkpoint | Cycles | Short /200 | Long /200 | Familiar Lua /200 | Deeper Lua /200 | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Path A | 6 | 113 | 21 | 114 | 33 | 192 |
| Path A | 9 | 114 | 14 | 114 | 32 | 154 |
| Path A | 12 | 113 | 15 | 113 | 31 | 128 |
| M5 SFT | 6 | 164 | 23 | 111 | 27 | 194 |
| M5 SFT | 9 | 165 | 24 | 114 | 29 | 157 |
| M5 SFT | 12 | 165 | 24 | 114 | 28 | 131 |

M5 gained one pair on each rule split going from six to nine cycles. Twelve cycles produced the same rule totals as nine.

### Future research — mid-loop specialist refresh

**Would later cycles help more if Kestrel could reconsider its specialist choices?** The 1B run reused specialist outputs from cycle one. As the model works through a rule chain or Lua program, the next step may need different specialists. The flat depth results motivate this hypothesis but leave the cause open.

The [existing refresh option](model.py) reruns both routers and recomputes specialist outputs from the updated state at cycle `C // 2 + 1` (cycle five of nine). At nine cycles and 2,048 positions, [estimated training compute](config.py) rises from 370.83 to 390.10 MFLOPs per token (+5.2%) with no added parameters.

Compare [training runs](MODAL.md) with and without `--mid-refresh`, matching initialization, data order, token budget and Path A training. At six, nine and twelve cycles, measure 4–5 hop rule pairs, paired Lua execution and cached decode speed. Record how often each bank changes specialists. Look for repeatable accuracy gains at comparable latency before scaling to 2B.

## Did the gains transfer to new prompts?

The [Math/Lua pilot](../../docs/guides/math_lua.md) weights GSM8K, the mean of three logic tasks, and MBPP-Lua equally. The score excludes 96 diagnostic items. Each task below has 100 questions.

| Checkpoint | Boolean | Ordering | Tracking | GSM8K | MBPP-Lua |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1B base | 16 | 0 | 0 | 0 | 0 |
| Path A | 72 | 1 | 4 | 0 | 0 |
| M5 SFT | 78 | 32 | 37 | 2 | 0 |
| M5 + Lua RLOO | 81 | 31 | 34 | 2 | 1 |

**M5 improved answer formatting.** Its pilot gain was 8.44 percentage points (paired 95% interval +6.44 to +10.67). On ordering and tracking, valid answers rose from 17/200 to 200/200. Correct answers rose from 5 to 69, close to the 67 expected from guessing among three choices. Ranking the choices directly by probability gave a much smaller change, from 63 to 69 correct.

**Lua reinforcement learning showed little transfer.** The 60 leave-one-out updates (RLOO) used 3,840 rollouts. The training pass rate averaged 80.2% over the first ten steps and 81.4% over the last ten. The pilot changed by just +0.22 points (paired 95% interval −0.56 to +1.12). The only MBPP-Lua pass was digit summation, a pattern with 51 examples in the RL pool. Both GSM8K matches contained incorrect arithmetic in the generated work.

The [paired analysis](../../shared/evaluation/math_lua/report.py) resampled whole question groups within tasks 2,000 times. Its intervals describe variation across questions. The base pilot used an earlier evaluator revision with the same item IDs, prompts and grading hashes. Paired intervals cover only the three later checkpoints.

## Maze RL from Path A

Both [maze policies](../../maze_loop_fuel/rl/README.md) started independently from the Path A EMA. Each trained for 30 groups and played the same 56 evaluation games before and after training.

| Policy | Updates | Fresh /36 before → after | Tiny /20 before → after |
| --- | ---: | ---: | ---: |
| Direct compass moves | 21 | 0 → 0 | 0 → 0 |
| Guided Lua | 29 | 0 → **23** | 4 → **15** |

The direct policy chose south on all 221 moves both times. Every game ended in a loop.

In guided mode, the [host supplies the Lua control flow](../../maze_loop_fuel/rl/policy.py). Kestrel chooses two flags and a direction order once for all boards. After training, it enabled both visible-goal pursuit and preference for unvisited neighbors, and changed the order from `NEWS` to `WENS`. The resulting policy solved 38/56 games with zero wall hits. In a separate unrestricted probe, syntax errors stopped all 48 episode evaluations. The guided result measures policy selection within a template.

## Run and checkpoint guide

The [Modal H100 run](../../scripts/modal_kestrel50.py) trained 50,461,840 parameters from scratch with seed 1729, progressive depth and `mid_refresh=false`. It processed 1,000,013,824 positions in 19,837 updates over 2 h 56 min 34 s (94,390 positions/s). All 2,014 logged training losses and gradient norms were finite. Neither specialist bank reported an inactive expert in those samples. The trainer’s own final nine-cycle EMA loss was 1.9251. The tables use the separate shared benchmark on `popos`.

The [v2 batch](../../queues/kestrel50_1b_posttrain_v2.yaml) ran on `popos` from 09:41:22 to 11:25:40 MST. Path A started from the base **non-EMA** checkpoint and ran 10,000 updates (128,523,520 padded positions). M5 started from Path A EMA and ran one epoch on 6,600 examples (413 updates). Lua RLOO started from M5 EMA.

Paths below are relative to `popos:~/Projects/hula/runs/kestrel50/`. Hashes are the first 12 hexadecimal digits of each evaluated checkpoint’s SHA-256.

| Stage | Evaluated checkpoint | SHA-256 prefix |
| --- | --- | --- |
| 1B base | `kestrel50_1b_h100_v1/ckpt_final_ema.pt` | `7b928ab80bd7` |
| Path A | `kestrel50_1b_stage2_pathA_v2/ckpt_final_ema.pt` | `01d4fa0b45dd` |
| M5 SFT | `kestrel50_1b_m5_align_sft_v2/ckpt_final_ema.pt` | `e928851a4cbd` |
| Lua RLOO | `kestrel50_1b_m5_rloo_lua_v2/ckpt_final.pt` | `1f42157ec130` |
| Direct maze | `kestrel50_1b_maze_rl_v2/direct/ckpt_final.pt` | `2e5811d02934` |
| Guided maze | `kestrel50_1b_maze_rl_v2/guided/ckpt_final.pt` | `26ad5b5ed61f` |

The Path A `benchmarks_v1/` directory includes the base depth, Lua pair and validation scores. Each stage keeps its own pilot under `benchmarks_v1/*_math_lua_c9/latest_summary.json`. Maze scores are in `baseline*/report.json` and `{direct,guided}/eval/report.json` under the maze run.

**Queue status.** Job 202 supplied the [base pilot](../../queues/kestrel50_1b_overnight_posttrain_v1.yaml). Of jobs 227–250, 23 reported success. Probe 239 exited successfully but wrote `probe_summary.json` where the queued snapshot expected `summary.json`. The saved probe recorded reward variation on 39/64 prompts. Training and downstream evaluations completed.
