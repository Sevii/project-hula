# What we learned from the three Mantis 50M models

28 December 2026 · 1B pretraining positions · Loop Fuel Path A · M5 SFT

**Choose Raptor for rule following and Prime Path A for Lua execution. Keep Hive as a memory experiment.** Raptor’s second expert branch made a measurable difference when solving long rules. Hive used its additional memory but did not turn that dependence into a lead on the tasks we tested. None of the three reliably used tools or adapted to game feedback.

The most useful next experiment is to repeat the same task-specific training on Raptor and Prime with equal active expert arithmetic. For an interactive model, give both verified practice using tools and recovering from mistakes before choosing which architecture to scale.

## Where the differences appeared

A pair counts only when the model answers **both** versions correctly after one input changes. Short rules require one to three hops. Long rules require four or five. Lua asks for a program’s output. Each cell follows the same model from raw pretraining through Loop Fuel Path A to M5 supervised fine-tuning.

| Model | Short rules /200 | Long rules /200 | Lua /600 | Original validation loss ↓ |
|---|---:|---:|---:|---:|
| Prime | 2 → 141 → 163 | 0 → 21 → 33 | 266 → 293 → 242 | 1.905 → 2.212 → 2.429 |
| Raptor | 2 → 194 → 195 | 0 → 81 → 83 | 228 → 258 → 212 | 1.896 → 2.159 → 2.320 |
| Hive | 1 → 76 → 73 | 0 → 13 → 17 | 224 → 251 → 192 | 1.905 → 2.194 → 2.476 |

**The rule-following gains came mainly from Path A.** At nine cycles all three pretrained models solved zero long pairs. Raptor acquired a large lead during the same reasoning curriculum. After M5, every short pair Hive solved was also solved by Raptor. Raptor solved 122 more. The advantage weakened with distance. Raptor solved 60/62 three-hop pairs, 65/104 four-hop pairs and only 18/96 five-hop pairs.

**Prime led on Lua throughout.** Its strongest result was 293/600 after Path A. Even that leaves over half the pairs unsolved. The smaller [Turbo checkpoint](mantis_prime_1b_benchmarks.md) had scored 332/600 at the raw 1B stage. Its training mix and schedule were different. We still need a matched Turbo control to credit the extra parameters or independent Sync layers.

### What changed during M5

Each entry below counts newly solved pairs and previously solved pairs lost, relative to Path A. Bold entries pass the adjusted 5% threshold described below.

| Model | Short rules, gained / lost | Long rules, gained / lost | Lua, gained / lost |
|---|---:|---:|---:|
| Prime | **27 / 5** | 20 / 8 | **20 / 71** |
| Raptor | 4 / 3 | 26 / 24 | **21 / 67** |
| Hive | 16 / 19 | 15 / 11 | **10 / 69** |

M5 improved Prime’s short rules. It barely changed Raptor’s aggregate rule scores, even as 50 of 200 long pairs changed status. Every model lost more Lua pairs than it gained. Truthiness and numeric loops account for 39 of Prime’s 51 net losses, 36 of Raptor’s 46 and 45 of Hive’s 59. All three also got worse on the original validation mix. This makes the Path A checkpoints valuable starting points for the next experiment.

## What the designs contributed

### How different were the final checkpoints?

The table shows the first checkpoint minus the second in percentage points on complete pairs after M5. Bold differences passed the 5% threshold after adjustment for all 57 paired tests. A smaller, uncertain difference can still matter in practice.

| M5 comparison | Short rules | Long rules | Lua |
|---|---:|---:|---:|
| Raptor minus Prime | **+16.0** | **+25.0** | −5.0 |
| Raptor minus Hive | **+61.0** | **+33.0** | +3.3 |
| Prime minus Hive | **+45.0** | +8.0 | **+8.3** |

Raptor’s advantage over Prime on long rules came from 69 pairs only Raptor solved and 19 only Prime solved. Prime’s Lua advantage over Raptor was clearer at Path A (293 vs 258, adjusted p = 0.028) than after M5 (242 vs 212, adjusted p = 0.215). Prime led Hive on Lua at every stage after adjustment.

### What happened when we changed one feature at inference?

I kept the M5 weights fixed and used the existing switches in [Raptor](../../models/mantis_raptor/model.py) and [Hive](../../models/mantis_hive/model.py). Each variant saw the original paired examples. Bold variant scores indicate a change from the unmodified model that survived adjustment.

| Model and intervention | Short /200 | Long /200 | Lua /600 |
|---|---:|---:|---:|
| Raptor, normal | 195 | 83 | 212 |
| Hold second expert IDs at their first-cycle choices | 186 | 78 | **141** |
| Remove the second routed update, keep the dense update | **166** | **37** | **36** |
| Hive, normal | 73 | 17 | 192 |
| Let each token read only its own cycle-three snapshot | **12** | 4 | **0** |
| Use the original memory for every read | **0** | **0** | **1** |

**Raptor.** Two experts read the context, then two more process the result of comparing the four lanes. Removing this second routed update cost 46 long-rule pairs. Keeping the first cycle’s expert identities fixed for each token while recomputing their weights cost only five. This checkpoint relies on the second transformation. We have much clearer evidence that changing experts across cycles matters for Lua than for rule following.

**Hive.** Each position publishes its intermediate state after cycle three. Later positions can read those snapshots on alternating cycles. Removing access to earlier snapshots while retaining the original memory on its usual cycles broke paired Lua execution. This is evidence of dependence on cross-position information. Restricting attention also changes the distribution of activations. The result leaves open whether Hive learned useful long-term recall or uses the second bank for ordinary nearby context. Its baseline performance gives little reason to pay for the larger cache yet.

**Prime.** Prime chooses two of 64 experts and uses one memory and a dense comparison. It gave us the best Lua checkpoint and the fastest measured nine-cycle decoding. The stronger front end is common to all three designs. To isolate individual Sync weights, we still need the [tied-weight control](../model_concepts/mantis_prime_concept.md).

### The speed tradeoff

Raptor and Prime each store 50,068,592 parameters. Raptor activates four routed experts per cycle and Prime activates two. The trainer estimated 381.7 versus 345.6 PFLOPs over pretraining, a 10.4% premium. Hive has 50,331,312 parameters, runs three cycles on its prompt prefix and stores 14 MiB of KV cache at length 2,048, compared with 12 MiB for Prime and Raptor.

| M5 model | Cycles | Short /200 | Long /200 | Decode tokens/s |
|---|---:|---:|---:|---:|
| Prime | 9 | 163 | 33 | 170 |
| Hive | 9 | 73 | 17 | 160 |
| Raptor | 6 | 194 | 34 | 165 |
| Raptor | 9 | 195 | 83 | 123 |
| Raptor | 12 | 194 | 79 | 101 |

At roughly Prime’s nine-cycle decode speed, six-cycle Raptor retained its short-rule lead and had almost the same long-rule score as Prime. Nine cycles gave Raptor its best observed long-rule score. Twelve cost more and offered no measured gain. These batch-one timings use a cached 1,024-token prefix. The [profiler results](mantis_hive_raptor_1b_posttrain_benchmarks.md) also include full-depth prefill times.

## What transferred

**M5 made answers easier to grade.** The [math, logic and Lua pilot](mantis_hive_raptor_1b_posttrain_benchmarks.md) rose by 7.78–8.56 percentage points for each model. All three paired 95% intervals for those gains exclude zero. The final scores of 16.11% for Prime, 16.56% for Raptor and 17.44% for Hive overlap in every paired comparison.

Ordering and tracking explain much of the gain. Prime produced a valid choice on 6/200 prompts before M5 and 198/200 after it. All 198 were B. Ranking the allowed answers directly removed the formatting obstacle. On that measure the three models went from 67 to 60, 63 to 63 and 68 to 67 correct respectively. In a three-choice task, uniform guessing averages about 67. M5 also left the models at 0–3 correct programs out of 100 on MBPP-Lua and 0–3 correct answers out of 100 on GSM8K.

**Interactive tasks exposed a shared failure.** The [context and Arcade runs](mantis_m5_context_arcade_v1.md) used final M5 weights. Prime and Hive completed 0/1,000 development episodes and Raptor completed 4/1,000. All four successes were short reading questions. Across the three models, none of 1,350 sandbox episodes produced an executable action. None of 750 conversations got past the first choice. No episode exhausted the 2,028-token window. These results tell us little about how much history a model can remember once it knows the interface.

Restricting the reading response to A–E exposed a second issue. On 100 paired questions where an edited fact required a different letter, Prime changed its choice twice, Raptor three times and Hive once. The same tendency showed up in Arcade. Hive and Raptor chose east on every distinct test Maze decision and solved 0/40 each.

| Arcade test comparison | Difference out of 100 | Paired 95% interval |
|---|---:|---:|
| Raptor minus Hive | +0.26 | −2.19 to +2.63 |
| Raptor minus Prime | +2.77 | +0.74 to +4.90 |
| Hive minus Prime | +2.51 | −0.11 to +5.13 |

Raptor scored 24.96 on Arcade, Hive 24.70 and Prime 22.19. The Raptor–Prime gap stands out by this individual interval. None beat the random control at 26.53 or the first-key control at 29.34. The random comparisons include zero for both Raptor and Hive. The first-key control led all three with paired intervals excluding zero.

The 50M checkpoints received plain-prompt SFT. They have yet to receive the dedicated maze curriculum. On a separate fresh-maze suite, [Turbo](mantis_turbo_maze_results.md) went from 0/36 after Path A to 34/36 after paired histories and complete rollouts. This makes matched interaction training an especially useful next experiment. The Arcade layouts and scoring differ from that earlier suite.

## What to try next

1. **Isolate the routing decision.** Train [Prime top-4](../../queues/mantis_prime_top4_pilot_100m.yaml) and Raptor on the same stream through Path A. Both would activate four experts per cycle. Prime would select all four before comparison. Compare short and long rules, paired Lua, validation loss and measured latency across at least two seeds. Keep top-2 Prime as the lower-cost baseline.
2. **Start the next SFT comparison from Path A.** Keep an unchanged control. In a second arm, mix in changed-input Lua pairs focused on truthiness and loops, vary answer positions, and evaluate both sides of each pair. Track original validation loss and task retention throughout. The current pilot score alone would have favored an SFT checkpoint that forgot many correct programs.
3. **Teach the interface before measuring memory.** Use separate training scenarios for short conversations, one-command tool actions, verified observations, maze recovery and full episodes. Test on held-out pairs where the same final observation requires different actions because the earlier history changed. Repeat Hive’s memory restrictions there. That would distinguish reliance on its second memory from a useful advantage in recalling earlier events.

## How to read the evidence

The [training plan](../../MANTIS50_TRAINING_PLAN.md) gave all three architectures four independently weighted Sync blocks, four lanes, a shared expert and a recurrent comparison step. They used seed 1729, the same tokenizer, data manifest, row counts by pool, batch schedule and 1,000,013,824 pretraining positions. Pretraining hardware differed. Each design has one training run. Path A used 10,000 updates. M5 used one epoch of 6,600 plain-prompt examples starting from Path A. The base checkpoint is raw and the other two are exponential moving averages. Raptor used smaller physical microbatches during Path A with the same logical batch.

I re-scored nine checkpoints and four inference interventions on the RTX 5070 Ti using the same 200 short rule pairs, 200 long rule pairs and 600 Lua pairs at nine cycles. Each pair changes an input and requires two correct answers. The [rule grader](../../models/mantis_turbo/eval.py) checks the first word within six tokens. The [Lua grader](../../scripts/eval_mantis_lua_pairs.py) requires the exact one-line result and an end token within twelve tokens. Every previously reported total, individual-answer rate, hop count and Lua family count matched the replay. Raptor’s raw 1B checkpoint filled a gap in that comparison.

The [audit](../audits/mantis50_1b_design_comparison_v1.json) gives the counts solved by one, both or neither checkpoint. I used two-sided exact McNemar tests on complete-pair outcomes, adjusting with Holm’s method over 57 comparisons. For each of the three tasks those are nine cross-model comparisons across stages, six adjacent-stage changes and four inference interventions. The unit is a paired example. Shared templates can limit generalization. The pilot, Arcade and context intervals come from their own published resampling protocols and are separate from those tests.

These are exploratory comparisons of fixed checkpoints on sampled tasks. The estimates do not measure training-seed variation. A feature’s removal can disrupt the computation learned around it. Only training matched controls can establish whether choosing that feature improves learning.
