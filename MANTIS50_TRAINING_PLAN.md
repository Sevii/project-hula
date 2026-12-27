# Mantis-50M build plan and training data

**Build Prime, Raptor and Hive.** Give each design the same 100M-position pilot and compare them after the same short reasoning curriculum. The [shared recipe](models/mantis50/data.py) also supports a fresh 2B run per design. Both data schedules passed CPU replay on `popos`. [Hive](models/mantis_hive/README.md) now has a working model, trainer and GPU preflight. Its pilot and full runs have separate launch files. Prime and Raptor remain planned experiments.

## Build and compare all three

Use width 512, four lanes, eight query heads, four KV heads, 64 channels per head and the current 8,192-token vocabulary. Give the four Sync passes independent block weights and share the anchor. Use 1,536-wide Prelude and Sync FFNs and a 1,792-wide Coda. Keep the shared Gear A expert, width-256 routed experts, signed rank-32 lane comparison and tied output head.

| Build order and concept | Parameters | MFLOPs at 9 cycles | What changes | Main experiment |
| --- | ---: | ---: | --- | --- |
| [Prime](docs/model_concepts/mantis_prime_concept.md) | 50,068,592 | 376.33 | Gear A selects two of 64 experts each cycle. Keep the original dense Gear B. | Separate the effects of independent Sync layers, wider FFNs and the larger expert pool. |
| [Raptor](docs/model_concepts/mantis_raptor_concept.md) | 50,068,592 | 418.80 | Split the bank into 32 experts per gear. Each selects two. Gear B routes on lane context and signed difference. | Compare against a Prime control selecting four experts in A to match expert arithmetic. |
| [Hive](docs/model_concepts/mantis_hive_concept.md) | 50,331,312 | 377.91 | Pool the lanes after cycle three. Alternate reads from a second causal KV bank and the original bank. | Mask earlier snapshots while preserving the current position to test cross-position memory. |

The estimates count training arithmetic per position at context 2,048. The linked concepts break down parameter counts, cache costs and experiments for each design.

Build the common blocks, optimizer and checkpoint format once. Verify parameter counts, gradients, packed-document isolation, cached vs full logits and deterministic recovery on CPU. For Hive, run three cycles on prompt tokens to populate the second bank. Its estimated BF16 cache at batch one and length 2,048 is 14 MiB, versus 12 MiB for Prime and Raptor. Check that changing a later token cannot affect earlier predictions through either bank.

Profile all three at 12 cycles on the 16 GB RTX 5070 Ti. Use the same microbatch for all pilots, starting at four sequences and trying two if needed. Measure peak memory, positions per second, prompt prefill and single-token decode separately. Compare quality at equal positions and again at equal elapsed time. Raptor runs twice as many routed expert evaluations per cycle, and Hive pays for prompt processing.

## Why change the training mix?

The [Mantis-Turbo report](docs/mantis_turbo_technical_report.md) shows a large gap between familiar and unfamiliar tasks. Stage 2 passed 200/200 procedural Lua plan-to-code problems. The later maze + M5 checkpoint produced 93/100 valid Lua submissions on MBPP-Lua, passed only 1/100 and solved 3/100 GSM8K items. The goal is to improve transfer while retaining navigation and rule following.

The [v2 replay](docs/audits/kestrel25_1b_pretraining.md) found that per-update rounding omitted Lua OSS and allocated 121.88M positions to Lua execution against a 62M target. The [corrected 1B replay](docs/audits/kestrel25_v3_replay.json) restores the intended proportions. At 2B those proportions would require 28M Lua OSS positions from 14.65M available, 36M easy PrOntoQA positions from 21.75M, and 148M full PrOntoQA positions from 88.42M.

**Use 2B per full run.** This gives all three candidates the same audited data without repacking or cycling any split. Keep PrOntoQA near 92M positions, increase FineMath, code and varied algorithmic practice, and shift some Lua reading to StarCoder. Keep Loop Fuel at 12% during cooldown. The [35% cooldown experiment](docs/m5_and_exp6b_results.md) improved several familiar tasks but lost accuracy on unseen PrOntoQA wording.

| Group | Observed v2 at 1B | Corrected v3 at 1B | Mantis-50M target | Positions at 2B | Mean loss weight at 2B |
| --- | ---: | ---: | ---: | ---: | ---: |
| English prose | 29.06% | 31.6% | 29.6% | 592M | 33.48% |
| Math and science | 20.94% | 20.4% | 24.0% | 480M | 26.68% |
| Code and Lua source | 18.13% | 19.8% | 22.2% | 444M | 24.91% |
| Structured reasoning, including Lua execution | 30.63% | 27.0% | 22.8% | 456M | 13.73% |
| OpenFrontier traces | 1.25% | 1.2% | 1.4% | 28M | 1.20% |

The last column measures each group's share of the cross-entropy weight, averaged over optimizer updates. Prompt downweighting makes the structured share smaller than its position share. Across the structured and trace domains, answer tokens receive 8.99% of the weight, down from 9.84% in the corrected 1B recipe. Check answer accuracy separately before changing those multipliers.

## Frozen recipe `mantis50_v1`

The percentages below apply to both horizons. Each physical row contributes 2,048 scheduled positions. The last column is the largest fraction drawn from any one split of that domain in the full replay.

| Domain | First 80% | Final 20% | Pilot target | Full target | Maximum pool used |
| --- | ---: | ---: | ---: | ---: | ---: |
| DCLM-Edu | 20% | 12% | 18.4M | 368M | 61.3% |
| FineWeb-Edu | 12% | 8% | 11.2M | 224M | 18.7% |
| FineMath | 18% | 20% | 18.4M | 368M | 73.6% |
| Science | 6% | 4% | 5.6M | 112M | 18.7% |
| General code | 14% | 9% | 13M | 260M | 43.3% |
| StarCoder Lua | 9% | 7.5% | 8.7M | 174M | 69.6% |
| Lua OSS | 0.5% | 0.5% | 0.5M | 10M | 68.3% |
| PrOntoQA | 4.5% | 5% | 4.6M | 92M | 83.7% |
| Algorithmic puzzles | 7.5% | 7% | 7.4M | 148M | 45.9% |
| Lua execution | 3.5% | 4.5% | 3.7M | 74M | 64.2% |
| Paired Lua execution | 2.5% | 3.5% | 2.7M | 54M | 83.4% |
| Loop Fuel | 2.5% | 12% | 4.4M | 88M | 88.3% |
| OpenFrontier | 0% | 7% | 1.4M | 28M | 40.1% |
| **Total** | **100%** | **100%** | **100M** | **2B** | |

Use seed 1729 and the [v3 physical pools](models/kestrel25/README.md#v3-pretraining). Keep domain order fixed because it affects shuffling. The loader carries fractional allocations across updates and transitions, keeps twins adjacent and prevents a second pass over any physical split. This applies within each run. Pilots and full runs deliberately share source material. The packed Loop Fuel pool also uses the existing Stage 2 release, so later practice revisits examples.

Use uniform loss weights on plain text and code. On structured examples set prompt, answer and EOS weights to 0.25, 6 and 1. Use 0.25, 1.5 and 1 for OpenFrontier. Preserve the audited loader's masking behavior for the comparison. It excludes packed EOS-to-next-document transitions but still scores 828,612 EOS inputs on continuous streams in the full run.

| Schedule event | Pilot | Full |
| --- | ---: | ---: |
| Finish learning-rate warmup | 3M | 60M |
| Move PrOntoQA and both Lua execution domains from easy to full splits | 20M | 400M |
| Double the global batch from 32,768 to 65,536 positions | 30,015,488 | 600,047,616 |
| Change six cycles to twelve | 65M | 1.3B |
| Begin cooldown and EMA, shuffle six, nine and twelve cycles in a 30/40/30 ratio | 80M | 1.6B |

Apply transitions before the first update starting at or beyond the threshold. Round the batch ramp to a whole 65,536-position block so the two half batches agree with the depth scheduler.

## Verification and handoff

| CPU replay on the pinned shards | Updates | Scheduled positions | Valid prediction targets |
| --- | ---: | ---: | ---: |
| [Pilot](docs/audits/mantis50_pilot_v1.json) | 1,984 | 100,007,936 | 98,777,572 |
| [Full](docs/audits/mantis50_full_v1.json) | 39,674 | 2,000,027,648 | 1,975,253,453 |

Both replays matched the preflight counts in all 16 pools. Each used 48 distinct fixed rows per validation domain across 12 domains. Paired Lua shares its validation domain with single Lua execution. OpenFrontier loss is reported separately. The replay found no matching validation rows or complete validation documents of at least 16 tokens among the sampled training blocks. This check does not exclude near-duplicates or prove benchmark decontamination.

The live checkout on `popos` had an older loader at review time. For these measurements the new recipe ran temporarily against snapshot `20261227_091655_kestrel25_stage2_m5`, whose loader and audit helper hashes matched the workspace. To reproduce from the Mac, use the [CPU audit queue](queues/mantis50_data_audit.yaml) with snapshot isolation. The following commands check the setup without queueing training.

```sh
.venv/bin/hula-q doctor --json
.venv/bin/hula-q submit queues/mantis50_data_audit.yaml --dry-run --json
.venv/bin/python -m pytest -q tests/test_mantis50_data.py
```

On a matching desktop snapshot, run `python -m models.mantis50.data --stage pilot` or `--stage full` to print a fresh audit. For trainer integration, instantiate `Mantis50DataConfig(stage)`, call `open_training_stream(cfg, checkpoint)` and pass the pre-update position count to `next_batch(cfg, loader, seen, device)`. Use `cfg.build_depth_schedule()` and the [fixed validation loader](models/kestrel25/data.py). Save the recipe, manifest digest, loader state, schedule cursor and RNG states alongside the optimizer and model.

## How to judge the pilots

Run the three 100M pilots from scratch. Compare loss by domain at six, nine and twelve cycles and use the same prompts for familiar and deeper Lua execution. Follow each with an identical short [Loop Fuel Path A](docs/loop_fuel_release_v1_exp6a_results.md) run, retaining compact math steps. Compare unseen syntax, paired state changes, arithmetic and Lua program behavior. Repeat close results with a second seed. A fresh Turbo run on this mix would isolate the architecture effect from the data change.

For the full runs, add matched maze rollouts and M5 practice after pretraining. Include arithmetic corrections and Lua functions with new algorithm families and executable tests. Measure GSM8K exact answers, MBPP-Lua pass@1, object tracking, unseen maze solves and wall collisions at the same checkpoints. Record formatting and runtime errors separately. Keep the confirmation and instruction test splits sealed while selecting the recipe.
