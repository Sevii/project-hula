# Should Mantis change tokenizers?

**Keep the current 8,192-token BPE for the existing checkpoints and all four Raptor architecture experiments. Test a new 8,192-token BPE on a separate fresh Raptor pilot.** The current tokenizer preserves the text and handles short actions well. Its main weakness is how many pieces it uses for rule vocabulary, mathematical text and some tool syntax.

On the planned Mantis mix, refitting at the same size saved an estimated **4.96% of text tokens**. On the long-rule benchmark it cut the 95th percentile from **208 to 142 tokens**. The longest current prompt there is only 213 tokens, well inside the 2,048-token window. Whether shorter sequences improve reasoning is an open question. This audit fitted tokenizers and measured their output. It did not train language models.

[Measurements and hashes](../docs/audits/mantis_tokenizer_v1.json) · [Reproduction script](../scripts/audit_mantis_tokenizer.py) · [Model comparison](../docs/results/mantis50_1b_design_comparison.md) · [Successor designs](../docs/model_concepts/mantis_raptor_successor_experiments.md)

## Decision by model

| Model | Recommendation |
|---|---|
| Prime | Keep the trained vocabulary. A refit saves 3.64% on the paired Lua prompts and just 0.23% on the answers. Prioritize Lua retention and balanced choice training. |
| Hive | Keep it. Reducing prefix length could help its three-cycle prefill. Measure time per complete request if testing a refit later. |
| Raptor | Keep existing raw, Path A and M5 lineages intact. Use ordinary Raptor for the independent tokenizer pilot because its rule performance makes it a useful test. |
| Raptor-Split | Keep the raw donor's tokenizer. Changing IDs would break the initial parity check for the new write. |
| Raptor-Asymmetric | Use one frozen tokenizer for 32/32, 48/16 and 16/48. These start fresh, so a separately proven replacement could be used across all three later. |
| Raptor-Adaptive | Keep the frozen M5 tokenizer. Score latency per completed answer, including EOS. A vocabulary change alters the number and identity of the controller's decisions. |
| Raptor-Memory | Keep the Path A tokenizer. The current maze format passes the observation-boundary check. Compare compact histories separately from adding memory. |

I checked the local raw and EMA 1B checkpoint metadata for Prime, Hive and Raptor. All six specify the same tokenizer hash (`de370561…a16d`), v3 manifest and 8,192 × 512 embedding. The [output head](../models/mantis_turbo/model.py) reuses those rows. Only **277 of 8,192 IDs** retained the same meaning in the fresh 8K fit. Swapping even a same-size vocabulary would scramble both inputs and predictions. Gecko also changes the special IDs, including EOS from 1 to 2.

## How much does a larger vocabulary buy?

The table estimates savings for the **same text** relative to the current tokenizer. Positive numbers mean less work. Holding training positions fixed would instead expose the model to more text, with a higher cost per position for a larger head.

| Vocabulary | Fewer tokens | Added parameters | Prime FLOPs saved | Hive FLOPs saved | Raptor FLOPs saved |
|---|---:|---:|---:|---:|---:|
| Mantis mix, 8,192 | 4.96% | 0 | 5.00% | 5.00% | 5.00% |
| Mantis mix, 12,288 | 8.79% | 2,097,152 | 5.45% | 5.47% | 5.77% |
| Mantis mix, 16,384 | 10.92% | 4,194,304 | 4.39% | 4.42% | 5.00% |
| Existing Gecko, 16,384 | 9.65% | 4,194,304 | 3.01% | 3.04% | 3.63% |

The 12K fit has the best arithmetic estimate. Its extra saving over the 8K refit is under one percentage point for every model, at a cost of 2.1M parameters. Start with 8K to preserve the model budget. Consider 12K if longer prose and code dominate future workloads. The 16K fit roughly doubles the current vocabulary projection work and offers little additional compression on rules or Lua execution.

### Where the 8K refit helps

| Validation domain | Current UTF-8 bytes/token | Fewer tokens with 8K refit |
|---|---:|---:|
| PrOntoQA | 2.34 | 39.41% |
| Loop Fuel | 2.00 | 11.66% |
| OpenFrontier | 2.59 | 7.93% |
| Science | 2.74 | 7.24% |
| FineMath | 2.70 | 7.11% |
| Lua execution | 2.09 | 3.59% |
| Lua OSS | 2.81 | 3.32% |
| General code | 2.43 | 3.26% |
| Lua StarCoder | 2.48 | 3.01% |
| DCLM prose | 3.61 | 0.46% |
| Synthetic tasks | 1.21 | −0.14% |
| Other prose | 3.72 | −1.74% |

The PrOntoQA gain is partly specific to repeated vocabulary. For example, ` zumpus` goes from three tokens to one, `Answer:` from five to two, and both ` True` and ` False` from two to one. The actual paired benchmark has a smaller gain than the pretraining validation pool. On 400 short and 400 long prompts, the refit saved 29.79% and 29.66% respectively. Test unfamiliar names and paraphrases before attributing this to better reasoning. Shorter labels also change how much loss weight each answer receives under [token weighting](../models/mantis50/data.py).

## What to change now

1. **Pin the tokenizer in M5 before training.** The [M5 trainer](../scripts/run_m5_alignment_sft.py) records a hash when saving but discards the donor metadata on load. Check against the donor with [the existing verifier](../shared/evaluation/runner.py), including an explicit expected hash when donor metadata is missing. Retain separate prompt and completion encoding. All 6,600 M5 examples round-tripped and fit the 512-position cap, with a maximum of 178. Joint encoding changed the IDs on all 1,800 Lua code and 400 expression rows because whitespace can merge across the boundary.
2. **Keep single digits and the current action labels.** ASCII digits stay separate, including leading zeros. Each bare direction is one token. Each M5 choice ` (A)`, ` (B)`, ` (C)` costs three tokens. Equal length rules out a shorter spelling as the explanation for the observed B preference. The 1,200 held-out Lua targets need at most ten text tokens plus EOS, inside their 12-token allowance. All 596 math/Lua pilot prompts fit with their generation budgets.
3. **Test compact maze histories as a separate data experiment.** Rebuilding the 28,000 [v3 and hard prompts](../docs/reviews/maze_rollouts_v3.md) from header, observations, actions, newlines and assistant cue gave identical IDs every time. The last distance ends cleanly before the move. History uses ` E` while the policy scores `E`, which have different IDs. Read the visible action span when constructing a memory entry.
4. **Use lowercase SQL keywords in a training-format trial.** With the current tokenizer the [curriculum example](training_curriculum_v1.md) falls from 31 to 25 tokens by changing only SELECT, FROM, WHERE and AND to lowercase. Preserve identifiers, quoted values and the exact RUN/FINAL headers. This is one example. The 450 tool opening prompts saved 4.49% with the 8K refit. Neither result establishes why models failed to call tools.

For the maze format trial, change the label row to `xy NESW move (one digit each)` and encode `(0,0) 0 1 3 0 E` as `00 0130 E`. This cuts a completed row from 15 to 9 tokens including newline. Restrict this test to one-digit boards. The [current parser](../maze_loop_fuel/observations.py) expects the original format. Version the renderer and parser together and keep the official evaluation unchanged.

| Route prompts | Current p95 | 8K refit p95 | Compact format p95, current BPE | Total tokens saved by compact format |
|---|---:|---:|---:|---:|
| Standard, 16,000 | 621 | 617 | 406 | 28.74% |
| Hard, 12,000 | 666 | 662 | 433 | 30.47% |

These are lengths of already accepted training prompts, capped at 980 during construction. The counts cannot show how many games would newly fit or whether action accuracy would survive. Match training and inference formatting, then compare complete solves, delayed decisions and latency.

## How to decide on a replacement

Run two fresh 100M-position Raptor pilots with the existing and refitted 8K vocabularies. Freeze the source splits, order, domain weights, optimizer, seed, architecture, depth schedule and Path A examples. Repack from source with distinct hashes, role masks and validation indices. Report actual bytes, padding, documents, loss share by role, elapsed time and peak memory. Compare unweighted negative log likelihood in **bits per UTF-8 byte** on identical text with consistent document boundaries. Raw per-token losses are incomparable across these vocabularies.

Compare short and long rule pairs, renamed rules, paired Lua, arithmetic and prompt latency after the same supervision. Check a second seed before adoption. Keep the existing BPE if the gains reduce to shorter synthetic names without measurable task or throughput benefits. Keep the proposed curriculum and expert-allocation comparisons independent.

## Method and limits

The [audit](../scripts/audit_mantis_tokenizer.py) checked the pinned manifest and every validation token file. It recovered 31,073 documents from 12 validation domains, covering 92,613,401 UTF-8 bytes and 32,058,103 stored text IDs. It observed 8,116 of 8,184 ordinary IDs. All 256 byte symbols are present. All recovered texts round-tripped. For 200 Loop Fuel rows a joint re-encode merged newline with a following space, consistent with the [separate encoding in the packer](../scripts/pack_loop_fuel_shards.py). The comparison uses whole-document text with EOS and padding removed. It does not check bytes lost before the original packing step.

The comparison BPE used 10,000 windows of 2,049 stored positions from the 13 v3 `train/` pools, spread across files in the nominal [80/20 pilot mix](../models/mantis50/data.py). The fit used decoded windows, so stream examples can be partial at window edges. It excluded validation, task evaluation and maze prompts. The 8K and 12K candidates are prefixes of one 16K merge list with unchanged digit handling and Mantis special tokens. Gecko is an independent reference.

For each phase, the audit weights each domain's candidate/current token ratio by scheduled position share. Paired Lua uses single Lua's validation ratio, matching the [shared validation design](../MANTIS50_TRAINING_PLAN.md). The separately measured paired Lua reduction is 3.51% versus 3.59% for single Lua. Estimates use the nominal fresh pilot schedule, with 65% at six cycles, 15% at twelve and 20% averaging nine. They use the model FLOP formulas at 2,048 positions, omit repacking and kernel effects, and do not predict wall time or the precise history of the 1B continuations.

To repeat on the training desktop with the v3 shards, Gecko tokenizer and task datasets available, run from the repository root with a new output path.

```sh
RAYON_NUM_THREADS=6 .venv/bin/python -m scripts.audit_mantis_tokenizer --output /tmp/mantis_tokenizer_recheck.json
```
