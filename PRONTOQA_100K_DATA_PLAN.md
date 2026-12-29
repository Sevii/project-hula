# 100,000 paired logic examples for Latent50

The [full training set](data/prontoqa/100k_v1/full/train.jsonl) contains **50,000 counterfactual pairs, giving 100,000 distinct training prompts**. Each prompt has a checked proof and a Boolean answer. One member of each pair is true and the other is false. The query is identical, so a model must respond to a change in the facts or rules to get both right.

The [generator](scripts/generate_prontoqa.py) and [independent verifier](shared/posttrain/verifiers/prontoqa.py) use [quotas](data_build/prontoqa_100k.json) measured in **pairs**. This extends the [PrOntoQA pilot](PRONTOQA_SFT_PLAN.md) with a separate release for [Latent50](docs/model_concepts/latent50_continuous_reasoning_spec.md).

## Full release verification

All 100,000 training proofs passed. Each edit reversed the answer while preserving the query and word counts. [Browse all 50,000 training pairs](data/prontoqa/100k_v1/full_review.md) with the edits highlighted or open the [first 100 prompts](docs/reviews/prontoqa_smoke_review.md) from the smoke run. The [proof targets](data/prontoqa/100k_v1/full/reason.jsonl) and [direct answers](data/prontoqa/100k_v1/full/direct.jsonl) use the same problem IDs in the same order.

| Split | Prompts | Pairs | True | False | Verified deductions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 100,000 | 50,000 | 50,000 | 50,000 | 220,000 |
| Development | 3,000 | 1,500 | 1,500 | 1,500 | 6,000 |
| In-range test | 6,000 | 3,000 | 3,000 | 3,000 | 12,000 |
| Depth test | 4,000 | 2,000 | 2,000 | 2,000 | 18,000 |
| **Total** | **113,000** | **56,500** | **56,500** | **56,500** | **256,000** |

The [release audit](data/prontoqa/100k_v1/full_audit.json) covers all four splits. The [audit script](scripts/audit_prontoqa.py) joined held-out prompts and keys by ID and replayed the proofs from the saved text. No normalized prompt or ID repeated, and no family crossed splits. The [training audit](data/prontoqa/100k_v1/full/audit.md) describes the external overlap checks. They exclude pretraining corpora.

An independent forward-chaining check recovered every answer at the stated depth. Removing each rule in turn made the answer underivable in all 256,000 cases where the proof cited that rule. Removing any of the 256,000 uncited rules preserved both the answer and the depth.

The six step-removal settings passed 600,000 training target checks. Removing zero, one or two steps left visible deductions in 100,000, 80,000 or 40,000 examples respectively. The other three settings left only the answer. The query-only, bag-of-words and rule-frequency shortcuts each scored 50,000/100,000 on individual prompts and 0/50,000 on complete pairs with ties resolved as True.

The trained Latent50 tokenizer was unavailable. Counting one position per UTF-8 byte of ordinary text and one per control marker gave upper bounds of 267 positions for direct training answers, 445 for explicit proofs and 455 with a full proof and eight latent positions. The largest bound across all splits was 980, within the 4,096-position context.

Two clean builds matched byte for byte. Every earlier example from the 100, 1,000 and 20,000 stages matched by ID in all three training files. The [manifest](data/prontoqa/100k_v1/full/manifest.json) records the source revision, seed, versions and file hashes.

| File | SHA-256 |
| --- | --- |
| `train.jsonl` | `9a88638ff5e12f0abaab69a6ddb8aeb54ab14a07d3122fcb566a105cd3f960d3` |
| `manifest.json` | `25df65eae0ce19f5c8d4d97aab9181f56819512e25609f1073afce7b98e7d896` |

Run these commands from the repository root. Omit `--history` when the three earlier releases are unavailable locally.

```bash
uv run scripts/generate_prontoqa.py --stage full
python3 -m scripts.audit_prontoqa data/prontoqa/100k_v1/full --history
```

## Expansion verification

The [20,000 training records](data/prontoqa/100k_v1/expansion/train.jsonl) cover 10,000 distinct families. All 44,000 deductions replayed correctly and every edit reversed the answer. The [audit](data/prontoqa/100k_v1/expansion/audit.md) lists edit positions, query signs and source draws. The [paired review](data/prontoqa/100k_v1/expansion_review.md) highlights the changed sentences.

| Hops | Prompts | True | False | Negated queries | Deductions |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,000 | 2,000 | 2,000 | 2,000 | 4,000 |
| 2 | 8,000 | 4,000 | 4,000 | 4,000 | 16,000 |
| 3 | 8,000 | 4,000 | 4,000 | 4,000 | 24,000 |

The rule-frequency shortcut, query-only majority and bag-of-words majority each scored 10,000/20,000 prompts and 0/10,000 complete pairs. Ties used True. All 810 distinct query strings and all 10,000 word-count groups had equal counts of both labels.

The six trace-removal settings passed 120,000 target checks. The [proof](data/prontoqa/100k_v1/expansion/reason.jsonl), [direct](data/prontoqa/100k_v1/expansion/direct.jsonl) and canonical files retained every pilot row byte for byte by ID. A separate clean build matched all [release files](data/prontoqa/100k_v1/expansion/manifest.json).

The Latent50 tokenizer was unavailable. Counting one position per UTF-8 byte of ordinary text and one per control marker gives upper bounds of 267 positions for direct answers, 442 for explicit proofs and 452 with eight latent positions and a full visible proof. All fit within 512 positions under the specified byte-level BPE.

```bash
uv run scripts/generate_prontoqa.py --stage expansion
python3 -m shared.posttrain.verifiers.prontoqa data/prontoqa/100k_v1/expansion
```

## Pilot verification

The [pilot](data/prontoqa/100k_v1/pilot/train.jsonl) contains 200 one-hop, 400 two-hop and 400 three-hop prompts. The [audit](data/prontoqa/100k_v1/pilot/audit.md) covers 500 distinct families and 2,200 verified deductions. All 500 edits flipped the answer. The earlier rule-frequency shortcut with a fixed True fallback scored 500/1,000 individual answers and 0/500 complete pairs.

All 100 smoke records and their proof and direct-answer exports matched byte for byte by problem ID. A second build matched every release file. The six removal settings passed 6,000 text-target checks. Removing zero, one or two steps left a visible proof in 1,000, 800 or 400 prompts respectively. Removing four, eight or all steps left only the answer. These checks cover the text data. Model-side cache isolation still needs a training test.

```bash
uv run scripts/generate_prontoqa.py --stage pilot
python3 -m shared.posttrain.verifiers.prontoqa data/prontoqa/100k_v1/pilot
```

## How many problems to generate

A hop is one rule application. The starting fact costs zero hops. Keep the pilot's 20/40/40 mix so 80% of training prompts require following at least two rules. Reserve four and five hops to test whether the model can follow a longer chain than it saw in training.

| Split | 1 hop | 2 hops | 3 hops | 4 hops | 5 hops | Pairs | Prompts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 10,000 | 20,000 | 20,000 | 0 | 0 | 50,000 | 100,000 |
| Development | 500 | 500 | 500 | 0 | 0 | 1,500 | 3,000 |
| In-range test | 1,000 | 1,000 | 1,000 | 0 | 0 | 3,000 | 6,000 |
| Depth test | 0 | 0 | 0 | 1,000 | 1,000 | 2,000 | 4,000 |
| **Total** | **11,500** | **21,500** | **21,500** | **1,000** | **1,000** | **56,500** | **113,000** |

The five hop columns count pairs. The training target is 50,000 true and 50,000 false answers, with **220,000 checked deductions** across the 100,000 proofs. Proof, direct and latent formats reuse those same problem IDs.

## What changes inside a pair

For this two-hop example both prompts ask whether Max is luminous. They share four sentences.

```text
Max is a wumpus. Wren is a rompus.
Every zumpus is luminous. Every tumpus is not luminous.
```

| | First prompt | Twin |
| --- | --- | --- |
| Rule for wumpus | Every wumpus is a zumpus. | Every wumpus is a tumpus. |
| Rule for rompus | Every rompus is a tumpus. | Every rompus is a zumpus. |
| Deduction 1 | Max is a zumpus. | Max is a tumpus. |
| Deduction 2 | Max is luminous. | Max is not luminous. |
| Answer | True | False |

Only the two rules above change in the prompt. The deductions and answer are targets. The swap preserves the word counts, sentence positions and terminal rules. A classifier that sees only the query or the bag of words must give both prompts the same label, scoring 50% on rows and 0% on complete pairs.

## Generation procedure

1. **Freeze the source.** Read the [pinned PrOntoQA generator](https://github.com/asaparov/prontoqa/blob/0a6412b6fddf46324a1cb96e066dd7b3d89b87d6/run_experiment.py#L327-L664) from `../Reference_Repositories/prontoqa`. Run it in an isolated worker with that directory as its working directory for `bad_patterns.txt`. Keep the checkout read-only. Reserve the bundled OOD archive, its demonstrations and model outputs for evaluation or exclusion checks.
2. **Expand the class vocabulary symmetrically.** Pass the 17 default fictional classes followed by the 21 additional names in `irrelevant_concept_names` as one 38-name pool. Both paths draw from the same pool. With 45 properties, the default one-hop capacity is only `C(17,2) × 45 = 6,120` families. The expanded pool allows `C(38,2) × 45 = 31,635` before exclusions, enough for the 11,500 requested.
3. **Draw a path.** Call `generate_question(h + 1, names, ...)` with the JSON settings. The upstream count includes the starting axiom. Skip null draws. Require an entity fact, exactly `h` Modus Ponens applications, `h` distinct classes and a final signed property. Check all `2h + 1` proof sentences against the logical forms and parse the string label explicitly. Keep only the proof's supporting facts and rules.
4. **Build a second path.** Choose another entity and `h` unused classes without replacement. Give it the same length and the opposite sign of the same property. Each class has exactly one outgoing rule. Randomize entity order and shuffle the two facts and `2h` rules together once. The same sentence slots apply to both members.
5. **Create the twin.** Choose one edit position `k` in `0..h-1`. At zero, exchange the entities' starting classes. Otherwise exchange the destinations of the two class rules at level `k`, counting the first rule as level one. Never swap terminal properties. Keep the query fixed. Solve both rendered prompts independently and require opposite answers. A false example must prove the negation of the query.
6. **Balance the cases.** For each split and depth, fill half the pairs with negated queries, using the upstream query sign. Within each sign, spread edits across positions with counts differing by at most one. Rotate remainders to balance the totals. For example, the 20,000 three-hop training pairs have 6,667, 6,667 and 6,666 edits by position. Shuffle row order independently of labels. Present one prompt at a time.

**Feasibility check.** With the expanded pool, 1,000 upstream calls per depth yielded 225, 161, 114, 92 and 41 usable source paths for hops 1–5, respectively, before pairing and deduplication. These were disposable checks with Python and NumPy seeded at `88500 + h`. For production, cap attempts per split and depth at 100 times its pair quota. Count rejection reasons and stop with a shortfall report if a quota cannot be filled.

## Keep evaluation separate

- Assign one pair per family. Define the family key as the unsigned property followed by the ordered graph levels, each containing the two sorted class names. Ignore path assignment, entity names, query sign and sentence order. All edits or rewordings inherit the source family ID.
- Reserve families before sampling. For hops 1–3, take the first 32 bits of the family hash modulo five. Bucket 0 goes to the in-range test, bucket 1 to development and the rest to training. All four- and five-hop families go to the depth test. Only the full build writes held-out examples, before it selects training prompts.
- Reject duplicate families and normalized prompts across the release. Normalize whitespace and case, sort the context sentences and retain the signed query. Exclude the earlier [exploratory draws](PRONTOQA_SFT_PLAN.md#local-feasibility-check), this plan's sample pair and feasibility draws, and matches to frozen evaluation sources. Log which external overlaps could be checked. Individual facts and rules can recur in different problems.
- Use `Every A is B` for training, `Each A is B` for development and `If someone is an A, then they are B` for both tests, with correct articles and negation. Keep the query format constant. Compare depths on the same test wording. Also render the same test families with training wording as a separate diagnostic to isolate sensitivity to phrasing. Count each family only once.
- Derive independent seeds from the release seed, split, depth and purpose using SHA-256. Seed Python and NumPy explicitly, fix `PYTHONHASHSEED=0`, and record software versions. In each split and depth, accept draws in deterministic order. Only the training split can contribute to tokenizer fitting or weight updates.

## Store proofs once and derive the training formats

Each stage has its own directory under `data/prontoqa/100k_v1/`. Use one canonical record per prompt with `problem_id`, `pair_id`, `family_id`, `split`, `task_family`, `template_id`, `hops`, `edit_position`, `question`, `answer`, `initial_fact`, `steps`, `verification_status` and generator provenance. Store each step's input fact, supporting rule ID (one-based sentence position), rule text and derived fact. Record the source seed and draw index so a rejected or accepted case can be reproduced.

| Output | Contents |
| --- | --- |
| `train.jsonl` | Verified records with proofs and answers, from 100 in smoke to 100,000 in full |
| `reason.jsonl` and `direct.jsonl` | Matched text prefixes and completion targets in the same row order |
| `review.md` | All 50 smoke pairs with sentence changes highlighted |
| `subsets/*.json` | Nested smoke, pilot and expansion IDs, keeping both members together |
| `{dev,test_in_range,test_depth}/prompts.jsonl` | Opaque problem ID and question only |
| `{dev,test_in_range,test_depth}/keys.jsonl` | Gold proofs, answers and grouping metadata for the scorer |
| `manifest.json` and `audit.md` | Source revision, config, seeds, versions, hashes, counts, rejection reasons, overlap results and length distributions |

The renderer exposes only the question and mode markers before generation. Keep IDs, hop counts, edits, logical forms and labels out of the prompt. Use the [Latent50 tokenizer layout](docs/model_concepts/latent50_config.json) when exporting token IDs. The text release can be built before the tokenizer exists.

- **Explicit proof** — Group the starting fact, first rule and first conclusion into step one. Each subsequent step contains one rule and its conclusion. Render the steps inside `<think>…</think>`, followed by `<answer>True</answer>` or `<answer>False</answer>` and EOS.
- **Direct** — Use the identical problem with only the answer region and EOS as targets. For the mixed warm start, assign 80% of pairs at each depth to proof mode and 20% to direct mode. Preserve all proofs for later replay and matched controls.
- **Latent** — Generate eight continuous positions from the question alone. Remove the first `min(m, h)` whole steps from the target. Omit the think delimiters when no steps remain. Replay examples always use full explicit proofs. For this dataset, `m=4`, `m=8` and `all` give identical answer-only targets. Keep the longer chains held out and report those stages as repeated answer-only training.

## Build and acceptance checks

1. **100 prompts.** Implement `scripts/generate_prontoqa.py` and an independent parser and rule checker in `shared/posttrain/verifiers/prontoqa.py`. Start with 10/20/20 training pairs by hop. Add disposable four- and five-hop fixtures. Inspect every edit position, both query signs and all templates. Test wrong entities, broken chains, skipped steps, contradictions, swapped labels and truncated proofs.
2. **1,000 prompts.** Check the rendered text against the verifier. Require a unique chain of the claimed depth, exact support for every conclusion and correct final polarity. Check that only the intended two sentence slots changed and that both members have identical query and word counts. Verify suffix removal and absence of gold text in latent inputs.
3. **20,000 prompts.** Audit depth, edit, label and query-sign distributions. Run the stock rule-frequency shortcut, query-only and bag-of-words baselines. Each must score 50% per prompt and 0% per pair with deterministic tie handling. Investigate any deviation before scaling. Check rendered lengths with the target tokenizer when available and reject whole overlength pairs before export.
4. **100,000 prompts.** Require exact quotas, 100% verified proofs, 100% label flips, zero duplicate or split violations and identical file hashes from two clean builds. Keep elapsed times outside reproducible files. Publish the audit and freeze the IDs. For evaluation, report the fraction of pairs with **both answers correct**, individual accuracy and proof validity separately by depth and edit position.

Reserve all evaluation families before selecting training subsets. Build the training set in increments, filling only the difference between consecutive quotas at each hop, query sign and edit position. Freeze IDs at each milestone so every larger subset contains all smaller ones. Use development results for decisions and keep the two scored tests sealed until the comparison is fixed.
