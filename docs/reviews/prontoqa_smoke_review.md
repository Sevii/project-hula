# PrOntoQA review of the first 100 prompts

**All 50 pairs passed.** I read the [paired examples](../../data/prontoqa/100k_v1/smoke/review.md) and checked the changed sentences, entity names, proof order and final polarity. The [verifier](../../shared/posttrain/verifiers/prontoqa.py) independently reconstructed both paths from the English in each prompt and replayed 220 deductions. All 100 proof targets and 100 direct targets match the same 100 problems.

| Hops | Prompts | Deductions | Pairs changing facts | Pairs changing rule 1 | Pairs changing rule 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 20 | 20 | 10 | 0 | 0 |
| 2 | 40 | 80 | 10 | 10 | 0 |
| 3 | 40 | 120 | 7 | 7 | 6 |
| **Total** | **100** | **220** | **27** | **17** | **6** |

## Findings

- **Every edit reversed the answer.** Each pair has one true and one false answer. Half of the queries at each depth are negated. In pair 43, rows 8 and 27 both start with Max as a yerpus and derive that Max is a quimpus. Changing the next rule sends Max to a rorpus or a kerpus. That changes whether the same claim about Max being “not dull” is true. The proof follows the changed rule in both cases.
- **The earlier shortcut failed.** The [stock rule-frequency heuristic](../../PRONTOQA_SFT_PLAN.md#why-use-pairs) found no unique candidate in any prompt. Its fixed True fallback got 50/100 answers and 0/50 complete pairs. A deterministic query-only or word-count classifier must also give the same prediction to both members. This checks specific shortcuts. Other shortcuts may remain.
- **No full prompt or family repeats.** Pairs 17 and 25 both ask whether Sam is mean. The facts and rules differ, and each pair includes both answers. Keep both pairs. All 38 class names and nine entities appear, with 29 distinct terminal properties.
- **Length reveals depth.** One-hop prompts have 23–24 words, two-hop prompts 33–34 and three-hop prompts 43–44. Length alone cannot select the correct label within a pair. Before interpreting longer-chain results, also test short problems padded with disconnected rules to the same length.

This is a text and data quality check. It gives no model accuracy result. The overlap audit covers exact normalized prompts from available evaluation sources and reconstructed exploratory families. It does not establish that every pretraining document is disjoint.

## Reproduce the review

From the Hula root, use the read-only PrOntoQA checkout at `../Reference_Repositories/prontoqa` or pass `--source` to the generator. The script pins its own Python dependencies. The verifier uses only the standard library.

```bash
uv run scripts/generate_prontoqa.py --stage smoke
python3 -m shared.posttrain.verifiers.prontoqa data/prontoqa/100k_v1/smoke
uv run --no-sync python -m pytest tests/test_prontoqa.py
```

Generated files are local under the Git-ignored `data/` directory. The [canonical records](../../data/prontoqa/100k_v1/smoke/train.jsonl) hold the steps and audit metadata. Feed only the `prefix` and `target` fields from the [proof](../../data/prontoqa/100k_v1/smoke/reason.jsonl) or [direct](../../data/prontoqa/100k_v1/smoke/direct.jsonl) view to the corresponding training pipeline. The targets already include EOS. The [manifest](../../data/prontoqa/100k_v1/smoke/manifest.json) records source versions, hashes and rejection counts.

Two clean builds produced identical files. The canonical training file has SHA-256 `1edaf494f06ddcc11721bc90c738792b129e030367b2b61853897fa74dd37e5a`. The generator accepts an identical rebuild and refuses to overwrite differing files. Use a fresh `--out` path for changes. See the [generation plan](../../PRONTOQA_100K_DATA_PLAN.md) for later stages.
