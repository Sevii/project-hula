# A 20,000-conversation assistant expansion for Shrew16

The [candidate bundle](../../data/smol_sft_v1/manifest.json) adds 20,000 training conversations to the existing 1,000 assistant and 1,000 Lua examples. The [v9 sweep](../results/shrew16_sft_v9_results.md) reached at most one verified pass on 120 development items. This experiment changes the number of examples, the distribution of tasks and the number of updates. Its effect on held-out performance is unknown.

## What was already available

| Local source | Count after checking overlap | Use |
| --- | ---: | --- |
| [Reviewed v9](../../data/sft_reviewed_v9) | 2,000 IDs | The original candidates and reviews v2 through v9 share the same IDs. Count them once. |
| [PrOntoQA train](../../data/prontoqa/100k_v1/full/train.jsonl) | 100,000 distinct questions in 50,000 pairs | Each pair contains one true and one false example. Direct and worked targets share the same questions. Use for a separate logic or verifier experiment. |
| [Reasoning Gym CodeIO](../../../llms/reasoning-gym/reasoning_gym/data) | 3,241 distinct task descriptions across the two archives | Code generators. Keep Reasoning Gym separate because it also feeds Hula evaluation. |
| [Slop Forensics](../../../Reference_Repositories/slop-forensics/results_by_domain) | 34,509 completions for 3,993 distinct prompt strings | Writing samples with multiple responses and no chosen/rejected labels. Excluded. |

The local Hugging Face cache had no dataset snapshots. The inventory covers the Mac. SSH to `popos` returned `No route to host`.

## New data and checks

Downloaded only the four training shards of [HuggingFaceTB/smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk/tree/f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc/data) to [the local cache](../../../llms/smol-smoltalk/f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc). They contain 460,341 conversations and occupy 922,475,727 bytes. The [dataset card](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) credits the SmolLM2 team and lists Apache-2.0. The shard hashes and revision are pinned in the [builder](../../data_build/build_smol_sft.py).

| Training category | Rows | Final reply tokens including EOS |
| --- | ---: | ---: |
| General instructions, including math and programming | 7,000 | 843,569 |
| Editing and rewriting | 5,000 | 413,839 |
| Summarization | 4,000 | 217,409 |
| Constraints | 2,000 | 213,276 |
| Two-turn conversations | 2,000 | 224,921 |
| **New candidates** | **20,000** | **1,913,014** |
| **With v9** | **22,000** | **2,082,082** |

These labels describe the sampling rules. They are approximate. The training data is synthetic, and the replies have undergone automated screening only. Keep this release separate from reviewed data. In particular, summary and rewrite tasks frequently involve email. This is an assistant-heavy mix. A single pass gives Lua 4.7% of the supervised tokens, down from 58.4% on v9. Track Lua performance and code loss separately.

- Each [training row](../../data/smol_sft_v1/candidates.jsonl) contains only an ID and messages. The [records](../../data/smol_sft_v1/records.jsonl) include the original source, shard and zero-based row. Each source conversation contributes at most one example. Multi-turn examples preserve the first exchange as context. Only the last reply and EOS receive loss.
- The builder preserves complete turns, moves summary and rewrite instructions into the user message and drops redundant editor personas. It rejects overlength examples instead of cutting replies. New rows fit 512 tokens total, including up to 160 supervised tokens. The longest v9 row takes 721 tokens.
- The screen checks tokenizer round trips, role order, secrets, control markers, repeated openings, simple arithmetic, formatting and some unsupported years and times. Normalized first requests and final replies are unique across the new examples and checked against v9.
- The builder excludes exact normalized requests and shared 12-word sequences from visible instruction prompts and local Gym, bAbI and harness prompt material. It never reads the private instruction answer files. Paraphrase and pretraining overlap remain possible. There is no independent verification of every answer.
- All 20,000 rows were matched to the pinned Parquet sources. The trainer loaded all 22,000 rows and a one-step CPU check used a temporary randomly initialized Shrew16. No trained checkpoint was changed.

## Use with the existing trainer

The bundle is Git-ignored. Only the three files in `data/smol_sft_v1/` are required in addition to the updated trainer and the v9 inputs. Run from the Hula root on a machine with the frozen parent. Omitting `--extra-bundle` selects the 2,000 reviewed v9 examples. The [v2 trainer](../guides/posttrain_v2.md) adds visible format instructions to Lua fixes and edits in either mix.

```sh
uv run python -m shared.posttrain sft \
  --ckpt runs/shrew16/shrew16_1B/ckpt_final.pt \
  --tokenizer data/lua_sft/tokenizer.json \
  --data-root data/sft_reviewed_v9 \
  --extra-bundle smol data/smol_sft_v1 \
  --run-dir runs/shrew16/shrew16_sft_v9_smol20k_ep1 \
  --batch-size 16 --microbatch-size 4 --epochs 1 --peak-lr 1e-5 \
  --save-every 250 --dry-run
```

The dry run should report 1,375 updates, 5,103,824 rendered tokens and 2,082,082 supervised tokens. For the first training comparison, remove `--dry-run`, compare against the frozen parent on Quick and the 120 development prompts, and leave the blind test sealed. Report drift as well as verified task passes. A lower training loss alone did not predict success in the v9 sweep.

## Rebuild

With the cache present, the builder runs offline. It needs the local tokenizer, reviewed v9 bundles, frozen instruction prompt files and evaluation sources. Choose a fresh output directory.

```sh
uv run python -m data_build.build_smol_sft --out data/smol_sft_rebuilt
```

If the raw cache is missing, fetch only the pinned training files before building. The builder verifies all four SHA-256 hashes before processing the first row.

```sh
rev=f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc
cache="../llms/smol-smoltalk/$rev"
mkdir -p "$cache"
for i in 0 1 2 3; do
  file="train-0000$i-of-00004.parquet"
  curl -fL --retry 3 -o "$cache/$file" \
    "https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk/resolve/$rev/data/$file"
done
```
