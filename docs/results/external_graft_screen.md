# External embedding grafts into four Hula models

## Decision

**Keep all four checkpoints unchanged. Test external embeddings at initialization next.** All 12 donor–recipient pairs outperformed their matched shuffles at both edit sizes. None beat its untouched recipient on the 80-prefix mixed sample. Qwen had the smallest average penalty. Nemotron and Inkling were strongest at identifying held-out Hula tokens.

These are results for frozen, already trained recipients. The experiment tests whether external input embeddings predict the directions of Hula embeddings and whether moving toward those predictions improves next-token loss immediately. We did not run the donors' internal layers, fine-tune a recipient or measure reasoning accuracy.

[Primary results](../audits/external_graft_screen_v1.json) · [Smaller rotation](../audits/external_graft_screen_small_v1.json) · [Runner](../../scripts/probe_external_grafts.py) · [Tests](../../tests/test_external_grafts.py)

## What transferred

Each prediction has to identify its actual Hula row among 1,370 held-out candidates by cosine similarity after centering. This is token retrieval. For example, a model can recover the right piece for a keyword without learning how to use it in a program. The table averages four recipients with equal weight.

| Input source | Hula vocabulary matches out of 8,184 | Same numeric ID | Lua ends matched | Identical Lua spans | Mean cosine | Top-1 retrieval |
|---|---:|---:|---:|---:|---:|---:|
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | 7,811 | 7 | 94.48% | 89.23% | 0.412 | 70.9% |
| [Nemotron 3 Nano 4B BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16) | 7,614 | 0 | 92.47% | 85.41% | 0.431 | 83.4% |
| [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | 7,044 | 2 | 95.21% | 90.30% | 0.423 | 83.5% |
| Spelling alone | — | — | — | — | 0.253 | 29.7% |

Nemotron had the highest mean cosine on every recipient. Inkling and Nemotron were effectively tied for retrieval. The shuffled donor predictions recovered at most one correct row per 1,370. The donor tables carry more information about Hula's vocabulary than our simple spelling features capture. This test cannot separate meaning from frequency, tokenization and other learned correlations.

The Lua percentages use 90,922 Hula positions across 1,200 prompt texts from the [frozen evaluation roster](../audits/mantis50_1b_design_comparison_v1.json). A matching end is a shared UTF-8 byte offset, including final positions. An identical span also has the same piece. All tokenizers round-tripped every prompt without templates or extra tokens. The prompts supplied no training data for this experiment.

## Did the edits improve prediction?

The table reports change in mean next-token loss in **nats per token** relative to the untouched checkpoint. Positive values mean the graft made prediction worse. Each cell gives the **0.10 radian edit / 0.02 radian edit**. We added the smaller angle after seeing the initial results, using the same prefixes and fits.

| Recipient | Original loss | Qwen | Nemotron | Inkling |
|---|---:|---:|---:|---:|
| Raptor | 2.95834 | +0.04952 / +0.00178 | +0.04949 / +0.00173 | +0.05580 / +0.00241 |
| Prime | 2.99158 | +0.04841 / +0.00226 | +0.04940 / +0.00250 | +0.05334 / +0.00243 |
| Hive | 2.96624 | +0.04760 / +0.00180 | +0.04746 / +0.00225 | +0.05363 / +0.00265 |
| Kestrel-50M | 2.98493 | +0.04558 / +0.00202 | +0.04753 / +0.00229 | +0.05291 / +0.00237 |

At 0.10 radians all 12 paired 95% intervals were above zero. At 0.02 radians the intervals included zero for all three Raptor grafts and Qwen into Hive. The other eight were above zero. Across the 12 pairs, perplexity increased by 4.66–5.74% at the larger angle and 0.17–0.27% at the smaller angle. The edited models consistently beat their own shuffled and spelling-only controls on the combined sample. The difference between Qwen and Nemotron was small relative to uncertainty in the effect of the edit.

### A check on the Python and Java results

At the smaller angle all 12 edits lowered loss on Python and Java separately. They raised loss for prose, Ruby and TypeScript. Spelling alone also helped in seven of eight Python and Java comparisons. We treated this as an exploratory result and used the next 14 distinct prefixes in each of Python and Java, excluding all 80 original prefixes, to check it with no further changes.

On [the 28 additional prefixes](../audits/external_graft_screen_code_v1.json), six pairs improved and six worsened overall. Only one of 12 improved on Python and nine improved on Java. All 12 paired 95% intervals for the combined change included zero. Qwen into Hive had the lowest point estimate at −0.00075 nats per token, with an interval from −0.00451 to +0.00317. There is no reliable code gain to act on here. These are short prefixes from the same source manifest and can share boilerplate.

## How we tested

1. **Freeze inputs.** Use raw 1,000,013,824-position checkpoints for Mantis Raptor, Prime, Hive and Kestrel-50M. Each uses a tied 8,192 × 512 table. Score each against itself. Their training histories can differ. Checkpoint paths, hashes, donor revisions and tensor names are in the audit JSON.
2. **Match bytes.** Use the ordinary vocabulary of each byte-level BPE tokenizer, excluding added tokens. The intersection contains 6,863 pieces. Thirteen Nemotron rows had norms below 1e−9, so all arms exclude those pieces. Sort the remaining 6,850 pieces by SHA-256 of `1729|piece`. Fit on the first 5,480 and hold back the other 1,370. No matching by numeric ID.
3. **Predict held-out directions.** Normalize rows to unit length. Use Hula's [spectral initialization code](../../shared/spectral_graft/initialization.py) for fit-only centering, scaling and 128-component PCA separately per donor. Fit ridge regression from these coordinates to centered unit Hula rows on the fit set, with penalty 0.01 times the mean Gram diagonal. For the spelling control, apply the same pipeline to hashed counts of one-, two- and three-symbol sequences in each byte-level piece, with boundary markers and 2,048 buckets.
4. **Edit and restore.** Add the fitted Hula mean back to the prediction and rotate only the held-out rows toward it. Keep each original norm and apply the same angle to both arms. The sham permutes held-out predictions with no fixed points within byte-length groups, pooling lengths of eight or more. One permutation is shared across donors and recipients. Both input and output change because the table is tied. Verify exact table restoration and never save modified checkpoints.
5. **Score actual next tokens.** Use the first 65 tokens of 16 distinct prefixes per group from the local Quick/Mid manifest `data/eval/quick_mid_2048_v1.json`, sorted by item ID, skipping duplicates and special tokens. The groups are prose, Python, Java, TypeScript and Ruby. Use 64 causal predictions per prefix, nine cycles and CPU FP32. The 5,120 targets include 863 occurrences of 259 edited token types. Loss includes all positions because edits can also change the input context.
6. **Quantify uncertainty.** Resample paired whole prefixes within group 5,000 times for percentile intervals. These intervals describe prefix variation for one split, one shuffle and fixed checkpoints. They exclude seed variation, and there is no correction for multiple comparisons. The four models share the same prompts and vocabulary, so their scores are correlated.

## Recommended next test

Use the [Kestrel-25M pretraining pilot](spectral_graft_results.md#experiment-2--kestrel-25m-spectral-initialization) to test whether a fresh recipient can learn faster from these embeddings. The existing Raptor initialization had a promising single-seed result, but combined embeddings with front-end changes. Keep those components separate here.

- Run scratch, Raptor embeddings only, and the original Raptor embeddings plus front end. Add Qwen, Nemotron and Inkling separately, each with a matching shuffled arm. That makes nine arms. For the external arms, seed the same 6,850 rows in a fixed 128-dimensional subspace after PCA and RMS matching. Leave the same random initialization everywhere else. A fresh target lacks the trained Hula coordinates used in this screen, so omit the regression onto an already trained recipient.
- Match data order, optimizer, schedule and evaluation depth. Use raw bits per byte at 100M positions as the primary metric and the 66–80M curve as a secondary check. Require an improvement over both scratch and the donor's shuffle before repeating on two new seeds. Compare against the Raptor controls before choosing a donor for a larger run.
- Budget about 2.7 GPU-hours for one nine-arm screen on `popos`, plus preparation and evaluation. This extrapolates the previous four pilots' 72 minutes and 6.63 GiB peak allocation per pilot. Only the input tables are needed for the external arms. No jobs were submitted.

For a later hidden-state graft, start with Qwen and Nemotron one at a time. Fit on training text at shared causal byte ends and hold out entire documents. Compare the front-end graft against that donor's embeddings alone. [Qwen](https://huggingface.co/Qwen/Qwen3.5-4B) mixes Gated DeltaNet and attention. [Nemotron](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16) mixes Mamba-2, MLP and attention layers. Their internal weights have different roles and dimensions from Hula's. [Inkling](https://huggingface.co/thinkingmachines/Inkling-2-Mini) is especially interesting for loop transfer because it runs its middle 12 layers three times. Its full published weights occupy about 19.5 GB, beyond the 16 GB card on `popos`. Budget offload or a larger GPU for that stage.

## Reproduce

From the Hula root with the pinned local checkpoints and data available, use the following commands. The [fetcher](../../scripts/fetch_graft_embeddings.py) reads public input tensors by byte range and never executes donor code. Source widths are 2,560 for Qwen, 3,136 for Nemotron and 2,304 for Inkling. The three BF16 tables total 3.02 GB in decimal units. The evaluation reads them offline and checks SHA-256 hashes.

```sh
cache=$(mktemp -d)
.venv/bin/python -m scripts.fetch_graft_embeddings "$cache"
.venv/bin/python -m scripts.probe_external_grafts "$cache" "$cache/primary.json"
.venv/bin/python -m scripts.probe_external_grafts "$cache" "$cache/small.json" --angle 0.02
.venv/bin/python -m scripts.probe_external_grafts "$cache" "$cache/code.json" --angle 0.02 --reserve-code
.venv/bin/python -m pytest tests/test_external_grafts.py tests/test_kestrel_graft.py tests/test_raptor_compression.py
```
