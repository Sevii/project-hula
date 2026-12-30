# Gemma 4 E2B base into Kestrel-25M

**Completed on one Modal H100** · [Results](../docs/results/kestrel25_gemma_base_width.md) · [CPU check](https://modal.com/apps/nicksledgian/main/ap-r8Ypys7BCAuvaMO6ip4HVl) · [Training batch](https://modal.com/apps/nicksledgian/main/ap-4GAZHFyU7dRLTezSMEincM)

Does a partial embedding graft outperform full replacement when the donor is a pretrained base model? Use [google/gemma-4-E2B](https://huggingface.co/google/gemma-4-E2B), identified as a pretrained base checkpoint in [Google's continued-pretraining guide](https://gemma.ai/tuning/continued-pretraining/). Leave the instruction-tuned variant out of this screen.

| Run | Columns overwritten on matched rows | New training | Role |
|---|---:|---:|---|
| Scratch | 0 | None | Reuse [seed 1729](../docs/audits/kestrel25_h100_graft_starter_v1.json), 1.13460 BPB |
| Gemma 128 | 128 of 512 | 100M | Partial projection, 384 seeded columns remain |
| Gemma 512 | 512 of 512 | 100M | Full replacement on the same rows |

The [Qwen results](../docs/results/kestrel25_qwen_width.md) make these the most informative widths. At 512, prose and code BPB fell 0.88% versus 128, but PrOntoQA BPB rose 13.57% and overall BPB rose 1.77%. At 256, neither overall BPB nor weighted loss improved on 128. Skip the midpoint and test whether the same tradeoff appears with Gemma.

## Compatibility checked on CPU

The [tokenizer audit](../docs/audits/kestrel25_gemma_base_overlap_v1.json) used the [pinned Gemma revision](https://huggingface.co/google/gemma-4-E2B/tree/433813a669639fd7eaa83155828e9000ed357d53). Of the 6,850 Qwen experiment rows, 6,702 (97.84%) decode to identical bytes and encode as one ordinary Gemma token. A further 133 require byte fallback and 15 have no single matching row.

Both arms use those 6,702 direct matches. The [projection script](../scripts/stage_kestrel_gemma.py) decodes Hula's byte-level alphabet, maps Gemma's leading-space marker to a space and verifies round trips. Both token ID hashes matched the audit. The archived order and split left 5,365 fit rows and 1,337 projection-check rows. Every vector was finite and the smallest norm was 0.99956. The remaining 1,490 Kestrel rows kept their seeded values.

The checkpoint header identifies the text input table as `model.language_model.embed_tokens.weight` with 262,144 rows and 1,536 columns of BF16 values. The 768 MiB byte-range read returned bytes 616992024 through 1422298391 inclusive. The script pins the revision, header digest and tensor digest. We excluded the separate per-layer embeddings and multimodal towers.

## Paired test

1. Fit PCA once on the normalized fit rows. Use the leading 128 or 512 components and match RMS to the corresponding seeded Kestrel columns at each width. Compute the fit RMS ratio in FP64 and round once to FP32. Save both patches and verify all untouched weights.
2. Reuse the [Qwen width protocol](kestrel25_graft_width.md) with seed 1729, the same 1,984 updates, fresh optimizers, identical data and depth traces, and fixed 12-cycle scoring. Run sequentially on one H100. Allow roughly 25–35 minutes including setup and Lua scoring.
3. Compare raw final BPB and weighted validation loss. Report paired 95% document intervals, each domain, prose and code combined, and 600 paired Lua examples. Favor 512 only if it beats both 128 and scratch on both primary measures, the paired BPB interval versus 128 favors 512, no domain regresses over 1% and no Lua interval is wholly negative against either control. Otherwise keep 128 only if it clears the equivalent checks versus scratch. Report inconclusive differences as such.

The two runs compare widths **within Gemma**. Existing Qwen scores provide context because their token mask differs by 148 rows. A causal donor comparison would require a matched-mask Qwen arm. A post-training comparison would require base and IT variants of the same Gemma model at fixed width. Neither follow-up is scheduled.

## Inspect the batch

The [launcher](../scripts/modal_kestrel_width.py) uses the dedicated Gemma volume, a read-only copy of the starter runs and read-only training shards. The worker re-scores the original scratch checkpoint, then trains only G128 and G512. The 40-minute timeout covers preparation, training and evaluation.

```sh
.venv/bin/modal app logs ap-4GAZHFyU7dRLTezSMEincM --tail 12 --timestamps
.venv/bin/modal volume get hula-kestrel25-gemma-base 30e70f3988ce4f7a82cf00cbc8869e14/status.json -
```

## Reproduce from the repository root

Reuse the cached files if present. For a fresh cache, fetch only the tokenizer, header and input embedding table from the pinned base checkpoint.

```sh
cache=outputs/spectral_graft/gemma_e2b_433813a
url=https://huggingface.co/google/gemma-4-E2B/resolve/433813a669639fd7eaa83155828e9000ed357d53
mkdir -p "$cache"
curl -fL "$url/tokenizer.json" -o "$cache/tokenizer.json"
curl -fL -r 0-1048575 --max-filesize 1048576 "$url/model.safetensors" -o "$cache/header.part"
curl -fL -r 616992024-1422298391 --max-filesize 805306368 "$url/model.safetensors" -o "$cache/embed.bf16"
```

Use the archived starter bundle and Lua inputs required by the [staging script](../scripts/stage_kestrel_bc.py). The last command launches another **billable** pair. The CPU check must match the prepared stage before GPU launch.

```sh
bin="$PWD/.venv/bin"
stage=$("$bin/python" -B -m scripts.stage_kestrel_gemma "$cache")
cd "$stage"
"$bin/modal" run scripts/modal_kestrel_width.py --check-only
"$bin/modal" run --detach scripts/modal_kestrel_width.py
```
