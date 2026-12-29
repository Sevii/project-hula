# Which pretraining subsets to try in Hula

Start with **DCLM-Edu at integer score 3+** for English and **FineMath-4+** for worked math. For code, the largest immediate opportunity is more distinct Lua. Reserve English PDFs for a separate experiment.

The [training inventory](../docs/guides/trainingdata.md) lists about 2B English prose tokens and 50–55B math, science and mathematical code tokens. The existing streams can cover a tiny run. For larger models, expanding English and general software has higher priority than collecting more math by volume.

## Source decisions

| Source | What to select | Where it belongs |
| --- | --- | --- |
| [DCLM-Edu](https://huggingface.co/datasets/HuggingFaceTB/dclm-edu) | `default`, `train`, `data/*.parquet`. Keep rows with `language == "en"` and `edu_int_score >= 3`. | Mix with FineWeb-Edu in `prose`. Check both sources for duplicates. Skip score 2 initially. |
| [FineMath](https://huggingface.co/datasets/HuggingFaceTB/finemath) | `finemath-4plus`, `train`. Prefer self-contained explanations with intact equations. | Replace some OpenWebMath in `science`. Keep as plain text. Forum answers need independent verification before using them as supervised solutions. |
| [FinePDFs-Edu](https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu) | `eng_Latn`, `train`, `data/eng_Latn/train/*.parquet`. Start with complete English lessons, textbooks and tutorials. | Optional small `prose` experiment. Remove repeated headers and footers, broken OCR, table dumps and worksheets that depend on missing diagrams. |
| [The Stack v2 train-smol-ids](https://huggingface.co/datasets/bigcode/the-stack-v2-train-smol-ids) | Defer ingestion. The gated `train` split groups file IDs by repository. Getting source content in bulk requires a separate Software Heritage/Inria agreement. | Prioritize Lua for `lua_oss`. For broader `code`, prioritize Python, C/C++, Rust, Go and TypeScript/JavaScript with examples and tests. Keep docs separate. |

### What “3+” buys

The [DCLM-Edu authors](https://huggingface.co/datasets/HuggingFaceTB/dclm-edu#description) recommend the integer field for small models. Every sampled file contained scores 2 through 5. A page with `edu_score = 2.59375` had `edu_int_score = 3`. Filtering the float would discard it.

| DCLM predicate | Documents kept out of 3,362,979 | Share |
| --- | ---: | ---: |
| `edu_int_score >= 3` | 1,062,126 | 31.58% |
| `edu_score >= 3.0` | 520,292 | 15.47% |
| `edu_int_score >= 4` | 176,558 | 5.25% |

These are document counts before cleaning. [Hula’s existing prose fetcher](../scripts/fetch_prose.py) reads only `text`, so changing its repository and path would discard the fields needed to filter.

**FineMath** uses a separate classifier. The authors report stronger GSM8K and MATH results for `finemath-4plus` than for `finemath-3plus` or `infiwebmath-4plus`. The 9.6B-token 4+ set is already inside the 34B-token 3+ set. For extra breadth, try `infiwebmath-4plus` next. If expanding to 3+, select the incremental score-3 rows and deduplicate across sources. Budget with Hula’s tokenizer. In the 4+ sample, Hula counted 1.34 times the published `token_count` in aggregate.

**FinePDFs-Edu** already keeps the top tenth per language. Its [scoring procedure](https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu#educational-scoring) can reward just one end of a long document. For a selective pilot, require `full_doc_lid == "eng_Latn"`, `is_truncated == false`, and a nonempty `fw_edu_scores` with `max(fw_edu_scores) >= 3.0`. This kept 563 of 3,000 sampled rows. Also check that [a majority of pages are English](https://huggingface.co/datasets/HuggingFaceFW/finepdfs#code-switching) and inspect extracted sections. The 563 count precedes those additional checks.

**Lua** has the tightest supply. The [Trapdoor24 schedule](../models/trapdoor24/config.py) assigns 6.25% to `lua_oss` in both phases. A 1B-token run therefore draws 62.5M tokens from a documented 14.65M training pool, about 4.3 passes. Adding **roughly 48M distinct training tokens** after filtering and holdout would bring that near one pass. The [existing Lua builder](../data_build/build_lua_corpus.py) can expand verified repositories independently of Stack access. If using Stack, verify each license against [Hula’s allowlist](../TRAINING_DATA_PLAN.md), preserve attribution and provenance, reject unlicensed, generated and vendored files, and cap each repository. Keep Lua dialects separate from Lua 5.4 and keep source code out of the verified execution pairs.

## What fits a 2,048-token window

Measured with [Hula’s 8,192-token vocabulary](../data/lua_sft/tokenizer.json), special-token insertion disabled, plus one EOS per document as in [hula-pack](../crates/hula-pack/src/main.rs). These are lengths of unedited documents. Stream packing can span windows. For long PDFs, split at coherent section boundaries and cap tokens per parent document.

| Sample | Documents | Median tokens | At most 2,048 tokens |
| --- | ---: | ---: | ---: |
| DCLM-Edu integer 3+ | 511 of 1,600 | 997 | 82.0% |
| FineMath-4+ | 3,000 | 1,075 | 77.5% |
| FineMath-3+ | 3,000 | 1,035 | 77.8% |
| InfiWebMath-4+ | 3,000 | 1,031 | 77.0% |
| InfiWebMath-3+ | 1,000 | 1,028.5 | 77.5% |
| FinePDFs-Edu English before filters | 3,000 | 1,590 | 58.3% |
| FinePDFs-Edu after the three metadata checks | 563 | 1,409 | 65.0% |

These spot checks measure selection yield and length. They do not establish model gains. No gated code was sampled.

## First comparison

Run three matched 100M-token pilots with the same seed, schedule, tokenizer and frozen validation sets. Use these proposed shares **within each domain**, measured by Hula tokens. Keep the existing domain weights, paired tasks and total budget fixed.

| Run | Change from baseline | Approximate new tokens |
| --- | --- | ---: |
| A | Current Trapdoor24 mix | 0 |
| B | Replace 30% of prose with DCLM-Edu 3+ | 10.4M |
| C | Replace 20% of science with FineMath-4+, taking the share from OpenWebMath | 2.2M |

The [loader](../shared/data.py) rounds sequence counts and keeps twins together. With all eight domains present, the default 16/32/32-sequence phases allocate 6/11/10 sequences to prose and 2/3/4 to science. Blend sources inside each stream so a small new source cannot round to zero. For a later PDF test, replace 5% of prose independently.

Compare fixed prose and science validation losses, [Quick retention](../docs/guides/evaluation.md) and [math/Lua development tasks](../docs/guides/math_lua.md). Repeat a promising comparison with a second seed before scaling. Keep the confirmation split sealed. Screen all new text against existing training data, validation, frozen evaluations and the native code holdout. Split by parent document or repository before chunking. Preserve source metadata in [raw JSONL](../docs/guides/text_training_data_format.md) and build separate experimental shards.

### Sampling record

All file indices and row groups are zero-based. Counts are from bounded reads of public Parquet files, with no extrapolation to the full corpora.

- [DCLM revision](https://huggingface.co/datasets/HuggingFaceTB/dclm-edu/tree/dbad8ad71224482740cd9c9d353591adbf62fe04/data) — both score columns from all rows in `000_00000`, `044_00002`, `088_00004`, `132_00006`, `176_00008`. Lengths use the first 320 rows of each.
- [FineMath revision](https://huggingface.co/datasets/HuggingFaceTB/finemath/tree/e92b25a616738fe95dc186b64dfb19f9c8525594) — first 1,000 rows per file. FineMath 4+ files 0/32/63, 3+ files 0/64/127, InfiWebMath 4+ files 0/16/31 and 3+ file 32.
- [FinePDFs revision](https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu/tree/9cfabe2127faca99b3d5c4dc6d1fcb397399ebde/data/eng_Latn/train) — 1,000 rows per file from English files 0/50/99, row groups 118/0/111 respectively.
