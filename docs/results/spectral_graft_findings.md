# How much pretraining can a spectral graft save?

*Hula research note · 29 December 2026 · Kestrel-25M · screening seed 1729*

**Graft width on Kestrel-25M.** At 100M positions, 128 columns gave the lowest overall BPB. Replacing all 512 columns improved prose and code BPB by 0.88% relative to 128 but raised PrOntoQA BPB by 13.57%. The [width comparison](kestrel25_qwen_width.md) motivates a [two-run Gemma base test](../../plans/kestrel25_gemma_base_width.md).

**Follow-up on Kestrel-50M.** At equal 300M budgets, Qwen lowered BPB by 4.51% on the original documents and 4.12% on reserved documents. Lua execution fell from 82 to 71 of 600 pairs. The [paired 50M results](kestrel50_qwen_300m.md) cover one seed and leave the amount of training we can skip open.

**Our best result so far is a 9.96% reduction in training positions.** Kestrel initialized from Qwen3.5-4B and trained for 90M positions beat a 100M model trained from scratch. At 80M it fell short. The next decision is whether this result repeats on two fresh seeds.

## What made the 90M result convincing enough to repeat?

We matched 6,850 vocabulary pieces by their byte representation, projected the Qwen embeddings into 128 dimensions and used them to initialize part of Kestrel’s tied input and output table. We trained the whole student from step zero. The shuffled control assigned the same vectors to other tokens of similar length.

Each row below used a complete schedule with its own warmup and cooldown. Within each row we held data order, training depth and all other starting weights fixed. We measured bits per byte (BPB) at 12 cycles on 74,643 held-out bytes. Lower is better.

| Training positions | Scratch | Aligned Qwen | Shuffled Qwen |
|---|---:|---:|---:|
| 100M | 1.13460 | 1.09153 | 1.10235 |
| 90M | 1.13622 | **1.11739** | 1.13736 |
| 80M | 1.15600 | 1.14174 | 1.15247 |

At 90M, **only aligned Qwen beat the 100M scratch target**. It used 9,961,472 fewer positions and scored 1.52% lower on BPB. Weighted validation loss fell 0.77%, and prose, Lua code and PrOntoQA all improved. The Lua execution test was less informative. The graft solved 6 of 600 pairs and scratch solved 5.

At 80M, Qwen still beat both same-budget controls. Against 100M scratch, however, BPB rose 0.63%, weighted loss rose 0.67% and PrOntoQA BPB rose 2.57%. We stopped before testing 50M.

## Why did even shuffled weights help at 100M?

Two effects appear to matter. **The spectrum helped on its own.** We kept random directions fixed and replaced the singular values of a scale-matched Gaussian matrix with Qwen’s. BPB improved from 1.12482 to 1.10946. That recovered about 58% of the full Qwen gain over scratch. Roughly 88% of the spectrum control’s gain came from PrOntoQA. It still requires donor statistics.

**Token assignment also mattered.** Aligned Qwen beat its shuffle at every tested budget. At 100M, reducing the graft to 64 columns gave 1.10736 BPB with the correct mapping and 1.14745 when shuffled. At that budget the 128-column shuffle beat scratch, while the 64-column shuffle trailed it.

## How this fits the earlier experiments

- [Raptor cycle compression](spectral_graft_results.md) recovered some long-rule accuracy at six cycles, solving 42 of 200 pairs against a target of 59. We stopped that approach. The three-donor Kestrel initialization also missed its early training target.
- [Editing trained Hula models](external_graft_screen.md) gave no aggregate improvement over the untouched checkpoints across 12 donor–recipient combinations. Vocabulary overlap made transfer possible but did not predict a useful edit.
- In the [H100 initialization screen](../audits/kestrel25_h100_graft_starter_v1.json), pretrained Raptor embeddings alone scored 1.11882 BPB. Adding its front end scored 1.12175 and using post-trained embeddings scored 1.12001. Those small differences leave the general base-versus-post-trained question open.

## What would change our training recipe?

Repeat the 90M trio and fresh 100M scratch and Qwen runs on seeds 1730 and 1731. Require the 90M graft to clear both evaluation sets and the retention checks on both seeds. Shorter scratch missed the target by just 0.14%, so the control could change the conclusion. A separate 90M spectrum-only test would show whether the simpler initialization can also save positions.

We have yet to establish net GPU or dollar savings. Scratch ran first and absorbed compilation, and evaluation work varied by arm. A fair timing comparison needs equivalent scoring, comparable caches and the cost of preparing the graft. A 1B-position run needs its own test.

[Detailed B/C results](kestrel25_graft_bc.md) · [Measurements and hashes](../audits/kestrel25_h100_bc_v1.json) · [Reproduction instructions](../../plans/kestrel_graft_bc.md)
