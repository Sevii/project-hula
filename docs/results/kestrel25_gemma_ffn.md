# Gemma feed-forward grafts into Kestrel-25M

**The aligned Prelude plus Sync graft had the best overall BPB. The shuffled control had the best weighted loss and best prose and Lua prediction.** The aligned graft's advantage came from PrOntoQA text. Adding only Prelude made overall prediction worse than the Gemma embedding baseline.

[Protocol and reproduction](../../plans/kestrel25_gemma_ffn.md) · [Measurements and hashes](../audits/kestrel25_gemma_ffn_v1.json) · [Completed Modal run](https://modal.com/apps/nicksledgian/main/ap-FrLBtvts36CWzhyL7r9jLb)

## Three new runs at 100M positions

The first two rows are [archived references](kestrel25_gemma_base_width.md). All other rows started with the same Gemma 512 embeddings and a fresh optimizer. Lower bits per byte (BPB) and weighted loss are better. The execution column counts pairs for which both Lua answers were correct.

| Initialization | Grafted share | Overall BPB | Weighted loss | BPB gain vs scratch | Lua pairs solved |
|---|---:|---:|---:|---:|---:|
| Scratch | 0% | 1.13460 | 2.34069 | 0% | 5/600 |
| Gemma embeddings | 13.61% | 1.10706 | 2.27921 | 2.43% | 6/600 |
| + Prelude | 19.85% | 1.11976 | 2.28595 | 1.31% | 6/600 |
| + Prelude and Sync | 26.09% | **1.08806** | 2.27527 | **4.10%** | 9/600 |
| + Both, shuffled | 26.09% | 1.10209 | **2.27256** | 2.87% | **14/600** |

![Compared with embeddings alone, the aligned two-block graft improved overall BPB through PrOntoQA. Shuffling yielded the strongest prose and Lua scores.](../figures/kestrel25_gemma_ffn.png)

## What did the FFNs add?

- **Prelude alone** raised BPB by 1.15% relative to embeddings alone (95% interval 0.66% to 1.76% worse). PrOntoQA BPB rose 5.37%. Pooled prose and code barely changed.
- **Adding Sync to Prelude** lowered BPB 2.83% relative to Prelude alone. Against embeddings alone the two-block graft lowered BPB 1.72% (1.25% to 2.32%) and weighted loss 0.17%. It passed the planned criteria for a longer test. The experiment leaves the effect of Sync alone open.
- **Alignment mattered differently across domains.** Against the shuffled two-block control, the aligned graft improved overall BPB 1.27% (0.73% to 1.94%) and PrOntoQA BPB 9.66%. Pooled prose and code BPB was 0.85% worse (0.44% to 1.38%), and weighted loss was 0.12% worse. PrOntoQA here measures text prediction. We did not score reasoning correctness.
- **Execution was sparse.** The aligned graft solved six pairs the shuffle missed and lost eleven the shuffle solved. The 95% interval for the difference spanned -2.17 to +0.50 percentage points. Even the strongest arm solved only 14 of 600 pairs.

| BPB by domain | Prose | Lua code | Prose + code | PrOntoQA |
|---|---:|---:|---:|---:|
| Scratch | 1.34839 | 1.04822 | 1.23002 | 0.85957 |
| Gemma embeddings | 1.31377 | 1.00556 | 1.19223 | 0.86154 |
| + Prelude | 1.31629 | 1.00433 | 1.19327 | 0.90783 |
| + Prelude and Sync | 1.31898 | 1.00296 | 1.19436 | **0.78162** |
| + Both, shuffled | **1.30822** | **0.99392** | **1.18428** | 0.86517 |

## Can we train for fewer positions?

The aligned two-block arm first crossed the final 100M scratch BPB at the 74M measurement and stayed below it at each later measurement. At 80M it reached **1.12578 BPB** against 1.13460 for full-budget scratch, but weighted loss was still **1.35% higher** (2.37238 versus 2.34069). These checkpoints came from a 100M schedule. No training was skipped.

For a direct test, train the aligned two-block graft, its shuffled control and scratch on complete 80M schedules. Compare each with 100M scratch. Track prose and code separately so that a gain on PrOntoQA cannot hide a regression elsewhere.

## How the experiment worked

The [stager](../../scripts/stage_kestrel_ffn.py) projected text layers 0 and 1 of Gemma 4 E2B base into Prelude and the shared Sync block. It retained 1,024 of 6,144 channels per FFN and calibrated the down projections on isolated embeddings from the 5,365 fit tokens. On 1,337 held-out tokens, average output cosine similarity to the projected donor increased from 0.403 to 0.539 for Prelude and 0.330 to 0.404 for Sync. These are isolated FFN probes without contextual activations.

The shuffled control used a common permutation of residual coordinates for both FFNs, keeping each channel's gate, up and down weights together. It preserved the internal structure of both networks while changing their relationship to the fixed embedding coordinates at initialization. This control can still transfer useful structure.

The [CPU check](https://modal.com/apps/nicksledgian/main/ap-JaCmwb2XsnMh7SEnmShvD0) and H100 worker matched all five initial weight hashes. The single H100 completed the three new runs and scoring in **38 minutes**. We verified all 15 data cursors and depth checks, 1,984 updates, 100,007,936 positions and the final raw scores at 12 cycles. Intervals use 10,000 paired resamples of 135 validation documents within domain or 600 Lua pairs within family. All arms used seed 1729, so these intervals do not quantify training-seed variation.

Modal volume `hula-kestrel25-gemma-ffn` holds the run directories and checkpoints under batch `32ff749a127e4df3bb4b0a1a4c1bd14d`.
