# What does the full graft buy beyond embeddings?

**Use the 384-dimensional embedding initialization as the baseline for the next round.** The full graft is the leading Loop30 recipe for prose and Lua prediction at a fixed budget. The next decisions are whether its Lua gains extend beyond two narrow tasks, whether it saves time, and whether the intermediate donor states earn their cost.

## What the runs establish

Here **S** is scratch NorMuon, **E** is `E384_rsmuon` and **G** is `G_v2_wide_rsmuon`. Each comparison uses raw Loop30 Stage 1 weights, the same training stream within budget and seed 1729. Lower pooled prose and Lua bits per byte (BPB) is better.

| Finished schedule | S | E | G | G reduction vs S | G reduction vs E |
|---|---:|---:|---:|---:|---:|
| [100M](../docs/results/loop30_stage0_v2_screen.md) | 1.24548 | 1.21883 | 1.19545 | 4.02% | 1.92% |
| [300M](../docs/results/loop30_stage0_300m_v2.md) | 1.12420 | 1.09845 | 1.08841 | 3.18% | 0.91% |

At 300M, E closes **72% of the absolute BPB gap** from S to G. G still improves on E in both domains and lowers broader validation loss excluding PrOntoQA by 0.78%. The [paired BPB interval](../docs/audits/loop30_stage0_300m_v2.json) for G over E is +0.39% to +1.45%. It samples just [13 prose and 17 Lua documents](../shared/spectral_graft/recipient_eval.py) and leaves training-seed variation unknown.

Three earlier findings shape the design.

- [Frozen embedding edits](../docs/results/external_graft_screen.md) beat their shuffles in all 12 comparisons and beat the untouched model in none. The [Raptor six-cycle correction](../docs/results/spectral_graft_results.md) solved 42 long pairs versus 40 shuffled and 83 at nine cycles. Prioritize initialization and keep a strong practical baseline.
- [Kestrel-25M](../docs/results/kestrel25_prontoqa.md) demonstrated a completed shorter schedule. Qwen 128 at 90M beat scratch at 100M by 1.01% on prose and Lua, while 80M missed. The [Gemma FFN shuffle](../docs/results/kestrel25_gemma_ffn.md) beat the aligned FFNs on this metric. The original PrOntoQA text sample contained 105 true answers and changed model rankings. Keep reasoning separate. At 300M, G answered only **1 of 588 true** and **588 of 588 false** items correctly.
- [Loop30 v1](../docs/results/loop30_stage0_screen.md) beat its shuffle by 7.52% but edged scratch by only 0.35%, with an interval spanning zero. V2 changed readout gains, ballast, free residual paths and embeddings together. [Readout knockouts](../shared/spectral_graft/diagnostics.py) show the trained model uses both sets of coordinates. Deleting 192 versus 318 coordinates at the output cannot establish equal contributions or permanent transfer.

## Where the Lua wins came from

I joined the [archived 300M outcomes](../tmp/curves_300m/) to the pinned Lua programs by pair ID and replayed the [pointer generator's](../crates/hula-synth/src/lua_exec.rs) update rule. A solve requires both changed-input programs to produce the exact answer. The following split was chosen **after** seeing the outcomes. It generates a hypothesis for a separate test.

| Disjoint subset | Pairs | S solves | E solves | G solves | G gained / lost vs E |
|---|---:|---:|---:|---:|---:|
| `string.sub` and length | 46 | 14 | 21 | 25 | 8 / 4 |
| First pointer lookup gives the correct result on both sides | 9 | 0 | 1 | 6 | 5 / 0 |
| All other programs | 545 | 16 | 18 | 17 | 8 / 9 |
| **Full roster** | **600** | **30** | **40** | **48** | **21 / 13** |

Those first 55 pairs account for **17 of the 18 net gains over scratch**. Some longer pointer loops return to the first value because the table is a permutation. That makes a one-lookup answer sufficient on those examples. The saved correctness flags cannot tell us how the model obtained it. All nine G pointer solves used tables of size four or five, with zero solves on 56 larger tables. All three arms scored zero on the 54 table-mutation pairs.

Across all families, G gained eight net pointer pairs versus E. Four additional substring solves offset four fewer numeric-loop solves. The full Lua difference is +3.00 percentage points versus S (95% interval +1.17 to +4.83) and +1.33 versus E (−0.50 to +3.33). The [existing promotion rule](../shared/spectral_graft/recipient_eval.py) permits the latter interval. It does not establish a Lua advantage over E.

[Kestrel-50M](../docs/results/kestrel50_qwen_300m.md) supplies a second reason to test this distinction. With Qwen embeddings, prose and Lua BPB improved 1.57%, yet solves fell from 82 to 71 on the same roster. Numeric loops alone went from 28 to 15, while substring solves rose from 31 to 33 and pointer solves from 7 to 11. Architecture, initialization and seed differ from Loop30.

## Experiments in priority order

### 1. Does the Lua gain survive on different programs?

**No new training.** Score the three saved raw 300M checkpoints on a separate 1,200-pair panel, 200 per family. The [audit script](../scripts/audit_loop30_transfer.py) removes programs already seen in the 600 pairs and duplicates within the new panel after stripping wrappers and normalizing local names. This is a second sample from the same validation generator. Check both sides against the actual training shards before scoring. The [data builder](../scripts/prepare_kestrel_data.py#L90-L96) explicitly blocks the old `val_id` and `test_ood` programs. Only side A of the historical pairs is covered by `val_id`. The [generator](../crates/hula-synth/src/lua_exec.rs#L813-L862) excludes its own twins, which may differ across versions.

Freeze **G versus E on the 1,086 pairs outside the two identified subsets** as the test of broader transfer. Report the 102 substring pairs, 12 first-lookup pairs, full 1,200 and G versus S separately. Use the same greedy 12-token limit and EOS rule. Bootstrap paired solves within family and report gains and losses. Require a positive lower 95% bound on the primary contrast to claim broader execution transfer. An interval spanning zero leaves that question open.

For a sharper test, generate matched pointer programs with **identical first lookup but different final answers**. Swap only later entries on the visited path. Cross table size (4–5 or 6–8), hops (2, 4 or 8) and return type (last pointer or sum), 100 pairs per cell. Hold prompt format and variable names fixed within each pair. Verify both answers with Lua 5.4, balance outputs and report accuracy by cell. A first-lookup-only strategy must fail every pair.

### 2. Can we spend less time for the same model quality?

Interpolating between adjacent [logged milestones](../tmp/curves_300m/) gives the following estimates. The step timer includes training batches and excludes separate preparation and evaluation.

| Target | E crossing | G crossing |
|---|---:|---:|
| S final BPB, 1.12420 | 260.62M positions · 548.8 s | 252.49M · 551.9 s |
| E final BPB, 1.09845 | 300.06M · 626.9 s | 279.78M · 606.4 s |

G reached the S target about 8.1M positions earlier than E, with essentially equal step time. At E's own target the estimated saving is 20.5 seconds. These are points inside a 300M schedule. The [donor capture](../tmp/hf_donor_bundles/hula_anchors_v1_g8_r384_t192/donors_manifest.json) took 173.8 seconds once. Compilation took 35.8 seconds for the whole 300M batch. Measure incremental preparation per recipe before claiming a net saving.

1. Replicate S, E and G at 300M on fresh paired seeds 1730, 1731 and 1732. Rotate arm order, match cursor hashes within each seed and freeze a larger disjoint prose and Lua sample before training. Retain the historical panel for continuity. This is 2.7B positions, roughly **1.9 H100-hours** at the [observed rate](../docs/results/loop30_stage0_300m_v2.md), excluding new evaluation work.
2. Run all three at **240M** on the same seeds with independently scaled warmup, batch ramp, curriculum and cooldown. This adds 2.16B positions, roughly **1.5 H100-hours**. Compare each short run with its own seed's 300M scratch and compare the three short runs with each other. A short scratch win would weaken attribution to grafting.
3. Report paired differences for each seed separately, plus their mean and range. For a 20% position-saving claim require lower or equal primary BPB and loss excluding PrOntoQA on each seed, neither domain over 1% worse, and the existing Lua guardrail. Report any remaining uncertainty about Lua regressions. For time savings also require lower end-to-end time under the stated cold or cached setup. If both grafts pass, use the faster one for this target.

### 3. Do the intermediate donor states matter?

The [current shuffle](../shared/spectral_graft/stage0_loop30.py) changes vocabulary rows, output head, bias and layer targets together. E also differs from G in table scaling, rails and [optimizer warmup](../scripts/loop30_stage0_worker.py). A G win over either arm leaves the contribution of intermediate donor states unresolved.

Run three 100M arms using the cached donors. Keep G's tied table, bias, rails, endpoint targets, optimizer and random initialization of free paths identical. Copy G's fit-calibrated `final_norm` into both controls since the compiler otherwise retunes it per arm. Verify the shared tensors by hash.

| Arm | Change only the targets at depths 1–7 |
|---|---|
| G | Original trajectories |
| Same-token shuffle | Reassign occurrences of each Hula token across fit passages with one shared permutation across depths. Keep passage starts, unmatched occurrences and validation fixed. Record the fraction moved. |
| Endpoint interpolation | Interpolate from depth 0 to 8 and match each intermediate layer's RMS on fit positions. |

The cached fit passages allow up to 8,010 of 9,601 noninitial positions to move across passages while preserving token identity. Compare 20M and final BPB, with final BPB and loss excluding PrOntoQA deciding. If G beats only the shuffle, try the simpler endpoint method. A win over both motivates replication at 300M. The screen costs about **17 H100 minutes** by scaling the [five-arm 100M run](../docs/results/loop30_stage0_v2_screen.md).

### 4. Can the donor see past the student's prefix?

The [alignment code](../shared/spectral_graft/stage0_loop30.py#L278-L301) selects the nearest donor character end in either direction. Replaying that rule with the pinned local Gemma tokenizer places the donor ahead on **999 of 9,601** fit prediction positions and **149 of 1,511** held-out anchor positions. On 814 and 118 respectively it reaches at least the next Hula token's character end. This checks a local tokenizer, one donor and the anchor targets. The independent student BPB scores remain valid.

Pin all three revisions and compare the original rule with states computed on the exact available byte prefix, retokenizing mismatches and masking incomplete UTF-8 boundaries consistently. Use separate cache tags. Verify zero future bytes, then compare teacher and student anchor loss and train E and G under each mapping at 100M. Compare the G advantage over E across mappings. A weaker teacher score with equal or better student BPB would favor prefix-only capture.

### 5. What caused the late improvement?

Save full training state just before 240M during experiment 2. The current [worker](../scripts/loop30_stage0_worker.py#L745-L758) changes the learning rate and [training mix](../models/mantis_turbo/config.py#L29-L58) together, including a rise in loop-fuel data from 3% to 12%. The G advantage over E was 0.28% at 230M, 0.61% before the first cooled update and 0.91% at 300M.

Fork E and G into learning-rate decay on/off × late mix on/off. Reuse the standard runs, adding six 60M continuations per seed. Restore optimizer, random state, loader, step and phase flags, and verify an exact replay before branching. The existing final weight files lack the state needed to resume. Measure change in the G advantage from 240M to 300M for each branch. An effect confined to the late mix would motivate a targeted curriculum test.

### 6. Can a graft teach the model to respond to a small change in code?

Make a second set of fit anchors from paired Lua programs in which one edit changes a later pointer hop or a loop bound. Keep the last token and prompt wrapper identical and omit the answer. Use fresh programs disjoint from all evaluation sets. First check whether donor states at the answer prefix distinguish the two outcomes on a development split.

Compare the standard [ridge fit](../shared/spectral_graft/stage0_loop30.py#L997-L1004) on these anchors against one that adds a row for the **difference between each pair's features and corresponding donor targets**. Give the difference rows a fixed share of the total fit weight. As a control, form differences between unrelated programs matched on family and length. Use the same anchors, donor states, ordinary fit rows and training stream across arms. Score on the identical-first-lookup challenge and numeric loops at 300M. If true pairs outperform both controls while retaining prose BPB, the relationship between programs contributed beyond extra Lua exposure.

**Scale after replication.** If G reliably beats E, test both initializations in [Loop30 Stage 2](../models/loop30/README.md) with a four-block core run twice and a compute-matched one-pass continuation for each. Compare the improvement from recurrence under G with the improvement under E on the new pointer pairs. This separates extra benefit from looping from the lead already present at conversion.

## Reproduce the offline review

From the repository root, run `.venv/bin/python -m scripts.audit_loop30_transfer` with the original local Lua bank and tokenizer. Add `--export /tmp/loop30_lua_1200.json` to write a new input for `score_lua_loop30`. Keep the historical 600-pair hash and scorer unchanged. The candidate ordered ID fingerprint is `a036675a3b2abc344339037657d3275c6af50742010979569c207a93d6de1cfe`.

Optional local inputs are `--kestrel outputs/spectral_graft/kestrel50/stage-me9hjsho/results` for the Kestrel comparison and `--gemma-tokenizer outputs/spectral_graft/gemma_e2b_433813a/tokenizer.json` for the offset check. The script verifies the archived file hashes for these inputs. No new model scores were generated.
