# Shrew16 readiness for v9 Lua and assistant training

**Start with a supervised pilot.** The data fits and the model can backpropagate on it. The initial evaluation issues recorded below have since been addressed in [phases 1 and 2](../../SHREW16_SFT_EVAL_PLAN.md#implementation-status). The frozen checkpoint baseline and completion-only trainer remain pending. Defer RL until sampled answers show enough variation in reward.

The [documented base](../model_concepts/shrew16_results.md) is `runs/shrew16/shrew16_1B/ckpt_final.pt`, with 16,617,216 parameters and six evaluation passes. The checkpoint was absent locally and SSH to `popos` returned “No route to host” on two attempts. Pretrained accuracy, GPU memory, rollout throughput and the training tokenizer checksum remain unverified. No weights were updated.

## Data checks

| V9 dataset | Train rows | Prompt tokens | Final answer + EOS | Total tokens | Longest sequence |
|---|---:|---:|---:|---:|---:|
| [Lua](../../data/sft_reviewed_v9/lua_sft/candidates_1000/manifest.json) | 1,000 | 119,240 | 98,752 | 217,992 | 652 |
| [General assistant](../../data/sft_reviewed_v9/assistant_sft/candidates_1000/manifest.json) | 1,000 | 93,533 | 70,316 | 163,849 | 721 |
| Combined | 2,000 | 212,773 | 169,068 | 381,841 | 721 |

I checked both manifests, file hashes, row and check IDs, message equality, role order, tokenizer round trips and per-row token counts. The local 8,192-token vocabulary matches the model configuration. The tokenizer SHA-256 is `de37056106f0516cc6233a49e0c1029c9f17b55be51486ea8f914774f9d2a16d`. EOS is 1 and padding is 2. Verify the same hash on the training host. A 1,024-token pilot fits all rows. A 512-token cap would exclude or truncate 26.

One pass over both files weights Lua at 58.4% of supervised tokens and assistant at 41.6%. Use that as the first baseline. Log results by intent. Lua test writing has 24,546 supervised tokens and prediction has only 689, even though both have 100 rows. A token-weighted loss alone can hide poor short-answer performance.

## Engineering checks

| Check | Evidence and action |
|---|---|
| Model | A random full-size CPU model at six passes produced finite gradients for I110 and multi-turn GA-M07 using final-answer-only cross-entropy. Cached next-token logits differed from a full forward pass by at most 0.0000012 on these examples. This checks mechanics only. |
| Shared evaluation | [The runner](../../shared/evaluation/runner.py#L36) requires 4,096 positions. [The manifest](../../shared/evaluation/manifest.py#L201) builds actual 4,096-token blocks. Freeze a separate 2,048-compatible manifest and compare base and tuned weights on identical blocks. Keep historical Quick scores separate. |
| Model interface | [Shrew16](../../models/shrew16/model.py#L644) returns final hidden state, optional intermediate state and diagnostics. [Shared scoring](../../shared/evaluation/scoring.py#L54) unpacks two values. Both local NLL calls raised a value-unpacking error. Adapt the interface for scoring and generation, then test cached and uncached paths. |
| Loss | [Torch cross-entropy](../../shared/kernels/torch_ops.py#L40) divides by all positions on the chunked path. With identical uniform four-class logits and 1,024 supervised labels, loss fell from 1.386295 at 4,096 positions to 0.346489 at 4,097. Sum loss on supervised tokens and divide by their count across the entire optimizer step. Require invariance to padding and microbatch boundaries. |
| Trainer | [The post-training plan](../../POST_TRAINING_PLAN.md) describes SFT and RLOO. [The current package](../../shared/posttrain) contains ProntoQA utilities and no runnable general trainer. Use the messages in the two candidates files. Keep IDs, metadata, checks and rubrics outside the model context. Shift by one token and supervise only the final answer plus one EOS, including for all 100 multi-turn rows. |
| Evaluation data | All 2,000 records are marked train. Create independent families before interpreting improvements. The [Lua plan](../../LUA_SFT_PLAN.md#L115) calls for 70 dev and 140 blind items at 1,000 rows. The [assistant plan](../../ASSISTANT_SFT_PLAN.md#L41) starts with 50 dev and 100 test. Freeze grading and screen for overlap with v9. |

## First experiment

1. Verify checkpoint identity, tokenizer hash and device on the training host. Score the frozen base on the independent tasks and fixed prose/code blocks. Track EOS rate, task success and answer loss separately.
2. Overfit 16 varied training examples as a plumbing check. Include a multi-turn conversation and a Lua prediction with significant whitespace. Check loss masking, checkpoint reload, finite gradients and routing utilization. Discard these diagnostic weights.
3. Restart from the base at six passes with one final exit, fixed load-balancing biases and no padding contributions to loss. Try one pass with AdamW at a peak learning rate of 0.00001 and 16 conversations per update, or 125 updates. These are conservative pilot choices. Evaluate on dev and flag prose or code regression over 0.05 nats/token, following the project plan. Reserve blind tests for the selected run.
4. For RL, probe short, objectively scored prompts on the base and after SFT. Use training prompts only. Compare any RL update against continued SFT from the same starting weights and with the same held-out evaluation.

## Reward feasibility

I replayed 100 Lua prediction programs in the pinned WASM worker and checked 214 assistant rows with exact-answer or typed JSON rules. All 314 references passed. Each check rejected one simple wrong answer, made by appending a question mark or substituting JSON null. This is a basic sanity check. It does not measure model success or establish that a reward resists gaming.

Start with 100 Lua predictions and 100 assistant extractions. Their median target lengths including EOS are six and five tokens. Preserve whitespace in Lua output, especially P01. The 100 JSON tasks and 14 other exact or structured tasks can follow. The 650 Lua implementation, fix and edit examples have private tests, but [the existing validator](../../scripts/generate_lua_sft.py#L307) appends tests to candidate code. Isolate grading from submissions and check correct, wrong and timed-out completions before awarding execution rewards. Keep free-form prose on SFT until semantic scoring is trustworthy.

For each initial task, sample 64 training prompts with one greedy and four temperature-1 completions each. Require EOS within the chosen cap and score the decoded answer against the private key. As a proposed adaptation of the [arithmetic pilot](../../RL_PLAN.md), advance a task only if at least 8 of its 64 prompts yield both passing and failing samples. If most groups are all wrong, try the supervised warm-up and repeat. If groups stay uniform, skip RLOO for that task. Within-prompt reward differences would give little or no learning signal.
