# A small reinforcement learning pilot for Loop30

**Can a 29M-parameter looped model learn more from a correct/incorrect score than from seeing the right answer?** Try one addition task on the two-pass model. Compare with supervised fine-tuning (SFT) from the same weights. Use the first 256 sampled answers to decide whether RL has a signal at all. Try one-line Python separately if the math experiment works.

This is a proposal for one 16 GB RTX 5070 Ti on `popos`. **Measure the frozen checkpoint first.** Leave pretraining, the tokenizer, Quick and Mid unchanged. All budgets and decision thresholds below are pilot choices.

## 1. Find out if the model can learn from its samples

Start from a completed [Stage 2A](LOOP30_TRAINING_PLAN.md) checkpoint such as `runs/stage2a_loop30/ckpt_final.pt`. Verify the mode, checkpoint hash and matching tokenizer before sampling. Record whether this is a pilot or full run. If only Stage 1 exists, use it to test the machinery and defer the loop comparison.

Give the model `CALC: 47 + 8 =`. The target continuation is ` 55` followed by `<|eos|>`. This uses [Hula's arithmetic format](crates/hula-synth/src/main.rs). Its simple additions use two operands of **equal** digit width. Using a single-digit second operand makes the task easier to enumerate and keeps these exact prompts outside that generator's simple additions.

| Frozen split | First operand | Second operand | Prompts | Use |
| --- | --- | --- | ---: | --- |
| Train | 10–99 | 1–9 | 512 | Sampling probe, SFT and RL |
| Dev | 10–99 | 1–9 | 128 | Check progress and decide whether to continue |
| Test | 10–99 | 1–9 | 170 | Final comparison on unseen pairs |
| Transfer | 100–999 | 1–9 | 256 | Does it work with another digit? |

Enumerate pairs in ascending order. Split by whether `a % 10 + b >= 10`. With one Python `Random(1729)`, shuffle no-carry then carry lists, taking 256/64/85 per list in order. Repeat on three-digit inputs for 128 per list. Freeze the IDs, strings, answers and split hash. Check prompt overlap with the original synthetic shards and evaluation files when available. Flag unverified pretraining overlap. Keep all evaluation examples, including Reasoning Gym, private code and Python tests, out of updates and demonstrations.

**Probe 64 training prompts**, half with carries. For each, decode greedily once and sample four independent completions at temperature 1 from the full distribution. Stop at EOS or eight new tokens. Give 1 only for EOS within the cap and a whole trimmed answer equal to the canonical decimal sum. Everything else earns 0, including a correct prefix with extra text. Never provide the answer length, constrain digits or reward formatting.

Report greedy accuracy, sampled accuracy, counts of prompts with 0/1/2/3/4 successes, missing EOS, examples of failures, elapsed time and peak VRAM. A group with 1–3 successes has both a better and a worse answer to learn from.

| Probe result | Decision |
| --- | --- |
| At least 8 of 64 groups are mixed | Start the comparison. At this rate a batch of 16 prompts averages two useful groups. |
| Fewer than 8 mixed and more all-wrong than all-correct groups | Give one supervised warm-up pass on the 512 train examples, then repeat the probe once with fresh samples. Save the warm checkpoint as the common starting point. |
| Any other initial result, or fewer than 8 mixed after warm-up | Stop. Report the warm-up gain separately if applicable. Inspect the all-wrong and all-correct groups for difficulty or saturation. |

## 2. Run one controlled comparison

Keep the initial checkpoint and the common starting weights frozen on disk. Give both branches the same two shuffled passes over the 512 training prompts in batches of 16. Use fresh AdamW states, all parameters including gates, learning rate `1e-5`, zero weight decay and gradient norm cap 1. Use the same settings for any warm-up. Keep the last checkpoint of each completed branch.

| Branch | Per prompt | Budget |
| --- | --- | --- |
| Starting weights | Greedy answer | No updates |
| Continued SFT | Cross-entropy on the correct continuation and EOS only | 64 batches, 1,024 labelled answers |
| REINFORCE with leave-one-out baseline (RLOO) | Four fresh samples, each compared with its three siblings | 64 batches, 4,096 completions, at most 32,768 generated tokens |

Match prompt exposure and update opportunities. RL spends more compute. Record actual updates, generated and rescored tokens, GPU time and peak memory for each branch. Target **15 minutes for the two training branches combined**, excluding suite evaluation. Time four trial batches per branch, reset to the common start and choose the largest whole number of passes (zero, one or two) that fits both branches together.

### One RL batch

1. Sample with gradients off and weights fixed. Group equal-length prompts for [Loop30KVCache](hula/model.py), which shares a position across the batch. Save emitted token IDs, stop positions and sampled log probabilities. Never re-tokenize sampled text for training.
2. For each answer compute `A = reward − mean(other three rewards)`. For rewards `[1, 0, 0, 0]` the advantages are `[1, −1/3, −1/3, −1/3]`. Uniform groups contribute zero. Skip the optimizer step on a wholly uniform batch so momentum cannot move the model.
3. Recompute log probabilities with gradients at the same weights and temperature. Use `forward_hidden` without the cache, the tied embedding projection and FP32 log-softmax. The last prompt position predicts the first answer token. Sum over sampled tokens through EOS or the cap, excluding prompt, padding and everything after EOS. [Evaluation NLL](hula/evaluation/scoring.py) returns a Python number, so keep this path differentiable.
4. Minimize `−mean(detached A × summed log probability)` over all 64 completions. Accumulate smaller batches if needed, preserving that denominator. Take at most one step, then discard the samples. This needs no critic, reference model, reward model or replay buffer.

## 3. Decide what the result means

- **Primary measure.** Freeze the endpoints before opening test and transfer results. Score greedy exact match, one attempt per prompt under the same eight-token rule. Report counts, percentage-point changes versus both starting weights and SFT, and paired 95% intervals from 2,000 resamples within carry strata. Show carry, no-carry and three-digit transfer separately.
- **Protect general ability.** Check dev before training and after each pass. Stop for nonfinite values or a full pass without any mixed groups. Run [Quick](docs/guides/evaluation.md) on the start and both endpoints using one frozen manifest. Flag any rise above 0.05 nats/token in prose or code loss versus the start. Mark missing checks as pending.
- **Advance** if RL solves at least nine more of the 170 test items than each baseline (about five points), with no flagged regression. Treat that as a reason to repeat with another training seed. If SFT matches or beats RL, keep the simpler recipe. An interval spanning zero leaves the comparison uncertain.
- **Does looping help?** After a promising run, repeat the protocol on its matched Stage 2B one-pass control. Use identical splits, warm-up and training budgets. Compare the RL gain over SFT in Stage 2A with the same gain in Stage 2B. Report actual cost since the original FLOP match covers pretraining. Replay the two-pass start and endpoints with `disable_p2` on these same addition prompts to check reliance on Pass 2. Quick's existing replay covers pointers. Defer [ProbeLoop50](PROBELOOP50_TRAINING_PLAN.md) until it has a working checkpoint.

## 4. Optional second task · one Python expression

Start again from the original Stage 2A weights. Keep code and arithmetic runs separate. Complete only the expression after `return` in prompts like this one.

```python
def f(x):
    """Multiply x by 3, then add 5."""
    return
```

Use `a*x + b` with `a = 2…9` and `b = 1…8`. Split the 64 coefficient pairs by `(a + b) % 4` into train (0, 1), dev (2) and test (3). Every coefficient appears in each split. Stop at the first newline or EOS within 24 tokens. Require a single return expression. Award 1 for passing all hidden integer cases, including negatives, zero and positive values, with exact types. Accept equivalent expressions. Keep parse rate and fraction of tests passed as diagnostics.

Use fresh task-specific tests and the [disposable sandbox](hula/evaluation/sandbox.py). Check a known solution and a failing solution first. Never run completions on the host. If isolation or grading fails, stop code RL and report it unavailable. Reserve [the existing 48 Python tasks](hula/evaluation/python_tasks.py) for evaluation only.

Probe 32 train prompts × 4 samples. Require at least four mixed groups after at most one SFT warm-up pass. Time grading before continuing. Limit the comparison to one pass of eight batches of four prompts per branch, with the same four samples per RL prompt. Report greedy all-tests-passed counts out of 16 test prompts. This measures recombination of familiar coefficients in a single template.

## Build order and local references

1. **Probe first.** Add the split builder, exact verifier and sampler behind a proposed `uv run python -m hula.rl probe` command. Write the configuration, hashes, samples and summary under a fresh `runs/rl_*/` directory. Confirm reproducibility, EOS and cap handling, and cached versus recomputed log probabilities on both modes.
2. **Add completion-only SFT** for the warm-up or control. Add RLOO only if the probe passes. Test masking, the hand-worked advantages above, no update on uniform batches, finite gate gradients and checkpoint reload with [Hula's loader](hula/eval.py). Save native checkpoints with parent hash, optimizer, seed, RNG state and separate rollout counters.
3. **After the comparison**, decide whether to repeat, run the one-pass control or stop. Keep the task and loss code independent of Loop30's cache so later models only need to supply sampling and differentiable scoring.

Use native PyTorch for the pilot. RLOO uses a single update per fresh batch, so we can skip the policy ratios and clipping used for repeated updates in microR1. The local clones provide examples without adding training dependencies.

| Checkout under `../llms/` | What to reuse |
| --- | --- |
| `microR1/train.py` · `fb0edfa` | Rollout and update separation, grouping and EOS masks. Hula already has its own generation path. |
| `trl/trl/trainer/rloo_trainer.py` · `b642682` | Check leave-one-out arithmetic and sequence log probabilities. Direct trainer integration would require adapting Hula's tokenizer and model interface. |
| `torch-rl/torchrl/objectives/llm/grpo.py` · `73ff8e7` | Check completion masking and loss reductions. Revisit the TensorDict and actor wrappers if the tasks become multi-turn. |

**Local feasibility check.** With random full-size Loop30 weights on CPU in FP32, two groups of four sampled eight-token sequences per mode gave a maximum absolute log-probability difference below `2e-6` between cached sampling and full recomputation. A manually assigned reward vector produced finite nonzero gradients in all 16 gate weight vectors. This checks the model interface only. Checkpoint availability, actual reward rates, CUDA parity and timings remain unverified.
