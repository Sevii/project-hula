# Mantis-Raptor-Split

**Can one lane keep a value while another applies a correction?**

[Raptor](mantis_raptor_concept.md) computes two updates in Gear B. A dense network handles every token and two selected experts supply a second vector. Raptor adds those vectors before deciding how much to write into each of its four lanes. Split gives each vector its own four signed coefficients. A lane can then accept one update while suppressing the other.

**Status** — Proposed continuation from the raw 1B Raptor checkpoint. The proposal changes the write step only. Expert selection, memory and exit depth stay fixed. See the [experiment index](mantis_raptor_successor_experiments.md) for the other designs.

| Design quantity | Raptor-Split |
|---|---:|
| Stored parameters | 50,068,628 |
| Added parameters | 36 |
| BF16 weights alone | 95.50 MiB |
| BF16 KV cache at batch 1, length 2,048 | 12 MiB |
| Cycles for prompt prefix / default prediction | 0 / 9 |
| Routed expert calls per prediction at nine cycles | 36 |

## Why separate the writes?

In the [M5 intervention study](../mantis50_1b_design_comparison.md), removing Gear B’s routed update dropped paired Lua execution from 212 to 36 out of 600. Holding expert identities fixed across cycles reduced it to 141. Raptor uses the routed contribution. The open question is whether sending it to the same lanes in the same proportions as the dense contribution limits what the model can retain.

Consider a program that changes a table after saving a reference.

```lua
local a = {n = 2}
local b = a
a.n = a.n + 3
return b.n
```

This returns 5. Replacing the third line with `a = {n = a.n + 3}` makes it return 2. A useful internal representation would preserve which object `b` refers to while updating the value of `a`. Both versions must pass. Vary the identifiers, values, intervening statements and location of the return. Use this example to illustrate the hypothesis and generate independent test families.

## One cycle

```text
Sync output h → fixed causal memory and four 512-wide lanes
    Gear A    → fetch, shared expert, two of 32 routed experts, lane mixing
    Gear B    → normalized lanes, rank-32 peer comparison, context u, difference d
                  dense SwiGLU(d, u)                → D
                  two of 32 experts selected on u,d → R
                  shared lane keys K                → separate weights w and v
              → add both weighted vectors to each lane
Exit          → original weighted pool, Sync contribution, Coda and tied logits
```

Keep the 8,192-token vocabulary, 2,048-position window, four independently weighted Sync blocks and single memory latch. The dense hidden width is 512. Each routed expert has hidden width 256. Both paths use the same normalized signed difference for the gate and the same context for the up projection. Preserve the difference floor of 0.01 and the original top-two routing weights.

Let `K` be the four by 32 matrix of normalized lane keys already computed by [comparison preparation](../../models/mantis_turbo/kernels/reference.py). For each token and cycle, use

```text
w = tanh(K a + b)                   a, c in R^32
v = tanh(K c + e)                   b, e in R^4

current  ΔL = w (D + R)ᵀ
split    ΔL = w Dᵀ + v Rᵀ
L_next[i]   = L_after_A[i] + w[i] D + v[i] R
```

The four-by-512 update matrix can now have rank two. That additional direction disappears if the coefficient vectors stay proportional or the updates become collinear. Measure both effects. A larger separation alone earns no credit on the task.

## Initialization, cost and cache

Copy `c ← a` and `e ← b` into distinct parameter storage. This gives the same update in exact arithmetic before the first optimizer step. Load every other parameter and both balancing biases from the donor. Reject missing or unexpected keys outside the two new tensors. Start both continuations with the same fresh Path A optimizer and EMA policy. Register the new tensors alongside the [original write parameters](../../models/mantis_turbo/model.py) exactly once.

| Change per model or cycle | Cost |
|---|---:|
| One additional write vector and bias | 32 + 4 parameters |
| Second coefficient projection per token per cycle | 128 multiply-accumulates, four biases and four tanh evaluations |
| Additional weighted vector per token per cycle | 4 × 512 elements |
| Additional KV banks or expert dispatches | 0 |

Extend [RoutedCompare](../../models/mantis_raptor/model.py) to expose both writes. Start with a Torch reference. Keep reductions and accumulation in FP32 and cast once on output. For exact comparison with the existing BF16 sum, also test the equivalent form `w(D + R)ᵀ + (v − w)Rᵀ` with the original sum’s rounding. Record any logit drift before training. A fused implementation can reuse the existing keys without materializing two full lane updates.

The prompt prefix still runs zero cycles. The cache holds only the Prelude, four Sync layers and original latch. No coefficient survives beyond its cycle. Check full-sequence, chunked and token-wise predictions at six, nine and twelve cycles.

## The experiment that decides the design

Fork the raw `mantis_raptor_continue_1b_l40s_v1/ckpt_final.pt` into ordinary Raptor and Split. Use the [same Path A recipe](../../queues/mantis_raptor_1b_stage2_m5.yaml) for 10,000 updates, including replay, matched depth draws and the same logical batches. Keep the 4,096-position physical limit for the first desktop trial. Evaluate both final EMA checkpoints at nine cycles before running any M5 alignment.

| Check | What it tests |
|---|---|
| Shared write versus independent writes after matched training | Whether the extra direction improves learning |
| Set `v = w` at evaluation on trained Split | Whether prediction depends on separate writes |
| Disable routed B while preserving dense B | Whether the new implementation preserves the original intervention |
| Compare the second singular value of ΔL by cycle and task | Whether the additional direction carries appreciable signal |
| Identical lanes and zero signed difference | Both updates must vanish even with independent biases |

Verify gradients to both write vectors, optimizer membership, cached parity and deterministic save/resume. Profile batch-one decode and peak training memory on the same GPU and backend for both arms.

**Decision.** Use [complete Lua pairs](../../scripts/eval_mantis_lua_pairs.py) as the primary endpoint. Inspect table pointers and local state, then check one-to-three-hop and four-to-five-hop rule pairs, reporting five hops separately. The historical Path A reference is 258/600 Lua, 194/200 short and 81/200 long. Compare against the rerun control. A proposed screen is a repeatable Lua gain with neither rule split down more than two percentage points and no more than 5% slower decode. Confirm on untouched families with a second paired training seed before combining Split with another change.
