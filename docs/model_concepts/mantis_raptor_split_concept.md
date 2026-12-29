# Mantis-Raptor-Split

**Can one lane keep a value while another applies a correction?**

[Raptor](mantis_raptor_concept.md) computes three updates in Gear B: a dense network handles every token and two selected experts supply routed vectors. Raptor adds all three vectors before deciding how much to write into each of its four lanes. Split keeps the shared dense write and learns read-aware and per-expert corrections for the routed contributions. Different lanes can then preserve a value while accepting one or both expert edits.

**Status** — Proposed continuation from the raw 1B Raptor checkpoint. The proposal changes the write step only. Expert selection, memory and exit depth stay fixed. See the [experiment index](mantis_raptor_successor_experiments.md) for the other designs.

| Design quantity | Raptor-Split |
|---|---:|
| Stored parameters (Full Expert Split) | 50,068,788 |
| Added parameters (Key Split / Full Expert Split) | 36 / 196 |
| BF16 weights alone | 95.50 MiB |
| BF16 KV cache at batch 1, length 2,048 | 12 MiB |
| Cycles for prompt prefix / default prediction | 0 / 9 |
| Routed expert calls per prediction at nine cycles | 36 |

## Why separate the writes?

In the [M5 intervention study](../results/mantis50_1b_design_comparison.md), removing Gear B’s routed update dropped paired Lua execution from 212 to 36 out of 600. Holding expert identities fixed across cycles reduced it to 141. Raptor uses the routed contribution. At the same time, Raptor’s Lua deficit versus Prime already existed at raw 1B (`228` vs `266/600`), and Path A actually lifted Raptor slightly more (`+30 → 258`) than Prime (`+27 → 293`). The open question is whether forcing dense and both routed experts through one shared lane write limits what the model can retain and update simultaneously.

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
    Gear B    → normalized lanes, rank-32 peer comparison (Q, K), context u, difference d
                  dense SwiGLU(d, u)                → D
                  two of 32 experts selected on u,d → π₁ F₁, π₂ F₂
                  shared Q, K and expert offsets    → w and per-expert v₁, v₂
              → add weighted dense and expert vectors to each lane
Exit          → original weighted pool, Sync contribution, Coda and tied logits
```

Keep the 8,192-token vocabulary, 2,048-position window, four independently weighted Sync blocks and single memory latch. The dense hidden width is 512. Each routed expert has hidden width 256. Both paths use the same normalized signed difference for the gate and the same context for the up projection. Preserve the difference floor of 0.01 and the original top-two routing weights.

Let `Q` and `K` be the 4 × 32 query and key matrices that [comparison preparation](../../models/mantis_turbo/kernels/reference.py) already derives from the RMS-normalized lanes. The original write `w` and the corrected expert writes `v₁, v₂` share the same starting scores `z`. Let `e₁, e₂` be the two selected expert IDs, `π₁, π₂` their mixture weights, `F₁, F₂` their outputs, and `R = π₁ F₁ + π₂ F₂`.

```text
z    = K a + b                                        a, δa_q, δa_k in R^32
w    = tanh(z)                                        b, δb in R^4
v_j  = tanh(z + Q δa_q + K δa_k + δb + δb_exp[e_j])   δb_exp in R^{32 × 4}

current  ΔL = w (D + R)ᵀ
split    ΔL = w (D + R)ᵀ + π₁ (v₁ − w) F₁ᵀ + π₂ (v₂ − w) F₂ᵀ
L_next[i]   = L_after_A[i] + w[i] D + π₁ v₁[i] F₁ + π₂ v₂[i] F₂
```

**What each parameter buys.** The four offsets `δb` express consistent lane preferences. The 32 coordinates of `δa_k` condition the expert write on lane keys, while `δa_q` conditions it on the peer-comparison queries `Q`—allowing an expert edit to target or avoid whichever lane was just read. The per-expert offsets `δb_exp` (`32 × 4 = 128` parameters) let the two selected experts write to different lanes on the same token (for example, one expert mutating `a` in lane 1 while the second preserves `b` in lane 2). Applying all corrections before `tanh` keeps every coefficient bounded in `(−1, 1)` and allows sign reversal.

The full design uses all four terms (lifting `ΔL` to rank up to three). Smaller forms express subsets without changing `_dispatch_routed`’s summed return `R`. Each row gives the routed write for that form.

| Form | Routed coefficient | Extra parameters | Max write rank | What it can change |
|---|---|---:|---:|---|
| Gain | `tanh((1 + tanh(g)) ⊙ z)` | 4 | 2 | Strength per lane, preserving sign and zeros |
| Bias | `tanh(z + δb)` | 4 | 2 | The point at which each lane switches sign |
| Key Split | `tanh(z + K δa_k + δb)` | 36 | 2 | Key dependence and lane preference (keeps summed `R`) |
| QK Split | `tanh(z + Q δa_q + K δa_k + δb)` | 68 | 2 | Read- and key-dependent lane write (keeps summed `R`) |
| Full Expert Split | `tanh(z + Q δa_q + K δa_k + δb + δb_exp[e_j])` | 196 | 3 | Read/key dependence plus per-expert lane targets |

The four-by-512 update matrix can now have rank two (Key/QK Split) or three (Full Expert Split). Those extra directions disappear if the coefficient vectors stay proportional or the updates become collinear. Measure both effects. A larger separation alone earns no credit on the task.

## Initialization, cost and cache

Before launching training, audit the raw 1B donor on validation batches for `b_update_cosine` and write saturation (`|z|` and `1 − tanh²(z)`). If `|z|` is already heavily saturated on some lanes, zero-initialized corrections inside `tanh` receive attenuated gradients and can produce a false negative; verify step-1 gradient norms on all new offsets and apply a higher `lr_mult` to the offset group if saturation is observed.

Load the donor’s `a` and `b` and initialize `δa_q`, `δa_k`, `δb` and `δb_exp` to zero. Then `v₁ = v₂ = w` initially, reproducing the donor exactly. All branches still train the shared write `a, b`; only the routed branches train the offsets. Keep every correction in the computation graph at zero so each receives gradients on step one. For the gain form, initialize `g` to zero as well.

Load every other parameter and both balancing biases from the donor. Reject missing or unexpected keys outside the new tensors. Start all continuations with the same fresh Path A optimizer and EMA policy. Register the new tensors alongside the [original write parameters](../../models/mantis_turbo/model.py) (with `weight_decay = 0.0`, matching `read`/`write` biases) exactly once.

| Change per model or cycle | Cost (Key Split → Full Expert Split) |
|---|---:|
| New parameters | 36 → 196 |
| Extra coefficient projection per token per cycle | 128 → 256 MACs, 4–8 adds, 4–8 tanh evaluations |
| Additional weighted vectors per token per cycle | 4 × 512 → 2 × 4 × 512 elements |
| Additional KV banks or expert dispatches | 0 |

[RoutedCompare](../../models/mantis_raptor/model.py) already bypasses Turbo’s fused single-token decoder. Its current `mantis_compare_prep` returns only one write, and `mantis_compare_writeback` receives one combined update. Split needs `Q`, `K` and `z` from preparation; Key/QK Split needs `D` and `R` separately until writeback, while Full Expert Split retains the two unsummed expert outputs `[n_tok, 2, 512]` before reducing across `top_k`. Preserve the donor’s rounding of `D + R`, accumulate the original write and correction(s) in FP32, then cast once on output. With routed B disabled, apply only `w Dᵀ`.

**Backend parity for latency screening.** Do not compare a pure-PyTorch Split fallback against a custom-CUDA `mantis_compare_prep` / `mantis_compare_writeback` baseline when enforcing the 5% decode screen, as launch overhead will dominate 256 MACs. Match backends during the initial quality and timing comparison, and add a small fused extension to `mantis_compare_prep` and `mantis_compare_writeback` once quality clears.

The prompt prefix still runs zero cycles. The cache holds only the Prelude, four Sync layers and original latch. No coefficient survives beyond its cycle. Check full-sequence, chunked and token-wise predictions at six, nine and twelve cycles.

## The experiment that decides the design

Fork the raw `mantis_raptor_continue_1b_l40s_v1/ckpt_final.pt` into ordinary Raptor and Full Expert Split (optionally including Key Split as a 36-parameter ablation if budget allows). Use the [same Path A recipe](../../queues/mantis_raptor_1b_stage2_m5.yaml) for 10,000 updates, including replay, matched depth draws and the same logical batches. Keep the 4,096-position physical limit for the first desktop trial. Evaluate final EMA checkpoints at nine cycles before running any M5 alignment.

| Check | What it tests |
|---|---|
| Donor pre-check (`|z|`, `1 − w²`, `b_update_cosine`) | Whether saturation could mask Split or dense/routed already collide |
| Shared write versus corrected expert writes after matched training | Whether the extra directions improve learning |
| Set `v₁ = v₂ = w` (and `δb_exp = 0` separately) at evaluation | Whether prediction relies on dense/routed split and per-expert targets |
| Disable routed B while preserving dense B | Whether the new implementation preserves the original intervention |
| Compare the 2nd and 3rd singular values of ΔL by cycle and task | Whether the additional write directions carry appreciable signal |
| Identical lanes and zero signed difference | All three updates must vanish even with nonzero offsets |

Verify gradients to every write vector, optimizer membership, cached parity and deterministic save/resume. Profile batch-one decode and peak training memory on the same GPU and matched backend for all arms.

**Decision.** Use [complete Lua pairs](../../scripts/eval_mantis_lua_pairs.py) as the primary endpoint. Inspect table pointers and local state, then check one-to-three-hop and four-to-five-hop rule pairs, reporting five hops separately. The historical Path A reference is 258/600 Lua, 194/200 short and 81/200 long. Compare against the rerun control. A proposed screen is a repeatable Lua gain with neither rule split down more than two percentage points and no more than 5% slower decode on matched kernels. Confirm on untouched families with a second paired training seed before combining Split with another change.
